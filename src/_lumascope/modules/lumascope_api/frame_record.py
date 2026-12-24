# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What the instrument reported about one captured frame, taken with the frame.

A saved file is written after its frame is taken -- sometimes much later,
behind a backlog, a Stop or an error abort -- and by then the camera, the
LED and the stage have moved on. A record built when the file is written
describes the scope at the write, not the frame: the next step's gain, no
LED current once the run has turned the light off. So the capture takes
these facts in the same camera-lane task as the grab and hands them on with
the frame, and the writer reads nothing live.
"""

import dataclasses
import datetime
import enum
import types
from collections.abc import Callable, Mapping
from typing import NamedTuple

import numpy as np

from _lumascope.drivers.camera import Frame
from _lumascope.modules import image_utils, wall_time
from _lumascope.modules.api_surface import api, api_fields
from _lumascope.modules.frame_validity import Judgment
from _lumascope.modules.lumascope_api.camera import AutoGainConvergence

# A frame with at least this fraction of its pixels saturated is blown -- an
# over-exposure symptom. Set high so a legitimately bright field does not
# trip it; a true blown-white frame saturates essentially every pixel. A
# record answers ``blown`` by it; the capture keeps a blown frame like any
# other.
BLOWN_FRACTION = 0.98


@api_fields('host_ns', 'camera_ticks', 'tick_hz', 'uncertainty_ns', 'wall_ns')
@dataclasses.dataclass(frozen=True)
class ClockMapping:
    """The camera's timestamp clock against the host's steady and wall clocks, measured once.

    To latch the clock is to have the camera note its reading at one
    instant. The host latches it between two reads of the scope's
    steady clock (``ScopeSession.host_steady_ns``); the latch fell somewhere inside
    that bracket, so its middle is the host time the latched value belongs to
    and half its width is how far off that can be. The read of the latched
    value comes after the bracket and is no part of it. The host's wall
    clock is read immediately before the bracket, outside it, so the
    bracket's width stays the latch's own, and is carried to the bracket's
    middle by the steady clock.

    Attributes:
        host_ns: The scope's steady clock (``ScopeSession.host_steady_ns``) at the
            middle of the bracket.
        camera_ticks: The camera's clock at the latch, in ticks.
        tick_hz: Ticks per second of the camera's clock, read from
            ``ScopeCapabilities.camera_timestamp_tick_hz``.
        uncertainty_ns: Half the bracket.
        wall_ns: The host's wall clock (``time.time_ns()``) at ``host_ns``.
    """

    host_ns: int
    camera_ticks: int
    tick_hz: int
    uncertainty_ns: int
    wall_ns: int

    def camera_ticks_at(self, host_ns: int) -> int:
        """The camera's clock at the host's steady time ``host_ns``, through
        this mapping: off by ``uncertainty_ns`` and by whatever the clocks
        drifted between ``host_ns`` and the latch."""
        return self.camera_ticks + round((host_ns - self.host_ns) * self.tick_hz / 1e9)

    def wall_time_at(self, ticks: int) -> datetime.datetime:
        """The host's wall time, local with its offset as every saved time
        is, at the camera's clock ``ticks``, through this mapping: off by
        ``uncertainty_ns`` and by whatever the clocks drifted between the
        latch and ``ticks``. One wall read anchors every tick mapped through
        it, so intervals between ticks are the camera's."""
        return wall_time.local_time(
            self.wall_ns + (ticks - self.camera_ticks) * 1_000_000_000 // self.tick_hz
        )


class SettingSource(enum.StrEnum):
    """Where a record's exposure or gain came from.

    FRAME: the frame's own chunk value, stamped by the camera on the frame
        (Pylon ace 2 / dart, the simulated camera).
    READ: a read of the camera's setting beside the grab, for a frame that
        carries no chunk value (IDS, FX2, a Basler frame whose chunk was not
        delivered): the setting in force, not a measurement of the frame.
    """

    FRAME = 'frame'
    READ = 'read'


class TimestampSource(enum.StrEnum):
    """What a record's time is.

    CAMERA_FRAME_START: the frame's start on the camera's own clock (its
        ``Timestamp`` chunk), mapped onto the host's wall clock through the
        camera's latched clock (``ClockMapping``). On the Baslers it is the
        camera's frame start, for a rolling shutter its first row's; on the
        simulated camera, its exposure's start.
    HOST_ARRIVAL: the host's wall clock when the frame arrived from the
        camera: a camera that stamps no ticks or has no latch, or a frame
        that came without its tick.
    HOST_WALLCLOCK: the host's wall clock read after the grab returned the
        frame. No longer written: it is what a still saved by ``4.0.0-beta``
        states.
    """

    CAMERA_FRAME_START = 'camera_frame_start'
    HOST_ARRIVAL = 'host_arrival'
    HOST_WALLCLOCK = 'host_wallclock'


@api_fields('at', 'source')
@dataclasses.dataclass(frozen=True)
class FrameTime:
    """When a frame was taken, with what that time is.

    One value, so a time is never stated without its source: two clocks
    give a frame its time, and a reader comparing frames must know which.

    Attributes:
        at: The frame's time, host local with its UTC offset.
        source: What ``at`` is (``TimestampSource``).

    Raises:
        ValueError: ``at`` states no offset. A time without one names no
            instant in the hour a clock change repeats, and cannot be
            compared with one that states one.
    """

    at: datetime.datetime
    source: TimestampSource

    def __post_init__(self) -> None:
        if self.at.utcoffset() is None:
            raise ValueError(
                f'a frame time states its UTC offset; {self.at.isoformat()} states none'
            )


def arrival_time(frame: Frame) -> FrameTime:
    """``frame``'s arrival from the camera on the host's wall clock: the one
    builder of an arrival time."""
    return FrameTime(at=wall_time.local_time(frame.wall_ns), source=TimestampSource.HOST_ARRIVAL)


def camera_frame_time(frame: Frame, mapping: ClockMapping) -> FrameTime | None:
    """``frame``'s start on the camera's clock, mapped through ``mapping``;
    None when the frame carries no tick. What a caller states for a frame
    without its tick is the caller's own policy."""
    ticks = _chunk_facts(frame.chunks).ticks
    if ticks is None:
        return None
    return FrameTime(at=mapping.wall_time_at(ticks), source=TimestampSource.CAMERA_FRAME_START)


class LightTiming(enum.StrEnum):
    """When a record's LED currents were read.

    BEFORE_GRAB: before the grab that took the frame (a still): the LEDs
        lit for it.
    ON_ARRIVAL: as the frame arrived from the camera (a recorded frame):
        the LEDs lit then, which is after the frame's exposure.
    """

    BEFORE_GRAB = 'before_grab'
    ON_ARRIVAL = 'on_arrival'


@api_fields(
    'auto_gain_convergence',
    'black_level',
    'binning',
    'camera_model',
    'camera_timestamp_tick_hz',
    'camera_timestamp_ticks',
    'captured_at',
    'clock_mapping',
    'dark',
    'exposure_ms',
    'exposure_source',
    'frame_id',
    'frame_significant_bits',
    'frame_white_bits',
    'frames_summed',
    'gain_db',
    'gain_source',
    'held_channel',
    'high_conversion_gain',
    'illumination_by_address_ma',
    'illumination_timing',
    'judgments',
    'saturated_fraction',
)
@dataclasses.dataclass(frozen=True)
class FrameRecord:
    """The instrument's own account of one captured frame.

    A field the instrument did not report is None. A still's record and a
    recorded frame's are built the same way.

    Attributes:
        captured_at: When the frame was taken, with what that time is
            (``FrameTime``).
        exposure_ms: The frame's exposure, in ms. For a summed capture this
            is each frame's exposure, not the total; ``frames_summed`` says how many.
            None for a recorded frame that carries no exposure of its own.
        exposure_source: Whether ``exposure_ms`` is the frame's own or the
            setting read beside the grab (``SettingSource``); None exactly
            when ``exposure_ms`` is.
        gain_db: Gain the frame was taken at, in dB; None as
            ``exposure_ms`` is.
        gain_source: Whether ``gain_db`` is the frame's own or the setting
            read beside the grab; None exactly when ``gain_db`` is.
        black_level: The camera's black level parameter the frame was taken
            at, in the camera's own units (``CameraAPI.read_black_level``).
            None for a recorded frame: no frame reports it.
        high_conversion_gain: Whether the camera's high conversion gain was
            on, as the camera last took it (``CameraAPI.high_conversion_gain``);
            False on a camera without the mode; None when not known.
        illumination_by_address_ma: Drive current of each LED address lit for the
            frame, by address. An address that was off is absent.
        illumination_timing: When those currents were read
            (``LightTiming``).
        frames_summed: Number of frames summed into the image.
        frame_significant_bits: The depth each summed frame was delivered at
            (the driver's per-frame stamp). With ``frames_summed`` it is what
            the sum's tag and its saturation are worked out from.
        frame_white_bits: The depth whose full scale the image is shown
            white at, a sum's included: ``frame_significant_bits``, or below
            it for a frame whose values pass one pixel's full scale
            (``Frame.white_bits``).
        camera_timestamp_ticks: The camera's own clock for the frame
            (for a summed capture, the first frame's).
        camera_timestamp_tick_hz: Ticks per second of ``camera_timestamp_ticks``' clock
            (``ScopeCapabilities.camera_timestamp_tick_hz``).
        frame_id: The camera's frame counter for the frame.
        binning: Binning the frame was delivered at.
        camera_model: The camera that took it.
        clock_mapping: The camera's clock mapped onto the host's, latched
            by the capture at the top of the cycle that grabbed the frame,
            before it began waiting for its changes (``ClockMapping``); None on a
            camera without a latch (``capabilities.camera_has_clock_latch``),
            and when the latch probe failed as the camera came up.
        judgments: The frame judged against each source's last change, as
            ``ImagingAPI.judge_frame`` judges one: for a summed capture, the first
            frame summed. Empty when no change has been recorded; None for
            a recorded frame, which is never judged.
        saturated_fraction: The fraction of the frame's pixels at or near
            full scale, measured when the
            capture asked for the check (``measure_saturation``); for a summed
            capture, its most saturated frame's, or the sum's own where that
            is more: a sum too bright for its 16 bits loses counts though no
            frame of it did. None when it did not ask.
        dark: True when the image kept has essentially no pixel above the
            dark floor while illumination was commanded on; a summed
            capture is judged as summed, against one frame's white.
            The frame is kept either way. None when the capture did not
            judge it (no LED on, or ``accept_dark``).
        held_channel: The key name of the channel whose stored settings the
            camera held for the grab; None when it held no channel's, after a raw camera write or with the settings a run's
            step wrote. The frame's own exposure and gain are
            ``exposure_ms`` and ``gain_db`` either way.
        auto_gain_convergence: Where the standing auto-gain arm landed when the capture
            locked it (``AutoGainConvergence``); None when no arm stood.
            The lock's exposure and gain are ``exposure_ms`` and ``gain_db``.
    """

    captured_at: FrameTime
    exposure_ms: float | None
    exposure_source: SettingSource | None
    gain_db: float | None
    gain_source: SettingSource | None
    black_level: float | None
    high_conversion_gain: bool | None
    illumination_by_address_ma: Mapping[int, float]
    illumination_timing: LightTiming
    frames_summed: int
    frame_significant_bits: int
    frame_white_bits: int
    camera_timestamp_ticks: int | None
    camera_timestamp_tick_hz: int | None
    frame_id: int | None
    binning: int
    camera_model: str | None
    clock_mapping: ClockMapping | None
    judgments: tuple[Judgment, ...] | None
    saturated_fraction: float | None
    dark: bool | None
    held_channel: str | None
    auto_gain_convergence: AutoGainConvergence | None

    def __post_init__(self):
        # A setting is stated with where it came from, or not at all.
        for value, source, name in (
            (self.exposure_ms, self.exposure_source, 'exposure'),
            (self.gain_db, self.gain_source, 'gain'),
        ):
            if (value is None) != (source is None):
                raise ValueError(f'a record states its {name} and its source together, or neither')
        # Frozen all the way down: the record travels to another thread and
        # is read there, so its mapping must not be shared with the capture's.
        object.__setattr__(
            self,
            'illumination_by_address_ma',
            types.MappingProxyType(dict(self.illumination_by_address_ma)),
        )

    @property
    def blown(self) -> bool | None:
        """Whether the frame is blown (``BLOWN_FRACTION``); None when its
        saturation was not measured."""
        if self.saturated_fraction is None:
            return None
        return self.saturated_fraction >= BLOWN_FRACTION


class _ChunkFacts(NamedTuple):
    """What a frame's own chunks state, in the record's units; None where
    the frame carried none."""

    exposure_ms: float | None
    gain_db: float | None
    ticks: int | None
    frame_id: int | None


def _chunk_facts(chunks: Mapping[str, int | float] | None) -> _ChunkFacts:
    """The one reading of a frame's chunks, for a still and a recorded frame
    alike: ``ExposureTime`` arrives in microseconds."""
    chunks = chunks or {}
    exposure_us = chunks.get('ExposureTime')
    ticks = chunks.get('Timestamp')
    frame_id = chunks.get('FrameID')
    return _ChunkFacts(
        exposure_ms=exposure_us / 1000.0 if exposure_us is not None else None,
        gain_db=chunks.get('Gain'),
        ticks=int(ticks) if ticks is not None else None,
        frame_id=int(frame_id) if frame_id is not None else None,
    )


def grab_record(
    *,
    captured_at: FrameTime,
    chunks: Mapping[str, int | float],
    read_exposure_ms: Callable[[], float],
    read_gain_db: Callable[[], float],
    black_level: float | None,
    high_conversion_gain: bool | None,
    lit: Mapping[int, float],
    frames_summed: int,
    frame_significant_bits: int,
    frame_white_bits: int,
    binning: int,
    camera_model: str | None,
    camera_timestamp_tick_hz: int | None,
    clock_mapping: ClockMapping | None,
    judgments: tuple[Judgment, ...],
    saturated_fraction: float | None,
    dark: bool | None,
    held_channel: str | None,
    auto_gain_convergence: AutoGainConvergence | None,
) -> FrameRecord:
    """The record of a still, built on the grab's lane beside the grab.

    Exposure and gain are the frame's chunk values where the camera stamps
    them; a frame without them takes ``read_exposure_ms`` / ``read_gain_db``,
    the camera's setting read here, beside the grab -- the nearest the frame
    has to its own account. A read the camera does not answer raises and
    fails the capture. ``chunks`` and ``captured_at`` are one frame's: for a
    summed capture, the first frame summed.
    """
    facts = _chunk_facts(chunks)
    if facts.exposure_ms is not None:
        exposure_ms, exposure_source = facts.exposure_ms, SettingSource.FRAME
    else:
        exposure_ms, exposure_source = read_exposure_ms(), SettingSource.READ
    if facts.gain_db is not None:
        gain_db, gain_source = facts.gain_db, SettingSource.FRAME
    else:
        gain_db, gain_source = read_gain_db(), SettingSource.READ
    return FrameRecord(
        captured_at=captured_at,
        exposure_ms=exposure_ms,
        exposure_source=exposure_source,
        gain_db=gain_db,
        gain_source=gain_source,
        black_level=black_level,
        high_conversion_gain=high_conversion_gain,
        illumination_by_address_ma=lit,
        illumination_timing=LightTiming.BEFORE_GRAB,
        frames_summed=frames_summed,
        frame_significant_bits=frame_significant_bits,
        frame_white_bits=frame_white_bits,
        camera_timestamp_ticks=facts.ticks,
        camera_timestamp_tick_hz=camera_timestamp_tick_hz,
        frame_id=facts.frame_id,
        binning=binning,
        camera_model=camera_model,
        clock_mapping=clock_mapping,
        judgments=judgments,
        saturated_fraction=saturated_fraction,
        dark=dark,
        held_channel=held_channel,
        auto_gain_convergence=auto_gain_convergence,
    )


def delivered_frame_record(
    *,
    captured_at: FrameTime,
    chunks: Mapping[str, int | float] | None,
    frame_significant_bits: int,
    frame_white_bits: int,
    lit: Mapping[int, float],
    held_channel: str | None,
    high_conversion_gain: bool | None,
    binning: int,
    camera_model: str | None,
    camera_timestamp_tick_hz: int | None,
) -> FrameRecord:
    """The record of a recorded frame, built on the camera callback as it arrives.

    Nothing here reads the camera: the callback must not raise, and a read
    there would be a second camera call per frame. So the frame states only
    what it carries -- exposure, gain, ticks and frame id from its chunks,
    none where it has no chunks, since a setting can change while the
    recording runs -- and what was true as it arrived: the LEDs lit, the
    channel the camera held and its conversion gain. The binning, camera
    and tick rate are the recording's, fixed while it runs. No black level
    (no frame reports it), no judgments (a recorded frame is never judged),
    no clock mapping, saturation or auto-gain lock.
    """
    facts = _chunk_facts(chunks)
    return FrameRecord(
        captured_at=captured_at,
        exposure_ms=facts.exposure_ms,
        exposure_source=SettingSource.FRAME if facts.exposure_ms is not None else None,
        gain_db=facts.gain_db,
        gain_source=SettingSource.FRAME if facts.gain_db is not None else None,
        black_level=None,
        high_conversion_gain=high_conversion_gain,
        illumination_by_address_ma=lit,
        illumination_timing=LightTiming.ON_ARRIVAL,
        frames_summed=1,
        frame_significant_bits=frame_significant_bits,
        frame_white_bits=frame_white_bits,
        camera_timestamp_ticks=facts.ticks,
        camera_timestamp_tick_hz=camera_timestamp_tick_hz,
        frame_id=facts.frame_id,
        binning=binning,
        camera_model=camera_model,
        clock_mapping=None,
        judgments=None,
        saturated_fraction=None,
        dark=None,
        held_channel=held_channel,
        auto_gain_convergence=None,
    )


@api_fields('kept', 'of')
@dataclasses.dataclass(frozen=True)
class SumProgress:
    """How far a sum has got: handed to ``sum_iteration_callback`` after each frame it keeps.

    Attributes:
        kept: The frames kept so far, from 1. A change that lands while the
            sum is taken (a gain, a light, a move) starts the sum again, and
            ``kept`` again from 1, so it never runs past ``of``.
        of: The frames the sum takes.
    """

    kept: int
    of: int


@api_fields('image', 'record')
@dataclasses.dataclass(frozen=True, eq=False)
class CapturedStill:
    """One captured still: its pixels and the instrument's record of them, together.

    Handed back by the grab that took them, so no caller reads a frame's
    record from a slot the next capture replaces. Two are equal only when
    they are the same still.

    Attributes:
        image: The captured array, read-only: the frame, a sum, or its 8-bit
            rendering.
        record: The instrument's account of the frame (``FrameRecord``).
    """

    image: np.ndarray
    record: FrameRecord

    @api(in_process=True)
    @property
    def significant_bits(self) -> int:
        """The depth of ``image``: 8 for an 8-bit array, else the bits its sum
        can reach; a single frame is its own depth.

        The one depth rule every save, evidence and display consumer
        shares, from the frame's own record: a depth read later from the
        camera describes the camera then, not this frame. A saved still
        records the same depth (``SavedStill.significant_bits``).

        Raises:
            Nothing.
        """
        if self.image.dtype == np.uint8:
            return 8
        return image_utils.summed_significant_bits(
            self.record.frames_summed, self.record.frame_significant_bits
        )

    @property
    def full_scale(self) -> int:
        """The value at which ``image`` is saturated: 255 for an 8-bit array,
        else what its sum can hold (``image_utils.summed_full_scale``), never
        the depth's power of two."""
        if self.image.dtype == np.uint8:
            return 255
        return image_utils.summed_full_scale(
            self.record.frames_summed, self.record.frame_significant_bits
        )
