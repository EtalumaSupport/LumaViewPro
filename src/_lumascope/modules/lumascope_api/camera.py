# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""CameraAPI -- sub-API for the camera's settings and their stores.

CameraAPI owns the camera's state: the camera cache, the held-channel record
and the auto-gain arm (under _state_lock), the camera lock, the camera
change listeners and the dispatch of camera commands onto the camera lane.
It writes the camera and saves the stored camera settings through the
writer a session binds (``Lumascope.bind_settings``). The capture
(``ImagingAPI``) holds a reference to it and calls its private hold, lock,
resume and dispatch members.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import logging as _logging
import threading
import time
import types
import typing
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import _lumascope.modules.binning as binning
import _lumascope.modules.common_utils as common_utils
import _lumascope.modules.image_mode as image_mode
from _lumascope.modules.image_mode import ImageMode
from _lumascope.modules.closed_sets import refuse_unless_offered
from _lumascope.lib.real_numbers import is_finite_number
from _lumascope.modules.finite_number import (
    cap_stored_value,
    refuse_unless_finite_number,
)
from _lumascope.modules.request_fields import key_path, refuse_unless_kind
from _lumascope.drivers import host_clock
from _lumascope.drivers.camera import AutoGainProfile, Frame
from _lumascope.drivers.exceptions import (
    CameraNoAnswerError,
    CameraReadFailedError,
    CameraWriteFailedError,
    HardwareError,
)
from _lumascope.lib.lumascope_error import Fault
from _lumascope.lvp_logger import logger
from _lumascope.lib.log_helpers import VERBOSE
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    AutoGainNotSettledError,
    AutoGainStillMovingNotice,
    CameraSettingFailedError,
    CameraSettingUnsupportedError,
    ControlSessionRefusedError,
    ExposureAtMaximumNotice,
    ExposureAtMinimumNotice,
    HardwareCommandRefusedError,
    Limits,
    MissingPart,
    SettingRefusedError,
    ValueClampedNotice,
)
from _lumascope.modules.scope_parts import Board, Part
from _lumascope.modules.activity_claim import ActivityHolder, current_taking, guarded_write
from _lumascope.modules.live_work import WorkKind
from _lumascope.modules.frame_validity import Change, FrameValidity, FrameValiditySource, MetBy
from _lumascope.modules.scope_capabilities import FrameSize, ScopeCapabilities
from _lumascope.modules.notification_center import notifications
from _lumascope.modules.sequential_io_executor import IOTask, SequentialIOExecutor
from _lumascope.modules.api_surface import Admission, api, api_fields
from _lumascope.modules.lumascope_api._constants import refuse_inverted_gain_range

if TYPE_CHECKING:
    from _lumascope.drivers.camera import Camera
    from _lumascope.modules.lumascope_api._lumascope import Lumascope

_api_log = _logging.getLogger('LVP.api')


# What a dispatched camera command does when no camera is connected: it is
# refused, naming the camera, unless its dispatch names the answer it is
# satisfied with -- an off whose end state already holds -- or leaves the
# question to its body, which alone can read what it was asked to do.
_REFUSED_WHEN_ABSENT = object()
_DECIDED_IN_BODY = object()

# The camera cache with no camera behind it: at construction, and again when
# the scope disconnects, so no read describes a camera that has left. Every
# value is None, unknown, until the camera reports it or takes a write.
_NO_CAMERA_CACHE = {
    'gain_db': None,
    'exposure_ms': None,
    'frame_size': None,
    'pixel_format': None,
    'binning': None,
    'black_level': None,
    'auto_gain': None,
    'auto_exposure': None,
    'high_conversion_gain': None,
    'line_noise_reduction': None,
}


def _camera_not_connected(member: str) -> HardwareCommandRefusedError:
    """The refusal of ``member`` for want of a camera, raised by whoever asked.

    Built from the asker's own answer, never a second poll: a camera that
    answered connected on a re-ask would leave the refusal unraised.
    """
    part = MissingPart(Part.CAMERA)
    return HardwareCommandRefusedError(part.reason, member, missing=part)


def _no_camera_cache() -> dict:
    """A fresh copy of ``_NO_CAMERA_CACHE``."""
    return dict(_NO_CAMERA_CACHE)


# A camera member that stores what it writes, admitted and counted by the
# session's claim (``guarded_write``); a scope no session composes has none.
_guarded_write = guarded_write(lambda camera: camera._scope._activity_claim)


class AutoGainConvergence(enum.StrEnum):
    """Where a continuous auto-gain arm landed when the capture locked it.

    The camera's loop moves two axes, exposure and gain, so a limit state
    is the pair at one end of both; an exposure at its ceiling with gain
    still under its limit is a converged lock, the loop having raised gain
    instead.

    CONVERGED: target brightness reached inside the arm's range.
    AT_MAXIMUM: exposure at the arm's ceiling and gain at its maximum -- the
        scene is too dark for the range, so target brightness was not
        reached.
    AT_MINIMUM: exposure at or below the class usable floor and gain at its
        minimum -- the scene is too bright for the range.
    FAILED: the camera reported no usable achieved value, so the capture
        ran without an exposure/gain evidence gate.
    NOT_SETTLED: a capture took its frame while the loop was still moving,
        or after the scene changed under its lock, so the frame may be too
        dark or too bright; it says so in place of any limit state, which
        claims a loop that arrived. Only a capture answers it, never
        ``lock_auto_gain``.
    The limit states are outcomes, not failures: the frame is saved with
    the achieved values and a run continues.
    """

    CONVERGED = 'converged'
    AT_MAXIMUM = 'at_maximum'
    AT_MINIMUM = 'at_minimum'
    FAILED = 'failed'
    NOT_SETTLED = 'not_settled'


# How near an axis's limit the achieved value is still at it: an exposure is
# read back quantised to the sensor's line time, a gain to the node's step.
_EXPOSURE_AT_LIMIT = 0.01
_GAIN_AT_LIMIT_DB = 0.05


def _lock_state(
    exposure_ms: float,
    gain_db: float,
    settings: AutoGainSettings,
    ceiling_ms: float | None,
) -> AutoGainConvergence:
    """Where an arm landed, judged on both of the loop's axes.

    ``ceiling_ms`` is the exposure ceiling the arm wrote, resolved against
    the camera's range; the gain limits are the arm's own, which the camera
    took or refused the arm.
    """
    floor = settings.min_exposure_ms or None
    if (
        ceiling_ms is not None
        and exposure_ms >= ceiling_ms * (1 - _EXPOSURE_AT_LIMIT)
        and gain_db >= settings.max_gain_db - _GAIN_AT_LIMIT_DB
    ):
        return AutoGainConvergence.AT_MAXIMUM
    if (
        floor is not None
        and exposure_ms <= floor * (1 + _EXPOSURE_AT_LIMIT)
        and gain_db <= settings.min_gain_db + _GAIN_AT_LIMIT_DB
    ):
        return AutoGainConvergence.AT_MINIMUM
    return AutoGainConvergence.CONVERGED


class CameraAutoMode(enum.StrEnum):
    """What one of the camera's auto loops is doing, as the camera reports it.

    ONCE: a one-shot the camera is still running; it turns itself Off when
        done, so it is the one mode that changes without a write.
    """

    OFF = 'off'
    ONCE = 'once'
    CONTINUOUS = 'continuous'


# The auto modes a caller sets: a one-shot is ``auto_gain_once``'s, which runs
# both loops.
type SettableAutoMode = typing.Literal[CameraAutoMode.OFF, CameraAutoMode.CONTINUOUS]

# A driver reads a mode as GenICam's ``GainAuto`` and ``ExposureAuto`` name it.
_AUTO_MODE_OF_GENICAM = {
    'Off': CameraAutoMode.OFF,
    'Once': CameraAutoMode.ONCE,
    'Continuous': CameraAutoMode.CONTINUOUS,
}


@api_fields(
    'max_exposure_ms',
    'max_gain_db',
    'min_exposure_ms',
    'min_gain_db',
    'profile',
    'target_brightness',
)
@dataclasses.dataclass(frozen=True)
class AutoGainSettings:
    """What the camera's auto-gain aims for, and the bounds it settles in.

    Building one judges nothing; the member that takes it
    (``set_auto_gain``) refuses a field outside its range,
    ``'out_of_range'``, and a minimum gain above the maximum,
    ``'gain_range_inverted'``.

    Attributes:
        target_brightness: The brightness the loop drives the frame to, a
            fraction of full scale: above 0, at most 1.
        min_gain_db: The lowest gain the loop may set, in dB, 0 or more.
        max_gain_db: The highest gain the loop may set, in dB, at least
            ``min_gain_db``.
        max_exposure_ms: The longest exposure the loop may set, in ms, above
            0; None for the camera's own longest.
        min_exposure_ms: The exposure at or below which a lock with gain at
            its minimum is ``AT_MINIMUM``, in ms, above 0; None for no floor.
            Under ``MINIMIZE_EXPOSURE`` it is also the loop's lower exposure
            bound; under ``MINIMIZE_GAIN`` the loop may go below it, to the
            camera's shortest.
        profile: Which the loop moves first, exposure or gain.
            A channel's stored auto-gain is armed with ``MINIMIZE_GAIN`` for
            a transmitted-light channel, ``MINIMIZE_EXPOSURE`` for a
            fluorescence one.
    """

    target_brightness: float
    min_gain_db: float
    max_gain_db: float
    max_exposure_ms: float | None = None
    min_exposure_ms: float | None = None
    profile: AutoGainProfile = AutoGainProfile.MINIMIZE_GAIN

    @classmethod
    def for_channel(cls, channel: str, stored: Mapping[str, Any]) -> AutoGainSettings:
        """The settings a channel's auto-gain arm takes from the stored ``auto_gain`` block.

        The one composition of a channel's arm. By the channel's kind of
        light: its target (``target_fraction``), since a sparse fluorescence
        field reaches a bright mean only with its bright objects clipped; its
        exposure ceiling (``max_exposure_ms``), so the loop cannot drive the
        sensor toward its native maximum on a dim scene, washing out
        brightfield and making the live view's loop hunt; its floor, so a
        lock can say whether the exposure bottomed out of the usable range;
        and its profile, the axis the loop moves first. The gain limits are
        the block's, for every kind.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, a channel whose kind of
                light offers no auto-gain (luminescence); ``offered`` names
                the release's channels that do.
        """
        import _lumascope.modules.config_helpers as config_helpers

        kind = config_helpers.ag_ae_channel_class(channel)
        if kind not in config_helpers.AG_AE_PROFILE:
            raise ArgumentRefusedError(
                'not_offered',
                argument='channel',
                value=channel,
                offered=tuple(
                    name
                    for name in common_utils.get_channels()
                    if config_helpers.ag_ae_channel_class(name) in config_helpers.AG_AE_PROFILE
                ),
            )
        return cls(
            target_brightness=stored['target_fraction'][kind],
            min_gain_db=stored['min_gain_db'],
            max_gain_db=stored['max_gain_db'],
            max_exposure_ms=float(stored['max_exposure_ms'][kind]),
            min_exposure_ms=config_helpers.get_ag_ae_min_exposure_ms(channel),
            profile=config_helpers.get_ag_ae_profile(channel),
        )


@dataclasses.dataclass(frozen=True)
class KeptLock:
    """An auto-gain lock a still leaves on the camera for the next one.

    Attributes:
        lock: What the lock found.
        changes: Every source's change count (``FrameValidity.invalidation_counts``)
            the lock holds for: one more of any, and the scene or the camera
            is no longer what the loop settled on.
        locked_at_seq: The frames the camera had delivered at the lock.
        last_still_seq: The frames it had delivered as the last still under
            the lock ended.
    """

    lock: AutoGainLock
    changes: Mapping[FrameValiditySource, int]
    locked_at_seq: int
    last_still_seq: int = 0


@dataclasses.dataclass(frozen=True)
class _AutoGainArm:
    """A commanded continuous auto-gain arm, held until a capture locks it.

    resume_after_capture: a live-view arm is re-armed after the capture
    so the view keeps adjusting; a protocol step's arm stays locked Off
    until the next step arms again.

    max_exposure_ms: the exposure ceiling the camera was armed with -- the
    stored ``max_exposure_ms`` resolved against the camera's range
    (``CameraAPI._applied_ae_bounds_ms``), None when the arm had none. Every
    reader of the arm's ceiling reads this, never the stored value.

    kept: the lock a run of stills shares, the camera's loop off under it
    until it is turned back on; None while the loop runs.
    """

    settings: AutoGainSettings
    resume_after_capture: bool
    max_exposure_ms: float | None
    kept: KeptLock | None = None


@dataclasses.dataclass(frozen=True)
class ChannelCameraRequest:
    """A channel's stored camera settings, read from its store, for the camera to take.

    Built only by ``CameraAPI._channel_request``, from the channel's store,
    or from the store as a channel write is about to leave it
    (``hold_channel_writing``), so no caller hands the camera settings the
    channel does not have, or is not about to have, stored.

    Attributes:
        gain_db: The channel's stored gain, in dB.
        exposure_ms: The channel's stored exposure, in ms.
        auto_gain: Whether the channel's gain is set by auto-gain; False
            for a channel that offers none (luminescence).
        auto_gain_settings: The stored auto-gain settings with the
            channel's exposure ceiling and floor
            (``AutoGainSettings.for_channel``); None exactly when the
            channel offers no auto-gain, so it has no arm to compose.
    """

    gain_db: float
    exposure_ms: float
    auto_gain: bool
    auto_gain_settings: AutoGainSettings | None


@dataclasses.dataclass(frozen=True)
class _HeldChannel:
    """The channel whose stored settings the camera holds.

    ``request`` is what the channel's store asked for: the comparison that
    decides whether a channel must be put on the camera again. It is None
    when the camera refused part of it, so the next ask writes again.
    ``taken`` is what the camera took, which differs from the request when
    a value outside the camera's range was clamped.
    """

    channel: str
    request: ChannelCameraRequest | None
    taken: CameraSettingsInEffect


@api_fields(
    'exposure_ms',
    'gain_db',
    'max_exposure_ms',
    'settings',
    'settle',
    'state',
    'stored_exposure_ms',
)
@dataclasses.dataclass(frozen=True)
class AutoGainLock:
    """The result of locking an auto-gain arm.

    Attributes:
        state: Where the arm landed; None when no arm was recorded, so
            nothing was locked and nothing was written to the camera.
        exposure_ms: The exposure the auto loop reached, in ms, written back
            as the manual exposure; None when ``state`` is None or
            ``FAILED``.
        gain_db: The gain the auto loop reached, in dB, written back as the
            manual gain; None exactly when ``exposure_ms`` is.
        max_exposure_ms: The exposure ceiling the camera was armed with, in
            ms: ``settings.max_exposure_ms`` held to the camera's range, so
            it differs from the stored value when the camera cannot reach
            it; None when the arm had none.
        resume_after_capture: Whether the arm is re-armed after the capture,
            or after the run of stills that shares the lock (a live-view
            arm), rather than left at the locked values (a protocol step's).
        settings: The auto-gain settings the arm was armed with, used to
            re-arm it; None when no arm was recorded.
        stored_exposure_ms: The exposure a caller stores as the channel's
            manual setting after the lock: ``exposure_ms`` raised to the
            arm's ``min_exposure_ms``, so a stored setting never makes
            near-black captures of ordinary scenes; ``exposure_ms`` keeps
            what the camera reached. None when ``exposure_ms`` is.
        settle: How the arm's settle ended, read once the lock turned the
            loop off: ``STEADY``, the loop held still; ``COUNT``, it met the
            ceiling without; ``END``, the lock came before either (an
            autofocus or a session locking a live arm). None when no arm was
            recorded, or the loop's off was refused, so it may still run.
    """

    state: AutoGainConvergence | None
    exposure_ms: float | None = None
    gain_db: float | None = None
    max_exposure_ms: float | None = None
    resume_after_capture: bool = False
    settings: AutoGainSettings | None = None
    stored_exposure_ms: float | None = None
    settle: MetBy | None = None

    def __post_init__(self) -> None:
        # Both achieved values or neither: a consumer that keeps the lock's
        # gain and a snapshot's exposure would leave a mixed camera state.
        if (self.exposure_ms is None) != (self.gain_db is None):
            raise ValueError(
                'AutoGainLock carries exposure_ms and gain_db together or not at all; '
                f'got exposure_ms={self.exposure_ms!r} gain_db={self.gain_db!r}'
            )
        # The values are what the lock reached, so a lock carries them
        # exactly when its state says it reached them: a consumer asks
        # whether the values are there, and the answer agrees with the state.
        reached = self.state not in (None, AutoGainConvergence.FAILED)
        if reached != (self.exposure_ms is not None):
            raise ValueError(
                f'AutoGainLock in state {self.state!r} carries the achieved values '
                'exactly when it reached them (every state but FAILED); '
                f'got exposure_ms={self.exposure_ms!r} gain_db={self.gain_db!r}'
            )


def _settle_words(change: Change | None, settle: MetBy | None) -> str:
    """How an auto-gain arm's settle ended, for the lock's log line: what met
    it (``unmet`` when nothing has) and its frames: those handed over before
    its end, else those counted toward it."""
    if change is None:
        return 'none'
    frames = (
        change.ended_seq - change.at_seq if change.ended_seq is not None else len(change.credits)
    )
    return f'{settle.value if settle is not None else "unmet"}+{frames}fr'


def stored_exposure_after_lock(exposure_ms: float, floor_ms: float | None) -> float:
    """The exposure to store as a manual setting after an auto-gain lock."""
    return max(exposure_ms, floor_ms) if floor_ms is not None else exposure_ms


def _refuse_a_contradicted_clamp(
    record: object, stored: object, applied: object, clamped: bool
) -> None:
    """Raise unless ``clamped`` says whether ``applied`` differs from ``stored``.

    clamped is not a caller's opinion: it is whether the write differs from
    the intent. A consumer that renders one while testing the other would
    report a limit that is not being applied.
    """
    if clamped != (applied != stored):
        raise ValueError(
            f'{type(record).__name__}: clamped={clamped!r} contradicts '
            f'stored={stored!r} applied={applied!r}'
        )


# What a stored camera setting actually becomes on the attached body, one
# record per setting, each in its setting's unit. A stored gain or exposure
# is the user's committed intent and outlives whichever camera happens to be
# attached. A smaller body cannot reach it, so the value written to hardware
# is the camera's limit while the stored value is left alone -- put a capable camera
# back and the intent applies again.
#
# The three facts travel together because both consumers need all three: the
# apply path writes the applied value, and a display has to show the stored
# one while saying the camera is holding it down. Handing out a bare number
# would make each consumer recompute ``clamped`` for itself, which is the
# second answerer these records exist to prevent.


@api_fields('applied_db', 'clamped', 'stored_db')
@dataclasses.dataclass(frozen=True)
class AppliedGain:
    """What a stored gain becomes on the attached camera, in dB (``applied_gain_db_for``).

    Attributes:
        stored_db: The gain the channel stores, in dB, unchanged.
        applied_db: The gain the camera is given, in dB: ``stored_db`` held
            to the camera's gain range, or ``stored_db`` itself when no
            camera publishes one.
        clamped: Whether ``applied_db`` differs from ``stored_db``.
    """

    stored_db: float
    applied_db: float
    clamped: bool

    def __post_init__(self) -> None:
        _refuse_a_contradicted_clamp(self, self.stored_db, self.applied_db, self.clamped)


@api_fields('applied_ms', 'clamped', 'stored_ms')
@dataclasses.dataclass(frozen=True)
class AppliedExposure:
    """What a stored exposure becomes on the attached camera, in ms (``applied_exposure_ms_for``).

    Attributes:
        stored_ms: The exposure the channel stores, in ms, unchanged.
        applied_ms: The exposure the camera is given, in ms: ``stored_ms``
            held to the camera's exposure range, or ``stored_ms`` itself when
            no camera publishes one.
        clamped: Whether ``applied_ms`` differs from ``stored_ms``.
    """

    stored_ms: float
    applied_ms: float
    clamped: bool

    def __post_init__(self) -> None:
        _refuse_a_contradicted_clamp(self, self.stored_ms, self.applied_ms, self.clamped)


@dataclasses.dataclass(frozen=True)
class AppliedWrite:
    """What a write's gain and exposure become on the attached camera (``applied_write_for``).

    Attributes:
        gain: The gain the write asked for, as the camera is given it; None
            when it asked for none.
        exposure: The exposure the write asked for, as the camera is given
            it; None when it asked for none.
    """

    gain: AppliedGain | None
    exposure: AppliedExposure | None


@dataclasses.dataclass(frozen=True)
class CameraSettingsInEffect:
    """The gain and the exposure on the camera after a write (``apply``).

    Each differs from the request when it was past the camera's range or
    the camera snapped it.

    Attributes:
        gain_db: The gain now in effect, in dB; None when it is not known
            (``set_gain_db`` says when) or the write asked for none.
        exposure_ms: The exposure now in effect, in ms; None when it is not
            known (``set_exposure_ms`` says when) or the write asked for
            none.
    """

    gain_db: float | None
    exposure_ms: float | None


def _applied_gain(stored_gain_db: float, limits: CameraSettingLimits | None) -> AppliedGain:
    """``stored_gain_db`` held to ``limits``' gain range; as it is with no range."""
    stored, applied = cap_stored_value(
        float(stored_gain_db),
        limits.min_gain_db if limits else None,
        limits.max_gain_db if limits else None,
    )
    return AppliedGain(stored_db=stored, applied_db=applied, clamped=applied != stored)


def _applied_exposure(
    stored_exposure_ms: float, limits: CameraSettingLimits | None
) -> AppliedExposure:
    """``stored_exposure_ms`` held to ``limits``' exposure range; as it is with no range."""
    stored, applied = cap_stored_value(
        float(stored_exposure_ms),
        limits.min_exposure_ms if limits else None,
        limits.max_exposure_ms if limits else None,
    )
    return AppliedExposure(stored_ms=stored, applied_ms=applied, clamped=applied != stored)


@api_fields(
    'min_gain_db', 'max_gain_db', 'max_analog_gain_db', 'min_exposure_ms', 'max_exposure_ms'
)
@dataclasses.dataclass(frozen=True)
class CameraSettingLimits:
    """The gain and exposure the attached camera takes now (``CameraAPI.setting_limits``).

    Read from the camera when it connects and again after each change of its
    readout, since these move with it: the exposure floor rises from Mono8
    to Mono12 on the Baslers and falls at binning 2 on the IDS. A limit the
    camera does not declare is None, and that end is not held.

    Attributes:
        min_gain_db: The least gain the camera takes, in dB.
        max_gain_db: The most gain the camera applies, digital stage
            included, in dB.
        max_analog_gain_db: The most gain before a digital stage, in dB,
            past which the camera multiplies digitized values and the noise
            with the signal: the analog maximum the camera's profile
            documents, or, for a camera whose profile states no digital
            stage, its gain maximum (all its gain is analog); None for a
            camera with a digital stage and no documented split.
        min_exposure_ms: The shortest exposure the camera takes, in ms.
        max_exposure_ms: The longest exposure the camera takes, in ms.
    """

    min_gain_db: float | None
    max_gain_db: float | None
    max_analog_gain_db: float | None
    min_exposure_ms: float | None
    max_exposure_ms: float | None


def _a_number(value: object) -> float | None:
    if not is_finite_number(value):
        return None
    return float(value)


def _setting_limits_of(driver: Camera, capabilities: ScopeCapabilities) -> CameraSettingLimits:
    """The gain and exposure range ``driver``'s camera reports now.

    The analog maximum is the one the camera's profile documents
    (``capabilities``), or, for a camera with no digital stage, the gain
    maximum read now.

    Raises:
        HardwareError: A read of the range failed.
    """
    gain_max = _a_number(driver.max_gain)
    gain_max = gain_max if gain_max is not None and gain_max > 0 else None
    exposure_min = driver.min_exposure
    exposure_max = driver.max_exposure
    analog_max = capabilities.camera_analog_gain_max_db
    if analog_max is None and not capabilities.camera_gain_has_digital:
        analog_max = gain_max
    return CameraSettingLimits(
        min_gain_db=_a_number(driver.min_gain),
        max_gain_db=gain_max,
        max_analog_gain_db=analog_max,
        min_exposure_ms=(
            float(exposure_min) if common_utils.is_valid_exposure_ms(exposure_min) else None
        ),
        max_exposure_ms=(
            float(exposure_max) if common_utils.is_valid_exposure_ms(exposure_max) else None
        ),
    )


# The frame-validity sources of the writes that change the sensor's readout,
# after each of which the gain and exposure range is read again: a pixel
# format moves the exposure floor on the Baslers, a binning on the IDS. Every
# camera write declares its source, so a readout write cannot leave the
# range unread. Exposure, gain and black level are not here: no record shows
# them moving the range, and they are the per-step writes.
_READOUT_SOURCES = frozenset(
    {
        FrameValiditySource.BINNING,
        FrameValiditySource.FRAME_SIZE,
        FrameValiditySource.PIXEL_FORMAT,
        FrameValiditySource.HIGH_CONVERSION_GAIN,
        FrameValiditySource.LINE_NOISE_REDUCTION,
    }
)


@api_fields('applied', 'clamped', 'stored')
@dataclasses.dataclass(frozen=True)
class AppliedAutoGain:
    """What a stored auto-gain preference becomes on the attached camera (``applied_auto_gain_for``).

    Attributes:
        stored: Whether the channel stores auto-gain on, unchanged.
        applied: Whether the camera runs auto-gain: ``stored``, and off on a
            camera without hardware auto-gain.
        clamped: Whether ``applied`` differs from ``stored``.
    """

    stored: bool
    applied: bool
    clamped: bool

    def __post_init__(self) -> None:
        _refuse_a_contradicted_clamp(self, self.stored, self.applied, self.clamped)


# The sign each camera setting a caller hands in must have: (bound, whether
# the bound itself is taken, the words). Judged before the value is held to
# the camera's range, since the camera's floor would otherwise turn a value
# that means nothing -- an exposure of no time, a negative gain -- into one
# the caller never asked for.
_SIGN_TAKEN: dict[str, tuple[float, bool, str]] = {
    'gain_db': (0.0, True, 'at least 0'),
    'exposure_ms': (0.0, False, 'above 0'),
    'black_level': (0.0, True, 'at least 0'),
    'width': (0.0, False, 'above 0'),
    'height': (0.0, False, 'above 0'),
}


def _held_to_range(
    setting: str, requested: float, minimum: float | None, maximum: float | None
) -> float:
    """The value a write of ``setting`` sends: ``requested`` held to the camera's range.

    Asked by every member that hands the camera a gain, an exposure, a
    black level or a frame side of its caller's, before anything is sent,
    so every camera answers alike: a body that would refuse a value past
    its limit and one
    that would silently clamp it are both sent the limit. An undeclared end
    narrows nothing. The member tells the clamp (``CameraAPI._tell_clamped``) once its
    write has landed.

    Raises:
        ArgumentRefusedError: ``'not_a_number'``, the request is not a
            finite number; ``'out_of_range'``, it has a sign the setting
            cannot take (``_SIGN_TAKEN``). Nothing was sent.
    """
    refuse_unless_finite_number(requested, setting)
    bound, bound_taken, takes = _SIGN_TAKEN[setting]
    if not (requested >= bound if bound_taken else requested > bound):
        raise ArgumentRefusedError('out_of_range', argument=setting, value=requested, takes=takes)
    return cap_stored_value(float(requested), minimum, maximum)[1]


def _refuse_unless_restorable(snapshot: dict) -> None:
    """Refuse a snapshot value its setter would refuse, before a restore writes anything.

    The kind-and-sign half of ``_held_to_range`` over each gain, exposure,
    black level and frame side the snapshot carries; the range half is met
    at each write, against the range in force once the geometry is back.

    Raises:
        ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``, naming
            the setting, a frame side by its axis.
    """
    for setting in ('gain_db', 'exposure_ms', 'black_level'):
        if snapshot.get(setting) is not None:
            _held_to_range(setting, snapshot[setting], None, None)
    frame = snapshot.get('frame_size')
    if frame is not None:
        for axis in ('width', 'height'):
            _held_to_range(axis, frame[axis], None, None)


# What a refusal says the camera holds, by setting, once it was read after the
# refusal. A setting no driver reads back (the conversion gain mode, line
# noise reduction) is never read, so it has no row: its value is not known.
_HELD_WORDS = {
    'gain_db': lambda v: f'It is at {v:.1f} dB.',
    'exposure_ms': lambda v: f'It is at {v:g} ms.',
    'black_level': lambda v: f'It is at {v:g}.',
    'frame_size': lambda v: f'It is at {v["width"]}x{v["height"]}.',
    'binning': lambda v: f'It is at {v}x{v} binning.',
    'pixel_format': lambda v: f'It is at {v}.',
    'auto_gain': lambda v: f'Its auto-gain is {v}.',
    'auto_exposure': lambda v: f'Its auto-exposure is {v}.',
}

# Each refused setting's first sentence, said of the value asked for; the
# value settings', and the black level's following sentence: a camera holding
# its black level automatically refuses a manual one.
_REJECTED_VALUE_WORDS = {
    'gain_db': (lambda v: f'The camera rejected the gain change to {float(v):.1f} dB.', ''),
    'exposure_ms': (lambda v: f'The camera rejected the exposure change to {float(v):g} ms.', ''),
    'black_level': (
        lambda v: f'The camera did not accept the black level {float(v):g}.',
        'A camera that sets its black level automatically takes no manual value.',
    ),
}

# The advice after a refused geometry write, which a loose cable also refuses.
_TRY_AGAIN = "Please try again, or check the camera's cable if this repeats."


def _rejection(
    setting: str, requested: object, said: str, held: Mapping[str, object], then: str = ''
) -> CameraSettingFailedError:
    """The typed refusal of a write the camera refused, in its one shape.

    ``said`` names what was asked; then what the camera holds now, read from
    it after the refusal (``held``, by setting; absent, not known); then
    ``then``. It says what the camera holds, not what happens next: a live
    view goes on at that value, while a protocol step does not capture at
    all. One home for every such raise: the setters, the channel apply and
    the reports of refusals whose flight ends in the API.
    """
    in_effect = held.get(setting)
    now = (
        'What it holds now is not known.' if in_effect is None else _HELD_WORDS[setting](in_effect)
    )
    words = ' '.join(part for part in (said, now, then) if part)
    return CameraSettingFailedError(setting, requested, message=words, in_effect=in_effect)


def _value_rejection(
    setting: str, requested: float, held: Mapping[str, object]
) -> CameraSettingFailedError:
    """The typed refusal of a camera value setting, in its one set of words."""
    said, then = _REJECTED_VALUE_WORDS[setting]
    return _rejection(setting, requested, said(requested), held, then)


# What a hold's request reads over the store when no write is about to land.
_NOTHING_WRITTEN: Mapping[str, object] = types.MappingProxyType({})


def _read_as_written(scope: Any, path: str, writing: Mapping[str, object]) -> Any:
    """The setting at ``path`` as it reads once ``writing`` is stored.

    ``writing`` maps dotted settings paths to the values a write is about to
    store; one at ``path`` replaces the setting, and one under it replaces
    that key inside the copy read.
    """
    value = scope.read_setting(path)
    for written, new in writing.items():
        if written == path:
            value = new
        elif written.startswith(f'{path}.'):
            *keys, leaf = written[len(path) + 1 :].split('.')
            block = value
            for key in keys:
                block = block[key]
            block[leaf] = new
    return value


def _refuse_unless_auto_gain_settings(settings: AutoGainSettings, argument: str) -> None:
    """Refuse auto-gain settings the arm cannot use.

    Read on the caller's thread, before the dispatch: the write reads the
    settings on the camera lane, where a bad one failed as the camera's
    rejection of a change it was never sent. The door has held the type;
    this holds each field to its rule.

    The target is judged by the one rule every stored target holds
    (``auto_gain.target_fraction.<kind>``), and each gain limit by the rule
    of the stored ``auto_gain`` setting of its name, so the record and the
    stored block take the same values. An exposure bound is a time, above
    0; None is no bound.

    Raises:
        ArgumentRefusedError: ``'not_a_number'``, naming the field's path
            under ``argument``; ``'out_of_range'`` for a number outside its
            field's range, its words that range; ``'gain_range_inverted'``,
            a minimum gain above the maximum; ``'not_offered'``, a
            ``profile`` that is not an ``AutoGainProfile``.
    """
    # By module, at the call: settings_paths imports what imports this module.
    from _lumascope.modules import settings_paths

    judges = (
        ('target_brightness', settings_paths.refuse_outside_target_fraction),
        ('min_gain_db', settings_paths.refuse_outside_range),
        ('max_gain_db', settings_paths.refuse_outside_range),
    )
    for key, judge in judges:
        value = getattr(settings, key)
        refuse_unless_kind(value, 'number', key_path(argument, key))
        try:
            judge(f'auto_gain.{key}', value)
        except SettingRefusedError as e:
            raise ArgumentRefusedError(
                'out_of_range',
                argument=key_path(argument, key),
                value=value,
                takes=e.takes,
                limits=e.limits,
            ) from e
    for key in ('max_exposure_ms', 'min_exposure_ms'):
        value = getattr(settings, key)
        refuse_unless_kind(value, 'number', key_path(argument, key), nullable=True)
        if value is not None and not value > 0:
            raise ArgumentRefusedError(
                'out_of_range', argument=key_path(argument, key), value=value, takes='above 0'
            )
    refuse_unless_offered(AutoGainProfile, settings.profile, key_path(argument, 'profile'))
    refuse_inverted_gain_range(dataclasses.asdict(settings), argument)


# A combined refusal's reason: the first of these any part carries. A value
# now not known (no answer) outranks a write not sent (a read it needed
# failed), which outranks a write the camera refused.
_COMBINED_REASONS = ('camera_no_answer', 'camera_read_failed', 'camera_rejected')


def _setting_noun(setting: str) -> str:
    """A camera setting's name as its refusal's words say it."""
    return setting.removesuffix('_db').removesuffix('_ms').replace('_', ' ')


def _no_answer_rejection(rejected: CameraSettingFailedError) -> CameraSettingFailedError:
    """The same setting's rejection when the camera answered neither try.

    Its own words, not the refusal's: a refusal leaves the camera at its
    previous value, but a write nobody answered may have been taken.
    """
    noun = _setting_noun(rejected.setting)
    return CameraSettingFailedError(
        rejected.setting,
        rejected.requested,
        message=(
            f'The camera did not answer the {noun} change, sent twice, so whether '
            "it took it is not known. Please check the camera's cable if this repeats."
        ),
        reason='camera_no_answer',
    )


def _read_failed_rejection(setting: str, requested: object) -> CameraSettingFailedError:
    """The refusal of a write not made because a read it needs failed.

    Its own words, not the camera's refusal: the setting itself was not
    written, though a selector or an auto-function limit written before the
    read may have been (IDS gain's GainSelector, an auto-gain arm's target),
    and the change may simply be asked again.
    """
    noun = _setting_noun(setting)
    return CameraSettingFailedError(
        setting,
        requested,
        message=(
            f'The {noun} change was not made: a read of the camera it needs failed. '
            "Please check the camera's cable if this repeats."
        ),
        reason='camera_read_failed',
    )


# What brings an unread gain and exposure range back: the camera API reads it
# after each readout change, and nothing reconnects a camera during a session.
_RANGE_READ_AGAIN = (
    'It is read again at the next change of binning, frame size or pixel format, '
    'else when LumaViewPro restarts.'
)
_RANGE_UNREAD = f"The camera's gain and exposure range could not be read. {_RANGE_READ_AGAIN}"


def _range_unread_rejection(asked: Mapping[str, object]) -> CameraSettingFailedError:
    """The refusal of a write of ``asked`` not sent because the camera's range is unread.

    ``asked`` maps each setting the write asked for to its requested value;
    every one is named, since none was sent. One setting is refused as a
    single write is; more than one in the combined shape ``apply`` gives.
    """
    settings = tuple(asked)
    nouns = [_setting_noun(setting) for setting in settings]
    named = nouns[0] if len(nouns) == 1 else f'{", ".join(nouns[:-1])} and {nouns[-1]}'
    sent = 'change was' if len(nouns) == 1 else 'changes were'
    return CameraSettingFailedError(
        ','.join(settings),
        asked[settings[0]] if len(settings) == 1 else tuple(asked.values()),
        message=(
            f"The camera's gain and exposure range could not be read, so the {named} "
            f'{sent} not sent. {_RANGE_READ_AGAIN}'
        ),
        reason='camera_read_failed',
    )


def _asked_of_apply(
    gain_db: float | None, exposure_ms: float | None, auto_gain: bool | None
) -> dict[str, object]:
    """Each part an apply asks for, mapped to its requested value; None asks for none.

    An auto-gain on or off is asked as the mode it puts the camera in.
    """
    mode = None if auto_gain is None else _mode_of(auto_gain)
    asked = {'gain_db': gain_db, 'exposure_ms': exposure_ms, 'auto_gain': mode}
    return {setting: value for setting, value in asked.items() if value is not None}


def _mode_rejection(
    setting: str, requested: object, what: str, held: Mapping[str, object]
) -> CameraSettingFailedError:
    """The typed refusal of a mode change, in its one set of words."""
    return _rejection(setting, requested, f'The camera did not take the {what} change.', held)


def _absent_mode_refusal(
    setting: str, requested: object, what: str, *, offered: tuple, consequence: str
) -> CameraSettingUnsupportedError:
    """The refusal of a camera setting the attached camera does not have.

    Nothing reached the camera. ``offered`` is what the camera can still be
    asked for (an auto mode's off, a toggle's standard setting, or nothing),
    and ``consequence`` the sentence saying what stays as it is.
    """
    return CameraSettingUnsupportedError(
        setting,
        requested,
        offered=offered,
        message=f'This camera has no {what}. {consequence}',
    )


def _has_settable_feature(published: bool | None, probe: Callable[[], bool]) -> bool:
    """Whether the camera has a settable feature, as a setter asks it.

    ``published`` is the capability bring-up recorded: True or False is the
    answer; None (its probe failed then) asks the camera now. The published
    field keeps None after: it is bring-up's record, and this probe answers
    its own call.

    Raises:
        What ``probe`` raises: each setter's probe refuses a failed read as
        a write not sent (``CameraAPI._read_a_write_needs``).
    """
    if published is None:
        return bool(probe())
    return published


# What stays as it is when an auto mode the camera lacks is refused.
_AUTO_MODE_STAYS = 'The gain and exposure stay as they are set.'


def _mode_of(state: bool) -> CameraAutoMode:
    """The continuous mode an on/off write puts a loop in."""
    return CameraAutoMode.CONTINUOUS if state else CameraAutoMode.OFF


def _arm_of(
    mode: CameraAutoMode, settings: AutoGainSettings | None, argument: str
) -> AutoGainSettings | None:
    """The arm a settable auto-gain ``mode`` and its ``settings`` ask for; None for Off.

    The settings go with Continuous alone: an Off given them would leave a
    caller believing they were kept.

    Raises:
        ArgumentRefusedError: ``'missing_key'``, Continuous without
            ``settings``; ``'not_read'``, Off with them; or what
            ``_refuse_unless_auto_gain_settings`` raises. Each names
            ``argument``.
    """
    if mode == CameraAutoMode.OFF:
        if settings is not None:
            raise ArgumentRefusedError(
                'not_read',
                argument=argument,
                value=settings,
                takes=f'with {CameraAutoMode.CONTINUOUS.value!r}',
            )
        return None
    if settings is None:
        raise ArgumentRefusedError('missing_key', argument=argument, value=None)
    _refuse_unless_auto_gain_settings(settings, argument)
    return settings


# The camera settings a restore puts back beyond gain and exposure, in the
# order it writes them: a binning write resets the frame, and the black
# level's range is the pixel format's.
_GEOMETRY_ORDER = (
    'binning',
    'frame_size',
    'pixel_format',
    'high_conversion_gain',
    'line_noise_reduction',
    'black_level',
)

# The two of them no driver reads back, each with its saved setting: the
# snapshot holds the value the camera last took and the one saved, which can
# differ (a toggle the camera refused at bring-up stays saved).
_HELD_TOGGLES = {
    'high_conversion_gain': 'camera.high_conversion_gain',
    'line_noise_reduction': 'camera.line_noise_reduction',
}

# The saved geometry settings: the binning, the frame and the unbinned region
# it was framed from, saved together whenever the camera's geometry changes.
_STORED_GEOMETRY = (
    'binning.size',
    'frame.width',
    'frame.height',
    'frame.native_width',
    'frame.native_height',
)

# Each fresh-read setting's noun, driver read, validity check and coercion,
# keyed by its camera-cache key. A read the camera did not answer raises in
# the driver; the check rejects a value the camera itself answered out of
# range (a negative gain, a zero frame), a failure too, never held.
_LIVE_SETTING_READS = {
    'gain_db': (
        'gain',
        lambda driver: driver.get_gain(),
        common_utils.is_valid_gain_db,
        float,
    ),
    'exposure_ms': (
        'exposure',
        lambda driver: driver.get_exposure_t(),
        common_utils.is_valid_exposure_ms,
        float,
    ),
    'binning': (
        'binning',
        lambda driver: driver.get_binning_size(),
        common_utils.is_valid_binning_size,
        int,
    ),
    'frame_size': (
        'frame size',
        lambda driver: driver.get_frame_size(),
        common_utils.is_valid_frame_size,
        lambda v: {'width': int(v['width']), 'height': int(v['height'])},
    ),
    'pixel_format': (
        'pixel format',
        lambda driver: driver.get_pixel_format(),
        common_utils.is_valid_pixel_format,
        str,
    ),
    'auto_gain': (
        'auto gain mode',
        lambda driver: driver.get_auto_gain_mode(),
        lambda mode: isinstance(mode, str) and mode in _AUTO_MODE_OF_GENICAM,
        _AUTO_MODE_OF_GENICAM.__getitem__,
    ),
    'auto_exposure': (
        'auto exposure mode',
        lambda driver: driver.get_auto_exposure_mode(),
        lambda mode: isinstance(mode, str) and mode in _AUTO_MODE_OF_GENICAM,
        _AUTO_MODE_OF_GENICAM.__getitem__,
    ),
    # None is a camera that reports no black level, held as such.
    'black_level': (
        'black level',
        lambda driver: driver.get_black_level(),
        lambda level: level is None or is_finite_number(level),
        lambda level: None if level is None else float(level),
    ),
}


def _describe_geometry(snapshot: dict) -> str:
    """The snapshot's settings beyond gain and exposure, for the log."""
    return ' '.join(f'{key}={snapshot[key]}' for key in _GEOMETRY_ORDER if key in snapshot)


@dataclasses.dataclass(frozen=True)
class GainChanged:
    """A gain event.

    Attributes:
        gain_db: The gain now in effect, in dB.
    """

    gain_db: float


@dataclasses.dataclass(frozen=True)
class ExposureChanged:
    """An exposure event.

    Attributes:
        exposure_ms: The exposure now in effect, in ms.
    """

    exposure_ms: float


class CameraAPI:
    """The camera's settings: each one's setter, its property and its read.

    A property (``gain_db``, ``exposure_ms``, ...) answers what the camera
    last reported or took, with no camera read, and None when that is
    unknown. A ``read_*`` asks the camera now, on the camera's lane,
    admitted whatever holds the scope. A setter is one command on that lane,
    waited for; a write the camera does not take raises
    ``CameraSettingFailedError``. The gain, exposure and auto-mode setters
    write the camera alone: a capture of a channel uses that channel's
    stored settings (``ScopeSession.set_channel_settings``).

    An arm is continuous auto-gain with what it aims for:
    ``set_auto_gain(CONTINUOUS, settings)`` arms it, and it stands until
    ``set_auto_gain(OFF)`` turns it off, ``lock_auto_gain`` holds the
    values it chose, or a channel's stored settings are put on the camera.
    A value past the camera's range is set at the range's
    end and told: the clamp is reported as a ``'value_clamped'`` notice
    (over REST an ``outcome`` event, never in the answer), and the setter
    answers the value set.
    """

    def __init__(self, scope: Lumascope, frame_validity: FrameValidity) -> None:
        self._scope = scope
        # The one frame validity, built by the scope and shared with the
        # capture: every camera write invalidates it, the capture drains it.
        self._frame_validity = frame_validity

        # _state_lock guards _auto_gain_arm and _held_channel. The camera
        # driver itself is serialized by the camera lane: every read and
        # write of the camera runs there.
        self._state_lock = threading.Lock()

        # Camera change listeners -- push-based UI update mechanism.
        # A gain listener is called with the gain in dB, an exposure listener
        # with the exposure in ms, whenever the camera's changes. Fires from
        # the thread that caused the change, so listeners MUST schedule UI
        # work via Clock.schedule_once.
        self._camera_listeners_lock = threading.Lock()
        self._gain_listeners: list = []
        self._exposure_listeners: list = []

        # The commanded continuous auto-gain arm, or None. Only the API
        # commands the auto mode and no driver reads it back, so this is
        # the single record that an arm is standing. Consumed atomically
        # by the capture that locks it (under _state_lock), which puts it
        # back with its lock where the next still may share it (KeptLock).
        self._auto_gain_arm: _AutoGainArm | None = None

        # The channel whose stored settings the camera holds, or None when it
        # holds no channel's: only ``_hold_channel_impl`` sets a channel, and every
        # raw camera door clears it (``_no_channels_write``). Under _state_lock.
        self._held_channel: _HeldChannel | None = None

        # Camera state cache -- the single store every held read answers
        # from. Updated when the camera connects, after every write the
        # camera took, and by each fresh read. Every entry is a validated
        # hardware reading, a value the camera took, or None: unknown, so a
        # driver failure sentinel can never be cached or returned, and
        # never-read is told from a real value (a 1x binning, a 0 dB gain).
        self._camera_cache_lock = threading.Lock()
        self._camera_cache = _no_camera_cache()
        # The exposure a write replaced with a shorter one, and the host
        # monotonic time by which a frame begun under it has ended; None
        # when none is pending. Guarded by _camera_cache_lock and written
        # with the cache's exposure (_commit_camera_writes).
        self._outgoing_exposure: tuple[float, float] | None = None
        # The camera's gain and exposure range as last read, or the failure
        # of that read, which every reader raises until a read succeeds; None
        # with no camera. Written by _read_setting_limits, under
        # _camera_cache_lock.
        self._setting_limits: CameraSettingLimits | HardwareError | None = None
        self._populate_camera_cache()

    @property
    def _driver(self) -> Camera | None:
        """Resolve the camera driver via the composition root each access.

        Lumascope's `_camera_driver` slot is reassigned on disconnect /
        reconnect and during tests that hot-swap drivers. Re-resolving
        here keeps CameraAPI in sync without rebinding.
        """
        return self._scope._camera_driver

    def _populate_camera_cache(self) -> None:
        """Populate camera cache from hardware. Called at init and on reconnect.

        Every key refreshes through the one fresh read (``_refresh_held``),
        so a failed read never overwrites a value held, and one key the
        camera did not answer cannot stop the rest of the round, the failure
        reported (``_report_unread``). The gain and exposure range is read
        with them (``_read_setting_limits``); the frame limits are
        ``capabilities.camera_limits``, read once at connect.
        """
        if not self._scope.camera_connected:
            return
        self._read_setting_limits()
        for key in _LIVE_SETTING_READS:
            self._refresh_held(key)
        logger.info('[SCOPE API ] Camera cache populated')

    def _refresh_cache_from_hardware_after_auto(self) -> None:
        """Resync gain + exposure cache to hardware after an auto cycle.

        The auto-gain / auto-exposure SDK paths drive hardware values
        directly without going through this layer's cache, so when the
        auto cycle toggles off the cache may hold a stale pre-auto
        value. Without this refresh, the cache-equality skip at
        ``set_gain_db`` / ``set_exposure_ms`` short-circuits subsequent
        setter calls and hardware silently stays at the converged auto
        value -- the user-visible failure shape was a protocol's first
        run capturing at an unintended exposure inherited from a
        pre-scan live-mode AG cycle.

        A read that fails leaves its value unknown (None), the failure
        reported (``_report_unread``) and the other read still made: the
        camera holds values the auto cycle chose, and the pre-auto ones are
        known-stale. The auto write before it took, so its caller is not
        told it failed.
        """
        if not self._scope.camera_connected:
            return
        gain = self._read_after_auto(self._driver.get_gain)
        exp = self._read_after_auto(self._driver.get_exposure_t)
        # A reading the camera answered out of range is unknown too -- NOT
        # keep-prior: the pre-auto cached value is known-stale here (hardware
        # moved during the auto cycle).
        self._commit_camera_writes(
            {
                'gain_db': float(gain) if common_utils.is_valid_gain_db(gain) else None,
                'exposure_ms': float(exp) if common_utils.is_valid_exposure_ms(exp) else None,
            }
        )
        # Diagnostic: record where hardware auto-gain/exposure actually
        # converged when the cycle ended. A converged gain that stayed near
        # the floor on a dim scene means the settle window ended before AG
        # ramped (under-converged -> dark capture); a gain at the ceiling
        # means the scene needs more light, not more settle frames.
        gain_said = 'unread' if gain is None else f'{gain} dB'
        exp_said = 'unread' if exp is None else f'{exp} ms'
        logger.debug(
            f'[AG CONVERGE] auto cycle ended; camera converged to gain={gain_said} '
            f'exposure={exp_said}'
        )

    def _read_after_auto(self, read: Callable[[], float]) -> float | None:
        """``read()``'s answer, or None, reported, when the read fails."""
        try:
            return read()
        except HardwareError as failed:
            self._report_unread(failed)
            return None

    def _report_unread(self, failed: HardwareError) -> None:
        """Report a camera read the API made for itself, with no caller to raise to.

        Bring-up's populate, the frame a binning write leaves and the refresh
        after an auto cycle are no person's ask: the failure is logged once,
        by the one reporter, and shown to no one. What the API holds instead
        is each caller's contract.
        """
        notifications.report_outcome(failed, solicited=False, category='Camera', log_only=True)

    def _invalidate_camera_cache(self) -> None:
        """Return the camera cache to the no-camera state, on disconnect.

        Every key: a cached read that went on
        describing the departed camera once decided a write -- a frame edit
        at the old size compared equal to the stale cache, skipped the
        camera and was stored with no camera behind it. A lane read still in
        flight may hold its value afterwards, where nothing reads it: every
        held read asks ``camera_connected`` first, which stays False once the
        camera is gone.
        """
        self._commit_camera_writes(_no_camera_cache())
        self._forget_held_channel()

    def _forget_held_channel(self) -> None:
        """Record that the camera holds no channel's stored settings."""
        with self._state_lock:
            self._held_channel = None

    def _no_channels_write(self, impl):
        """``impl``, run once the camera is recorded as holding no channel.

        A raw door writes numbers that are no channel's, so after it the camera
        holds none, whatever the write did; cleared before the write, since a
        write that raises may have changed the camera all the same.
        """

        def write(*args, **kwargs):
            self._forget_held_channel()
            return impl(*args, **kwargs)

        return write

    def _fire_gain_listeners(self, gain_db: float) -> None:
        """Notify all gain listeners of the gain now in effect."""
        with self._camera_listeners_lock:
            listeners = list(self._gain_listeners)
        notifications.tell_listeners(listeners, gain_db, category='Camera')

    def _fire_exposure_listeners(self, exposure_ms: float) -> None:
        """Notify all exposure listeners of the exposure now in effect."""
        with self._camera_listeners_lock:
            listeners = list(self._exposure_listeners)
        notifications.tell_listeners(listeners, exposure_ms, category='Camera')

    def _frame_under_the_arm(self) -> Frame | None:
        """The camera's newest frame taken under the standing auto-gain arm.

        The lock wants what the camera's auto loop has reached NOW, so the
        newest frame is the answer, but only one that arrived after the arm
        did (its ``auto_gain`` change): a frame from before the arm holds
        the values the loop started from, not what it reached. When the
        newest is older, a newer one is waited for, within a grab's bound.
        Nothing that judges or records a particular frame reads this: those
        read the chunks of the frame they hold (``Frame.chunks``).

        Returns:
            The frame, or None when no camera is attached or none arrived
            under the arm within the bound.
        """
        driver = self._driver
        if driver is None:
            return None
        armed = self._frame_validity.changes().get(FrameValiditySource.AUTO_GAIN)
        frame = driver.grab()
        deadline = time.monotonic() + self._grab_wait_s()
        while armed is not None and (frame is None or frame.seq <= armed.at_seq):
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            frame = driver.grab_new_capture(timeout_s=left)
        return frame

    def _camera_write(
        self,
        write_fn: Callable[[], object],
        *,
        member: str,
        refusal: Callable[[Mapping[str, object]], CameraSettingFailedError] | None,
        invalidates: tuple[FrameValiditySource, ...] = (),
        force_invalidate: tuple[FrameValiditySource, ...] = (),
        targets: tuple[tuple[FrameValiditySource, float | None], ...] = (),
        force_clear: tuple[FrameValiditySource, ...] = (),
        ends: tuple[FrameValiditySource, ...] = (),
        cache_update: dict[str, object] | None = None,
        target_from_result: tuple[FrameValiditySource, ...] = (),
        holds: tuple[str, ...] = (),
    ) -> object:
        """Single sanctioned path for a camera-state write and its validity
        consequence. Every camera setter routes its hardware write through here
        so the write and the frame-validity invalidation it requires are
        declared together -- a new setter cannot write a camera node and forget
        to invalidate.

        Order is load-bearing: the write happens first, then ``force_invalidate``
        fires unconditionally (the always-mark-RED contract for the manual value
        setters, so a hardware-rejected write still expires validity rather than
        leaving a stale frame acceptable), then the applied-only block runs.

        A write either applied or raises, so no setter answers a refusal with
        a value a caller could forget to check: a driver's write returns once
        it applied (a value it reports, or nothing) and raises otherwise.
        A write the camera did not answer (``CameraNoAnswerError``) is sent
        once more, at once: every setting write is value-idempotent, and a
        refusal is not resent, since the camera would refuse it again. Not
        answered the second time either, its value is not known, so the
        chunk target of each source it would have recorded is cleared (the
        next captures settle by frame count), each value it would have held
        is held as None, its applied-only invalidations fire, and the
        refusal is raised as ``'camera_no_answer'``. A first try whose
        driver could not read what the write needs (``CameraReadFailedError``)
        sent nothing: it is refused as ``'camera_read_failed'``, not resent,
        and nothing held changes; the same failure on the resend follows a
        try that may have been taken, so it is the unanswered case. A write
        the camera did not take (``CameraWriteFailedError``, every driver's
        one write failure) is
        refused as ``refusal(held)``: a write of several nodes may have
        landed some, so each value it holds (``cache_update`` and ``holds``)
        is read from the camera and held, None where that read fails or no
        driver reads it back (``_HELD_TOGGLES``), and its frame validity is
        treated as the unanswered case's, so a capture waits for a frame
        taken after the refusal. Each raise carries the driver's exception
        as its cause. Any other hardware fault is not the write's refusal
        and leaves as itself: a stream stop that failed before the write
        (``CameraStreamStopFailedError``) sent nothing. A camera found
        removed answers as removed whatever met it. Anything else is our
        own defect and leaves as itself, never named the camera's refusal.

        A write declaring a readout source (``_READOUT_SOURCES``) is followed,
        whether it returned or raised, by a read of the camera's gain and
        exposure range (``_read_setting_limits``), which never raises.

        A camera declared removed by the time a sent write returns is refused
        as an absent one, whatever the driver answered: a camera that is gone
        has no value in effect, and its absence is one answer however the
        command met it. Asked here, after the unconditional block and before
        anything is recorded, because every camera write passes through. The
        removal latch is asked, not ``active``: ``_mark_disconnected()``
        leaves the SDK handle attached until its teardown runs off this
        thread, so a write to a vanished camera still reaches the driver and
        comes back looking like a refusal.

        Args:
            write_fn: Zero-arg callable performing the driver write (including
                any lock it needs) and returning the driver's result.
            member: The public command the write belongs to, named by the
                refusal when the camera is found gone.
            refusal: Builds the ``CameraSettingFailedError`` this write raises
                when the driver refuses it, in the words of the setting's
                refusal, from what the camera holds after it (by held key;
                empty when nothing was read). Required, so a new setter
                states it; ``None`` only for a write that sends nothing to
                the camera.
            invalidates: Sources to invalidate only when the write was applied.
            force_invalidate: Sources to invalidate unconditionally, regardless
                of the result.
            targets: ``(source, value)`` pairs passed to ``set_target`` when the
                write was applied (``value`` None clears the target).
            force_clear: Sources whose chunk target is cleared (set to None)
                unconditionally -- the mode/one-shot setters drop their manual
                target whether or not the driver reported the write applied, so
                chunk-match falls back to skip-frames settling (target
                maintenance stays outside the applied gate). Clear-only by
                construction: an unconditional write can only ever drop a
                target, never record one for a possibly-rejected value.
            ends: Sources whose change the write ends when it applied
                (``FrameValidity.end``): turning the auto-gain loop off ends
                its settle. Ended before ``force_invalidate`` fires, or the
                write's own changes would start again the settle it ends; a
                refused write ends nothing, so they do start it again for a
                loop that may still run.
            cache_update: Keys to write into the ``_camera_cache`` snapshot when
                the write was applied.
            target_from_result: Sources whose chunk target is taken from the
                driver's own return value instead of from ``targets``. A driver
                may clamp, snap or quantize the request before the hardware
                sees it; the frame then carries chunk data describing what was
                APPLIED, so a target recorded from the request can never match
                and every subsequent frame is rejected. Declaring the target
                here -- rather than computing it at the call site -- is what
                keeps a transforming setter from silently reintroducing that
                mismatch. A driver returning nothing (applied, but unable to
                report a value) falls back to the ``targets`` entry for that
                source.
            holds: Held keys the caller records itself from the write's
                result, which ``cache_update`` cannot name in advance. With
                the ``cache_update`` keys, these are held as None when the
                camera answers neither try, and read from the camera when it
                refuses the write.

        Returns:
            The driver write's result, so the caller can read the value the
            driver applied and fire its listeners.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera: it was declared removed by the time the write
                returned, or found not connected by the read after a
                refusal. Chained to the driver's exception when it raised.
            CameraSettingFailedError: The camera still present, the driver
                refused the write (``'camera_rejected'``), did not take it
                (``'camera_rejected'``, chained), answered
                neither try (``'camera_no_answer'``, chained), or could not
                read what the write needs, so nothing was sent
                (``'camera_read_failed'``, chained).
            CameraStreamStopFailedError: The camera's stream did not stop
                for a write that needs it stopped, so nothing was written.
        """
        # The register may change anywhere from the first try's start: a
        # try the camera did not answer may still have taken it.
        began_ns = host_clock.steady_ns()
        sent_again = False

        def mark_changed_unknown() -> None:
            # A write that may have changed the camera, to what is not known:
            # each target cleared, so the next captures settle by frame count,
            # and each applied-only source invalidated from the write's start,
            # so a capture waits for a frame taken after it.
            for source, _value in targets:
                self._frame_validity.set_target(source, None)
            for source in invalidates:
                self._frame_validity.invalidate(source, began_ns=began_ns)

        try:
            try:
                result = write_fn()
            except CameraNoAnswerError as unanswered:
                if refusal is None:
                    raise
                _api_log.info(f'{member}: the camera did not answer ({unanswered}); sent again')
                sent_again = True
                result = write_fn()
        except (CameraNoAnswerError, CameraReadFailedError) as ex:
            if refusal is None:
                raise
            if isinstance(ex, CameraReadFailedError) and not sent_again:
                # Every driver reads what a write needs before its first
                # write, so a first try's failed read sent nothing.
                refused = refusal({})
                raise self._read_failed(member, refused.setting, refused.requested) from ex
            mark_changed_unknown()
            unknown = (*(cache_update or ()), *holds)
            if unknown:
                self._commit_camera_writes(dict.fromkeys(unknown))
            if self.camera_removed:
                raise _camera_not_connected(member) from ex
            raise _no_answer_rejection(refusal({})) from ex
        except CameraWriteFailedError as ex:
            if refusal is None:
                raise
            if self.camera_removed:
                raise _camera_not_connected(member) from ex
            mark_changed_unknown()
            held = self._read_after_refusal(member, (*(cache_update or ()), *holds), ex)
            raise refusal(held) from ex
        except HardwareError as ex:
            if refusal is not None and self.camera_removed:
                raise _camera_not_connected(member) from ex
            raise
        else:
            for source in ends:
                self._frame_validity.end(source)
        finally:
            for source in force_invalidate:
                self._frame_validity.invalidate(source, began_ns=began_ns)
            for source in force_clear:
                self._frame_validity.set_target(source, None)
            # A readout write that raised may still have changed the camera.
            if _READOUT_SOURCES.intersection((*invalidates, *force_invalidate)):
                self._read_setting_limits()
        if refusal is not None and self.camera_removed:
            raise _camera_not_connected(member)
        for source in invalidates:
            self._frame_validity.invalidate(source, began_ns=began_ns)
        for source, value in targets:
            if source in target_from_result and is_finite_number(result):
                value = float(result)
            self._frame_validity.set_target(source, value)
        if cache_update:
            self._commit_camera_writes(cache_update)
        return result

    def _landed_value(self, result: object, key: str, scale: float = 1.0) -> float | None:
        """The value a write the camera took left in effect, in the API's unit.

        A driver that can say what it applied answers with a number, and that
        number is the truth: a body that clamps, snaps or quantizes applies
        something other than the request. A driver whose read-back failed
        answers nothing, so the camera is read again (``_read_fresh``); if
        that read fails too the value is not known, None, the failure
        reported (``_report_unread``) and nothing raised: the write took.

        Args:
            result: The driver's answer to the write.
            key: The held key the write sets (``_LIVE_SETTING_READS``).
            scale: Multiplier from the driver's unit to the API's.
        """
        if is_finite_number(result):
            return float(result) * scale
        try:
            return self._read_fresh(key)
        except CameraReadFailedError as failed:
            self._report_unread(failed)
            return None

    def _read_after_refusal(
        self, member: str, keys: tuple[str, ...], refused: HardwareError
    ) -> dict[str, object]:
        """Read each of ``keys`` from the camera after it refused a write, and hold it.

        A write of several nodes may have landed some before the one refused,
        so what the camera holds is read, not assumed. A read that fails is
        held None, as is a key no driver reads back (``_HELD_TOGGLES``).

        Returns:
            The value held for each key.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming
                ``member``, chained to ``refused``: the read found no camera.
        """
        held: dict[str, object] = {}
        for key in keys:
            if key in _HELD_TOGGLES:
                held[key] = None
                continue
            try:
                held[key] = self._read_fresh(key)
            except CameraReadFailedError:
                held[key] = None
            except HardwareCommandRefusedError:
                raise _camera_not_connected(member) from refused
        unread = {key: value for key, value in held.items() if value is None}
        if unread:
            self._commit_camera_writes(unread)
        return held

    def _read_a_write_needs(
        self, member: str, setting: str, requested: object, read: Callable[[], object]
    ) -> object:
        """``read()``'s answer, for a write of ``setting`` that needs it first.

        A read that fails sends nothing, so the write is refused as one not
        sent, in the one shape ``_camera_write`` gives the same fact.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, the camera was
                declared removed by the time the read failed.
            CameraSettingFailedError: ``'camera_read_failed'``, chained to the
                read.
        """
        try:
            return read()
        except CameraReadFailedError as failed:
            raise self._read_failed(member, setting, requested) from failed

    def _range_a_write_needs(
        self, member: str, asked: Mapping[str, object]
    ) -> CameraSettingLimits | None:
        """The camera's range, for a write of ``asked`` that is checked against it.

        ``asked`` maps each setting the write asks for to its requested
        value. A range whose last read failed sends nothing, so the write is
        refused as one not sent for a failed read, naming every setting in
        ``asked``.

        Returns:
            CameraSettingLimits | None: The range; None with no camera.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, the camera was
                declared removed by the time the read failed.
            CameraSettingFailedError: ``'camera_read_failed'``, chained to the
                range's failed read.
        """
        try:
            return self.setting_limits
        except CameraReadFailedError as failed:
            if self.camera_removed:
                raise _camera_not_connected(member) from failed
            raise _range_unread_rejection(asked) from failed

    def _read_failed(
        self, member: str, setting: str, requested: object
    ) -> HardwareCommandRefusedError | CameraSettingFailedError:
        """What a write of ``setting`` not sent for a failed read raises."""
        if self.camera_removed:
            return _camera_not_connected(member)
        return _read_failed_rejection(setting, requested)

    def _commit_camera_writes(self, updates: dict) -> None:
        """Cache write-through for authoritative values.

        Authoritative means the value did not come from a read: a driver
        write that was applied, or a deliberate invalidation.

        An exposure made shorter is kept as outgoing until a frame begun
        before the write has ended, for ``longest_exposure_ms``.
        """
        with self._camera_cache_lock:
            before = self._camera_cache['exposure_ms']
            after = updates.get('exposure_ms', before)
            if before is not None and after is not None and after < before:
                now = time.monotonic()
                outgoing = (before, now + before / 1000)
                pending = self._outgoing_exposure
                if pending is not None and pending[1] > now:
                    outgoing = (max(pending[0], outgoing[0]), max(pending[1], outgoing[1]))
                self._outgoing_exposure = outgoing
            self._camera_cache.update(updates)

    @property
    def camera_removed(self) -> bool:
        """Whether this scope's camera was declared removed by its driver.

        The driver's removal latch, set once by whatever saw the camera go
        (an SDK removal callback, a bus probe, the grab loop) and cleared
        only by the driver's next connect. False when the scope has no
        camera at all -- nothing was removed.

        Returns:
            bool: True once the camera has been declared removed.

        Raises:
            Nothing.
        """
        return self._driver is not None and self._driver.is_device_removed()

    # --- Setters ---
    def _set_gain_db_impl(self, gain_db: float, *, asked: float | None = None) -> float | None:
        """Set the camera gain, and answer with the gain now in effect.

        The composition primitive the auto-gain lock, the exposure ceiling,
        the camera restore and the channel apply build on; a write that did
        not apply raises (``_camera_write``), and each of them catches it,
        carries on at the gain the camera holds, and answers for it in its
        own outcome. Nothing is logged or shown here: a refusal is reported
        once, by whoever ends its flight.

        Args:
            gain_db: Gain value in dB.
            asked: The caller's gain that ``set_gain_db`` held to the range
                as ``gain_db``: a clamp is told once the write has landed,
                whether or not the gain could be read back. None for the
                composition callers, which tell their own.

        Returns:
            float | None: The gain in dB now in effect -- the driver's own
                answer when it gives one, since a body that clamps or
                quantizes applies something other than the request, else
                the camera's gain read after the write (``_landed_value``).
                ``None`` when that read failed too: the write took, and the
                gain is not known.

        Raises:
            CameraSettingFailedError: The write did not apply
                (``_camera_write``); the gain is not recorded, since frames
                keep streaming at the old one and IDS has no chunk backstop
                to catch the mismatch downstream.
                Its ``reason`` says how.
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none active or one removed during the write
                (``_camera_write``).
        """
        if not self._scope.camera_connected:
            raise _camera_not_connected('set_gain_db')
        # The validity invalidate must never be gated by the software cache:
        # a cache desynced from hardware once short-circuited it, so a frame at
        # a stale gain was captured as valid. force_invalidate marks 'gain' RED
        # on every write (even a rejected one); the value the driver says it
        # applied is recorded as the chunk target and cached only when the
        # write was not rejected. The driver compares against live hardware and
        # skips a truly redundant SDK write; the cache-equality check here gates
        # only the UI listener + info log, where a missed redundant update is
        # harmless.
        prior = self.gain_db

        def _write_gain():
            return self._driver.gain(gain_db)

        ok = self._camera_write(
            _write_gain,
            member='set_gain_db',
            refusal=lambda held: _value_rejection('gain_db', gain_db, held),
            force_invalidate=(FrameValiditySource.GAIN,),
            targets=((FrameValiditySource.GAIN, float(gain_db)),),
            target_from_result=(FrameValiditySource.GAIN,),
            holds=('gain_db',),
        )
        applied = self._landed_value(ok, 'gain_db')
        self._commit_camera_writes({'gain_db': applied})
        if asked is not None:
            self._tell_clamped(('gain_db', asked, gain_db), solicited=True)
        if applied is not None and (prior is None or abs(applied - prior) >= 0.001):
            _api_log.log(VERBOSE, f'set_gain_db {applied}dB')
            self._fire_gain_listeners(applied)
        return applied

    def _set_exposure_ms_impl(
        self, exposure_ms: float, *, asked: float | None = None
    ) -> float | None:
        """Set the camera exposure time, and answer with the exposure now in
        effect.

        Silent, and raising when the write did not apply, for the reason
        given on ``_set_gain_db_impl``.

        Args:
            exposure_ms: Exposure time in milliseconds.
            asked: The caller's exposure that ``set_exposure_ms`` held to
                the range as ``exposure_ms``, told as ``_set_gain_db_impl``
                tells its gain.

        Returns:
            float | None: The exposure in milliseconds now in effect --
                converted from the driver's microseconds when it reports
                them, since a body that quantizes onto an increment or a row
                grid applies something other than the request, else the
                camera's exposure read after the write (``_landed_value``).
                ``None`` when that read failed too: the write took, and the
                exposure is not known.

        Raises:
            CameraSettingFailedError: The write did not apply
                (``_camera_write``); the exposure is not recorded.
                Its ``reason`` says how.
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none active or one removed during the write
                (``_camera_write``).
        """
        if not self._scope.camera_connected:
            raise _camera_not_connected('set_exposure_ms')
        # The validity invalidate must never be gated by the software cache:
        # a cache desynced from hardware once short-circuited it, capturing a
        # frame at a stale exposure as valid. Always invalidate + drive the
        # setter; the cache-equality check gates only the UI listener + log.
        prior = self.exposure_ms

        # Record the applied exposure for chunk-match. ChunkExposureTime is
        # microseconds; the API takes milliseconds. Convert at the seam so the
        # chunk value and frame_validity's tolerance share units. force_invalidate
        # marks 'exposure' RED on every write; target + cache only when the write
        # was not rejected.
        def _write_exposure():
            return self._driver.exposure_t(exposure_ms)

        ok = self._camera_write(
            _write_exposure,
            member='set_exposure_ms',
            refusal=lambda held: _value_rejection('exposure_ms', exposure_ms, held),
            force_invalidate=(FrameValiditySource.EXPOSURE,),
            targets=((FrameValiditySource.EXPOSURE, float(exposure_ms) * 1000.0),),
            target_from_result=(FrameValiditySource.EXPOSURE,),
            holds=('exposure_ms',),
        )
        applied = self._landed_value(ok, 'exposure_ms', scale=0.001)
        self._commit_camera_writes({'exposure_ms': applied})
        if asked is not None:
            self._tell_clamped(('exposure_ms', asked, exposure_ms), solicited=True)
        if applied is not None and (prior is None or abs(applied - prior) >= 0.001):
            _api_log.log(VERBOSE, f'set_exposure {applied}ms')
            self._fire_exposure_listeners(applied)
        return applied

    def _tell_clamped(self, *writes: tuple[str, float, float], solicited: bool) -> None:
        """Report, as one notice, each value of a landed camera write that was held to the range.

        ``writes`` holds ``(setting, requested, sent)`` for each value the
        caller handed in; one sent as asked is not named, and with none held
        nothing is reported. ``solicited`` is whether a person asked for the
        write: a setter answers the call that asked; a restore puts back what a
        run, an autofocus or a characterization saved, and its clamp is muted
        with an unattended run as its refusals are.
        """
        clamped = [
            ('camera', setting, float(requested), sent)
            for setting, requested, sent in writes
            if sent != float(requested)
        ]
        if clamped:
            notifications.report_outcome(
                ValueClampedNotice(clamped, self._scope.channel_identity),
                solicited=solicited,
                category='Camera',
            )

    # --- Public dispatch ---
    # These three are what every caller reaches: an SDK script, a REST
    # handler, the GUI -- and the run, the autofocus sweep and the diagnostics,
    # which call them under their taking so the lane admits their work while
    # they hold the scope. From a task already on the lane's worker the lane
    # runs the body inline.

    # How long a dispatched camera write waits on the camera worker before
    # giving up, counted from its turn. A gain or exposure write is a short
    # SDK call, so this is a liveness bound rather than a budget -- if it
    # ever expires, the worker is wedged and the caller should hear about it
    # instead of blocking forever. Deliberately not a
    # public parameter: an external caller has no way to know what value
    # would be right.
    _CAMERA_WRITE_TIMEOUT_S = 5.0

    # A command whose body may stop and restart the grab is slower than a
    # value write: a grab restart on a Pylon body has been measured at 11 s
    # (frame size, pixel format, and on Pylon the conversion-gain mode and
    # line-noise reduction too). Such a command takes this bound once per
    # restart it may make, and the calls queued behind it wait that long
    # before they judge the camera stuck. The bound stays a liveness verdict,
    # not a budget: the wait ABANDONS at it without cancelling, so a
    # timed-out write still lands later and the caller's view of the camera
    # diverges -- which is why this must be sized so a healthy write can
    # never hit it.
    _CAMERA_GEOMETRY_TIMEOUT_S = 30.0

    # A restore may restart the grab five times (binning, frame size, pixel
    # format, and on Pylon the conversion-gain mode and line-noise reduction)
    # and then writes the black level, gain, exposure and the auto-gain arm.
    _CAMERA_RESTORE_TIMEOUT_S = 5 * _CAMERA_GEOMETRY_TIMEOUT_S + 4 * _CAMERA_WRITE_TIMEOUT_S

    # The shortest a grab waits for the camera's next frame before the camera
    # is judged to have delivered none. A liveness verdict, not a budget: a
    # camera whose next frame is only slow to arrive -- the first frame after
    # a start, or a host busy enough to delay it -- must not be judged to have
    # stopped, so it matches the other capture paths' 5 s new-frame wait.
    _GRAB_WAIT_FLOOR_S = 5.0

    def _dispatch_camera(
        self,
        impl,
        name,
        args=(),
        kwargs=None,
        *,
        timeout_s,
        falsifies_recording=False,
        satisfied_when_absent=_REFUSED_WHEN_ABSENT,
    ):
        """Run one camera command for an external caller, on the right thread.

        The body runs on the scope's camera lane, serialized against every
        other camera-bus operation, and this blocks until it has. A lane that
        will not accept work tells the caller so, because the alternative is
        `put` returning None and the command disappearing with nothing raised
        and nothing logged.

        The lane's ``call`` decides a refusal and raises it to the caller:
        the lane is closed, or a run, a diagnostic or a home holds the scope and this
        call is not made under its taking, or ``falsifies_recording`` is set
        and a recording holds the scope. Once admitted, the task asks for the
        camera before the body runs, and again when the body raises a fault
        (``_asking_for_the_camera``), so a camera the command finds removed
        is refused as one already gone. A call ``disconnect()`` finds queued,
        or one made after it, is refused ``scope_disconnected``; one it finds
        running answers ``LaneCallStillRunningError`` ``'lane_closed'``.

        ``satisfied_when_absent`` is what the command answers with no camera
        connected: an off whose end state already holds. Left out, the
        command is refused naming the camera.

        ``timeout_s`` is how long the command may healthily run, so the lane
        is told it as the task's cost too: a call queued behind this one, or
        a run waiting for the lane, waits that long before it judges the
        camera stuck.
        """
        kwargs = kwargs or {}
        task = IOTask(
            action=self._asking_for_the_camera(impl, name, satisfied_when_absent),
            args=args,
            kwargs=kwargs,
            falsifies_recording=falsifies_recording,
            slow_task_threshold_sec=timeout_s,
        )
        return self._scope._lane_for(Board.CAMERA).call(task, name, timeout_s)

    def _read_on_lane(self, impl, name, args=(), *, satisfied_when_absent=_REFUSED_WHEN_ABSENT):
        """Run one camera read on the camera lane, admitted whatever holds the scope.

        The one way a published camera read reaches the camera: a node read
        must not interleave with a camera write, and a run, a diagnostic, a
        home or a control session changes nothing a read reports, so none of
        them stops it (``call_overriding``). It waits its turn behind what is
        queued ahead, each command there for the cost it declared, and an
        engineering diagnostic, which declares none, up to the restore's
        bound. A read declares no cost of its own, so a call behind a read
        the camera does not answer gives up at its own bound.

        The camera is asked for before dispatch, so after the scope's shutdown,
        when the lane would refuse, the read still answers as it does with
        no camera: refused naming the camera (``scope_disconnected`` after
        the scope's shutdown), or ``satisfied_when_absent``. A camera that leaves
        while the read is queued is answered the same way at the lane.
        """
        if not self._scope.camera_connected:
            if satisfied_when_absent is _REFUSED_WHEN_ABSENT:
                self.refuse_camera_not_connected(name)
            return satisfied_when_absent
        task = IOTask(
            action=self._asking_for_the_camera(impl, name, satisfied_when_absent), args=args
        )
        return self._scope._lane_for(Board.CAMERA).call_overriding(
            task, name, self._CAMERA_RESTORE_TIMEOUT_S, self._scope._camera_override_key
        )

    def _submit_camera(self, impl, name, args=(), *, waiter, cost_s) -> SequentialIOExecutor:
        """Put one camera command on the camera lane without waiting for it.

        ``cost_s`` is how long the command may healthily run, the task's
        declared cost, as ``_dispatch_camera``'s ``timeout_s`` is.

        The command is admitted or refused on the calling thread, as
        ``_dispatch_camera`` admits it, so a refusal raises here; its outcome
        settles ``waiter``, a Future the caller made and marked running. With
        no camera connected the outcome is the refusal naming the camera.

        Returns:
            The camera lane, whose ``bounded`` gives the caller its outcome
            within a bound, as ``_dispatch_camera`` bounds a call.

        Raises:
            HardwareCommandRefusedError: the lane is closed, or a run, a
                diagnostic or a home holds the scope and this call is not made under
                its taking.
        """
        task = IOTask(
            action=self._asking_for_the_camera(impl, name, _REFUSED_WHEN_ABSENT),
            args=args,
            slow_task_threshold_sec=cost_s,
        )
        executor = self._scope._lane_for(Board.CAMERA)
        executor.submit(task, name, waiter=waiter)
        return executor

    def _asking_for_the_camera(self, impl, member: str, satisfied_when_absent):
        """``impl``, run only once the camera is asked for, on the lane.

        The camera's one presence question for an outside command, asked
        after the lane admits it and before the body writes, and for the
        API's own follow-up a command leaves behind (the live-view re-arm
        after a capture, satisfied with nothing to resume): with no camera
        connected the command is refused naming it, or answers
        ``satisfied_when_absent`` when its dispatch names one. A body that
        is what finds the camera gone is answered the same way: its refusal
        naming the camera (``_camera_write``'s), or any fault it raises with
        the camera declared removed by then (``camera_removed``), since a
        camera that is not there has no fault of its own to report; the
        fault is the refusal's cause. So an off is satisfied whenever the
        camera went. A refusal or defect of any other kind keeps its type.
        A body handed ``_DECIDED_IN_BODY`` asks for the camera itself, and
        a camera it finds removed is refused, never satisfied. Bring-up's
        direct ``_impl`` calls do not pass through here and ask for
        themselves.
        """
        decided_in_body = satisfied_when_absent is _DECIDED_IN_BODY
        refused_when_absent = decided_in_body or satisfied_when_absent is _REFUSED_WHEN_ABSENT

        @functools.wraps(impl)
        def ask_then_run(*args, **kwargs):
            if not decided_in_body and not self._scope.camera_connected:
                if refused_when_absent:
                    raise _camera_not_connected(member)
                return satisfied_when_absent
            try:
                return impl(*args, **kwargs)
            except HardwareCommandRefusedError as refusal:
                if refused_when_absent or refusal.missing != MissingPart(Part.CAMERA):
                    raise
                return satisfied_when_absent
            except Fault as fault:
                if not self.camera_removed:
                    raise
                if refused_when_absent:
                    raise _camera_not_connected(member) from fault
                return satisfied_when_absent

        return ask_then_run

    def refuse_camera_not_connected(self, member: str) -> None:
        """Refuse when no camera is connected.

        Asked by every outside camera command on the camera lane before it
        writes. Offered alone to a caller that must refuse before work of its
        own starts: Go To Step asks it before moving, and a frame listener
        before it is registered. Off the lane after the scope's shutdown it
        answers as a command on the lane would, ``scope_disconnected``.

        A consult seam, not part of the L2 API surface: an L2 caller's camera
        command asks it itself.

        Raises:
            HardwareCommandRefusedError: ``'scope_disconnected'`` after
                the scope's shutdown; ``'not_connected'``, naming the camera.
                Nothing was sent.
        """
        refused = self.camera_not_connected_refusal(member)
        if refused is not None:
            raise refused

    def camera_not_connected_refusal(self, member: str) -> HardwareCommandRefusedError | None:
        """The refusal ``refuse_camera_not_connected`` raises, or None when it raises none.

        For a read that answers a refusal as a value rather than raising it
        (``RuntimeState.optics_status``). A consult seam, not part of the L2
        API surface.
        """
        if self._scope._lane_for(Board.CAMERA).pending_shutdown:
            return HardwareCommandRefusedError('scope_disconnected', member)
        if not self._scope.camera_connected:
            return _camera_not_connected(member)
        return None

    @api(sets='gain_db', admitted_by=(Admission.LANE_CALL,))
    def set_gain_db(self, gain_db: float) -> float | None:
        """Set the camera gain, wait for it, and answer with the gain in effect.

        The write is one command on the camera's lane: it waits for any
        camera command already in flight, and returns once the camera has
        taken the gain. A write the camera does not apply raises, so the
        returned value is the success and a refusal cannot pass for one. The
        write is a raw one: afterwards the camera holds no channel's stored
        settings until a channel's are put on again, and a still taken
        meanwhile, one naming a channel included, keeps the raw values and
        its ``FrameRecord.held_channel`` is None. A channel's own gain, which a capture
        of that channel uses, is its stored setting
        (``ScopeSession.set_channel_settings(channel, gain_db=...)``).

        A gain past the camera's range now (``setting_limits``) is set at
        the range's end, and the clamp is told once the camera has taken it
        (``'value_clamped'``), so the answer is the gain the camera runs.

        Args:
            gain_db: The gain in dB, at least 0.

        Returns:
            float | None: The gain in dB now in effect, which differs from the
                request when it was past the range or the camera snapped it.
                ``None`` when the camera took the write and its gain could
                not be read back.

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, the gain is not a
                finite number; ``'out_of_range'``, it is below 0. Nothing was
                sent to the camera.
            CameraSettingFailedError: ``'camera_rejected'``, the camera refused
                the gain or its driver raised from the write (chained);
                ``'camera_no_answer'``, it answered neither of two tries, so
                whether it took the gain is not known; ``'camera_read_failed'``,
                a read the write needs failed, the camera's range among them
                when its last read failed (``setting_limits``), so nothing was
                sent. No notification is published: the raise is the report.
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected or one removed during the write.
        """
        # The range is the connected camera's: with none, or the scope
        # disconnected, that is the answer, not a range it no longer has.
        self.refuse_camera_not_connected('set_gain_db')
        limits = self._range_a_write_needs('set_gain_db', {'gain_db': gain_db})
        sent = _held_to_range(
            'gain_db',
            gain_db,
            limits.min_gain_db if limits else None,
            limits.max_gain_db if limits else None,
        )
        return self._dispatch_camera(
            self._no_channels_write(self._set_gain_db_impl),
            'set_gain_db',
            args=(sent,),
            kwargs={'asked': gain_db},
            timeout_s=self._CAMERA_WRITE_TIMEOUT_S,
        )

    @api(sets='exposure_ms', admitted_by=(Admission.LANE_CALL,))
    def set_exposure_ms(self, exposure_ms: float) -> float | None:
        """Set the camera exposure time, wait for it, and answer with the
        exposure in effect.

        One command on the camera's lane, waited for, as ``set_gain_db``
        is; a write the camera does not apply raises. The write is a raw
        one: afterwards the camera holds no channel's stored settings. A
        channel's own exposure, which a capture of that channel uses, is its
        stored setting (``ScopeSession.set_channel_settings(channel, exposure_ms=...)``).

        An exposure past the camera's range now (``setting_limits``) is set
        at the range's end and told, as ``set_gain_db``'s gain is.

        Args:
            exposure_ms: The exposure time in milliseconds, above 0.

        Returns:
            float | None: The exposure in milliseconds now in effect, which
                differs from the request when it was past the range or the
                camera quantized it. ``None`` when the camera took the
                write and its exposure could not be read back.

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, the exposure is not a
                finite number; ``'out_of_range'``, it is 0 or below. Nothing
                was sent to the camera.
            CameraSettingFailedError: ``'camera_rejected'``, the camera refused
                the exposure or its driver raised from the write (chained);
                ``'camera_no_answer'``, it answered neither of two tries, so
                whether it took the exposure is not known;
                ``'camera_read_failed'``, a read the write needs failed, the
                camera's range among them when its last read failed
                (``setting_limits``), so nothing was sent. No notification
                is published: the raise is the report.
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected or one removed during the write.
        """
        # The range is the connected camera's: with none, or the scope
        # disconnected, that is the answer, not a range it no longer has.
        self.refuse_camera_not_connected('set_exposure_ms')
        limits = self._range_a_write_needs('set_exposure_ms', {'exposure_ms': exposure_ms})
        sent = _held_to_range(
            'exposure_ms',
            exposure_ms,
            limits.min_exposure_ms if limits else None,
            limits.max_exposure_ms if limits else None,
        )
        return self._dispatch_camera(
            self._no_channels_write(self._set_exposure_ms_impl),
            'set_exposure_ms',
            args=(sent,),
            kwargs={'asked': exposure_ms},
            timeout_s=self._CAMERA_WRITE_TIMEOUT_S,
        )

    @api(admitted_by=(Admission.LANE_CALL,))
    def set_auto_gain(
        self,
        mode: SettableAutoMode,
        settings: AutoGainSettings | None = None,
    ) -> None:
        """Put the camera's auto-gain in ``mode``, and wait for it.

        One command on the camera's lane, waited for. A write the camera
        does not apply raises and records no arm. With no camera connected,
        turning auto-gain off is satisfied, as a camera already in manual is;
        so is turning off a mode a camera without hardware auto-gain never
        had, with nothing written. The write is a raw one, which the next channel the
        camera holds replaces; a channel's own auto-gain, which a capture of
        that channel uses, is ``ScopeSession.set_channel_settings``' ``auto_gain``.

        Args:
            mode: ``CameraAutoMode.CONTINUOUS`` to arm auto-gain, or ``OFF``
                (``'continuous'`` or ``'off'`` on the wire). Continuous
                auto-gain runs the camera's exposure loop with it.
            settings: What the arm aims for and settles in; given with
                ``CONTINUOUS``, and only with it. A capture locks the arm,
                and the captures after it share the lock while nothing
                changes; the camera's auto-gain is turned back on once they
                stop, within about a second of 10 frames passing with none.

        Returns:
            Nothing: the mode in effect is ``auto_gain``. Over REST it is a
            ``POST`` rather than a ``PUT`` of ``auto_gain``, since it takes
            ``settings`` with the mode.

        Raises:
            CameraSettingFailedError: ``'camera_rejected'``, the camera refused
                the change or its driver raised from it (chained);
                ``'camera_no_answer'``, it answered neither of two tries, so
                whether it took the change is not known;
                ``'camera_read_failed'``, the camera's range, which an arm's
                exposure ceiling is held to, could not be read, so nothing
                was sent. Nothing was recorded, and the raise is this
                refusal's report; another write the camera refuses while
                auto-gain is turned on or off is reported on its own.
            CameraSettingUnsupportedError: ``'auto_gain_unsupported'``,
                turning auto-gain on for a camera without it.
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, for turning auto-gain on with no camera connected or
                one removed during the write; turning it off is satisfied
                either way.
            ArgumentRefusedError: ``'not_offered'``, a ``mode`` other than
                those two (``ONCE`` is not settable). ``'missing_key'``,
                ``CONTINUOUS`` without ``settings``; ``'not_read'``, ``OFF``
                with them. ``'not_a_number'``, one of the settings is not a
                number; ``'out_of_range'``, one is outside its range;
                ``'gain_range_inverted'``, their minimum gain is above their
                maximum; ``'not_offered'``, their ``profile`` is not an
                ``AutoGainProfile``. Nothing is sent.
        """
        arm = _arm_of(mode, settings, 'settings')
        return self._dispatch_camera(
            self._no_channels_write(self._set_auto_gain_impl),
            'set_auto_gain',
            args=(arm,),
            timeout_s=self._CAMERA_WRITE_TIMEOUT_S,
            satisfied_when_absent=_REFUSED_WHEN_ABSENT if arm is not None else None,
        )

    def _set_auto_gain_impl(
        self, arm: AutoGainSettings | None, *, resume_after_capture: bool = True
    ) -> None:
        """Enable or disable automatic gain adjustment.

        A write that did not apply raises, as the value impls do, unreported
        and recording no arm: the lock would otherwise write back values
        from a loop that never ran. An arm the camera refused also turns
        both auto modes Off and clears any arm standing
        (``_auto_off_after_refused_arm``); a refused Off is not resent, the
        modes held as read and the arm kept while the loop runs.

        Args:
            arm: The settings continuous auto-gain is armed with; None turns
                it off.
            resume_after_capture: with an ``arm``, whether a capture
                that locks this arm re-arms it afterwards (live view) or
                leaves the camera at the locked values (a protocol step).
                Nothing is written for turning off a mode a camera without
                hardware auto-gain never had.

        Raises:
            CameraSettingUnsupportedError: ``'auto_gain_unsupported'``,
                turning auto-gain on for a camera without it. Nothing
                reaches the camera.
            CameraSettingFailedError: The write did not apply (``_camera_write``).
                Its ``reason`` says how.
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none active, on or off: a dispatch satisfied
                with no camera answers an off for it (``_asking_for_the_camera``).
        """

        if not self._scope.camera_connected:
            raise _camera_not_connected('set_auto_gain')
        state = arm is not None
        mode = _mode_of(state)
        if not self._camera_has_auto_gain():
            # Such a camera is already manual, so off is its state rather
            # than a write: no validity invalidation, no target clear, no
            # cache resync. Its driver answers no auto-mode call truthfully,
            # so it is never asked.
            if state:
                raise _absent_mode_refusal(
                    'auto_gain',
                    mode,
                    'automatic gain',
                    offered=(CameraAutoMode.OFF,),
                    consequence=_AUTO_MODE_STAYS,
                )
            self._commit_camera_writes({'auto_gain': CameraAutoMode.OFF})
            return
        floor_ms, ceiling_ms = (
            self._applied_ae_bounds_ms(arm, member='set_auto_gain', mode=mode)
            if state
            else (None, None)
        )

        def _write_auto_gain():
            if not state:
                self._driver.auto_gain(False)
                return
            self._driver.auto_gain(
                state,
                target_brightness=arm.target_brightness,
                min_gain_db=arm.min_gain_db,
                max_gain_db=arm.max_gain_db,
                ae_max_exposure_ms=ceiling_ms,
                ae_min_exposure_ms=floor_ms,
                profile=AutoGainProfile(arm.profile),
            )

        # Auto-gain dynamically adjusts the value, so clear the manual gain
        # target (chunk-match falls back to skip-frames calibration). Arming
        # hardware continuous AG needs the camera several frames to settle
        # against the lit scene, so invalidate 'auto_gain' to hold capture for
        # the settle count. The mode flip leaves the gain value node
        # unchanged, so these are forced, not gated on a value delta.
        # Turning it off leaves the exposure where the camera's loop put it as
        # well, so the exposure asked for before the arm is no longer the
        # camera's: its target is cleared too, or every later capture would be
        # held to it and refused.
        arm_settle = state
        if arm_settle:
            self._clamp_exposure_into_bounds_before_arm(floor_ms, ceiling_ms)

        def refused(held: Mapping[str, object]) -> CameraSettingFailedError:
            return _mode_rejection('auto_gain', mode, 'auto-gain', held)

        try:
            self._camera_write(
                _write_auto_gain,
                member='set_auto_gain',
                refusal=refused,
                force_invalidate=(FrameValiditySource.GAIN, FrameValiditySource.AUTO_GAIN)
                if arm_settle
                else (FrameValiditySource.GAIN, FrameValiditySource.EXPOSURE),
                force_clear=(FrameValiditySource.GAIN,)
                if arm_settle
                else (FrameValiditySource.GAIN, FrameValiditySource.EXPOSURE),
                ends=() if arm_settle else (FrameValiditySource.AUTO_GAIN,),
                # Continuous auto-gain runs the camera's exposure loop with it.
                cache_update={'auto_gain': mode, 'auto_exposure': mode},
            )
        except CameraSettingFailedError as rejected:
            if state and rejected.reason == 'camera_rejected':
                raise self._auto_off_after_refused_arm('set_auto_gain', refused) from (
                    rejected.__cause__
                )
            raise
        with self._state_lock:
            self._auto_gain_arm = (
                _AutoGainArm(arm, resume_after_capture, ceiling_ms) if arm_settle else None
            )
        # Hardware-truth wins over cache after the auto cycle ends.
        if not state:
            self._refresh_cache_from_hardware_after_auto()

    def _auto_off_after_refused_arm(
        self, member: str, refused: Callable[[Mapping[str, object]], CameraSettingFailedError]
    ) -> CameraSettingFailedError:
        """Turn both auto modes Off after the camera refused to turn auto-gain on.

        The arm writes two nodes, so the camera may run a loop it took while
        no arm is recorded: the capture's lock, its frame-wait bound and the
        restore would each meet a loop no arm stands behind. So both modes
        are written Off, by the driver's one off call, never by re-entering
        ``_set_auto_gain_impl``; the arm, standing or not, is cleared; and
        the gain and exposure the loop may have moved are read again, both
        invalidated, so a capture waits for a frame taken after it. An Off
        the camera refuses too is reported, the modes then held as read.

        Returns:
            The arm's refusal, saying the auto-gain mode the camera holds.
        """
        try:
            self._camera_write(
                lambda: self._driver.auto_gain(False),
                member=member,
                refusal=lambda held: _mode_rejection(
                    'auto_gain', CameraAutoMode.OFF, 'auto-gain', held
                ),
                force_invalidate=(FrameValiditySource.GAIN, FrameValiditySource.EXPOSURE),
                force_clear=(FrameValiditySource.GAIN, FrameValiditySource.EXPOSURE),
                # The refused arm still recorded its settle; with the loop off
                # there is none to wait for.
                ends=(FrameValiditySource.AUTO_GAIN,),
                cache_update={'auto_gain': CameraAutoMode.OFF, 'auto_exposure': CameraAutoMode.OFF},
            )
            mode = CameraAutoMode.OFF
        except CameraSettingFailedError as not_off:
            self._report_refused_write(not_off)
            mode = not_off.in_effect
        with self._state_lock:
            self._auto_gain_arm = None
        self._refresh_cache_from_hardware_after_auto()
        return refused({'auto_gain': mode})

    @api(admitted_by=(Admission.LANE_CALL,))
    def lock_auto_gain(self) -> AutoGainLock:
        """Lock a standing continuous auto-gain arm and return the result.

        The camera's auto loop chose an exposure and a gain no caller
        asked for; the lock writes them back as manual values, so the next
        frame is held to them like any manual setting. They are read from
        the newest frame taken under the arm when the camera reports them,
        else from the camera itself. The lock is one command on the camera's
        lane, waited for. A caller leaving
        auto-gain stores ``stored_exposure_ms`` / ``gain_db`` as the manual
        setting; when no arm stands the result's ``state`` is None and
        nothing was written. With no camera connected no arm can stand, and
        that is the answer.

        Raises:
            Nothing.
        """
        # The lock waits for a frame taken under the arm before it writes.
        wait_s = self._grab_wait_s() + self._CAMERA_WRITE_TIMEOUT_S
        return self._dispatch_camera(
            self._no_channels_write(self._lock_auto_gain_impl),
            'lock_auto_gain',
            timeout_s=wait_s,
            satisfied_when_absent=AutoGainLock(state=None),
        )

    def _lock_auto_gain_impl(self, *, tell: bool = True) -> AutoGainLock:
        """Turn a standing continuous auto-gain arm into locked manual values.

        The camera's auto loop chose an exposure and gain the caller never
        requested, so the capture gate's recorded targets are stale. The
        lock writes the achieved values back as manual values through the
        ordinary setters, which re-targets the gate; the next frame must
        then prove them like any manual setting. The achieved values come
        from the chunks of the newest frame taken under the arm when the
        camera has them (the same node and unit the gate compares), else
        from the cache the disarm just resynced from hardware; with no frame
        under the arm within a grab's bound, the lock found nothing usable.
        An arm a run of stills has locked already is answered with that lock,
        told when it was made: the loop is off and nothing is written.

        Args:
            tell: Tell an attended user what the lock found. A capture may
                lock more than once before it keeps a frame, so it passes
                False and tells its last lock's outcome itself.

        Returns:
            An AutoGainLock; ``state`` is None when no arm was recorded, and
            nothing was written.
        """
        with self._state_lock:
            arm, self._auto_gain_arm = self._auto_gain_arm, None
        if arm is None:
            return AutoGainLock(state=None)
        if arm.kept is not None:
            return arm.kept.lock
        settings = arm.settings
        floor = settings.min_exposure_ms or None
        ceiling = arm.max_exposure_ms
        # Read under the arm, before the disarm: a frame from before the arm
        # carries the values the loop started from.
        frame = self._frame_under_the_arm()
        try:
            self._set_auto_gain_impl(None)
        except CameraSettingFailedError as rejected:
            self._report_refused_write(rejected)
        # Read after the off, which ends a settle still unmet: what ended it
        # is then fixed, where before the off the delivery thread could
        # still be crediting it.
        settle_change = self._frame_validity.changes().get(FrameValiditySource.AUTO_GAIN)
        settle = settle_change.met_by(None) if settle_change is not None else None
        settled = _settle_words(settle_change, settle)
        chunks = (frame.chunks if frame is not None else None) or {}
        exp_us = chunks.get('ExposureTime')
        gain = chunks.get('Gain')
        if frame is None:
            # No frame came under the arm: what the loop reached is not known.
            exp_ms: object = None
            gain = None
        elif is_finite_number(exp_us) and is_finite_number(gain):
            exp_ms = exp_us / 1000.0
        else:
            exp_ms = self.exposure_ms
            gain = self.gain_db
        if not (common_utils.is_valid_exposure_ms(exp_ms) and common_utils.is_valid_gain_db(gain)):
            # No usable achieved value: the disarm dropped the exposure and
            # gain targets, so the capture proceeds without an exposure/gain
            # gate rather than rejecting forever.
            logger.warning(
                '[AG CONVERGE] locked: state=FAILED -- the camera reported no '
                f'usable achieved exposure/gain (exposure={exp_ms} gain={gain}); '
                f'the capture proceeds ungated on exposure and gain; settle={settled}'
            )
            lock = AutoGainLock(
                AutoGainConvergence.FAILED,
                max_exposure_ms=ceiling,
                resume_after_capture=arm.resume_after_capture,
                settings=settings,
                settle=settle,
            )
            if tell:
                self._notify_auto_gain_outcome(lock)
            return lock
        exp_ms = float(exp_ms)
        gain = float(gain)
        # The write-back pins the values auto-gain just reached, which the
        # camera already holds, so a refused write-back leaves the lock's
        # state true and the capture proceeds; the refusal itself is reported.
        for write_back, value in (
            (self._set_exposure_ms_impl, exp_ms),
            (self._set_gain_db_impl, gain),
        ):
            try:
                write_back(value)
            except CameraSettingFailedError as rejected:
                self._report_refused_write(rejected)
        state = _lock_state(exp_ms, gain, settings, ceiling)
        line = (
            f'[AG CONVERGE] locked: state={state.value} exposure={exp_ms:.3f} ms '
            f'gain={gain:.2f} dB (class floor={floor} ms ceiling={ceiling} ms) settle={settled}'
        )
        # All four states at info: a converged lock logged only at debug left
        # no trace in a customer bundle of what the camera settled at.
        logger.info(line)
        lock = AutoGainLock(
            state,
            exposure_ms=exp_ms,
            gain_db=gain,
            max_exposure_ms=ceiling,
            resume_after_capture=arm.resume_after_capture,
            settings=settings,
            stored_exposure_ms=stored_exposure_after_lock(exp_ms, floor),
            settle=settle,
        )
        if tell:
            self._notify_auto_gain_outcome(lock)
        return lock

    def _notify_auto_gain_outcome(self, lock: AutoGainLock) -> None:
        """Tell an attended user what the lock found; a protocol run is
        unattended and gets the log line only.

        A live-view arm (``resume_after_capture``) is the attended case:
        the user toggled auto-gain off, took a manual capture, or started a
        manual autofocus. A protocol step's arm is not, and during a run
        only a fatal, run-aborting error may reach the screen. The limit
        states are information -- the setting keeps the class floor or
        ceiling and cannot show the raw value -- and a lock that found
        nothing usable is an error, because the frame was taken without an
        exposure check.
        """
        if not lock.resume_after_capture:
            return
        if lock.state == AutoGainConvergence.AT_MAXIMUM:
            outcome = ExposureAtMaximumNotice(lock.max_exposure_ms, lock.settings.max_gain_db)
        elif lock.state == AutoGainConvergence.AT_MINIMUM:
            outcome = ExposureAtMinimumNotice(lock.settings.min_exposure_ms)
        elif lock.state == AutoGainConvergence.NOT_SETTLED:
            outcome = AutoGainStillMovingNotice()
        elif lock.state == AutoGainConvergence.FAILED:
            outcome = AutoGainNotSettledError()
        else:
            return
        notifications.report_outcome(outcome, solicited=False, category='Auto-gain')

    def _clamp_exposure_into_bounds_before_arm(
        self, floor_ms: float | None, ceiling_ms: float | None
    ) -> None:
        """Bring the exposure inside the auto loop's range before enabling it.

        Writing a bound does not move an exposure already outside it: the
        camera then leaves the exposure where it is and adjusts gain only.
        Above the ceiling, the lock reads the pinned value and the stored
        setting clips it to the slider -- the live view halves in brightness
        at toggle-off. Under a gain-first arm's floor, gain is found for an
        exposure the stored setting then raises to the floor, over target.
        Clamping through the ordinary setter re-targets the gate as well, so
        the next frame proves it. The cache is a setter's write or a
        hardware resync at every arm (both arming callers write the
        exposure just before; every disarm resyncs), so an unknown exposure
        is the only skip.
        """
        current_ms = self.exposure_ms
        if current_ms is None:
            return
        if ceiling_ms is not None and current_ms > ceiling_ms:
            bound_ms, which = ceiling_ms, 'above the class ceiling'
        elif floor_ms is not None and current_ms < floor_ms:
            bound_ms, which = floor_ms, 'below the class floor'
        else:
            return
        logger.info(
            f'[AG ARM] exposure {current_ms:.3f} ms {which} {bound_ms:g} ms; '
            'clamped to it before arming'
        )
        try:
            self._set_exposure_ms_impl(float(bound_ms))
        except CameraSettingFailedError as rejected:
            # The arm goes ahead at the exposure the camera holds.
            self._report_refused_write(rejected)

    def _report_refused_write(
        self,
        rejection: CameraSettingFailedError
        | HardwareCommandRefusedError
        | ControlSessionRefusedError,
    ) -> None:
        """Report a camera refusal whose flight ends in this class.

        The auto-gain lock's write-back and disarm, the exposure-ceiling clamp,
        the camera restore and the live-view re-arm each carry on with the
        camera as it is, so no caller hears the refusal; this is where it is
        reported, once, through the one reporter. No person asked for these
        writes.
        """
        notifications.report_outcome(rejection, solicited=False, category='Camera')

    def _auto_gain_stands(self) -> bool:
        """Whether a continuous auto-gain arm is standing, for a capture to lock."""
        with self._state_lock:
            return self._auto_gain_arm is not None

    # How old a lock a run of stills shares may grow, in frames, before the
    # loop is run again. A sample that brightens by itself records no change,
    # so without a limit a long run would saturate under its first lock.
    _KEPT_LOCK_FRAMES = 50
    # How many frames pass with no still before live view has its loop back.
    _RUN_OF_STILLS_GAP_FRAMES = 10

    def _keep_the_lock(self, kept: KeptLock) -> bool:
        """Leave a capture's lock on the camera for the next still; whether it was.

        Only a live-view arm's, whose loop held still: a loop that did not
        settle, or whose off the camera refused, is no lock to share.
        """
        lock = kept.lock
        if not (
            lock.resume_after_capture
            and lock.settle == MetBy.STEADY
            and lock.state not in (AutoGainConvergence.FAILED, AutoGainConvergence.NOT_SETTLED)
        ):
            return False
        kept = dataclasses.replace(kept, last_still_seq=self._scope._frames_delivered())
        with self._state_lock:
            self._auto_gain_arm = _AutoGainArm(
                lock.settings, lock.resume_after_capture, lock.max_exposure_ms, kept
            )
        return True

    def _take_the_kept_lock(self, *, to_share: bool) -> KeptLock | None:
        """Take the lock a run of stills keeps, for a still to share, or turn its loop back on.

        Args:
            to_share: A still is asking: a lock nothing has changed since,
                and not too old, is taken from the arm and returned.

        Returns:
            KeptLock | None: The lock to share. None when none was kept, or
            the loop was turned back on in its place.
        """
        with self._state_lock:
            arm = self._auto_gain_arm
            if arm is None or arm.kept is None:
                return None
            self._auto_gain_arm = None
        kept = arm.kept
        if (
            to_share
            and self._frame_validity.invalidation_counts == kept.changes
            and self._scope._frames_delivered() - kept.locked_at_seq < self._KEPT_LOCK_FRAMES
        ):
            return kept
        self._resume_auto_gain_impl(kept.lock)
        return None

    def _run_of_stills_has_ended(self) -> bool:
        """Whether a lock is kept and enough frames have passed with no still under it."""
        with self._state_lock:
            arm = self._auto_gain_arm
        return (
            arm is not None
            and arm.kept is not None
            and self._scope._frames_delivered() - arm.kept.last_still_seq
            >= self._RUN_OF_STILLS_GAP_FRAMES
        )

    def _resume_after_a_run_of_stills(self) -> None:
        """Give live view its auto-gain loop back once a run of stills has ended.

        Asked by the session's stream check, on its thread. The write is the
        API's own, so it goes to the lane whatever holds the scope, and is
        judged again there: a still queued ahead of it goes on with the run.
        """

        def resume() -> None:
            if self._run_of_stills_has_ended():
                self._take_the_kept_lock(to_share=False)

        if self._run_of_stills_has_ended():
            self._scope._queue_on_the_camera_lane(resume, 'set_auto_gain', category='Camera')

    def run_auto_gain_for_a_recording(self) -> None:
        """Turn the loop back on, and wait for it, where a run of stills has it locked.

        Not part of the L2 surface: a recording asks it before it waits for
        the changes in force, so its loop runs from its first frame.

        Raises:
            HardwareCommandRefusedError: As every camera command's.
        """
        self._dispatch_camera(
            self._take_the_kept_lock,
            'set_auto_gain',
            kwargs={'to_share': False},
            timeout_s=self._CAMERA_WRITE_TIMEOUT_S,
            satisfied_when_absent=None,
        )

    def _resume_auto_gain_impl(self, lock: AutoGainLock, *, to_settle_again: bool = False) -> bool:
        """Re-arm continuous auto-gain after its lock is done with; whether it was.

        Args:
            lock: What the capture's lock found, and how its loop was armed.
            to_settle_again: The capture goes on under the loop, on a scene
                that changed after the lock, so a protocol step's arm is
                turned back on too; otherwise only a live-view arm is.
        """
        if lock.state is None or lock.settings is None:
            return False
        if not (lock.resume_after_capture or to_settle_again):
            return False
        # Run after the capture's frame is in hand, often from its finally, so
        # nothing here is raised over that frame. A camera that went has no arm
        # to resume, as an off is satisfied without one: the removal is told
        # by the camera's status and by the next command that meets it.
        rearm = self._asking_for_the_camera(self._set_auto_gain_impl, 'set_auto_gain', None)
        try:
            rearm(lock.settings, resume_after_capture=lock.resume_after_capture)
        except (
            CameraSettingFailedError,
            HardwareCommandRefusedError,
            ControlSessionRefusedError,
        ) as not_rearmed:
            self._report_refused_write(not_rearmed)
            return False
        return True

    @api(sets='auto_exposure', admitted_by=(Admission.LANE_CALL,))
    def set_auto_exposure(self, mode: SettableAutoMode) -> CameraAutoMode | None:
        """Put the camera's auto-exposure in ``mode``, and wait for it.

        One command on the camera's lane, waited for; a write the camera
        does not apply raises. With no camera connected, turning
        auto-exposure off is satisfied, as a camera already in manual is;
        so is turning off a mode a camera without hardware auto-exposure
        never had, with nothing written.

        Args:
            mode: ``CameraAutoMode.OFF`` or ``CONTINUOUS`` (``'off'`` or
                ``'continuous'`` on the wire).

        Returns:
            The camera's auto-exposure mode, as ``auto_exposure`` reads it;
            None when it is not known, as with no camera connected.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, for any other
                ``mode`` (``ONCE`` is not settable). Nothing is sent.
            CameraSettingFailedError: ``'camera_rejected'``, the camera refused
                the change or its driver raised from it (chained);
                ``'camera_no_answer'``, it answered neither of two tries, so
                whether it took the change is not known. No notification is
                published: the raise is the report.
            CameraSettingUnsupportedError: ``'auto_exposure_unsupported'``,
                turning auto-exposure on for a camera without it.
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, for turning auto-exposure on with no camera connected
                or one removed during the write; turning it off is satisfied
                either way.
        """
        self._dispatch_camera(
            self._no_channels_write(self._set_auto_exposure_impl),
            'set_auto_exposure',
            args=(mode,),
            timeout_s=self._CAMERA_WRITE_TIMEOUT_S,
            satisfied_when_absent=(None if mode == CameraAutoMode.OFF else _REFUSED_WHEN_ABSENT),
        )
        return self.auto_exposure

    def _set_auto_exposure_impl(self, mode: CameraAutoMode) -> None:
        """Put automatic exposure adjustment in ``mode``.

        Nothing is written for turning off a mode a camera without hardware
        auto-exposure never had.

        Args:
            mode: ``CameraAutoMode.OFF`` or ``CONTINUOUS``, as the door
                refused any other.

        Raises:
            CameraSettingUnsupportedError: ``'auto_exposure_unsupported'``,
                turning auto-exposure on for a camera without it. Nothing
                reaches the camera.
            CameraSettingFailedError: The write did not apply
                (``_camera_write``); the cache is not resynced.
                Its ``reason`` says how.
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none active, on or off, as ``_set_auto_gain_impl``.
        """

        if not self._scope.camera_connected:
            raise _camera_not_connected('set_auto_exposure')
        state = mode == CameraAutoMode.CONTINUOUS
        if not self._camera_has_auto_exposure():
            # See _set_auto_gain_impl: off is such a camera's state, not a write.
            if state:
                raise _absent_mode_refusal(
                    'auto_exposure',
                    mode,
                    'automatic exposure',
                    offered=(CameraAutoMode.OFF,),
                    consequence=_AUTO_MODE_STAYS,
                )
            self._commit_camera_writes({'auto_exposure': CameraAutoMode.OFF})
            return
        # Auto-exposure dynamically adjusts the value, so clear the manual
        # exposure target (chunk-match falls back to skip-frames calibration).
        # The mode flip leaves the exposure value node unchanged, so the
        # invalidate + target-clear are forced, not gated on a value delta.
        self._camera_write(
            lambda: self._driver.auto_exposure_t(state),
            member='set_auto_exposure',
            refusal=lambda held: _mode_rejection('auto_exposure', mode, 'auto-exposure', held),
            force_invalidate=(FrameValiditySource.EXPOSURE,),
            force_clear=(FrameValiditySource.EXPOSURE,),
            cache_update={'auto_exposure': mode},
        )
        # Hardware-truth wins over cache after the auto cycle ends.
        if not state:
            self._refresh_cache_from_hardware_after_auto()

    # ------------------------------------------------------------------
    # The camera's stored settings: applied, then saved
    # ------------------------------------------------------------------

    def _saved_after(self, impl, updates: dict[str, object]):
        """A camera-lane body: ``impl``, then the save of ``updates``.

        Each stored setting's write and its save are one lane task, so no
        other camera command lands between them: saved on the caller's
        thread after the task, two callers' binnings left one saved beside a
        camera at the other. A body that raises, its refusal for a camera
        not there among them, saves nothing.
        """

        def write_then_save(*args):
            impl(*args)
            self._scope._store_settings(updates)

        return write_then_save

    @api(sets='high_conversion_gain', admitted_by=(Admission.LANE_CALL, Admission.GUARDED_WRITE))
    @_guarded_write
    def set_high_conversion_gain(self, enabled: bool) -> bool | None:
        """Turn the camera's high conversion gain on or off, then save it.

        High conversion gain lowers the sensor's read-noise floor at the cost
        of dynamic range. ``camera.high_conversion_gain`` is saved only
        once the camera took the mode, so the saved
        settings never name a mode the camera is not in. Off on a camera
        without the mode is its state, and is saved.

        Args:
            enabled: True for high conversion gain, False for low.

        Returns:
            Whether the camera's high conversion gain is on, as
            ``high_conversion_gain`` reads it.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected or one removed during the write.
                Nothing is saved.
            CameraSettingUnsupportedError: ``'high_conversion_gain_unsupported'``,
                on, for a camera without the mode. Nothing reaches the camera or
                is saved.
            CameraSettingFailedError: ``'camera_rejected'``, the camera refused
                it or its driver raised from it (chained);
                ``'camera_no_answer'``, it answered neither of two tries, so
                whether it took it is not known; ``'camera_read_failed'``,
                the camera did not answer whether it has the mode, so nothing
                was sent. Nothing is saved.
        """
        self._dispatch_camera(
            self._saved_after(
                self._set_high_conversion_gain_impl,
                {'camera.high_conversion_gain': enabled},
            ),
            'set_high_conversion_gain',
            args=(enabled,),
            timeout_s=self._CAMERA_GEOMETRY_TIMEOUT_S,
        )
        return self.high_conversion_gain

    @api(sets='line_noise_reduction', admitted_by=(Admission.LANE_CALL, Admission.GUARDED_WRITE))
    @_guarded_write
    def set_line_noise_reduction(self, enabled: bool) -> bool | None:
        """Turn the camera's line-noise filter on or off, then save it.

        ``camera.line_noise_reduction`` is saved only once the camera took
        it, as ``set_high_conversion_gain``'s setting is.

        Args:
            enabled: True to turn the filter on, False to turn it off.

        Returns:
            Whether the camera's line-noise filter is on, as
            ``line_noise_reduction`` reads it.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected or one removed during the write.
                Nothing is saved.
            CameraSettingUnsupportedError: ``'line_noise_reduction_unsupported'``,
                on, for a camera without the filter. Nothing reaches the camera
                or is saved.
            CameraSettingFailedError: ``'camera_rejected'``, the camera refused
                it or its driver raised from it (chained);
                ``'camera_no_answer'``, it answered neither of two tries, so
                whether it took it is not known; ``'camera_read_failed'``,
                the camera did not answer whether it has the filter, so
                nothing was sent. Nothing is saved.
        """
        self._dispatch_camera(
            self._saved_after(
                self._set_line_noise_reduction_impl,
                {'camera.line_noise_reduction': enabled},
            ),
            'set_line_noise_reduction',
            args=(enabled,),
            timeout_s=self._CAMERA_GEOMETRY_TIMEOUT_S,
        )
        return self.line_noise_reduction

    @api(sets='image_mode', admitted_by=(Admission.LANE_CALL, Admission.GUARDED_WRITE))
    @_guarded_write
    def set_image_mode(self, mode: ImageMode) -> ImageMode:
        """Capture in ``mode``: apply the camera format it needs, then save it.

        The mode names a
        capture depth, and the format is chosen from the ones this camera
        reports, so a sensor is never asked for a format it lacks; a pixel
        format is set only this way, so a capture's depth and its save
        policy agree. A camera that reports none (none is connected) has
        nothing to apply; the mode is saved and bring-up applies it.

        Args:
            mode: The image mode, the capture depth and save encoding to use.

        Returns:
            The image mode captures are taken in, as ``image_mode`` reads it.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, ``mode`` is not an image
                mode. Nothing is applied or saved.
            HardwareCommandRefusedError: ``'scope_held'``, a
                run, a diagnostic, a home or a recording holds the scope (a
                recording's frames are written at the depth it started with).
                ``'not_connected'``, naming the camera, when it went away
                between the format query and the apply. Nothing is saved.
            CameraSettingFailedError: ``'camera_rejected'``, the camera refused
                the format or its driver raised from it (chained);
                ``'camera_no_answer'``, it answered neither of two tries, so
                whether it took the format is not known;
                ``'camera_read_failed'``, the camera did not answer which
                formats it offers, so nothing was sent. Nothing is saved, so
                captures are never tagged with a depth the camera is not
                delivering.
        """
        capture_depth = image_mode.resolve_image_mode(mode)['capture_depth']
        target = image_mode.select_capture_pixel_format(
            capture_depth, self._scope.capabilities.camera_pixel_formats
        )
        if target is None:
            self._scope._store_settings({'image_mode': mode})
            return self.image_mode
        self._dispatch_camera(
            self._saved_after(self._set_pixel_format_impl, {'image_mode': mode}),
            'set_image_mode',
            args=(target,),
            timeout_s=self._CAMERA_GEOMETRY_TIMEOUT_S,
            falsifies_recording=True,
        )
        return self.image_mode

    @api(sets='binning', admitted_by=(Admission.LANE_CALL, Admission.GUARDED_WRITE))
    @_guarded_write
    def set_binning(self, binning: int) -> int:
        """Bin the camera by ``binning``, keep the framed region, and save both.

        The framed region is
        saved unbinned (``frame.native_width`` / ``frame.native_height``), so
        a new binning divides that region by the new factor rather than
        rescaling the last displayed size, and cycling the binning
        round-trips. The binning goes first and the frame after it, because
        the camera's frame limits depend on the binning in force; one caller
        running both in order is what keeps a frame edit from being worked
        out against a binning the camera has not reached.

        Args:
            binning: The binning factor, one the camera offers
                (``ScopeCapabilities.camera_binning_sizes``).

        Returns:
            The binning the camera holds, as ``binning`` reads it; the frame
            it delivers at it is ``frame_size``.

        Raises:
            HardwareCommandRefusedError: ``'scope_held'``, a
                run, a diagnostic, a home or a recording holds the scope (a
                recording's frames and their pixel size follow the binning it
                started with). ``'not_connected'``, naming the camera, with none
                connected or one removed during the write. Nothing is saved.
            CameraSettingUnsupportedError: ``'binning_unsupported'``, this
                camera does not offer ``binning``. Nothing reaches the camera.
            CameraSettingFailedError: The camera did not take the binning
                (nothing is saved) or the frame after it (the binning is
                saved, with the frame the camera reports holding at it, and no
                frame when it has never reported one): ``'camera_rejected'``,
                it refused the write or its driver raised from it (chained);
                ``'camera_no_answer'``, it answered neither of two tries, so
                whether it took the write is not known;
                ``'camera_read_failed'``, a read the write needs failed, so
                that write was not sent.
        """
        self._refuse_unusable_binning(binning, 'set_binning')
        # Two geometry writes in one lane task, each given its whole limit.
        return self._dispatch_camera(
            self._bin_and_save_impl,
            'set_binning',
            args=(binning,),
            timeout_s=2 * self._CAMERA_GEOMETRY_TIMEOUT_S,
            falsifies_recording=True,
        )

    def _bin_and_save_impl(self, size: int) -> int:
        """On the camera lane: bin by ``size`` and save it, then frame the saved region at it; the binning taken.

        The grab restarts once, after the frame.
        """
        with self._driver.one_grab_restart():
            native = self._native_frame()
            self._set_binning_impl(size)
            # The frame the camera holds at the new binning, saved beside it; one
            # whose read-back failed is unknown, and the frame apply below saves
            # the frame it writes.
            held = self._held('frame_size')
            saved = {'binning.size': binning.binning_size_int_to_str(size)}
            if held is not None:
                saved.update(
                    {'frame.width': int(held['width']), 'frame.height': int(held['height'])}
                )
            self._scope._store_settings(saved)
            self._apply_frame_impl(native, self._target_frame(native, size))
            return size

    @api(sets='frame_size', admitted_by=(Admission.LANE_CALL, Admission.GUARDED_WRITE))
    @_guarded_write
    def set_frame_size(self, width: int, height: int) -> FrameSize:
        """Frame the camera at ``width`` x ``height`` at the binning it holds, and save it.

        The size is what the
        person sees and captures (post-binning); the unbinned region it
        implies is saved beside it. A size the camera already delivers is
        not written again.

        A side below the camera's minimum frame or above the scope's maximum
        at the binning held (the sensor, or the model's smaller maximum,
        ``capabilities.camera_limits``) is set at that limit, and the call,
        once the frame is saved, reports one ``'value_clamped'`` notice; an
        undeclared end narrows nothing. A side floored only to the camera's
        pixel grid is not told.

        Args:
            width: The frame's width in pixels, after binning.
            height: The frame's height in pixels, after binning.

        Returns:
            The frame the camera delivers: the request, clamped to the
            limits, floored to even sides.

        Raises:
            ArgumentRefusedError: ``'out_of_range'``, a side is 0 or below.
                Nothing reaches the camera or is saved.
            HardwareCommandRefusedError: ``'scope_held'``, a
                run, a diagnostic, a home or a recording holds the scope (a
                recording's frames are fitted to the geometry it started with).
                ``'not_connected'``, naming the camera, with none connected
                or one removed during the write. Nothing is saved.
            CameraSettingFailedError: ``'camera_rejected'``, the camera refused
                the frame or its driver raised from the write (chained);
                ``'camera_no_answer'``, it answered neither of two tries, so
                whether it took the frame is not known;
                ``'camera_read_failed'``, the camera did not answer its frame
                grid, so nothing was sent. Nothing is saved.
        """
        delivered, held = self._dispatch_camera(
            self._frame_and_save_impl,
            'set_frame_size',
            args=(width, height),
            timeout_s=self._CAMERA_GEOMETRY_TIMEOUT_S,
            falsifies_recording=True,
        )
        self._tell_clamped(
            ('frame_width', width, held['width']),
            ('frame_height', height, held['height']),
            solicited=True,
        )
        return delivered

    def _frame_and_save_impl(self, width: int, height: int) -> tuple[FrameSize, dict[str, float]]:
        """On the camera lane: frame at ``width`` x ``height`` at the binning held, and save it.

        Returns the frame delivered and each side as held to the camera's
        limits at that binning (``_held_to_range``), which the caller tells.
        """
        # The range is the connected camera's: with none, or the scope
        # disconnected, that is the answer, not a range it no longer has.
        self.refuse_camera_not_connected('set_frame_size')
        factor, held = self._frame_held_to_limits('set_frame_size', width, height)
        # The region saved is the held request, unbinned, so a binning change
        # worked out from it never asks for a frame the sensor does not have.
        native = {axis: int(side) * factor for axis, side in held.items()}
        return self._apply_frame_impl(native, self._target_frame(native, factor)), held

    def _frame_held_to_limits(
        self, member: str, width: float, height: float
    ) -> tuple[int, dict[str, float]]:
        """The binning held, and ``width`` x ``height`` each held to the camera's limits at it.

        On the camera lane. The one rule a frame side a caller hands in
        meets (``_held_to_range``), for ``set_frame_size`` and for a
        restore's saved frame alike.

        Raises:
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``, a
                side that is no size (``_held_to_range``).
            CameraSettingFailedError: ``'camera_read_failed'``, the binning
                could not be read.
        """
        factor = self._read_a_write_needs(
            member,
            'frame_size',
            {'width': width, 'height': height},
            lambda: self._held_or_read('binning'),
        )
        limits = self._scope.capabilities.camera_limits
        minimum = limits.min_frame if limits else None
        maximum = limits.max_frame if limits else None
        held = {
            axis: _held_to_range(
                axis,
                requested,
                getattr(minimum, axis) if minimum else None,
                getattr(maximum, axis) // factor if maximum else None,
            )
            for axis, requested in (('width', width), ('height', height))
        }
        return factor, held

    @api(reads=True)
    def frame_at_binning(self, binning: int) -> FrameSize:
        """The frame ``set_binning(binning)`` will ask the camera for; nothing is applied.

        The same arithmetic the apply uses, answered from the saved region
        and the camera's limits, so a display can show the new frame beside
        the new binning while the apply is still running. The camera's own
        answer (its grid, its minimum at the new binning) can differ; the
        saved frame after the apply is the truth.

        Args:
            binning: The binning factor, one the camera offers.

        Returns:
            FrameSize: The displayed frame, in pixels, at ``binning``.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected; ``'scope_disconnected'`` after
                the scope's shutdown.
            CameraSettingUnsupportedError: ``'binning_unsupported'``, this
                camera does not offer ``binning``, as ``set_binning`` refuses
                it.
        """
        self._refuse_unusable_binning(binning, 'frame_at_binning')
        frame = self._target_frame(self._native_frame(), binning)
        return FrameSize(width=frame['width'], height=frame['height'])

    def _refuse_unusable_binning(self, size: int, member: str) -> None:
        """Refuse a binning with no camera to take it, or one this camera does not offer.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera and ``member``, with none connected;
                ``'scope_disconnected'`` after the scope's shutdown.
            CameraSettingUnsupportedError: ``size`` is not one of
                ``capabilities.camera_binning_sizes``.
        """
        # Asked before the offered sizes: a scope with no camera offers
        # none, and "does not support" would name the wrong cause.
        self.refuse_camera_not_connected(member)
        offered = self._scope.capabilities.camera_binning_sizes
        if size not in offered:
            raise CameraSettingUnsupportedError(
                'binning',
                size,
                offered,
                message=(
                    f'This camera does not support {binning.binning_size_int_to_str(size)} binning.'
                ),
            )

    def _native_frame(self) -> dict:
        """The saved unbinned region.

        Returned as it is saved, never re-capped: a small reading during a
        reconnect would otherwise shrink the region for good. The saved frame
        always carries it: the shipped settings hold it, settings preparation
        adds it to an older file, and bring-up saves one that gives the frame
        the camera delivered.
        """
        frame = self._scope.read_setting('frame')
        return {'width': int(frame['native_width']), 'height': int(frame['native_height'])}

    def _target_frame(self, native: dict, factor: int) -> dict:
        """The displayed frame a saved ``native`` region gives at a new ``factor``.

        The region divided by the binning and floored to the camera's
        alignment, never below it, so it follows from the region alone and is
        never under the smallest frame the camera delivers
        (``camera_limits.min_frame``, the same alignment). No one asked for
        this frame -- a binning change derives it -- so there is no request
        to tell. A frame a person asks for is held to the limits first
        (``set_frame_size``).
        """
        alignment = self.pixel_alignment
        return binning.native_to_displayed(
            native, factor, {'width': alignment.width, 'height': alignment.height}
        )

    def _apply_frame_impl(self, native: dict, target: dict) -> FrameSize:
        """On the camera lane: apply the displayed ``target``, then save it and the
        ``native`` region it came from.

        A frame the camera already delivers is not written again, but is
        saved with its region; the lane task asked for the camera first, so
        nothing is saved for a camera that is not there.
        """
        if target == self._held('frame_size'):
            delivered = target
        else:
            delivered = self._set_frame_size_impl(target['width'], target['height'])
        self._scope._store_settings(
            {
                'frame.native_width': int(native['width']),
                'frame.native_height': int(native['height']),
                'frame.width': int(delivered['width']),
                'frame.height': int(delivered['height']),
            }
        )
        return FrameSize(width=int(delivered['width']), height=int(delivered['height']))

    def _held_or_read(self, key: str) -> object:
        """The value held for ``key``, read fresh from the camera when it is unknown.

        For a write or a frame's record that needs the camera's geometry: an
        unknown one is asked for rather than assumed. A write that needs it
        reads it through ``_read_a_write_needs``, so a failed read is that
        write not sent.

        Raises:
            CameraReadFailedError: It is unknown and the camera does not answer.
        """
        value = self._held(key)
        return value if value is not None else self._read_fresh(key)

    def _delivered_geometry(self, meant: dict) -> dict:
        """The saved geometry keys for the binning and frame the camera holds.

        Asked after the camera's geometry was written directly -- by
        bring-up, which may run at a binning or frame other than the saved
        one, and by the restore. ``meant`` holds the ``_STORED_GEOMETRY``
        keys the writer meant (the saved ones, or the snapshot's). The
        binning and frame are the camera's, saved together, since a frame
        beside a binning the camera is not at describes a region the sensor
        does not have. The region meant stays where it gives the delivered
        frame at that binning (``_target_frame``, the arithmetic a binning
        change uses, raised to the camera's minimum), else it is the
        delivered frame times the binning, so the next binning change is
        worked out from what the sensor holds: asked whether or not the
        binning and frame changed, since a settings file saved before the
        region existed takes the shipped one, which need not give its frame.

        The values held, with no camera read: a restore asks this from its
        failure path, where a read could only fail again. A frame not known
        (never reported, or a write landed and its read-back failed) saves
        the binning alone, and nothing is saved while the binning is unknown.
        """
        delivered = self._held('frame_size')
        factor = self._held('binning')
        if factor is None:
            return {}
        held = {'binning.size': binning.binning_size_int_to_str(factor)}
        if delivered is None:
            return held
        held['frame.width'] = int(delivered['width'])
        held['frame.height'] = int(delivered['height'])
        native = {'width': meant['frame.native_width'], 'height': meant['frame.native_height']}
        if self._target_frame(native, factor) != delivered:
            native = {'width': delivered['width'] * factor, 'height': delivered['height'] * factor}
        held['frame.native_width'] = int(native['width'])
        held['frame.native_height'] = int(native['height'])
        return held

    def _store_delivered_geometry(self) -> None:
        """Save the binning and frame bring-up's camera took (``_delivered_geometry``).

        Bring-up applies the saved binning and frame to the camera directly.
        A binning the camera does not offer is replaced by the one it
        reports, and a saved frame the camera cannot run is refitted as a
        binning change derives one (``_target_frame``), so what the camera
        delivers can differ from what was saved;
        saving the delivered pair keeps the settings and every reader of them
        on the geometry the camera actually holds. With no camera connected
        nothing was delivered, so nothing is saved.
        """
        if not self._scope.camera_connected:
            return
        saved = {path: self._scope.read_setting(path) for path in _STORED_GEOMETRY}
        self._store_changed(self._delivered_geometry(saved))

    def _store_changed(self, updates: dict[str, object]) -> None:
        """Save each of ``updates`` whose saved value differs, in one batch; nothing when none does."""
        changed = {
            path: value
            for path, value in updates.items()
            if self._scope.read_setting(path) != value
        }
        if changed:
            logger.info(f'[SCOPE API ] the camera holds {changed}; saved')
            self._scope._store_settings(changed)

    def _max_frame_unbinned(self) -> dict | None:
        """The largest frame the scope delivers, unbinned
        (``capabilities.camera_limits.max_frame``), or None when it is unknown.
        """
        limits = self._scope.capabilities.camera_limits
        size = limits.max_frame if limits else None
        if size is None:
            return None
        return {'width': size.width, 'height': size.height}

    def _set_frame_size_impl(self, w: int, h: int) -> dict:
        """Set the camera frame size in pixels.

        Success is observed by receiving the DELIVERED geometry; rejection
        is a raise. A caller therefore cannot record a rejected or clamped
        apply as current geometry -- the only value available to record is
        the one the camera actually took (a rejected resize once left the
        UI, FOV math, and saved settings claiming a size the camera never
        held, and the retry was absorbed by a dedupe record built from the
        request).

        Args:
            w: Frame width in pixels.
            h: Frame height in pixels.

        Returns:
            dict: The DELIVERED ``{'width', 'height'}`` -- the
                clamped/snapped geometry actually in effect, which may
                differ from the request.

        Raises:
            CameraSettingFailedError: A live driver rejected the apply; its
                ``reason`` says how. No notification is published: the raise
                is the report.
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none active or one removed during the write.
        """

        if not self._scope.camera_connected:
            raise _camera_not_connected('set_frame_size')

        def _refused(held: Mapping[str, object]) -> CameraSettingFailedError:
            return _rejection(
                'frame_size',
                {'width': w, 'height': h},
                f'The camera did not accept the frame size {w}x{h}.',
                held,
                _TRY_AGAIN,
            )

        # A frame-size change reallocates buffers; the pipeline must flush, so
        # invalidate unconditionally. Cache the DELIVERED size, not the request:
        # a driver may clamp or snap the request to its legal grid
        # (oversize-then-crop, alignment multiples), and FOV / pixel-size math
        # reads this cache, so it must reflect what the camera actually
        # delivers. The delivered geometry comes from the write's own return
        # value -- a separate get_frame_size() read-back is deliberately
        # avoided because a transient read error there can spuriously drop the
        # camera.
        delivered = self._camera_write(
            lambda: self._driver.set_frame_size(w, h),
            member='set_frame_size',
            refusal=_refused,
            force_invalidate=(FrameValiditySource.FRAME_SIZE,),
            holds=('frame_size', *self._reset_by_a_readout_write()),
        )
        delivered_size = {'width': int(delivered['width']), 'height': int(delivered['height'])}
        self._commit_camera_writes({'frame_size': dict(delivered_size)})
        return delivered_size

    def _set_binning_impl(self, size: int) -> None:
        """Set camera pixel binning size.

        Args:
            size: Binning factor (1 = no binning, 2 = 2x2, etc.).

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none active or one removed during the write.
            CameraSettingFailedError: A live driver rejected the apply or
                raised from it (chained). A raise rather than a status,
                so a rejected binning cannot be
                recorded as current by a caller that drops the return --
                a rejected binning silently poisons every native-ROI /
                FOV / stitch derivation built on the recorded factor.
                Its ``reason`` says how.
        """
        if not self._scope.camera_connected:
            raise _camera_not_connected('set_binning')

        def _refused(held: Mapping[str, object]) -> CameraSettingFailedError:
            return _rejection(
                'binning',
                size,
                f'The camera did not accept {size}x{size} binning.',
                held,
                _TRY_AGAIN,
            )

        # Binning realloc only takes effect when the driver applied it,
        # so the invalidate is gated on the driver result.
        # The factor is committed to the cache only when the driver
        # applied it. A rejected write must not leave the requested
        # value where scale-bar / FOV math reads it -- the hardware
        # is still at the previous binning.
        self._camera_write(
            lambda: self._driver.set_binning_size(size=size),
            member='set_binning',
            refusal=_refused,
            invalidates=(FrameValiditySource.BINNING,),
            cache_update={'binning': int(size)},
            # The frame follows the binning, so a binning not known leaves it
            # not known, and a refused one has it read.
            holds=('frame_size', *self._reset_by_a_readout_write()),
        )
        # The delivered frame size is binning-dependent: it halves at 2x, so
        # the size held before the write no longer describes the camera and
        # is dropped. The driver's set_binning_size returns no geometry, so
        # this refresh reads the camera -- a deliberate exception to the
        # no-read-back preference, accepted because binning changes are
        # rare user actions, not per-frame traffic.
        self._commit_camera_writes({'frame_size': None})
        self._refresh_held('frame_size')
        _api_log.info(f'set_binning {size}x{size} -> True')

    def _set_pixel_format_impl(self, pixel_format: str) -> None:
        """Set the camera pixel format, for ``set_image_mode``, which it names.

        Args:
            pixel_format: Format string (e.g. 'Mono8', 'Mono12').

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none active or one removed during the write.
            CameraSettingFailedError: A live driver rejected the format
                (unsupported) or raised from the apply (chained). A raise
                rather than a status, so a caller that drops the
                return cannot record a rejected format as current --
                capture depth, saved-file tagging, and data-rate math all
                key off the recorded format.
                Its ``reason`` says how.
        """
        if not self._scope.camera_connected:
            raise _camera_not_connected('set_image_mode')

        def _refused(held: Mapping[str, object]) -> CameraSettingFailedError:
            return _rejection(
                'pixel_format',
                pixel_format,
                f'The camera did not accept the pixel format {pixel_format}.',
                held,
                _TRY_AGAIN,
            )

        # Format change reallocates geometry only when the driver applied
        # it, so invalidate + snapshot are gated on the driver result.
        self._camera_write(
            lambda: self._driver.set_pixel_format(pixel_format),
            member='set_image_mode',
            refusal=_refused,
            invalidates=(FrameValiditySource.PIXEL_FORMAT,),
            cache_update={'pixel_format': pixel_format},
            holds=self._reset_by_a_readout_write(),
        )

    def _reset_by_a_readout_write(self) -> tuple[str, ...]:
        """The held toggles a refused image-mode, binning or frame write leaves not known.

        A camera may reset its conversion gain when its readout is written
        (the IDS U3-34L does), and its driver puts the mode back once the
        write lands; a write refused midway may have reset it and not put it
        back, so the API holds it None rather than say the camera holds it.
        A camera without the mode has nothing to reset and keeps its False;
        one whose probe failed at bring-up (None) may have it.
        """
        if self._scope.capabilities.camera_supports_high_conversion_gain is False:
            return ()
        return ('high_conversion_gain',)

    def _set_high_conversion_gain_impl(self, enabled: bool) -> None:
        """Set the camera sensor's high conversion gain on or off.

        High conversion gain lowers the sensor read-noise floor (better
        low-light signal-to-noise) at the cost of dynamic range; Low is
        the standard wide-range mode. A camera without the mode
        (``capabilities.camera_supports_high_conversion_gain``) is already
        at Low, so off is its state rather than a write.

        Args:
            enabled: True for High (low noise), False for Low (wide dynamic
                range).

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none active or one removed during the write.
            CameraSettingUnsupportedError: on, for a camera without the
                mode. Nothing reaches the camera.
            CameraSettingFailedError: The driver refused the change or raised
                from it (chained).
                Its ``reason`` says how.
        """
        if not self._scope.camera_connected:
            raise _camera_not_connected('set_high_conversion_gain')
        driver = self._driver
        if not _has_settable_feature(
            self._scope.capabilities.camera_supports_high_conversion_gain,
            lambda: self._read_a_write_needs(
                'set_high_conversion_gain',
                'high_conversion_gain',
                enabled,
                driver.supports_conversion_gain_mode,
            ),
        ):
            if not enabled:
                self._commit_camera_writes({'high_conversion_gain': False})
                return
            raise _absent_mode_refusal(
                'high_conversion_gain',
                enabled,
                'high conversion gain',
                offered=(False,),
                consequence='It stays at its standard conversion gain.',
            )
        self._camera_write(
            lambda: self._driver.set_conversion_gain_mode('High' if enabled else 'Low'),
            member='set_high_conversion_gain',
            refusal=lambda held: _mode_rejection(
                'high_conversion_gain', enabled, 'high conversion gain', held
            ),
            invalidates=(FrameValiditySource.HIGH_CONVERSION_GAIN,),
            cache_update={'high_conversion_gain': enabled},
        )

    def _set_line_noise_reduction_impl(self, enabled: bool) -> None:
        """Enable or disable the camera line-noise reduction filter.

        A camera-side filter that smooths horizontal stripe artifacts in
        the sensor readout. A camera without it
        (``capabilities.camera_supports_line_noise_reduction``) is already
        unfiltered, so off is its state rather than a write.

        Args:
            enabled: True turns the filter on; False off.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none active or one removed during the write.
            CameraSettingUnsupportedError: Turning the filter on for a camera
                without it. Nothing reaches the camera.
            CameraSettingFailedError: The driver refused the change or raised
                from it (chained).
                Its ``reason`` says how.
        """
        if not self._scope.camera_connected:
            raise _camera_not_connected('set_line_noise_reduction')
        driver = self._driver
        if not _has_settable_feature(
            self._scope.capabilities.camera_supports_line_noise_reduction,
            lambda: self._read_a_write_needs(
                'set_line_noise_reduction',
                'line_noise_reduction',
                enabled,
                driver.supports_line_noise_reduction,
            ),
        ):
            if not enabled:
                self._commit_camera_writes({'line_noise_reduction': False})
                return
            raise _absent_mode_refusal(
                'line_noise_reduction',
                enabled,
                'line noise reduction',
                offered=(False,),
                consequence='Its readout stays unfiltered.',
            )
        self._camera_write(
            lambda: self._driver.set_line_noise_reduction(enabled=enabled),
            member='set_line_noise_reduction',
            refusal=lambda held: _mode_rejection(
                'line_noise_reduction', enabled, 'line noise reduction', held
            ),
            invalidates=(FrameValiditySource.LINE_NOISE_REDUCTION,),
            cache_update={'line_noise_reduction': bool(enabled)},
        )

    @api(reads=True, admitted_by=(Admission.LANE_OVERRIDE,))
    def read_black_level(self) -> float | None:
        """Read the camera's black level from the camera.

        Waits its turn behind queued camera work, then up to 170 s for its answer.

        The value is the camera's own black level parameter, in the camera's
        own units, as the vendors' EMVA 1288 sheets state it: on a Basler
        body one unit moves the gray value by a model-specific step (0.0625 DN
        at 12-bit depth on the daA3840), on an IDS body it is DN of the current
        pixel format, on the FX2 it is the sensor's Row Black Target. The
        offset it makes in DN is measured, not derived from it.

        Returns:
            float | None: The black level; None when the camera reports none.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected; ``'scope_disconnected'`` after
                the scope's shutdown.
            CameraReadFailedError: ``'camera_read_failed'``, the driver raised
                from the read or answered a value that is no black level; the
                value held is left as it was.
        """
        return self._read_on_lane(self._read_black_level_impl, 'read_black_level')

    def _read_black_level_impl(self) -> float | None:
        """``read_black_level``'s body, on the lane."""
        return self._read_fresh('black_level')

    @api(reads=True, admitted_by=(Admission.LANE_OVERRIDE,))
    def read_black_level_range(self) -> Limits | None:
        """Read the range ``set_black_level`` accepts, live, in the units of
        ``read_black_level``.

        Waits its turn behind queued camera work, then up to 170 s for its answer.

        The camera's own minimum and maximum for its current pixel format;
        the range changes with the format. ``set_black_level`` refuses a value
        outside it before anything reaches the camera.

        Read live, never held: the range follows the pixel format.

        Returns:
            The camera's lowest and highest black level; None when the
                camera has no black level setting. A camera holding its black
                level automatically still answers its range;
                ``set_black_level`` is then refused by the camera.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected; ``'scope_disconnected'`` after
                the scope's shutdown.
            CameraReadFailedError: ``'camera_read_failed'``, the camera has a
                black level setting and the read failed.
        """
        return self._read_on_lane(self._read_black_level_range_impl, 'read_black_level_range')

    def _read_black_level_range_impl(self) -> Limits | None:
        limits = self._read_unheld(
            'read_black_level_range',
            'black level range',
            lambda driver: driver.read_black_level_range(),
        )
        return None if limits is None else Limits(*limits)

    @api(reads=True, admitted_by=(Admission.LANE_OVERRIDE,))
    def read_frame_rate_fps(self) -> float | None:
        """Read from the camera the frame rate its current settings allow, in
        frames per second.

        Waits its turn behind queued camera work, then up to 170 s for its answer.

        The camera's own figure: Basler's resulting acquisition frame rate,
        the rate IDS's AcquisitionFrameRate holds, the simulator's pacing rate.
        The FX2 reports none. It is what the camera says it can do, not what
        reaches the host; what reaches the host is
        ``ImagingAPI.delivered_rate``.

        Returns:
            float | None: Frames per second; None when the camera reports
                none.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected; ``'scope_disconnected'`` after
                the scope's shutdown.
            CameraReadFailedError: ``'camera_read_failed'``, the driver raised
                from the read.
        """
        return self._read_on_lane(
            lambda: self._read_unheld(
                'read_frame_rate_fps',
                'frame rate',
                lambda driver: driver.get_resulting_frame_rate(),
            ),
            'read_frame_rate_fps',
        )

    @api(sets='black_level', admitted_by=(Admission.LANE_CALL,))
    def set_black_level(self, level: float) -> float | None:
        """Set the camera's black level, wait for it, and answer with the
        value in effect.

        See ``read_black_level`` for what the value means. The value holds
        until the next connect, when the camera reloads its default user set.

        A level past the range the camera reports for its current pixel
        format is set at the range's end and told, as ``set_gain_db``'s gain
        is.

        Args:
            level: The black level, in the camera's own units for its current pixel
                format, at least 0.

        Returns:
            float | None: The black level now in effect, which differs from
                the request when it was past the range or the camera snapped
                it. ``None`` when the camera took the write and its black
                level could not be read back, or when it reports none.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected or one removed during the write.
            CameraSettingUnsupportedError: ``'black_level_unsupported'``,
                this camera has no black level setting
                (``capabilities.camera_supports_black_level`` is False).
                Nothing reached the camera.
            ArgumentRefusedError: ``'not_a_number'``, ``level`` is not a
                finite number; ``'out_of_range'``, it is below 0. Nothing was
                sent to the camera.
            CameraSettingFailedError: ``'camera_rejected'``, the camera refused
                it, as a camera holding its black level automatically does, or
                its driver raised from the write (chained);
                ``'camera_no_answer'``, it answered neither of two tries, so
                whether it took the level is not known; ``'camera_read_failed'``,
                the camera did not answer whether it has a black level or its
                range, so nothing was sent.
        """
        return self._dispatch_camera(
            self._set_black_level_impl,
            'set_black_level',
            args=(level,),
            kwargs={'solicited': True},
            timeout_s=self._CAMERA_WRITE_TIMEOUT_S,
        )

    def _set_black_level_impl(self, value: float, *, solicited: bool) -> float | None:
        """Set the black level; the refusals of ``set_black_level`` are raised
        here, and a level past the range is held to it and told here, on the
        camera lane, because the range is a live camera read, as the support
        probe is when bring-up's failed. A write that did not apply raises
        ``CameraSettingFailedError`` (``_camera_write``); with no camera
        active, it is refused ``'not_connected'``. ``solicited`` is
        whether a person asked for it, as ``_tell_clamped`` says.
        """
        driver = self._driver
        if not self._scope.camera_connected:
            raise _camera_not_connected('set_black_level')
        if not _has_settable_feature(
            self._scope.capabilities.camera_supports_black_level,
            lambda: self._read_a_write_needs(
                'set_black_level', 'black_level', value, driver.supports_black_level
            ),
        ):
            raise _absent_mode_refusal(
                'black_level',
                value,
                'black level setting',
                offered=(),
                consequence='The black level stays as it is.',
            )
        low, high = self._read_a_write_needs(
            'set_black_level', 'black_level', value, driver.read_black_level_range
        )
        sent = _held_to_range('black_level', value, low, high)

        def _write_black_level():
            return self._driver.set_black_level(sent)

        result = self._camera_write(
            _write_black_level,
            member='set_black_level',
            refusal=lambda held: _value_rejection('black_level', sent, held),
            invalidates=(FrameValiditySource.BLACK_LEVEL,),
            holds=('black_level',),
        )
        held = self._landed_value(result, 'black_level')
        self._commit_camera_writes({'black_level': held})
        self._tell_clamped(('black_level', value, sent), solicited=solicited)
        return held

    def _read_fresh(self, key: str) -> object:
        """Read ``key`` from the camera now, and hold what it answered.

        The one fresh read of a held camera setting (``_LIVE_SETTING_READS``),
        held through ``_hold_read``, refused as ``read_<key>``.

        Returns:
            The coerced value.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected; ``'scope_disconnected'`` after
                the scope's shutdown.
            CameraReadFailedError: The driver raised a hardware fault, or
                answered a value out of the setting's range; the value held
                is left as it was.
        """
        self.refuse_camera_not_connected(f'read_{key}')
        driver = self._driver
        if key in ('auto_gain', 'auto_exposure') and not self._camera_has_auto_mode(key):
            # Such a camera runs no such loop, and its driver is never asked.
            return self._hold_read(key, lambda: CameraAutoMode.OFF)
        noun, reader, is_valid, coerce = _LIVE_SETTING_READS[key]

        def read():
            try:
                live = reader(driver)
            except HardwareError as ex:
                raise CameraReadFailedError(f"The camera's {noun} could not be read: {ex}") from ex
            if not is_valid(live):
                raise CameraReadFailedError(
                    f"The camera's {noun} could not be read: it answered {live!r}"
                )
            return coerce(live)

        return self._hold_read(key, read)

    def _hold_read(self, key: str, read: Callable[[], object]) -> object:
        """Run ``read`` and hold its answer as ``key``.

        Runs on the camera lane, as every camera write does, so no write
        lands while the read is in flight.

        Raises:
            CameraReadFailedError: As ``read`` raises it; nothing is held.
        """
        value = read()
        with self._camera_cache_lock:
            self._camera_cache[key] = value
        return value

    def _refresh_held(self, key: str) -> None:
        """Read ``key`` fresh into the value held; a read the camera did not answer is reported.

        For the API's own refreshes, which have no caller to raise to:
        bring-up's populate, and the frame a binning write leaves. A failed
        read leaves the value held as it was (``_report_unread``).
        """
        try:
            self._read_fresh(key)
        except CameraReadFailedError as failed:
            self._report_unread(failed)

    def _read_unheld(
        self, member: str, noun: str, reader: Callable[[Camera], object]
    ) -> object | None:
        """Read a setting the camera holds no copy of here, from the camera now.

        Returns:
            The driver's answer; None when the camera reports none.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected (``member`` refused);
                ``'scope_disconnected'`` after the scope's shutdown.
            CameraReadFailedError: The driver raised a hardware fault.
        """
        self.refuse_camera_not_connected(member)
        driver = self._driver
        try:
            return reader(driver)
        except HardwareError as ex:
            raise CameraReadFailedError(f"The camera's {noun} could not be read: {ex}") from ex

    def _grab_sizing_exposure_s(self) -> float:
        """The exposure in seconds, for sizing a grab's wait and a frame's cost.

        The longest exposure the camera may be using (``longest_exposure_ms``),
        with no read of the camera. 0 when even that is unknown (no exposure
        held and no maximum reported): every wait sized from it has a floor
        of its own, and with no exposure to scale it is the floor that sizes
        it.
        """
        exposure_ms = self.longest_exposure_ms
        return exposure_ms / 1000 if common_utils.is_valid_exposure_ms(exposure_ms) else 0.0

    def _grab_wait_s(self) -> float:
        """How long a grab waits for the camera's next frame: three exposures,
        and never less than ``_GRAB_WAIT_FLOOR_S``."""
        return max(self._grab_sizing_exposure_s() * 3, self._GRAB_WAIT_FLOOR_S)

    @api(reads=True, admitted_by=(Admission.LANE_OVERRIDE,))
    def read_gain_db(self) -> float:
        """Read the camera's gain from the camera, in dB.

        Waits its turn behind queued camera work, then up to 170 s for its answer.

        Returns:
            float: The gain.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected; ``'scope_disconnected'`` after
                the scope's shutdown.
            CameraReadFailedError: ``'camera_read_failed'``, the driver raised
                from the read or answered a value that is no gain; the
                value held is left as it was.
        """
        return self._read_on_lane(self._read_fresh, 'read_gain_db', args=('gain_db',))

    @api(reads=True, admitted_by=(Admission.LANE_OVERRIDE,))
    def read_exposure_ms(self) -> float:
        """Read the camera's exposure time from the camera, in milliseconds.

        Waits its turn behind queued camera work, then up to 170 s for its answer.

        Returns:
            float: The exposure.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected; ``'scope_disconnected'`` after
                the scope's shutdown.
            CameraReadFailedError: ``'camera_read_failed'``, the driver raised
                from the read or answered a value that is no exposure; the
                value held is left as it was.
        """
        return self._read_on_lane(self._read_fresh, 'read_exposure_ms', args=('exposure_ms',))

    def read_auto_gain(self) -> CameraAutoMode:
        """Read the camera's auto-gain mode from the camera.

        Waits its turn behind queued camera work, then up to 170 s for its answer.

        A camera without hardware auto-gain answers ``OFF`` unasked.

        Returns:
            CameraAutoMode: The mode.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected; ``'scope_disconnected'`` after
                the scope's shutdown.
            CameraReadFailedError: ``'camera_read_failed'``, the driver raised
                from the read or answered a value that is no auto-gain mode; the
                value held is left as it was.
        """
        return self._read_on_lane(self._read_fresh, 'read_auto_gain', args=('auto_gain',))

    def read_auto_exposure(self) -> CameraAutoMode:
        """Read the camera's auto-exposure mode from the camera.

        Waits its turn behind queued camera work, then up to 170 s for its answer.

        A camera without hardware auto-exposure answers ``OFF`` unasked.

        Returns:
            CameraAutoMode: The mode.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected; ``'scope_disconnected'`` after
                the scope's shutdown.
            CameraReadFailedError: ``'camera_read_failed'``, the driver raised
                from the read or answered a value that is no auto-exposure mode; the
                value held is left as it was.
        """
        return self._read_on_lane(self._read_fresh, 'read_auto_exposure', args=('auto_exposure',))

    @api(reads=True, admitted_by=(Admission.LANE_OVERRIDE,))
    def read_binning(self) -> int:
        """Read the camera's binning factor from the camera.

        Waits its turn behind queued camera work, then up to 170 s for its answer.

        Returns:
            int: The factor, 1 or more.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected; ``'scope_disconnected'`` after
                the scope's shutdown.
            CameraReadFailedError: ``'camera_read_failed'``, the driver raised
                from the read or answered a value that is no binning; the
                value held is left as it was.
        """
        return self._read_on_lane(self._read_fresh, 'read_binning', args=('binning',))

    @api(reads=True, admitted_by=(Admission.LANE_OVERRIDE,))
    def read_frame_size(self) -> FrameSize:
        """Read the size of the frames the camera delivers, from the camera.

        Waits its turn behind queued camera work, then up to 170 s for its answer.

        Returns:
            FrameSize: The delivered size, in pixels after binning.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected; ``'scope_disconnected'`` after
                the scope's shutdown.
            CameraReadFailedError: ``'camera_read_failed'``, the driver raised
                from the read or answered a value that is no frame size; the
                value held is left as it was.
        """
        size = self._read_on_lane(self._read_fresh, 'read_frame_size', args=('frame_size',))
        return FrameSize(size['width'], size['height'])

    @api(reads=True, admitted_by=(Admission.LANE_OVERRIDE,))
    def read_pixel_format(self) -> str:
        """Read the camera's pixel format from the camera (e.g. ``'Mono12'``).

        Waits its turn behind queued camera work, then up to 170 s for its answer.

        The format follows ``set_image_mode``, which chooses it.

        Returns:
            str: The format.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected; ``'scope_disconnected'`` after
                the scope's shutdown.
            CameraReadFailedError: ``'camera_read_failed'``, the driver raised
                from the read or answered a value that is no pixel format; the
                value held is left as it was.
        """
        return self._read_on_lane(self._read_fresh, 'read_pixel_format', args=('pixel_format',))

    @api
    @property
    def pixel_alignment(self) -> FrameSize:
        """Return the camera's deliverable frame-size granularity.

        Every camera delivers the size asked for exactly, by acquiring the next
        window up on its grid and cropping back, so the only constraint is even
        sides, which a recording's encoding needs: 2 by 2.

        Returns:
            FrameSize: The step each side of a delivered frame is a multiple
            of, in pixels.

        Raises:
            Nothing.
        """
        if not self._scope.camera_connected:
            return FrameSize(width=2, height=2)
        step = self._driver.profile.alignment
        return FrameSize(width=int(step['width']), height=int(step['height']))

    # --- Held reads ---
    # Each answers what the camera last reported (a fresh read, the populate
    # at connect) or took (a write it accepted), with no camera read, and
    # None whenever that is unknown: before the camera's first report, with
    # no camera connected, after an auto cycle whose read-back failed.

    def _held(self, key: str) -> Any:
        """The camera cache's value for ``key``; None while no camera is connected.

        Asks the camera's one presence record (``Lumascope.camera_connected``)
        when read, so a camera removed mid-session reads as gone from the
        moment its driver marks it, with nothing written into the cache.
        """
        if not self._scope.camera_connected:
            return None
        with self._camera_cache_lock:
            return self._camera_cache[key]

    def _read_setting_limits(self) -> None:
        """Read the camera's gain and exposure range into the store.

        On the camera lane, or in bring-up, after the connect and each
        readout write. A read that fails is held, not raised: the command
        that preceded it landed and returns as it did, and every reader of
        ``setting_limits`` raises the failure until a read succeeds.
        """
        held: CameraSettingLimits | HardwareError | None = None
        if self._scope.camera_connected:
            try:
                held = _setting_limits_of(self._driver, self._scope.capabilities)
            except HardwareError as failed:
                logger.warning(
                    f"[SCOPE API ] The camera's gain and exposure range read failed: {failed}"
                )
                held = failed
        with self._camera_cache_lock:
            self._setting_limits = held

    @api
    @property
    def setting_limits(self) -> CameraSettingLimits | None:
        """The gain and exposure the camera takes now; no camera read.

        Read from the camera at connect and after each change of its
        readout (pixel format, binning, frame size, conversion gain,
        line-noise reduction, and a restore of saved camera settings that
        writes them), so it is
        the range in force. Each setter clamps a value to it.

        Returns:
            CameraSettingLimits | None: The range; None with no camera.

        Raises:
            CameraReadFailedError: ``'camera_read_failed'``, the last read of
                the range failed; raised until a read succeeds.
        """
        if not self._scope.camera_connected:
            return None
        with self._camera_cache_lock:
            held = self._setting_limits
        if isinstance(held, HardwareError):
            raise CameraReadFailedError(_RANGE_UNREAD) from held
        return held

    @api
    @property
    def known_setting_limits(self) -> CameraSettingLimits | None:
        """The camera's gain and exposure range when it is known; no camera read.

        ``setting_limits`` for a display or a wait's bound: a slider's stop,
        whether a stored value is clamped, how long a frame may take. A range
        whose last read failed is not known, and this answers None for it
        where ``setting_limits`` raises. Never a write's bound: a write
        checked against the range reads ``setting_limits``, and is refused
        while the range is unread.

        Returns:
            CameraSettingLimits | None: The range; None with no camera, or
                while the last read of the range failed.

        Raises:
            Nothing.
        """
        if not self._scope.camera_connected:
            return None
        with self._camera_cache_lock:
            held = self._setting_limits
        return held if isinstance(held, CameraSettingLimits) else None

    @property
    def active(self) -> bool:
        """Whether the camera is connected and active; no camera read.

        ``Lumascope.camera_connected``, so a removed camera reads False at
        once, as one that never came up does.

        Raises:
            Nothing.
        """
        return self._scope.camera_connected

    @api
    @property
    def gain_db(self) -> float | None:
        """The gain in dB the camera last reported or took; None when unknown.

        Under a continuous auto-gain arm the camera chooses its own gain,
        and this is the one from before the arm until ``read_gain_db``
        reads the camera's.

        Raises:
            Nothing.
        """
        return self._held('gain_db')

    @api
    @property
    def exposure_ms(self) -> float | None:
        """The exposure in ms the camera last reported or took; None when unknown.

        Under a continuous auto-gain arm the camera chooses its own exposure,
        and this is the one from before the arm until ``read_exposure_ms``
        reads the camera's.

        Raises:
            Nothing.
        """
        return self._held('exposure_ms')

    @api
    @property
    def black_level(self) -> float | None:
        """The black level the camera last reported or took (see
        ``read_black_level``); None when unknown or the camera reports none.

        Raises:
            Nothing.
        """
        return self._held('black_level')

    @api
    @property
    def binning(self) -> int | None:
        """The binning factor the camera last reported or took; None when unknown.

        Raises:
            Nothing.
        """
        return self._held('binning')

    @api
    @property
    def frame_size(self) -> FrameSize | None:
        """The size of the frames the camera delivers, as it last reported or
        took it, in pixels after binning; None when unknown.

        Raises:
            Nothing.
        """
        size = self._held('frame_size')
        return FrameSize(size['width'], size['height']) if size is not None else None

    @api
    @property
    def pixel_format(self) -> str | None:
        """The pixel format the camera last reported or took (e.g. ``'Mono12'``),
        chosen by ``set_image_mode``; None when unknown.

        Raises:
            Nothing.
        """
        return self._held('pixel_format')

    @api
    @property
    def auto_gain(self) -> CameraAutoMode | None:
        """The camera's auto-gain mode, as the camera last reported or took it;
        None when unknown. It changes with ``set_auto_gain``,
        ``lock_auto_gain``, a channel's stored settings put on the camera
        and a fresh read of the camera, and reads ``ONCE`` while the one-shot
        auto-gain of a run's video step runs, until a read of the camera
        finds it ended.

        Raises:
            Nothing.
        """
        return self._held('auto_gain')

    @api
    @property
    def auto_exposure(self) -> CameraAutoMode | None:
        """The camera's auto-exposure mode, as the camera last reported or took
        it; None when unknown. It changes with ``set_auto_exposure``, and
        with auto-gain, which switches exposure with the gain
        (``set_auto_gain``, ``lock_auto_gain``, a channel's stored settings
        put on the camera and a one-shot).

        Raises:
            Nothing.
        """
        return self._held('auto_exposure')

    @api
    @property
    def high_conversion_gain(self) -> bool | None:
        """Whether the camera's high conversion gain is on, as the camera last
        took it; None when unknown, as after a value the camera refused. No
        driver reads it back. A camera without the mode is at its standard
        conversion gain: False.

        Raises:
            Nothing.
        """
        return self._held('high_conversion_gain')

    @api
    @property
    def line_noise_reduction(self) -> bool | None:
        """Whether the camera's line-noise filter is on, as the camera last took
        it; None when unknown. No driver reads it back. A camera without the
        filter reads unfiltered: False.

        Raises:
            Nothing.
        """
        return self._held('line_noise_reduction')

    @api
    @property
    def image_mode(self) -> ImageMode:
        """The image mode captures are taken in: the saved one, which
        ``set_image_mode`` writes. The camera holds no copy of a mode, only
        the pixel format the mode chose (``pixel_format``).

        Raises:
            ConfigurationDefectError: ``'scope_not_composed'``, no session bound this scope.
        """
        return ImageMode(self._scope.read_setting('image_mode'))

    @property
    def longest_exposure_ms(self) -> float | None:
        """The longest exposure the camera may be using now, in ms.

        While continuous auto-gain is armed the camera picks its own
        exposure up to the ceiling the arm was given (the sensor maximum
        when it was given none), and the held exposure is the value from
        before the arm; otherwise, and while a run of stills has the arm
        locked, the held exposure is the one in force.
        With the exposure unknown it is the sensor maximum, the longest a
        frame can take. Right after a write made the exposure shorter, a
        frame begun before the write is still exposing under the longer one
        until it ends, so that one answers until then. A consumer bounding
        how long a frame may take -- a feed-death watch, a grab's wait --
        needs this, not the held value.

        Returns:
            float | None: The bound in ms; None when it is unknown and no
                maximum is known: none reported, or the last read of the
                camera's range failed (``setting_limits`` raises it).

        Raises:
            Nothing.
        """
        with self._camera_cache_lock:
            outgoing = self._outgoing_exposure
        if outgoing is not None and time.monotonic() >= outgoing[1]:
            outgoing = None
        with self._state_lock:
            arm = self._auto_gain_arm
        if arm is None or arm.kept is not None:
            bound = self._or_the_sensor_maximum_ms(self.exposure_ms)
        else:
            bound = self._or_the_sensor_maximum_ms(arm.max_exposure_ms)
        if bound is not None and outgoing is not None:
            return max(bound, outgoing[0])
        return bound

    def _or_the_sensor_maximum_ms(self, exposure_ms: float | None) -> float | None:
        """``exposure_ms``, or the sensor's maximum where it is not known.

        A bound for a wait, which has a floor of its own: a range whose read
        failed is no maximum known, the failure raised by ``setting_limits``
        to every caller that checks a value against it.
        """
        if exposure_ms is not None:
            return exposure_ms
        limits = self.known_setting_limits
        return None if limits is None else limits.max_exposure_ms

    def _settle_ahead_exposure_s(self) -> float | None:
        """The longest exposure auto-gain may settle at before the next still, in seconds.

        None when no arm stands, so no still settles one. A settle a caller
        cannot see at its call may still be ahead: a kept lock that has gone
        stale, or a change that lands before the still's turn.
        """
        with self._state_lock:
            arm = self._auto_gain_arm
        if arm is None:
            return None
        return (self._or_the_sensor_maximum_ms(arm.max_exposure_ms) or 0.0) / 1000.0

    @api(reads=True)
    def applied_gain_db_for(self, stored_gain_db: float) -> AppliedGain:
        """What a stored gain becomes on the attached camera.

        The stored gain clamped to the attached camera's range, the gain a
        channel's settings put on it. The stored value is left as it is,
        so a camera with a wider range takes it again.

        Args:
            stored_gain_db: The gain a channel stores, in dB.

        Returns:
            An ``AppliedGain``: the stored gain, the gain the camera would
            run, and whether they differ. With no camera connected nothing
            is clamped.

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, the gain is not a
                finite number.
            CameraReadFailedError: ``'camera_read_failed'``, the camera's
                range could not be read after its last readout change
                (``setting_limits``).
        """
        refuse_unless_finite_number(stored_gain_db, 'stored_gain_db')
        return _applied_gain(stored_gain_db, self.setting_limits)

    @api(reads=True)
    def applied_exposure_ms_for(self, stored_exposure_ms: float) -> AppliedExposure:
        """What a stored exposure becomes on the attached camera.

        The stored exposure clamped to the attached camera's range, the
        exposure a channel's settings put on it, as ``applied_gain_db_for``
        is for the gain. The stored value is left as it is.

        Args:
            stored_exposure_ms: The exposure a channel stores, in milliseconds.

        Returns:
            An ``AppliedExposure``: the stored exposure, the exposure the
            camera would run, and whether they differ. With no camera
            connected nothing is clamped.

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, the exposure is not a
                finite number.
            CameraReadFailedError: ``'camera_read_failed'``, the camera's
                range could not be read after its last readout change
                (``setting_limits``).
        """
        refuse_unless_finite_number(stored_exposure_ms, 'stored_exposure_ms')
        return _applied_exposure(stored_exposure_ms, self.setting_limits)

    def applied_write_for(
        self, gain_db: float | None = None, exposure_ms: float | None = None
    ) -> AppliedWrite:
        """What a write of this gain and exposure becomes on the attached camera, asked as the write asks.

        ``applied_gain_db_for`` and ``applied_exposure_ms_for`` answer for a
        display; this answers for a write about to be sent, so a range whose
        last read failed refuses it as the camera's own writes are refused,
        naming each setting asked for, and nothing is sent. Changes nothing.

        Args:
            gain_db: The gain the write carries, in dB; None for none.
            exposure_ms: The exposure the write carries, in milliseconds;
                None for none.

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, a value given is not a
                finite number.
            CameraSettingFailedError: ``'camera_read_failed'``, the camera's
                range could not be read after its last readout change, naming
                every setting asked for.
            HardwareCommandRefusedError: ``'not_connected'``, the camera was
                declared removed by the time the range's read failed.
        """
        for value, argument in ((gain_db, 'gain_db'), (exposure_ms, 'exposure_ms')):
            if value is not None:
                refuse_unless_finite_number(value, argument)
        return self._applied_write('applied_write_for', gain_db, exposure_ms, None)

    def _applied_write(
        self,
        member: str,
        gain_db: float | None,
        exposure_ms: float | None,
        auto_gain: bool | None,
    ) -> AppliedWrite:
        """What a write of ``member`` sends for this gain and exposure, held to the range it asked.

        The range is asked once, as a write asks it (``_range_a_write_needs``),
        and both values are held to that answer, so a re-read failing between
        an ask and a second read cannot reach the caller as a bare read. A
        gain, an exposure and an arm's ceiling are each checked against the
        range; turning auto-gain off alone needs none.

        Raises:
            What ``_range_a_write_needs`` raises.
        """
        limits = None
        if gain_db is not None or exposure_ms is not None or auto_gain:
            limits = self._range_a_write_needs(
                member, _asked_of_apply(gain_db, exposure_ms, auto_gain)
            )
        return AppliedWrite(
            gain=None if gain_db is None else _applied_gain(gain_db, limits),
            exposure=None if exposure_ms is None else _applied_exposure(exposure_ms, limits),
        )

    def _applied_ae_bounds_ms(
        self, settings: AutoGainSettings, *, member: str, mode: CameraAutoMode
    ) -> tuple[float | None, float | None]:
        """The exposure bounds an auto loop runs between on the attached camera.

        The one resolution of the stored bounds for every reader: the arm's
        bound writes, the exposure brought inside them before the arm, the
        lock's AT_MAXIMUM test, the frame-time bound and the one-shot. The
        upper is ``max_exposure_ms``; the lower is ``min_exposure_ms`` under
        ``MINIMIZE_EXPOSURE``, whose loop would otherwise spend gain before
        exposure down to the camera's shortest, and None, the camera's
        shortest, under ``MINIMIZE_GAIN``. A bound outside the camera's range
        applies at the camera's limit and the stored one is kept, the rule a
        stored channel value follows (``applied_exposure_ms_for``), logged
        where it is resolved. None stays None. ``member`` and ``mode`` are
        the auto-gain write's, which a range whose last read failed refuses.

        Returns:
            (lower, upper), in ms.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, the camera was
                declared removed by the time the range's read failed.
            CameraSettingFailedError: ``'camera_read_failed'``, naming
                ``auto_gain``: the camera's range is unread, so the
                auto-gain write is not sent.
        """
        lower = (
            settings.min_exposure_ms
            if settings.profile == AutoGainProfile.MINIMIZE_EXPOSURE
            else None
        )
        bounds = []
        for name, stored_ms in (('floor', lower), ('ceiling', settings.max_exposure_ms)):
            if stored_ms is None:
                bounds.append(None)
                continue
            self._range_a_write_needs(member, {'auto_gain': mode})
            applied = self.applied_exposure_ms_for(stored_ms)
            if applied.clamped:
                logger.info(
                    f'[AG ARM] exposure {name} {applied.stored_ms:g} ms is outside the '
                    f"camera's range; the loop runs under {applied.applied_ms:g} ms"
                )
            bounds.append(applied.applied_ms)
        return bounds[0], bounds[1]

    @api(reads=True)
    def applied_auto_gain_for(self, stored_auto_gain: bool) -> AppliedAutoGain:
        """What a stored auto-gain preference becomes on the attached camera.

        A camera without hardware auto-gain runs manual whatever the channel
        stored, and the stored preference is left alone so a camera that has
        the mode takes it again.

        Args:
            stored_auto_gain: Whether a channel stores auto-gain on.

        Returns:
            An ``AppliedAutoGain``: the stored preference, whether the camera
            would run auto-gain, and whether they differ.

        Raises:
            Nothing.
        """
        stored = bool(stored_auto_gain)
        applied = stored and self._camera_has_auto_gain()
        return AppliedAutoGain(stored=stored, applied=applied, clamped=applied != stored)

    def _camera_has_auto_gain(self) -> bool:
        """Whether the attached camera has hardware auto-gain
        (``capabilities.camera_supports_auto_gain``). The IDS and FX2 drivers
        have no auto-gain to drive, so nothing may ask them to change it.
        """
        return self._scope.capabilities.camera_supports_auto_gain

    def _camera_has_auto_exposure(self) -> bool:
        """Whether the attached camera has hardware auto-exposure
        (``capabilities.camera_supports_auto_exposure``)."""
        return self._scope.capabilities.camera_supports_auto_exposure

    def _camera_has_auto_mode(self, key: str) -> bool:
        """Whether the attached camera has the loop ``key`` (``'auto_gain'``
        or ``'auto_exposure'``) names."""
        if key == 'auto_gain':
            return self._camera_has_auto_gain()
        return self._camera_has_auto_exposure()

    # --- Save / restore ---
    @api(in_process=True, engineering=True, admitted_by=(Admission.LANE_OVERRIDE,))
    def save_camera_state(self, tag: str) -> dict:
        """Snapshot the camera's settings, for restoration.

        The gain and exposure are the values held (the last the camera
        reported or took, with no read of the camera now), None for one that
        is unknown, which the restore leaves as it is. ``auto_gain_arm`` is always present: the standing
        continuous arm, or None when none stood -- a run that ends with
        its step-end disarm otherwise leaves the loop off while the channel
        toggle shows on, until a slider write happens to re-arm it.

        With a camera active the snapshot also holds its frame size and
        pixel format, its binning where it offers more than one size, and its
        black level where that can be set (``capabilities``). These are read
        live, and a failed read raises: the camera cannot report its own
        setting, and a restore that left it out would leave the scope changed
        without saying so. It holds the conversion-gain mode and line-noise
        reduction too, as held, since no driver reads them back; one unknown
        is recorded None, which the restore leaves as it is, as the gain.
        With them, ``stored`` holds the saved image mode, binning, frame,
        unbinned region, conversion-gain mode and line-noise reduction, which
        the restore saves back: three image modes share one format, so the
        mode cannot be read back from the camera, and a toggle the camera
        refused at bring-up stays saved while the camera holds another. A
        scope no session composed has no settings to read them from.

        Args:
            tag: Descriptive name for the snapshot (for logging).

        Returns:
            dict: Snapshot suitable for passing to ``restore_camera_state``.

        Raises:
            CameraReadFailedError: ``'camera_read_failed'``, a setting the
                camera offers could not be read.
            ConfigurationDefectError: ``'scope_not_composed'``, no session bound this
                scope; read only with a camera active.
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, which left while the snapshot waited on its lane or
                read it.
            LaneCallStillRunningError: ``'call_overran'``, the snapshot
                ran past the restore's bound, 170 s, or the camera work ahead
                of it is stuck; ``'lane_closed'``, the scope disconnected
                while it was read.
        """
        # One task on the camera lane, so no camera write lands between the
        # snapshot's reads. With no camera it reads nothing of one, and is
        # taken here: the lane after a disconnect would refuse it.
        if not self._scope.camera_connected:
            return self._save_camera_state_impl(tag)
        return self._read_on_lane(self._save_camera_state_impl, 'save_camera_state', args=(tag,))

    def _save_camera_state_impl(self, tag: str) -> dict:
        snapshot = {'tag': tag}
        snapshot.update(self._camera_geometry_now())
        snapshot['gain_db'] = gain_db = self.gain_db
        if gain_db is None:
            # The warning belongs HERE, not at restore: an absent field at
            # restore time can be a deliberate caller trim (autofocus keeps
            # the fields its run explicitly targeted), but at save time a
            # missing value has exactly one meaning -- the camera never
            # reported it -- and a later partial restore would otherwise be
            # untraceable.
            logger.warning(
                f'[SCOPE API ] save_camera_state tag={tag}: the gain is '
                f'unknown; the restore will leave gain unchanged'
            )
        snapshot['exposure_ms'] = exposure_ms = self.exposure_ms
        if exposure_ms is None:
            logger.warning(
                f'[SCOPE API ] save_camera_state tag={tag}: the exposure is '
                f'unknown; the restore will leave exposure unchanged'
            )
        for key in _HELD_TOGGLES:
            if key in snapshot and snapshot[key] is None:
                logger.warning(
                    f'[SCOPE API ] save_camera_state tag={tag}: the {key} is '
                    f'unknown; the restore will leave it unchanged'
                )
        if snapshot.keys() & set(_GEOMETRY_ORDER):
            # The saved settings the restore puts back beside the camera's:
            # three image modes share one format, so the mode cannot be read
            # back from the camera, and the region is the saved intent.
            snapshot['stored'] = {
                path: self._scope.read_setting(path)
                for path in ('image_mode', *_STORED_GEOMETRY, *_HELD_TOGGLES.values())
            }
        with self._state_lock:
            snapshot['auto_gain_arm'] = self._auto_gain_arm
            snapshot['held_layer'] = self._held_channel
        _api_log.log(
            VERBOSE,
            f'save_camera_state tag={tag}: '
            f'gain={gain_db if gain_db is not None else "unknown"} '
            f'exp={exposure_ms if exposure_ms is not None else "unknown"} '
            f'arm={snapshot["auto_gain_arm"] is not None} '
            f'{_describe_geometry(snapshot)}',
        )
        return snapshot

    def _camera_geometry_now(self) -> dict:
        """The camera's restorable settings beyond gain and exposure, read live.

        Empty when no camera is active. Binning appears only where the camera
        offers more than one size, the black level only where it can be set,
        or where the camera reports one when its probe failed at bring-up.
        The conversion-gain mode and line-noise reduction are the values held,
        None when unknown: no driver reads them back.

        Raises:
            CameraReadFailedError: ``'camera_read_failed'``, a setting the
                camera offers could not be read.
        """
        if not self._scope.camera_connected:
            return {}
        caps = self._scope.capabilities
        now = {key: self._read_fresh(key) for key in ('frame_size', 'pixel_format')}
        if len(caps.camera_binning_sizes) > 1:
            now['binning'] = self._read_fresh('binning')
        if caps.camera_supports_black_level:
            black_level = self._read_black_level_impl()
            if black_level is None:
                raise CameraReadFailedError("The camera's black level could not be read")
            now['black_level'] = black_level
        elif caps.camera_supports_black_level is None:
            # Its probe failed at bring-up: the camera's answer now decides.
            # One that reports none has none to restore; a restore meets the
            # setter's own live probe.
            black_level = self._read_black_level_impl()
            if black_level is not None:
                now['black_level'] = black_level
        for key in _HELD_TOGGLES:
            now[key] = self._held(key)
        return now

    @api(
        in_process=True,
        engineering=True,
        admitted_by=(Admission.LANE_CALL, Admission.GUARDED_WRITE),
    )
    @_guarded_write
    def restore_camera_state(self, snapshot: dict) -> None:
        """Restore every camera setting a saved state holds, and wait.

        The binning, frame size, pixel format, conversion-gain mode,
        line-noise reduction and black level go back first, each only where
        it differs from the camera's value now, since a write of an unchanged
        one restarts grabbing for nothing; then the
        gain, the exposure and the auto-gain arm. A setting absent from the
        snapshot, or recorded as None, is skipped and named in the log. A
        gain, exposure, black level or frame size the snapshot carries meets
        its setter's rule: one the setter refuses is refused before anything
        is written, and one past the camera's range is put back at the
        range's end and told (``'value_clamped'``, as unasked-for). The
        auto-gain loop goes back to the snapshot's state: re-armed when an
        arm was recorded, turned off first when none was and one stands now,
        untouched when the snapshot does not say. The restore is one command
        on the camera's lane, so its writes cannot interleave with another
        caller's. A camera already declared removed when the restore
        starts has nothing to put back: it returns with nothing written, its
        removal already told by whatever noticed it.

        Args:
            snapshot: Return value from ``save_camera_state``.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera: none is connected and the snapshot holds a setting
                to restore, or the restore found it removed.
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``, a
                gain, exposure, black level or frame side in the snapshot
                that its setter refuses, naming it (a frame side by its
                axis). Nothing was written.
            CameraSettingFailedError: the camera did not take the binning, the
                frame size or the format: ``'camera_rejected'``, it refused
                the write or its driver raised from it (chained);
                ``'camera_no_answer'``, it answered neither of two tries, so
                whether it took the write is not known;
                ``'camera_read_failed'``, the compare read or a read the
                write needs failed, so that write was not sent. The restore
                stops there, with what the camera holds saved.
        """
        return self._dispatch_camera(
            self._restore_camera_state_impl,
            'restore_camera_state',
            args=(snapshot,),
            timeout_s=self._CAMERA_RESTORE_TIMEOUT_S,
            satisfied_when_absent=_DECIDED_IN_BODY,
        )

    def _restore_camera_state_impl(self, snapshot: dict) -> None:
        """Restore every camera setting a saved state holds.

        The binning, frame size, pixel format, conversion-gain mode,
        line-noise reduction and black level go back first, in
        ``_GEOMETRY_ORDER``, each only where it differs from the camera's
        value now: an unchanged write of any but the black level would
        restart grabbing for nothing. Then gain, exposure and the arm.

        Fields absent from the snapshot, or recorded as None, are skipped
        and named in the log: either the caller deliberately trimmed them
        (autofocus keeps the values its run explicitly targeted) or they were
        unknown at save time -- save_camera_state already WARNed about the
        latter. A present one meets its setter's rule: refused before any
        write by its kind and sign (``_refuse_unless_restorable``), and held
        to the range at its write.
        The auto-gain loop goes back to the snapshot's state: re-armed after
        the setters when an arm was recorded; disarmed before them when none
        was and one stands now (a run aborted between a step's arm and its
        disarm), since a value written under the camera's loop is taken back
        by it; untouched when the field is absent. A re-arm clamps the
        exposure to the class ceiling like any arm.

        Args:
            snapshot: Return value from ``save_camera_state``.
        """
        if not snapshot:
            return
        tag = snapshot.get('tag', '?')
        # A removed camera has nothing to restore, and each setter would
        # report its absence again after the removal was already reported
        # by whatever noticed it -- a run's ending, the stall check.
        if self.camera_removed:
            _api_log.info(f'restore_camera_state tag={tag}: camera removed; nothing restored')
            return
        # Decided here rather than at the lane's door, because only the
        # snapshot says whether there is anything to restore: one taken with
        # no camera holds no setting and no arm, and restoring it is
        # satisfied with none connected.
        if not self._scope.camera_connected:
            if any(
                snapshot.get(key) is not None
                for key in ('gain_db', 'exposure_ms', *_GEOMETRY_ORDER)
            ) or (snapshot.get('auto_gain_arm') is not None):
                raise _camera_not_connected('restore_camera_state')
            return
        # An absent field is a legitimate trim, skipped; a present one its
        # setter would refuse is refused here, before anything is written.
        _refuse_unless_restorable(snapshot)
        gain_db = snapshot.get('gain_db')
        gain_known = gain_db is not None
        exposure_ms = snapshot.get('exposure_ms')
        exposure_known = exposure_ms is not None
        # The log of record goes BEFORE the hardware writes: a setter may
        # raise a typed exception mid-restore, and the post-mortem then
        # needs the line stating what this restore was about to do (a
        # partial restore with no record once misattributed wrong-
        # brightness images to protocol settings).
        arm_recorded = 'auto_gain_arm' in snapshot
        arm = snapshot.get('auto_gain_arm')
        with self._state_lock:
            standing = self._auto_gain_arm
        if arm_recorded and arm is not None:
            arm_action = 're-armed'
        elif arm_recorded and standing is not None:
            arm_action = 'disarmed'
        else:
            arm_action = 'unchanged'
        _api_log.log(
            VERBOSE,
            f'restore_camera_state tag={tag}: '
            f'gain={gain_db if gain_known else "skipped"} '
            f'exp={exposure_ms if exposure_known else "skipped"} '
            f'arm={arm_action} '
            f'{_describe_geometry(snapshot)}',
        )
        # The camera holds the snapshot's channel only once every one of its
        # settings is back; until then, and after a trimmed or refused restore,
        # it holds none.
        self._forget_held_channel()
        self._restore_camera_geometry_and_save(snapshot)

        def _within_range(setting: str, value: float) -> None:
            # Held by the rule a setter's value meets (_applied_write), the
            # range read now the geometry is back; a clamp is told once the
            # write has landed, as unasked-for.
            if setting == 'gain_db':
                sent = self._applied_write(
                    'restore_camera_state', value, None, None
                ).gain.applied_db
                self._set_gain_db_impl(sent)
            else:
                sent = self._applied_write(
                    'restore_camera_state', None, value, None
                ).exposure.applied_ms
                self._set_exposure_ms_impl(sent)
            self._tell_clamped((setting, value, sent), solicited=False)

        writes = []
        if arm_action == 'disarmed':
            writes.append(lambda: self._set_auto_gain_impl(None))
        if gain_known:
            writes.append(lambda: _within_range('gain_db', gain_db))
        if exposure_known:
            writes.append(lambda: _within_range('exposure_ms', exposure_ms))
        if arm_action == 're-armed':
            writes.append(
                lambda: self._set_auto_gain_impl(
                    arm.settings, resume_after_capture=arm.resume_after_capture
                )
            )
        # Each refusal is reported and the restore goes on to its next write,
        # so one setting the camera did not take leaves no other unrestored.
        refused = False
        for write in writes:
            try:
                write()
            except CameraSettingFailedError as rejected:
                refused = True
                self._report_refused_write(rejected)
        if gain_known and exposure_known and arm_recorded and not refused:
            with self._state_lock:
                self._held_channel = snapshot.get('held_layer')

    def _restore_camera_geometry_and_save(self, snapshot: dict) -> None:
        """Write back the snapshot's settings beyond gain and exposure, then save them.

        The camera is written through the private bodies and then saved as
        bring-up saves (``_delivered_geometry``): where the camera took the
        snapshot's binning and frame, the snapshot's saved keys go back
        exactly, its image mode, conversion-gain mode and line-noise
        reduction with them; where a write was refused part
        way, what the camera holds is saved, and the refusal is raised. Only
        a key whose value changes is written, so a run or an autofocus that
        changed nothing saves nothing.

        Raises:
            CameraSettingFailedError: The camera refused binning, frame size or
                format, or its compare read failed (``'camera_read_failed'``);
                the restore stops there, as a setter's raise does, with what
                the camera holds saved.
        """
        stored = snapshot.get('stored')
        try:
            with self._driver.one_grab_restart():
                self._restore_camera_geometry(snapshot)
        except Exception:
            # Whatever stopped it -- a refused write, a failed compare read
            # after an earlier write landed -- the camera may have changed,
            # so what it holds is saved; a camera that left holds nothing.
            if stored is not None and self._scope.camera_connected:
                self._store_changed(self._delivered_geometry(stored))
            raise
        if stored is not None and self._scope.camera_connected:
            self._store_changed(
                {
                    'image_mode': stored['image_mode'],
                    **{path: stored[path] for path in _HELD_TOGGLES.values()},
                    **self._delivered_geometry(stored),
                }
            )

    def _restore_camera_geometry(self, snapshot: dict) -> None:
        """Write back each of the snapshot's settings beyond gain and exposure
        that differs from the camera's value now, in ``_GEOMETRY_ORDER``.

        A compare read that fails sends nothing for its key, and is that
        key's refusal (``'camera_read_failed'``): binning, frame size and
        format stop the restore as their refused write would; the black
        level is reported and the rest go on, as its refused write is.

        Raises:
            CameraSettingFailedError: The camera refused binning, frame size or
                format, or its compare read failed (``'camera_read_failed'``);
                the restore stops there, as a setter's raise does.
        """
        for key in _GEOMETRY_ORDER:
            wanted = snapshot.get(key)
            if wanted is None:
                continue
            if key in ('binning', 'frame_size', 'pixel_format'):
                if key == 'frame_size':
                    # Held at the binning just restored, as set_frame_size holds it.
                    asked = wanted
                    _, held = self._frame_held_to_limits(
                        'restore_camera_state', asked['width'], asked['height']
                    )
                    wanted = {axis: int(side) for axis, side in held.items()}
                now = self._read_a_write_needs(
                    'restore_camera_state', key, wanted, lambda key=key: self._read_fresh(key)
                )
                if now == wanted:
                    continue
                if key == 'binning':
                    self._set_binning_impl(wanted)
                elif key == 'frame_size':
                    self._set_frame_size_impl(wanted['width'], wanted['height'])
                    self._tell_clamped(
                        ('frame_width', asked['width'], wanted['width']),
                        ('frame_height', asked['height'], wanted['height']),
                        solicited=False,
                    )
                else:
                    self._set_pixel_format_impl(wanted)
                continue
            # A value the camera refuses, or one it cannot be read to compare,
            # is reported and the rest go on, as one setting's refusal leaves
            # no other unrestored.
            try:
                if key == 'black_level':
                    now = self._read_a_write_needs(
                        'restore_camera_state', key, wanted, self._read_black_level_impl
                    )
                else:
                    now = self._held(key)
                if now == wanted:
                    continue
                if key == 'high_conversion_gain':
                    self._set_high_conversion_gain_impl(wanted)
                elif key == 'line_noise_reduction':
                    self._set_line_noise_reduction_impl(wanted)
                else:
                    self._set_black_level_impl(wanted, solicited=False)
            except CameraSettingFailedError as rejected:
                self._report_refused_write(rejected)

    # --- Camera config orchestration ---
    def hold_channel(self, channel: str) -> CameraSettingsInEffect:
        """Put ``channel``'s stored settings on the camera unless it holds them, and wait.

        See ``_hold_channel_impl``; this adds the dispatch described on
        ``_dispatch_camera``. The settings are the channel's stored ones,
        read here (``_channel_request``), never a caller's.

        Raises:
            As ``_channel_request`` says, before anything is written; then
            as ``_hold_channel_impl`` says.
        """
        request = self._channel_request(channel, 'hold_channel')
        return self._dispatch_camera(
            self._hold_channel_impl,
            'hold_channel',
            args=(channel, request),
            timeout_s=self._CAMERA_WRITE_TIMEOUT_S,
        )

    def hold_channel_writing(
        self, channel: str, writing: Mapping[str, object]
    ) -> CameraSettingsInEffect:
        """Put ``channel``'s settings on the camera as a write is about to store them, and wait.

        ``hold_channel`` for the settings a channel write is about to store:
        ``writing`` maps dotted settings paths (``'BF.gain_db'``,
        ``'auto_gain.min_gain_db'``) to the values the write stores,
        read over the store (``_channel_request``). The camera is asked
        before the store, so a value it refuses is never stored. The caller
        stores ``writing`` itself once this returns, so the camera holds
        ``channel`` at what the store then holds.

        Not API: only the Session's channel writes call it
        (``tests/guards/test_only_a_channel_write_asks_ahead_of_its_store.py``).

        Raises:
            As ``hold_channel`` says.
        """
        request = self._channel_request(channel, 'hold_channel_writing', writing)
        return self._dispatch_camera(
            self._hold_channel_impl,
            'hold_channel_writing',
            args=(channel, request),
            timeout_s=self._CAMERA_WRITE_TIMEOUT_S,
        )

    def _channel_request(
        self, channel: str, member: str, writing: Mapping[str, object] = _NOTHING_WRITTEN
    ) -> ChannelCameraRequest:
        """``channel``'s stored gain, exposure and auto-gain, with the auto-gain
        bounds its channel class and the installation's override give it.

        The one builder of a hold's request, on the calling thread. The
        channel's block is read in one call, so its gain, exposure and
        auto-gain come from one moment; the bounds are judged only for a
        channel that arms auto-gain, as ``apply`` judges them: a channel with
        auto-gain off never hands the camera these settings. Each setting is
        read as ``writing`` leaves it (``_read_as_written``), so a value
        derived from a written one, the class's exposure ceiling among them,
        derives from what is about to be stored.

        Raises:
            ArgumentRefusedError: ``'channel_unknown'``, ``channel`` is no
                channel; or the stored bounds, read under
                ``auto_gain``, are ones the arm cannot read
                (``_refuse_unless_auto_gain_settings``).
            HardwareCommandRefusedError: ``'not_on_this_scope'``, this scope
                has no ``channel``, naming ``member``.
            ConfigurationDefectError: ``'channels_unresolved'``, this scope's
                channels could not be resolved.
        """
        scope = self._scope
        scope.channel_identity.refuse_unless_on_scope(channel, member, then='be held')
        stored = _read_as_written(scope, channel, writing)
        # A channel whose block carries no auto-gain does not offer it: it
        # never arms, so it has no arm to compose.
        offers_auto_gain = 'auto_gain' in stored
        request = ChannelCameraRequest(
            gain_db=stored['gain_db'],
            exposure_ms=stored['exposure_ms'],
            auto_gain=offers_auto_gain and stored['auto_gain'],
            auto_gain_settings=(
                AutoGainSettings.for_channel(channel, _read_as_written(scope, 'auto_gain', writing))
                if offers_auto_gain
                else None
            ),
        )
        if request.auto_gain:
            _refuse_unless_auto_gain_settings(request.auto_gain_settings, 'auto_gain')
        return request

    def get_held_channel(self) -> str | None:
        """The channel whose stored settings the camera holds, read from the record.

        Returns:
            str | None: The channel the Session last put on the camera whole;
                None when the camera holds no channel's settings: a raw camera
                write came after it (``set_gain_db``, ``set_exposure_ms``,
                ``apply`` and the other raw doors), a restore was trimmed
                or refused, the camera refused part of the
                channel, or no camera is connected.
        """
        with self._state_lock:
            held = self._held_channel
        if held is None or held.request is None:
            return None
        return held.channel

    def _holding(self, channel: str, request: ChannelCameraRequest) -> _HeldChannel | None:
        """The record, when the camera holds ``channel`` at ``request``; else None."""
        with self._state_lock:
            held = self._held_channel
        if held is not None and held.channel == channel and held.request == request:
            return held
        return None

    def _hold_channel_for_capture(
        self, channel: str, request: ChannelCameraRequest, member: str
    ) -> None:
        """``_hold_channel_impl`` from inside a capture's own camera-lane task.

        The capture is already the task its taking admitted, so this is not
        admitted again against whatever holds the scope now: a run that took
        the scope after the capture was put on the lane would otherwise
        refuse the capture it waits for. A write falsifies a recording, so
        one needed while a recording runs is refused; a channel the camera
        already holds needs none and is never refused. With the camera
        holding no channel's settings (a raw camera write came last) nothing
        is written: the raw values stand, and the frame's record says so.

        Raises:
            HardwareCommandRefusedError: ``'scope_held'``,
                naming the recording, when a write is needed while one runs;
                nothing was written.
            CameraSettingFailedError: as ``_hold_channel_impl`` says.
        """
        with self._state_lock:
            held = self._held_channel
        if held is None or self._holding(channel, request) is not None:
            return
        claim = self._scope._activity_claim
        refusing = claim.enter_falsifying_change(current_taking()) if claim is not None else None
        if isinstance(refusing, ActivityHolder) and refusing.kind == WorkKind.RECORDING:
            raise HardwareCommandRefusedError('scope_held', member, refusing.kind)
        # Any other holder took the scope after this capture was admitted.
        # An activity holding it lets no recording start, so the write is not
        # counted; a control session taken since lets its holder start one,
        # and that recording is not refused for this write -- the capture's
        # one write, already under way when the session was taken.
        try:
            self._hold_channel_impl(channel, request)
        finally:
            if claim is not None and refusing is None:
                claim.leave_falsifying_change()

    def _hold_channel_impl(
        self, channel: str, request: ChannelCameraRequest
    ) -> CameraSettingsInEffect:
        """Put ``channel``'s stored settings on the camera unless it holds them.

        The one writer of the camera's held channel. Nothing is written when
        the camera already holds ``channel`` at this request: every camera
        write invalidates the frames, so a needless one costs the next
        capture a drain. For the same reason, when it holds ``channel`` with
        auto-gain off and the request keeps it off, only a gain or an
        exposure the request changes is written; any other change puts the
        whole channel on the camera.

        Returns:
            The gain and exposure in effect, as
            ``_apply_settings_impl`` returns them.

        Raises:
            CameraSettingFailedError: as ``_apply_settings_impl``
                says. The camera is recorded as holding ``channel`` at what it
                took, with no request, so the next ask writes again.
        """
        held = self._holding(channel, request)
        if held is not None:
            return held.taken
        with self._state_lock:
            standing = self._held_channel
        self._forget_held_channel()
        # Held manual and asked manual, the camera's loop is off and each
        # setting the request leaves as it was is on the camera. An auto-gain
        # loop on either side owns the gain and the exposure, and turning it
        # off or on is the whole apply's.
        manual = (
            standing is not None
            and standing.channel == channel
            and standing.request is not None
            and not standing.request.auto_gain
            and not request.auto_gain
        )
        try:
            if manual:
                taken = self._apply_settings_impl(
                    None if request.gain_db == standing.request.gain_db else request.gain_db,
                    None
                    if request.exposure_ms == standing.request.exposure_ms
                    else request.exposure_ms,
                    channel=channel,
                )
                taken = CameraSettingsInEffect(
                    gain_db=standing.taken.gain_db if taken.gain_db is None else taken.gain_db,
                    exposure_ms=(
                        standing.taken.exposure_ms
                        if taken.exposure_ms is None
                        else taken.exposure_ms
                    ),
                )
            else:
                taken = self._apply_settings_impl(
                    request.gain_db,
                    request.exposure_ms,
                    channel=channel,
                    auto_gain=request.auto_gain,
                    auto_gain_settings=request.auto_gain_settings,
                )
        except CameraSettingFailedError:
            now = CameraSettingsInEffect(gain_db=self.gain_db, exposure_ms=self.exposure_ms)
            with self._state_lock:
                self._held_channel = _HeldChannel(channel, None, now)
            raise
        with self._state_lock:
            self._held_channel = _HeldChannel(channel, request, taken)
        return taken

    def apply(
        self,
        gain_db: float,
        exposure_ms: float,
        auto_gain: SettableAutoMode | None = None,
        auto_gain_settings: AutoGainSettings | None = None,
        resume_after_capture: bool = True,
        channel: str | None = None,
    ) -> CameraSettingsInEffect:
        """Apply a gain, an exposure and an auto-gain mode in one batched call, and wait.

        The batch is one command on the camera's lane, so no other camera
        command lands between its writes. Turning auto-gain off goes first
        and arming it last, so the gain and the exposure are written with
        the camera's loop off; an arm may lower the exposure to its own
        ceiling, ``auto_gain_settings``' ``max_exposure_ms``. Every write is
        attempted even when an earlier one is refused, so one refused setting
        does not leave the others at a previous channel's values; the refusal
        is raised once all have run. A gain or an exposure past the camera's
        range is set at its end and told, in one notice for both, as
        ``set_gain_db`` and ``set_exposure_ms`` tell theirs.

        Args:
            gain_db: The gain in dB, at least 0.
            exposure_ms: The exposure time in milliseconds, above 0.
            auto_gain: The auto-gain mode the camera is left in:
                ``CameraAutoMode.CONTINUOUS`` arms it from
                ``auto_gain_settings``; ``OFF`` turns it off; None, the
                default, leaves the mode as it is and writes none.
            auto_gain_settings: The arm's settings; given with
                ``CONTINUOUS``, and only with it.
            resume_after_capture: With ``auto_gain`` ``CONTINUOUS``, whether a
                capture that locks the arm re-arms it afterwards (live view)
                or leaves the camera at the locked values (a protocol step).
            channel: The channel these settings belong to, named in the log
                line; None, the default, names none.

        Returns:
            CameraSettingsInEffect: The gain and the exposure now in effect.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, an ``auto_gain`` other
                than ``CONTINUOUS`` or ``OFF``; ``'missing_key'``,
                ``CONTINUOUS`` without ``auto_gain_settings``; ``'not_read'``,
                ``auto_gain_settings`` with any other ``auto_gain``;
                ``'not_a_number'``, one of the settings, the gain or the
                exposure is not a finite number; ``'out_of_range'``, the gain
                is below 0, the exposure 0 or below, or one of the settings
                outside its range; ``'gain_range_inverted'``, the settings'
                minimum gain is above their maximum; ``'not_offered'``, the
                settings' ``profile`` is not an ``AutoGainProfile``. Nothing
                was written.
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected; nothing was written.
            CameraSettingFailedError: The camera did not take the gain, the
                exposure or the auto-gain change. When more than one,
                ``setting`` names each, comma-separated, ``requested`` holds
                their values in that order, the message carries each
                sentence, and the reason is the first any of them carries of
                ``'camera_no_answer'``, ``'camera_read_failed'`` and
                ``'camera_rejected'``. With the camera's range unread
                (``setting_limits``), ``'camera_read_failed'`` naming the
                gain, the exposure and the auto-gain mode asked for, none
                of which was written.
        """
        arm = None
        if auto_gain is not None:
            # No door judges this member's arguments, so it judges its own.
            refuse_unless_offered(
                CameraAutoMode,
                auto_gain,
                'auto_gain',
                within=typing.get_args(SettableAutoMode.__value__),
            )
            arm = _arm_of(auto_gain, auto_gain_settings, 'auto_gain_settings')
        elif auto_gain_settings is not None:
            raise ArgumentRefusedError(
                'not_read',
                argument='auto_gain_settings',
                value=auto_gain_settings,
                takes=f'with auto_gain {CameraAutoMode.CONTINUOUS.value!r}',
            )
        armed = None if auto_gain is None else arm is not None
        # The range is the connected camera's, as for the single setters.
        self.refuse_camera_not_connected('apply')
        limits = self._range_a_write_needs('apply', _asked_of_apply(gain_db, exposure_ms, armed))
        gain_sent = _held_to_range(
            'gain_db',
            gain_db,
            limits.min_gain_db if limits else None,
            limits.max_gain_db if limits else None,
        )
        exposure_sent = _held_to_range(
            'exposure_ms',
            exposure_ms,
            limits.min_exposure_ms if limits else None,
            limits.max_exposure_ms if limits else None,
        )
        in_effect = self._dispatch_camera(
            self._no_channels_write(self._apply_settings_impl),
            'apply',
            args=(gain_sent, exposure_sent),
            kwargs={
                'channel': channel,
                'auto_gain': armed,
                'auto_gain_settings': arm,
                'resume_after_capture': resume_after_capture,
            },
            timeout_s=self._CAMERA_WRITE_TIMEOUT_S,
        )
        self._tell_clamped(
            ('gain_db', gain_db, gain_sent),
            ('exposure_ms', exposure_ms, exposure_sent),
            solicited=True,
        )
        return in_effect

    def _apply_settings_impl(
        self,
        gain_db: float | None,
        exposure_ms: float | None,
        *,
        channel: str | None,
        auto_gain: bool | None = None,
        auto_gain_settings: AutoGainSettings | None = None,
        resume_after_capture: bool = True,
    ) -> CameraSettingsInEffect:
        """Apply per-channel camera settings in a single batched call.

        Sets gain, exposure, and auto-gain state. Replaces 3 separate
        IOTask queues with a single call for atomicity. Turning auto-gain
        off goes first and arming it goes last, so gain and exposure are
        written with the camera's loop off. Arming may clamp
        the exposure just handed in down to the channel class's auto-exposure
        ceiling (the loop cannot bring an exposure above its bound back
        inside it); the log line below reports the request, the arm's own
        line records the clamp.

        Every write is attempted even when an earlier one is refused, so one
        refused setting does not leave the others at a previous channel's
        values; the refusal is raised once all of them have run.

        Args:
            gain_db: Camera gain in dB; None leaves the gain as it is and
                writes none.
            exposure_ms: Exposure time in milliseconds; None leaves the
                exposure as it is and writes none.
            channel: The channel these settings belong to. Required, and
                keyword-only: two channels sharing a gain and an exposure
                otherwise write identical log lines, and one apply becomes
                indistinguishable from two. None when the caller names none
                (``apply`` given no channel).
            auto_gain: The auto-gain mode to leave the camera in: True arms
                it, False turns it off, None leaves the mode as it is and
                writes none. A camera without hardware auto-gain applies
                True as manual (``applied_auto_gain_for``); the store keeps it.
            auto_gain_settings: The arm's settings; read only when
                ``auto_gain`` is True, which needs them.

        Returns:
            CameraSettingsInEffect: Each value now in effect (see
                ``_set_gain_db_impl``), or None for one not written.

        Raises:
            CameraSettingFailedError: The camera did not take the gain, the
                exposure or the auto-gain change. When more than one, ``setting``
                names each, comma-separated, ``requested`` and ``in_effect``
                hold their values in that order, the message carries each
                sentence, and the reason is
                the first any of them carries of ``'camera_no_answer'``,
                ``'camera_read_failed'`` and ``'camera_rejected'``. With
                the camera's range unread (``setting_limits``),
                ``'camera_read_failed'`` naming every part asked for, none
                of which was written.
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none active, or one declared removed by the time
                the range's read failed.
        """
        if not self._scope.camera_connected:
            raise _camera_not_connected('apply')
        # These arrive as the channel's STORED values, which a smaller camera
        # need not be able to reach. Capping here is what lets the store keep
        # the user's intent: the write below carries a value this body takes,
        # so the chunk target and the cache record what the sensor is actually
        # at, and no driver is asked for a value it would refuse (pylon, IDS)
        # or silently self-clamp while reporting success (FX2) -- that
        # divergence is why the cap cannot be left to the driver.
        if gain_db is not None:
            refuse_unless_finite_number(gain_db, 'stored_gain_db')
        if exposure_ms is not None:
            refuse_unless_finite_number(exposure_ms, 'stored_exposure_ms')
        applied = self._applied_write('apply', gain_db, exposure_ms, auto_gain)
        gain, exposure = applied.gain, applied.exposure
        auto = None if auto_gain is None else self.applied_auto_gain_for(auto_gain)

        def _write_mode():
            return self._set_auto_gain_impl(
                auto_gain_settings if auto.applied else None,
                resume_after_capture=resume_after_capture,
            )

        # The camera's loop owns gain and exposure while it runs: a value
        # written under it is answered as applied and then taken back by the
        # loop's next update, and turning the loop off afterwards freezes the
        # loop's value. So a manual channel's values are written once the loop
        # is off, and an auto channel's seed values before it is armed (the
        # arm's ceiling clamp reads the exposure just written).
        refused: list[CameraSettingFailedError] = []

        def _attempt(write):
            try:
                return write()
            except CameraSettingFailedError as rejected:
                refused.append(rejected)
                return None

        if auto is not None and not auto.applied:
            _attempt(_write_mode)
        gain_result = (
            None if gain is None else _attempt(lambda: self._set_gain_db_impl(gain.applied_db))
        )
        exposure_result = (
            None
            if exposure is None
            else _attempt(lambda: self._set_exposure_ms_impl(exposure.applied_ms))
        )
        if auto is not None and auto.applied:
            _attempt(_write_mode)
        # Every number written when the camera held one down, so a bundle
        # shows the intent that was stored next to the value the sensor took;
        # the clamped one alone would read as the user having chosen it.
        stored = []
        if (gain is not None and gain.clamped) or (exposure is not None and exposure.clamped):
            if gain is not None:
                stored.append(f'gain={gain.stored_db}dB')
            if exposure is not None:
                stored.append(f'exp={exposure.stored_ms}ms')
        clamped_note = f' clamped(stored {" ".join(stored)})' if stored else ''
        if auto is not None and auto.clamped:
            clamped_note += ' clamped(stored auto_gain=True: no hardware auto-gain)'
        mode = 'unchanged' if auto is None else auto.applied
        gain_said = 'unchanged' if gain is None else f'{gain.applied_db}dB'
        exposure_said = 'unchanged' if exposure is None else f'{exposure.applied_ms}ms'
        _api_log.log(
            VERBOSE,
            f'camera.apply channel={channel} gain={gain_said} '
            f'exp={exposure_said} auto_gain={mode}{clamped_note}',
        )
        if len(refused) == 1:
            raise refused[0]
        if refused:
            # The first reason any part carries, in _COMBINED_REASONS' order:
            # a value now not known outranks a write not sent, which outranks
            # a write the camera refused.
            reasons = {r.reason for r in refused}
            raise CameraSettingFailedError(
                ','.join(r.setting for r in refused),
                tuple(r.requested for r in refused),
                message=' '.join(str(r) for r in refused),
                reason=next(reason for reason in _COMBINED_REASONS if reason in reasons),
                in_effect=tuple(r.in_effect for r in refused),
            ) from refused[0]
        return CameraSettingsInEffect(gain_db=gain_result, exposure_ms=exposure_result)

    def auto_gain_once(self, settings: AutoGainSettings) -> None:
        """Run one-shot auto-gain, and wait for it.

        See ``_auto_gain_once_impl`` for the settle contract; this adds
        the dispatch described on ``_dispatch_camera`` and the raise below.
        The one-shot aims for ``settings``' target within its gain bounds and
        exposure bounds, under its profile; it records no arm.

        Raises:
            CameraSettingFailedError: The camera refused the one-shot; its
                ``reason`` says how. The raise is this refusal's report;
                turning auto-gain off after it, refused too, is reported on
                its own.
            CameraSettingUnsupportedError: The camera has no hardware
                auto-gain.
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected or one removed during the write.
            ArgumentRefusedError: as ``set_auto_gain`` refuses its
                ``settings``; nothing is sent.
        """
        _refuse_unless_auto_gain_settings(settings, 'settings')
        self._dispatch_camera(
            self._no_channels_write(self._auto_gain_once_impl),
            'auto_gain_once',
            args=(settings,),
            timeout_s=self._CAMERA_WRITE_TIMEOUT_S,
        )

    def _auto_gain_once_impl(self, settings: AutoGainSettings) -> None:
        """Run auto-gain for a single frame on the camera.

        Args:
            settings: The target, the gain bounds and the exposure ceiling
                (``max_exposure_ms``) the one-shot settles within.

        Raises:
            CameraSettingFailedError: The write did not apply
                (``_camera_write``). A one-shot the camera refused also turns
                both auto modes Off and clears any arm standing
                (``_auto_off_after_refused_arm``).
                Its ``reason`` says how.
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none active.
        """
        if not self._scope.camera_connected:
            raise _camera_not_connected('auto_gain_once')
        if not self._camera_has_auto_gain():
            raise _absent_mode_refusal(
                'auto_gain',
                CameraAutoMode.ONCE,
                'automatic gain',
                offered=(CameraAutoMode.OFF,),
                consequence=_AUTO_MODE_STAYS,
            )
        # One-shot AG changes both gain and exposure on the camera from a single
        # driver call; the pipeline still needs frames to flush the converged
        # values, so both validity markers must go RED until they settle. The
        # converged values are chosen by the SDK, so clear any manual chunk-match
        # target and fall back to skip-frames settling. Both invalidations and
        # target-clears are forced -- one call, two sources, no value write the
        # authority could observe.
        floor_ms, ceiling_ms = self._applied_ae_bounds_ms(
            settings, member='auto_gain_once', mode=CameraAutoMode.ONCE
        )

        def refused(held: Mapping[str, object]) -> CameraSettingFailedError:
            return _mode_rejection('auto_gain', CameraAutoMode.ONCE, 'one-shot auto-gain', held)

        try:
            self._camera_write(
                lambda: self._driver.auto_gain_once(
                    state=True,
                    target_brightness=settings.target_brightness,
                    min_gain_db=settings.min_gain_db,
                    max_gain_db=settings.max_gain_db,
                    ae_max_exposure_ms=ceiling_ms,
                    ae_min_exposure_ms=floor_ms,
                    profile=AutoGainProfile(settings.profile),
                ),
                member='auto_gain_once',
                refusal=refused,
                force_invalidate=(FrameValiditySource.GAIN, FrameValiditySource.EXPOSURE),
                force_clear=(FrameValiditySource.GAIN, FrameValiditySource.EXPOSURE),
                # It replaces a standing arm's loop, whose settle ends with it.
                ends=(FrameValiditySource.AUTO_GAIN,),
                # The one-shot runs both loops once, and the camera turns them
                # off when it is done: until a read finds Off, it is still
                # running.
                cache_update={
                    'auto_gain': CameraAutoMode.ONCE,
                    'auto_exposure': CameraAutoMode.ONCE,
                },
            )
        except CameraSettingFailedError as rejected:
            if rejected.reason == 'camera_rejected':
                raise self._auto_off_after_refused_arm('auto_gain_once', refused) from (
                    rejected.__cause__
                )
            raise
        with self._state_lock:
            self._auto_gain_arm = None
        # One-shot AG always ends with the auto cycle complete and the
        # SDK toggled back to Off internally; hardware holds the
        # converged value while LVP's cache is still pre-auto.
        self._refresh_cache_from_hardware_after_auto()

    # --- Frame-flow listeners ---
    def add_gain_listener(self, listener: Callable[[float], None]) -> None:
        """Register a callback for each change of the camera's gain.

        The listener is called with the gain now in effect, in dB, whenever
        a write changes it, whoever made the write: ``set_gain_db``,
        ``apply``, a channel's settings put on for a capture, an auto-gain
        lock, a restore. It never fires per frame. It is called from the
        thread that made the change, so a GUI listener schedules its drawing
        on its UI thread.

        Args:
            listener: ``callable(gain_db: float)``

        Raises:
            Nothing.
        """
        with self._camera_listeners_lock:
            self._gain_listeners.append(listener)

    def remove_gain_listener(self, listener: Callable[[float], None]) -> None:
        """Unregister a gain listener.

        Args:
            listener: A callable previously passed to
                ``add_gain_listener``. Silently ignores listeners that
                are not currently registered.

        Raises:
            Nothing.
        """
        with self._camera_listeners_lock:
            try:
                self._gain_listeners.remove(listener)
            except ValueError:
                pass

    def add_exposure_listener(self, listener: Callable[[float], None]) -> None:
        """Register a callback for each change of the camera's exposure.

        The listener is called with the exposure now in effect, in ms,
        whenever a write changes it, whoever made the write:
        ``set_exposure_ms``, ``apply``, a channel's settings put on for a
        capture, an auto-gain lock, a restore. It never fires per frame. It
        is called from the thread that made the change, so a GUI listener
        schedules its drawing on its UI thread.

        Args:
            listener: ``callable(exposure_ms: float)``

        Raises:
            Nothing.
        """
        with self._camera_listeners_lock:
            self._exposure_listeners.append(listener)

    def remove_exposure_listener(self, listener: Callable[[float], None]) -> None:
        """Unregister an exposure listener.

        Args:
            listener: A callable previously passed to
                ``add_exposure_listener``. Silently ignores listeners that
                are not currently registered.

        Raises:
            Nothing.
        """
        with self._camera_listeners_lock:
            try:
                self._exposure_listeners.remove(listener)
            except ValueError:
                pass
