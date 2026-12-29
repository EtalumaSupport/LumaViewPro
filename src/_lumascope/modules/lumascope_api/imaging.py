# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""ImagingAPI -- sub-API for camera capture / image acquisition.

ImagingAPI owns the capture: _last_capture_info, _focusing_event, the frame
listeners, the stream check and _camera_temp_event. The camera's settings and state are CameraAPI's
(``src/_lumascope/modules/lumascope_api/camera.py``), which it holds and calls.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging as _logging
import math
import textwrap
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING

import numpy as np

from _lumascope.modules.finite_number import (
    SUM_COUNT_RANGE,
    cap_stored_value,
    refuse_outside,
    refuse_unless_count,
    refuse_unless_wait_s,
)
import _lumascope.modules.autofocus_functions as autofocus_functions
import _lumascope.modules.image_utils as image_utils
from _lumascope.drivers import host_clock
from _lumascope.drivers.camera import Frame
from _lumascope.drivers.exceptions import (
    CameraReadFailedError,
    CameraWriteFailedError,
    HardwareError,
)
from _lumascope.lib import profile_trace
from _lumascope.lvp_logger import logger
from _lumascope.lib.log_helpers import FRAME_FAULT_QUIET_S, VERBOSE, FaultBurst
from _lumascope.modules.activity_claim import a_guarded_write
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    CameraStopStalledNotice,
    CameraStreamStalledError,
    CaptureFailedError,
    FrameHandlerRemovedNotice,
    HardwareCommandRefusedError,
    ValueClampedNotice,
)
from _lumascope.modules.frame_validity import (
    Change,
    Counter,
    FrameValidity,
    FrameValiditySource,
    Judgment,
    MetBy,
)
from _lumascope.modules.image_utils import ImageStatistics
from _lumascope.modules.lumascope_api.camera import (
    AutoGainConvergence,
    AutoGainLock,
    ChannelCameraRequest,
    KeptLock,
    _camera_not_connected,
)
from _lumascope.modules.lumascope_api.frame_record import (
    CapturedStill,
    ClockMapping,
    FrameRecord,
    FrameTime,
    SumProgress,
    arrival_time,
    camera_frame_time,
    grab_record,
)
from _lumascope.modules.lumascope_api.illumination import lit_other_than, live_lit_pairs
from _lumascope.modules.notification_center import notifications
from _lumascope.modules.video_cadence import StallWatch, prologue_stall_threshold_s
from _lumascope.modules.api_surface import Admission, api, api_fields


@dataclasses.dataclass(frozen=True)
class _NoFrame:
    """A grab that ended without a frame, handed back for its caller to raise.

    The grab raises nothing itself: ``_capture_still_impl`` first asks whether
    its window was dirtied (a re-grab, not a failure) and runs its own
    cleanup, then raises. ``reason`` is a ``CaptureFailedError`` reason, or
    ``'removed'`` for a camera found gone, which is refused as every camera
    command is, naming the caller's member. ``leg`` is where the grab
    stopped -- ``'entry'``, ``'grab'`` or ``'sum'`` -- for the log.
    """

    reason: str
    leg: str
    source: FrameValiditySource | None = None

    @property
    def removed(self) -> bool:
        return self.reason == 'removed'

    def error(self, member: str) -> CaptureFailedError | HardwareCommandRefusedError:
        if self.removed:
            return _camera_not_connected(member)
        return CaptureFailedError(self.reason, source=self.source)


@dataclasses.dataclass(frozen=True)
class _Grabbed:
    """A grab that got its frame: the image it returns, and the frame it came from.

    ``image`` is what the caller is handed -- the frame's own pixels, a sum,
    an 8-bit rendering or a scale-bar copy -- read-only in every case.
    ``frame`` is the last frame the image was made from and ``earliest`` the
    first (the same frame, but for a sum). ``earliest`` is the one a change
    could have reached last, so the one the capture is judged by, and the
    one its record and its log describe: the image's instant is its first
    frame's start.
    ``saturated_fraction`` and ``dark`` are what the grab found of the frames
    it kept, for the capture's record (``FrameRecord``): None when it was not
    asked to look.
    """

    image: np.ndarray
    frame: Frame
    earliest: Frame
    saturated_fraction: float | None
    dark: bool | None


@dataclasses.dataclass(frozen=True)
class _Judged:
    """What a capture's grab judges each frame by: a frame is kept only when
    every change it does not exclude counts it (``FrameValidity.judge``).
    """

    exclude_sources: tuple[FrameValiditySource, ...]

    def unmet(self, frame_validity: FrameValidity, frame: Frame) -> Judgment | None:
        """The first change ``frame`` does not count for, by source; None when it counts for all."""
        for judgment in frame_validity.judgments(frame):
            if judgment.change.source not in self.exclude_sources and not judgment.counts:
                return judgment
        return None


@dataclasses.dataclass(frozen=True)
class _FeedMark:
    """The camera's feed at one instant on the scope's steady clock: where a wait starts.

    A wait that gives up states against its mark how long it waited and what
    the feed did meanwhile (``account``). Both counts are read because they
    stop apart: frames handed over stop when the feed stops, frames stored
    stop when the store stage wedges while the feed runs, and both rising
    with no frame taken is a wait that missed frames the store had. The last
    stored frame is read at the give-up; a fresh-frame wait leaves the store
    as it was, so it is the last frame that arrived.
    """

    at_ns: int
    handed_over: int
    stored: int

    @classmethod
    def read(cls, driver: Camera) -> _FeedMark:
        return cls(host_clock.steady_ns(), driver.frames_delivered, driver.delivered_counts[0])

    def account(self, driver: Camera) -> str:
        """The wait from this mark to now and what the feed did in it, for a give-up line."""
        now = _FeedMark.read(driver)
        last = driver.grab()
        last_stored = (
            f'last stored seq={last.seq}, {(now.at_ns - last.arrived_ns) / 1e9:.3f}s before'
            if last is not None
            else 'no frame in the store'
        )
        return (
            f'waited {(now.at_ns - self.at_ns) / 1e9:.3f}s from steady {self.at_ns / 1e9:.3f}s; '
            f'handed over {self.handed_over}->{now.handed_over}, '
            f'stored {self.stored}->{now.stored}; {last_stored}'
        )


def _not_settled(lock: AutoGainLock) -> AutoGainLock:
    """``lock`` as a capture states it when its loop had not settled on the scene pictured.

    It stands in place of a limit state, which claims a loop that arrived; a
    lock with no usable values stays ``FAILED``.
    """
    if lock.state == AutoGainConvergence.FAILED:
        return lock
    return dataclasses.replace(lock, state=AutoGainConvergence.NOT_SETTLED)


# What an auto-gain lock itself writes; every other source is the scene.
_THE_LOOPS_OWN = (
    FrameValiditySource.AUTO_GAIN,
    FrameValiditySource.GAIN,
    FrameValiditySource.EXPOSURE,
)


def _counted_by(change: Change) -> str:
    """Who counted the change's frames, as runs of one counter in the order
    counted: ``drain x3``, or ``delivery x1,drain x2``."""
    runs: list[list] = []
    for credit in change.credits:
        if runs and runs[-1][0] is credit.by:
            runs[-1][1] += 1
        else:
            runs.append([credit.by, 1])
    return ','.join(f'{by.value} x{count}' for by, count in runs) or 'none'


def _capture_line(grabbed: _Grabbed, record: FrameRecord, previous_seq: int | None) -> str:
    """The one line a successful capture leaves: the frame it returned, how
    well the camera's clock was mapped beside it, and how long after each
    change it came, so a support bundle shows whether the rule held.

    A change is stated on the first capture line after it, not on every
    line after: a judgment that counts is stated only for a change recorded
    at or after ``previous_seq``, the last frame of the previous successful
    capture (None before the first); a judgment that does not count is
    always stated. A change recorded after that capture returned has an
    ``at_seq`` at or past its last frame, since frames handed over only go
    up; one recorded while that frame was still the newest is stated on
    both lines. The saved file keeps every judgment whole
    (``Judgment.fields``)."""
    frame = grabbed.earliest
    frame_id = (frame.chunks or {}).get('FrameID')
    parts = [
        f'capture_still: frame seq={frame.seq} id={frame_id if frame_id is not None else "na"}'
    ]
    if grabbed.frame is not frame:
        parts[0] += f' (sum to seq={grabbed.frame.seq})'
    mapping = record.clock_mapping
    parts[0] += (
        ' clock=none' if mapping is None else f' clock=+-{mapping.uncertainty_ns / 1000:.0f}us'
    )
    for judgment in record.judgments:
        if judgment.counts and previous_seq is not None and judgment.change.at_seq < previous_seq:
            continue
        f = judgment.fields()
        in_force = f' in_force+{f["after_in_force_ms"]}ms' if 'after_in_force_ms' in f else ''
        met = (
            f' ended+{f["ended_after"]}fr'
            if 'ended_after' in f
            else f' steady+{f["steady_after"]}fr'
            if 'steady_after' in f
            else ''
        )
        parts.append(
            f'{f["source"]} {"counts" if f["counts"] else "DOES NOT COUNT"} '
            f'+{f["frames_after"]}fr +{f["after_write_ms"]}ms{in_force} '
            f'skip={f["skip"]}{met} by={_counted_by(judgment.change)}'
        )
    return ' | '.join(parts)


@api_fields('stop_s', 'resets_at_connect')
@dataclasses.dataclass(frozen=True)
class SlowCameraStop:
    """The camera's slowest stop this session, told because it outlasted every exposure the camera takes.

    The stream check tells it once a session as ``'camera_stop_stalled'``,
    the first time the driver's longest stop outlasts the camera's maximum
    exposure by 5 s.

    Attributes:
        stop_s: How long the stop took, in seconds.
        resets_at_connect: Whether LumaViewPro resets the camera when it
            connects to it, so a restart clears what a stall left.
    """

    stop_s: float
    resets_at_connect: bool


@api_fields('bytes_per_s', 'frame_rate_fps')
@dataclasses.dataclass(frozen=True)
class DeliveredRate:
    """What the camera delivered to the host over the last second.

    ``bytes_per_s / frame_rate_fps`` is the bytes one frame takes on the link.
    Both are 0 when nothing was delivered in the last window: no camera, a
    camera not streaming, or no recent window measured.

    Attributes:
        frame_rate_fps: The frames stored per second, whatever any display
            does with them.
        bytes_per_s: The bytes per second ``frame_rate_fps``' frames took on the
            link: the payload the camera sent, not the transport's protocol
            overhead.
    """

    frame_rate_fps: float
    bytes_per_s: float

    @property
    def megabytes_per_s(self) -> float:
        """``bytes_per_s`` in decimal megabytes, the unit links are rated in."""
        return self.bytes_per_s / 1_000_000


NOT_DELIVERING = DeliveredRate(frame_rate_fps=0.0, bytes_per_s=0.0)

# A frame's histogram: equal bins over the 8-bit range, of every fourth pixel
# of every fourth row, about 16 times fewer pixels to convert and count.
HISTOGRAM_BINS = 128
HISTOGRAM_STRIDE = 4


@api_fields('counts', 'frame_seq')
@dataclasses.dataclass(frozen=True)
class FrameHistogram:
    """A frame's 8-bit values, counted in 128 equal bins over 0-255.

    Attributes:
        counts: The sampled pixels in each bin, the darkest bin first.
        frame_seq: The ``seq`` of the frame binned.
    """

    counts: tuple[int, ...]
    frame_seq: int


@api_fields('statistics', 'focus_score', 'frame_seq')
@dataclasses.dataclass(frozen=True)
class FrameMeasures:
    """What a live frame measures, for a window to show beside its histogram.

    Attributes:
        statistics: The statistics of the frame's 8-bit values, over the
            pixels its histogram counts.
        focus_score: The score autofocus would give the frame, its center
            quarter's; None when it was not asked for, and when the center
            shows nothing to focus on (every pixel black or blown).
        frame_seq: The ``seq`` of the frame measured.
    """

    statistics: ImageStatistics
    focus_score: float | None
    frame_seq: int


if TYPE_CHECKING:
    import concurrent.futures

    from _lumascope.drivers.camera import Camera
    from _lumascope.modules.lumascope_api._lumascope import Lumascope
    from _lumascope.modules.lumascope_api.camera import CameraAPI
    from _lumascope.modules.scheduler import Scheduler

_api_log = _logging.getLogger('LVP.api')


# Per Firmware/docs/PERFORMANCE_BUDGETS.md plugin_live_processing_handler_ms
# row. Budget anchors to the 30 fps realistic-cap target (measured on the
# rigs: daA3840 max sustained median 17.6 fps; a2A3536 49.9 fps).
# Plugin gets ~70% of the inter-frame window; driver keeps ~10 ms headroom.
HANDLER_BUDGET_MS = 24

# K consecutive over-budget invocations before auto-removal. ~1 second at
# 30 fps. Forgiving enough to absorb a single bursty frame; strict enough
# to protect the imaging pipeline from a hung plugin.
HANDLER_DROP_K = 30


class _BudgetedHandler:
    """Wraps a user-supplied frame listener with budget + drop-policy
    enforcement. Created by ImagingAPI.add_frame_listener; transparent
    to plugin authors -- the wrapper itself is what gets registered with
    the driver, not the user's handler.

    Re-entrancy: not a concern. Each driver's fire-site is single-
    threaded (Pylon SDK contract / IDS grab loop / sim acquisition thread). Auto-
    removal calls ImagingAPI._remove_wrapper which takes the driver
    lock, but the driver's _store_frame snapshots callbacks under
    lock and invokes outside -- no deadlock risk on the same-thread
    auto-remove path.
    """

    __slots__ = (
        '_budget_trace',
        '_consecutive_over',
        '_consecutive_raised',
        '_first_error',
        '_handler',
        '_imaging',
        '_name',
        '_over_budget',
        '_removed',
    )

    def __init__(self, imaging: ImagingAPI, handler, name: str) -> None:
        self._imaging = imaging
        self._handler = handler
        self._name = name
        self._consecutive_over = 0
        self._consecutive_raised = 0
        # The first error of the current run of failures, for the removal's words.
        self._first_error: str | None = None
        self._removed = False
        # Counted, since a handler slow every other frame is never removed.
        self._over_budget = FaultBurst(
            f"live_processing handler '{name}' over budget",
            lambda line: logger.warning(f'[SCOPE API ] {line}'),
            quiet_s=FRAME_FAULT_QUIET_S,
        )
        # Budget-consumption census. The over-budget branch below already
        # logs, but only once it is ALREADY over -- so a handler sitting just
        # under the cap is indistinguishable from one costing nothing, right
        # up until a faster frame rate pushes it over and the listener is
        # auto-removed mid-recording. One writer per handler, and a handler
        # outlives the recordings it serves, so the row's identity is the
        # handler rather than a recording; correlate by timestamp against a
        # recording-scoped trace.
        self._budget_trace = profile_trace.BatchTrace(
            'handler_budget_trace.csv',
            'ts_ms,handler,elapsed_ms,budget_ms,consecutive_over,drop_k',
            profile_trace.NO_RECORDING,
        )

    def __call__(self, frame: Frame) -> None:
        if self._removed:
            return
        t0 = time.perf_counter()
        try:
            self._handler(frame)
        except Exception as e:
            # A handler that raises on every frame would otherwise log a
            # traceback per frame for as long as the camera streams. The
            # first of a run of failures is logged with its traceback; the
            # rest are counted, and a handler still failing after the same
            # number of frames that drops a slow one is dropped the same way.
            # Not counted toward the time budget: failing and being slow are
            # different faults, told apart in the removal's words.
            self._consecutive_raised += 1
            if self._consecutive_raised == 1:
                logger.exception(f"[SCOPE API ] live_processing handler '{self._name}' raised: {e}")
                self._first_error = textwrap.shorten(
                    f'{type(e).__name__}: {e}', width=200, placeholder=' ...'
                )
            if self._consecutive_raised >= HANDLER_DROP_K:
                self._auto_remove('handler_raised')
            return
        self._consecutive_raised = 0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if profile_trace.ENABLE_PROFILE_TRACE:
            self._budget_trace.add(
                [
                    f'{time.time() * 1000.0:.3f}',
                    self._name,
                    f'{elapsed_ms:.3f}',
                    HANDLER_BUDGET_MS,
                    self._consecutive_over,
                    HANDLER_DROP_K,
                ]
            )
        if elapsed_ms > HANDLER_BUDGET_MS:
            self._consecutive_over += 1
            self._over_budget.happened(
                'over budget',
                f"live_processing handler '{self._name}' over budget: {elapsed_ms:.1f}ms "
                f'(budget {HANDLER_BUDGET_MS}ms); {HANDLER_DROP_K} in a row remove it',
            )
            if self._consecutive_over >= HANDLER_DROP_K:
                self._auto_remove('handler_over_budget', elapsed_ms)
        else:
            self._consecutive_over = 0
            self._over_budget.good()

    def retire(self) -> None:
        """No call reaches the handler from here on, whatever the driver goes on calling."""
        self._removed = True
        self._over_budget.end()

    def _auto_remove(self, reason: str, last_elapsed_ms: float = 0.0) -> None:
        """Drop trigger: K consecutive over-budget or raising calls.

        Removes self from ImagingAPI's listener registry and reports the
        removal once. The frame thread has no caller to raise to, so the
        outcome is built and handed to the reporter; the author of the
        handler learns it from the warning.
        """
        self.retire()
        self._imaging._remove_wrapper(self)
        notifications.report_outcome(
            FrameHandlerRemovedNotice(
                self._name,
                reason,
                budget_ms=HANDLER_BUDGET_MS,
                drop_k=HANDLER_DROP_K,
                last_ms=last_elapsed_ms,
                first_error=self._first_error if reason == 'handler_raised' else None,
            ),
            solicited=False,
            category='Live Processing',
        )


class ImagingAPI:
    """Live frames: frame listeners, streaming on and off, the delivered
    rate, and whether a frame counts after a change. A still is
    ``ScopeSession.capture_still``; the camera's settings are ``CameraAPI``'s.

    A change is a write that alters the next frames (an LED, a gain, an
    exposure, a move, ...), recorded under its source
    (``FrameValiditySource``). A frame counts for a change once the frames
    its source's rule asks for (``capabilities.frame_rules``) have arrived
    after it, and for a move once its axis has settled: judged in frames,
    never by time.
    """

    def __init__(self, scope: Lumascope, camera: CameraAPI, frame_validity: FrameValidity) -> None:
        self._scope = scope
        # The camera this captures with: its lock serializes the grab against
        # its writes, its dispatch puts a capture on the camera lane, and its
        # hold and auto-gain lock run inside a capture's own lane task.
        self._camera = camera

        # _state_lock guards _last_capture_info, _last_frame_summing and
        # _last_line_seq.
        self._state_lock = threading.Lock()

        # Once-per-episode latch for the enabled-but-no-objective scale-bar
        # skip log; the gates run per displayed frame, so an unlatched
        # warning would flood the log at display rate.
        self._scale_bar_objective_skip_logged = False

        # Per-frame listener registry. Each user handler is wrapped in
        # a _BudgetedHandler; the wrapper is what's registered with the
        # driver's _frame_callbacks list. The dict keys are the user
        # handlers so remove_frame_listener(handler) can look up the
        # wrapper. Lock protects register + remove + auto-remove
        # mutations -- the read path (driver fan-out) doesn't touch
        # this dict.
        self._frame_listener_lock = threading.Lock()
        self._frame_listener_wrappers: dict = {}

        # Boolean operation flags -- threading.Event for wait/signal.
        self._focusing_event = threading.Event()  # set => autofocus in progress

        # Capture / autofocus return slots. Reads/writes under
        # self._state_lock. Per the Sentinel-return contract: None
        # means "no result yet."

        # Evidence about the most recent capture past its call (hold
        # duration, drained frame count, rechecks, deadline): what a capture
        # leaves frame or not. A frame's own facts are its record's, handed
        # back with it. Read via last_capture_info.
        self._last_capture_info = None
        # The last frame of the last successful capture, written by that
        # capture alone and read only by the next one's log line, which
        # states only the changes recorded since; None before the first.
        # Not in _last_capture_info: that slot is how a capture waited,
        # nothing of its frame, and a failed capture replaces it.
        self._last_line_seq: int | None = None
        # (frames summed, each frame's delivered depth) of the frame the last
        # capture produced, set by the reducer that summed it, or None before
        # the first. The one account of a capture's sum, read only by the
        # record the capture builds, so no caller restates the count.
        self._last_frame_summing: tuple[int, int, int] | None = None

        # Frame validity -- ground-truth for "is this frame ready to score /
        # save?" The scope builds the one instance and hands it to the camera,
        # which invalidates it on every write, and to the capture, which
        # drains it.
        self._frame_validity = frame_validity
        # The stream check's state (start_stream_check). The watch and its
        # bound are written only on the scheduler's thread, by _check_stream.
        self._stream_check_scheduler: Scheduler | None = None
        self._stream_check_handle: object | None = None
        self._stream_watch: StallWatch | None = None
        self._stream_watch_bound_s: float | None = None
        self._stream_stall_reported = False
        # The failed restart last told, so each is told once whatever the
        # stall flag held when it came.
        self._failed_restart_told: Exception | None = None
        # The camera's slow stop, told once a session by _judge_stop on the
        # scheduler's thread and never cleared (see slow_camera_stop).
        self._slow_camera_stop: SlowCameraStop | None = None
        # The delivered rate (_sample_delivery), written only on the
        # scheduler's thread: the last (frames, wire bytes, time) reading, and
        # the published (rate, time) pair, replaced whole so a reader on any
        # thread sees one window's rate.
        self._delivery_reading: tuple[int, int, float] | None = None
        self._delivered_rate: tuple[DeliveredRate, float] | None = None
        # Notified each time a rate is published, for wait_for_delivered_rate.
        self._delivered_rate_published = threading.Condition()

        # Camera temp logging scheduler handle.
        self._camera_temp_event = None
        self._camera_temp_unschedule_fn = None

    @property
    def _driver(self) -> Camera | None:
        """Resolve the camera driver via the composition root each access.

        Lumascope's `_camera_driver` slot is reassigned on disconnect /
        reconnect and during tests that hot-swap drivers. Re-resolving
        here keeps ImagingAPI in sync without rebinding.
        """
        return self._scope._camera_driver

    def _chunk_target_mismatch(self, chunks: Mapping[str, int | float] | None) -> str | None:
        """Name the first chunk-validatable source whose value in ``chunks``
        does not match its recorded target, or None if all match.

        ``chunks`` are the frame's own, the frame being judged. None also
        covers every can't-verify case (no chunk support, chunk key absent,
        no target recorded) -- absence of evidence is not a mismatch, and
        cameras without chunks rely on skip-count settling.
        """
        if not chunks:
            return None
        fv = self._frame_validity
        for source in fv.CHUNK_VALIDATABLE_SOURCES:
            key = fv.CHUNK_KEY_FOR_SOURCE.get(source)
            value = chunks.get(key) if key else None
            if value is None:
                continue
            if fv.target(source) is None:
                continue
            if not fv.chunk_match(source, value):
                return source
        return None

    # The capture bound is wider, and it is a BASE: a dispatched capture
    # legitimately spends time draining stale frames before it returns, and
    # the dispatcher adds the caller's declared work on top -- the grab's
    # timeout window and the summed-frame time -- so a healthy
    # long capture is never timed out by its own liveness bound.
    _CAPTURE_WAIT_TIMEOUT_S = 30.0

    # Budget for the capture drain-and-recheck deadline. The deadline bounds
    # how long a capture keeps draining and re-grabbing while invalidations
    # arrive; it is frozen at capture entry so a sustained invalidation
    # stream extends the WORK but never the BUDGET -- recomputing it from
    # the live validity counter is exactly the unbounded-drain failure the
    # deadline exists to end. The floor absorbs one full grab timeout
    # (>= 1.0 s) plus one re-check cycle at the deepest camera-source skip
    # count (3 frames); the frame-period floor is conservative against the
    # slowest observed sim frame period (~0.126 s) -- overestimating only
    # widens the budget, never re-admits a live-lock, because the frame
    # count is frozen; the margin covers frame-period jitter on top of that
    # conservative floor.
    _CAPTURE_DEADLINE_FLOOR_S = 3.0
    _CAPTURE_DEADLINE_MIN_FRAME_PERIOD_S = 0.15
    _CAPTURE_DEADLINE_MARGIN = 1.5

    # --- SDK-perf knobs (write-only by design) ---
    #
    # Considered get_X companions for the cluster below
    # (set_bandwidth_reserve_mode, set_device_link_throughput_limit,
    #  set_gev_packet_size, set_gev_inter_packet_delay).
    # Rejected because: these are Pylon / GEV / USB SDK perf knobs
    # the customer typically configures once at startup; the SDK
    # exposes them as nodemap writes and readback either returns a
    # stale value or raises depending on the camera firmware. The
    # write-only shape matches the Pylon Configuration class pattern.
    # Revisit if a future caller has a concrete need to read the
    # current setting (e.g. a self-tuning bandwidth limiter); the
    # capability tokens for "supports readback" would belong on
    # scope.capabilities.

    def _write_bench_knob(self, knob: str, **kwargs) -> None:
        """Call the driver's bench knob ``knob`` with ``kwargs``.

        A knob is offered by some drivers, bodies and transports and not
        others, and the bench sweep calls every one on every camera: a
        driver without it raises its refusal, as a camera without the node
        does, and the sweep logs it and goes on. No camera ends the sweep:
        the later cells would measure nothing.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                knob: no camera is active.
            CameraWriteFailedError: The driver does not offer the knob.
            HardwareError: What the driver's write raises.
        """
        if not self._scope.camera_connected:
            raise _camera_not_connected(knob)
        write = getattr(self._driver, knob, None)
        if write is None:
            raise CameraWriteFailedError(
                f'{knob} was not written: {type(self._driver).__name__} does not offer it'
            )
        write(**kwargs)

    def _set_bandwidth_reserve_mode(self, mode: str) -> None:
        """Set BandwidthReserveMode (GigE-only Pylon node).

        ``'Default'`` reserves a portion of GigE bandwidth for
        retransmits; ``'Performance'`` dedicates all bandwidth to
        image transmit. Per dmA3536-9gm spec, ``'Performance'``
        unlocks 9.5 fps vs the default 9.3 fps. USB3 cameras do not
        offer the node.

        Args:
            mode: ``'Default'`` or ``'Performance'``.

        Raises:
            HardwareError: As ``_write_bench_knob``.
        """
        self._write_bench_knob('set_bandwidth_reserve_mode', mode=mode)

    def _set_device_link_throughput_limit(
        self,
        mode: str,
        value_bps: int | None = None,
    ) -> None:
        """Set the camera's DeviceLinkThroughputLimit mode and value.

        Both nodes are live-writable per the SDK lock-state table -- no
        StopGrabbing/StartGrabbing wrap. Per-camera defaults bench-
        witnessed (USB3): ace 2 a2A3536-31umBAS at 360 MB/s -> 28.8 fps;
        dart daA3840-45um at 160 MB/s -> 18.7 fps. Setting ``mode='Off'``
        lets the camera run at sensor-readout maximum (~31.2 fps ace 2;
        ~44.9 fps dart on USB3).

        Used by the diagnostic-probe sweep in ``tools/`` to characterize
        failure rate vs throughput across camera + firmware + host
        cells. Per Basler docs: "Corrupt or dropped frames may occur if
        the DeviceLinkThroughputLimit parameter is too high" -- bench-
        test failure rate alongside fps before settling on a per-camera
        production default.

        **Transport caveat (GigE):** on GigE cameras (e.g. dmA3536-9gm)
        DLTL is bounded above by the GigE wire limit (~110 MB/s usable
        on 1 Gbps Ethernet). Setting above wire limit is a no-op; below
        caps fps proportionally. For GigE bandwidth control use
        ``set_gev_inter_packet_delay`` / ``set_bandwidth_reserve_mode``
        instead -- those are the GigE-side tools.

        Args:
            mode: ``'On'`` or ``'Off'`` (case-sensitive; matches Pylon
                enum entry symbolic names).
            value_bps: Throughput cap in bytes per second when
                ``mode='On'``. Ignored when ``mode='Off'``. If None
                while ``mode='On'``, only the mode is changed and the
                existing limit value is preserved.

        Raises:
            HardwareError: As ``_write_bench_knob``.
        """
        self._write_bench_knob('set_device_link_throughput_limit', mode=mode, value_bps=value_bps)

    def _set_gev_packet_size(self, size_bytes: int) -> None:
        """Set GevSCPSPacketSize (GigE-only Pylon node).

        Packet size in bytes. 1500 = standard Ethernet MTU; 9000 =
        typical jumbo-frame size. Larger packets reduce per-camera
        CPU + packet rate but require OS-level jumbo-frame config.
        USB3 cameras do not offer the node.

        Args:
            size_bytes: Packet size in bytes (positive int).

        Raises:
            HardwareError: As ``_write_bench_knob``.
        """
        self._write_bench_knob('set_gev_packet_size', size_bytes=size_bytes)

    def _set_gev_inter_packet_delay(self, delay_ticks: int) -> None:
        """Set GevSCPD (GigE inter-packet delay, in clock ticks).

        Inserts a wait between successive packets to throttle the
        camera. Used when multiple cameras share a single GigE link
        or when the host CPU can't keep up. 0 = no delay. USB3 cameras
        do not offer the node.

        Args:
            delay_ticks: Non-negative int; camera-specific tick rate.

        Raises:
            HardwareError: As ``_write_bench_knob``.
        """
        self._write_bench_knob('set_gev_inter_packet_delay', delay_ticks=delay_ticks)

    # --- Capture ---
    def _refuse_a_sum_not_offered(self, sum_count: int) -> None:
        """Refuse a sum under a held channel that offers none (transmitted light).

        On the camera's lane, before any frame, so the channel judged is the
        one the frame is taken under: the one the camera holds, a named
        still's hold having come first. A camera that holds no channel (a
        raw camera write came after the last) sums as it is set.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, ``sum_count`` above 1
                while the held channel does not carry ``frames_summed``;
                ``offered`` is ``(1,)``.
        """
        if sum_count == 1:
            return
        channel = self._camera.get_held_channel()
        if channel is None or 'frames_summed' in self._scope.read_setting(channel):
            return
        raise ArgumentRefusedError(
            'not_offered', argument='frames_summed', value=sum_count, offered=(1,)
        )

    def _capture_still_impl(
        self,
        force_to_8bit: bool = True,
        *,
        member: str,
        accept_dark: bool = False,
        exclude_sources: tuple[FrameValiditySource, ...] = (),
        measure_saturation: bool = False,
        timeout_s: float = 0.0,
        sum_count: int = 1,
        sum_delay_s: float = 0.0,
        sum_iteration_callback: Callable[[SumProgress], None] | None = None,
        exposed_after_call: bool = False,
    ) -> CapturedStill:
        """Capture a frame guaranteed to reflect the current hardware state.

        Drains stale frames from the camera pipeline until every change (LED,
        gain, exposure, motion, ...) has had its source's frame count
        (``capabilities.frame_rules``), a move counted from its axis
        settling. Then grabs, keeping only a frame that the one
        judgment (``FrameValidity.judge``) counts for every change it does not
        exclude, and taking the next frame otherwise.

        Counting frames adapts to the camera's frame rate -- fast exposures
        drain quickly, slow exposures drain slowly.

        Args:
            force_to_8bit: Convert to 8-bit output.
            member: The public member the capture is refused as.
            exclude_sources: Sources to ignore for validity, e.g. ``(FrameValiditySource.Z_MOVE,)``.
                The frame returned can predate an excluded change, so a
                frame that is measured or recorded never excludes one.
            measure_saturation: Measure the frame's saturation; the record
                carries the fraction (``FrameRecord`` ``saturated_fraction``,
                ``blown``). A blown frame is kept like any other. Without it
                both are None.
            accept_dark: Caller-intent override for the derived darkness
                judgment. The capture derives whether illumination is
                commanded ON from the illumination API itself (a channel
                counts as lit only at strictly positive current, so an
                enabled 0 mA channel is dark by design); when a channel is
                lit, the kept image is judged, its record's ``dark`` True
                when essentially no pixel is lit. The frame is kept either
                way: darkness never chooses the frame. accept_dark=True skips
                the judgment, the record's ``dark`` None -- for callers whose
                dark frames are legitimate while lit: autofocus sweeps (an
                out-of-focus fluorescence plane can carry no signal) and
                benchmark probes.
            timeout_s: Timeout (seconds) for the final capture_image call.
            sum_count: Number of frames to sum for noise reduction.
            sum_delay_s: Delay between summed frames.
            sum_iteration_callback: Called after each summed frame with how
                far the sum has got (``SumProgress``).
            exposed_after_call: Record the caller's change
                (``FrameValiditySource.CALLER``) once the capture can run,
                so only a frame exposed after it is kept.

        Returns:
            CapturedStill: The captured image with its record.

        Raises:
            CaptureFailedError: no frame: ``'no_frame'``, the camera
                delivered none within its grab window, draining, grabbing or
                waiting for a sum's next frame; ``'deadline_expired'``, state
                changes outran the budget below; ``'no_fresh_frame'``, frames
                came but none within ``timeout_s`` counted for the
                ``setting`` changed; ``'chunk_rejected'``,
                frames counted but none at the ``setting`` asked;
                ``'record_read_failed'``, a frame came but the camera did not
                answer a read its record needs, chained from the
                ``CameraReadFailedError``.
            CameraReadFailedError: The camera did not answer whether it is
                grabbing, asked before the capture; nothing was captured.
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, absent at the call or removed during the capture;
                ``'camera_not_streaming'``, connected but not grabbing.
                Nothing reports either here: the raise is the report, so a
                live-view auto-gain arm is not re-armed on a removal.
            ArgumentRefusedError: ``'not_offered'``, as
                ``_refuse_a_sum_not_offered`` says.

        The capture honors invalidation across its whole window: hardware
        state changing between the drain's settle and the grab's return is
        detected via the invalidation counters, and the capture re-drains,
        re-derives its expectations (dark floor included), and re-grabs.
        The drain-and-recheck deadline bounds that loop -- a sustained
        invalidation stream raises ``'deadline_expired'`` in bounded time
        instead of an open-ended hold. A standing auto-gain arm is locked
        once its loop has held still on the scene as it is; a scene that
        changes after that turns the loop back on to settle again. A settle
        never refuses a capture: when its time is spent the loop is locked
        where it is, and the frame's record says ``NOT_SETTLED``. A live-view
        arm's lock is kept for the next still, which takes the camera's next
        frame under it while nothing has changed (``KeptLock``). The deadline clock
        suspends while commanded motion is still physically settling
        (motion has its own authoritative completion signal, and a frame
        budget must not out-vote it), and it governs only the drain and
        re-check loops: the interior of one grab is bounded by
        ``timeout_s`` and, for summed captures, the sum window itself.
        The one state change no polling design can see is a driver write
        whose invalidate has not yet landed when the grab returns; that
        residual is microseconds wide and accepted.
        """
        # A capture refused at its call records nothing; every capture past
        # it records its evidence in last_capture_info, frame or not.
        self._refuse_a_sum_not_offered(sum_count)
        if not self._scope.camera_connected:
            raise _camera_not_connected(member)

        # active (connected) is necessary but not sufficient to deliver a
        # frame: connect() configures the camera without starting the feed
        # (the lifecycle split), and disable_streaming() deliberately halts it.
        # A not-grabbing camera cannot produce a capture, so it is refused
        # as that, distinctly, so a stopped or not-yet-started feed is not
        # misread as a grab timeout.
        if not self._driver.is_grabbing():
            # A camera removed since the check above stops grabbing as its
            # removal is marked: it is refused as the loss it is.
            if not self._scope.camera_connected:
                raise _camera_not_connected(member)
            logger.warning(
                '[SCOPE API ] capture_still: no active grab (streaming not '
                'started or stopped) -- refused until the feed is running.'
            )
            raise HardwareCommandRefusedError('camera_not_streaming', member)

        # Past the refusals, so a refused capture records nothing, and
        # before the deadline is frozen, so it budgets the change's frames.
        if exposed_after_call:
            self._frame_validity.invalidate(
                FrameValiditySource.CALLER, began_ns=host_clock.steady_ns()
            )

        # Before the deadline too: a kept lock gone stale owes a settle.
        kept_lock = self._camera._take_the_kept_lock(to_share=True)

        hold_start = time.monotonic()
        hold_mark = _FeedMark.read(self._driver)
        exposure_s = self._camera._grab_sizing_exposure_s()
        grab_timeout_s = self._camera._grab_wait_s()

        # The deadline is frozen at entry: the pending frame count and the
        # exposure are read once and never re-raised, so invalidations
        # arriving after entry extend the work but not the budget. The sum
        # term mirrors the public dispatcher's liveness wait -- a long
        # summed capture legitimately grinds for its whole sum window, and
        # a re-grab repeats that window. The timeout term is the grab's own
        # window for a frame its changes count and its chunks match, which
        # the dispatcher's wait carries too: without it, a change landing
        # while the grab passes over such frames charges that wait to a
        # budget that never held it, and the capture is refused as
        # invalidation churn instead. The settle term is what the changes
        # are owed, the public dispatcher's own (``_settle_budget``), and
        # with the floor it is a recording's whole wait (``_settle_limit``).
        frame_cost_s = max(exposure_s, self._CAPTURE_DEADLINE_MIN_FRAME_PERIOD_S)
        n_entry, settle_limit_s = self._settle_limit(exclude_sources, frame_cost_s)
        picture_s = sum_count * (frame_cost_s + sum_delay_s) + timeout_s
        deadline_s = settle_limit_s + picture_s
        # Pause-and-resume accounting: an interval is charged to the budget
        # only when no commanded motion was still settling at the check.
        # Charging suspended intervals would expire the budget across one
        # legitimate long stage move and fail a capture that motion's own
        # completion signal is about to release.
        _clock = {'last': hold_start, 'active': 0.0}

        def _deadline_expired() -> bool:
            now = time.monotonic()
            if not self._frame_validity.owed(exclude_sources=exclude_sources).moving:
                _clock['active'] += now - _clock['last']
            _clock['last'] = now
            return _clock['active'] > deadline_s

        def _record_capture_info() -> None:
            with self._state_lock:
                self._last_capture_info = {
                    'hold_ms': (time.monotonic() - hold_start) * 1000.0,
                    'drained': drain_iterations,
                    'rechecks': recheck_cycles,
                    'deadline_s': deadline_s,
                    'n_entry': n_entry,
                    'active_s': _clock['active'],
                }

        def _deadline_expired_error(where: str) -> CaptureFailedError:
            _release_the_lock()
            logger.warning(
                f'[SCOPE API ] capture_still: capture DEADLINE EXPIRED '
                f'({where}) -- active={_clock["active"]:.3f}s > '
                f'deadline_s={deadline_s:.3f}s (n_entry={n_entry}, '
                f'rechecks={recheck_cycles}, '
                f'wall={time.monotonic() - hold_start:.3f}s); invalidation '
                f'outran the capture budget. Distinct from grab failure. '
                f'{hold_mark.account(self._driver)}'
            )
            _record_capture_info()
            return CaptureFailedError('deadline_expired')

        # `drained` accumulates across every drain re-entry; `rechecks`
        # counts how many times the window was dirtied and re-run.
        drain_iterations = 0
        recheck_cycles = 0
        # A standing auto-gain arm is locked after its settle drains and
        # before the grab; the loop then re-enters so the lock's own
        # setter writes drain and the gate sees the locked targets.
        # A lock shared by a run of stills is this still's from the start.
        lock: AutoGainLock | None = kept_lock.lock if kept_lock is not None else None
        shared_lock = lock
        # Whether the time this capture has for the loop to settle is spent:
        # from then on it is locked where it is, and no later change turns
        # it back on.
        settle_time_spent = False
        but_the_loop = (*exclude_sources, FrameValiditySource.AUTO_GAIN)
        not_the_scene = (*exclude_sources, *_THE_LOOPS_OWN)

        def _counts(
            exclude: tuple[FrameValiditySource, ...],
            of: Mapping[FrameValiditySource, int] | None = None,
        ) -> dict[FrameValiditySource, int]:
            counts = self._frame_validity.invalidation_counts if of is None else of
            return {s: c for s, c in counts.items() if s not in exclude}

        def _give_the_picture_its_time() -> None:
            # The settle may have used the budget, so what is left to do, the
            # changes still owed but the loop's and the picture, keeps its own.
            nonlocal deadline_s
            deadline_s = max(
                deadline_s,
                _clock['active'] + self._settle_limit(but_the_loop, frame_cost_s)[1] + picture_s,
            )

        def _release_the_lock(*, kept: bool = False) -> None:
            # Every end of the capture but a removal, whose raise is its
            # report: what its last lock found is told once, by the still
            # that made it, and a live view's loop is turned back on, at
            # once or after the run of stills that shares the lock. A loop
            # not settled is told of the image it exposed, so only of one
            # that was kept.
            if lock is None:
                return
            if lock is not shared_lock and (kept or lock.state != AutoGainConvergence.NOT_SETTLED):
                self._camera._notify_auto_gain_outcome(lock)
            if kept and lock.state == AutoGainConvergence.NOT_SETTLED:
                logger.warning(
                    '[AG CONVERGE] not settled: the still was taken with auto-gain still '
                    f'moving, at exposure={lock.exposure_ms:.3f} ms gain={lock.gain_db:.2f} dB'
                )
            # Only the stream check ends a run of stills, so with none
            # running no lock is left standing.
            if not (
                kept
                and kept_lock is not None
                and self._stream_check_handle is not None
                and self._camera._keep_the_lock(dataclasses.replace(kept_lock, lock=lock))
            ):
                self._camera._resume_auto_gain_impl(lock)

        def _settle_time_is_spent() -> bool:
            nonlocal settle_time_spent
            if not settle_time_spent and _clock['active'] > settle_limit_s:
                settle_time_spent = True
                _give_the_picture_its_time()
            return settle_time_spent

        while True:
            if _deadline_expired():
                raise _deadline_expired_error('recheck-top')
            # Grab plumbing is re-derived each cycle so a mid-window
            # exposure change sizes the NEXT drain and grab for the state
            # that now holds -- a grab timeout sized to a stale short
            # exposure fails healthy long-exposure frames and reports the
            # staleness as a drain failure. Plumbing only: the budget
            # above stays frozen.
            grab_timeout_s = self._camera._grab_wait_s()

            # The camera's clock, mapped once per cycle and before its drain,
            # for the frame's record and its time. A failed latch fails the
            # capture, as a failed read for the record does.
            try:
                mapping = self._clock_mapping_for_record()
            except HardwareError:
                _release_the_lock()
                raise

            # Snapshot the invalidation counters BEFORE the drain: any
            # invalidation landing after this line -- during the drain,
            # the derivation, or the grab itself -- differs at the compare
            # below, so no gap exists in which a change can hide. The
            # counters are immune to frames settling the pending state
            # (that erasure is exactly why pending-state snapshots cannot
            # do this job).
            counts_before = _counts(exclude_sources)

            # Drain stale frames until every change is met by its source's
            # rule (``FrameValidity.owed``), and a move until its axis
            # settles. A chunk certifies the register in force when the
            # frame was tagged, not the light integrated into it, so it
            # never stands in for a write's count; only an auto-gain arm's
            # settle reads the chunks, for the loop holding still, and the
            # lock's write-back then waits its own counts. Each drained grab
            # passes its frame whole so a frame concurrently counted by
            # the preview poller is not counted twice.
            while True:
                # Read before the check, so a change landing after it is not
                # taken for one the loop settled on.
                scene = _counts(_THE_LOOPS_OWN)
                if self.changes_in_force(exclude_sources):
                    break
                expired = _deadline_expired()
                if lock is None and self._camera._auto_gain_stands() and _settle_time_is_spent():
                    if self.changes_in_force(but_the_loop):
                        break
                    expired = _deadline_expired()
                if expired:
                    raise _deadline_expired_error('drain-loop')
                drain_mark = _FeedMark.read(self._driver)
                drained = self._driver.grab_new_capture(timeout_s=grab_timeout_s)
                if drained is not None:
                    self._frame_validity.count_frame(drained, by=Counter.DRAIN)
                    drain_iterations += 1
                else:
                    owed = self._frame_validity.owed(exclude_sources=exclude_sources)
                    # The removal latch is set the moment a removal is seen;
                    # ``active`` is released later, off-thread.
                    removed = not self._scope.camera_connected
                    logger.warning(
                        f'[SCOPE API ] capture_still: frame drain failed -- '
                        f'grab_new_capture returned status=False after '
                        f'{grab_timeout_s:.1f}s timeout '
                        f'(drained={drain_iterations}, frames_owed={owed.frames}, '
                        f'device_removed={removed}); {drain_mark.account(self._driver)}'
                    )
                    _record_capture_info()
                    if removed:
                        # The raise is the report: nothing to re-arm.
                        raise _camera_not_connected(member)
                    _release_the_lock()
                    raise CaptureFailedError('no_frame')

            if lock is None:
                # The lock consumes the arm under _state_lock and reports
                # state None when nothing stood; no unguarded peek first.
                lock = self._camera._lock_auto_gain_impl(tell=False)
                if lock.state is not None:
                    if settle_time_spent or lock.settle == MetBy.COUNT:
                        lock = _not_settled(lock)
                    after = self._frame_validity.invalidation_counts
                    kept_lock = KeptLock(
                        lock,
                        changes={**scene, **{s: after[s] for s in _THE_LOOPS_OWN if s in after}},
                        locked_at_seq=self._scope._frames_delivered(),
                    )
                    _give_the_picture_its_time()
                    continue

            # The dark-floor expectation is the API's own fact, derived
            # after the drain settles -- never posted by callers -- so the
            # value cannot drift from commanded state. A re-run of this
            # loop re-derives it, because the state change that dirtied
            # the window is exactly what makes the old derivation stale.
            # The same read is the frame's LED record: an LED change during
            # the grab dirties the window and re-runs this loop, so a frame
            # that survives the compare below was lit exactly as read here.
            # A read after the grab would not be -- an emergency LED-off can
            # run on another thread at any moment.
            lit = live_lit_pairs(self._scope.illumination)
            expected_lit = bool(lit)

            # The grab keeps only a frame every change counts. A change
            # landing since the drain ended is caught by the compare below,
            # which re-runs the cycle for it.
            judged = _Judged(exclude_sources=exclude_sources)
            grabbed = self._get_image_impl(
                force_to_8bit=force_to_8bit,
                measure_saturation=measure_saturation,
                dark_floor_check=expected_lit and not accept_dark,
                timeout_s=timeout_s,
                sum_count=sum_count,
                sum_delay_s=sum_delay_s,
                sum_iteration_callback=sum_iteration_callback,
                new_capture_timeout_s=grab_timeout_s,
                verify_chunk_targets=True,
                judged=judged,
            )

            # Post-grab compare: a changed counter means the window was
            # dirtied and the frame (or failure) predates the state the
            # caller commanded. The compare runs BEFORE any failure is
            # raised: a dirtied-window failure is recoverable -- it was
            # caused by the very change this loop exists to honor -- so
            # only a clean-window failure is raised as a genuine one. Compare
            # spans both key sets: a source's first-ever invalidation adds a
            # key the snapshot lacks.
            dirtied = _counts(exclude_sources) != counts_before
            if kept_lock is not None and _counts(not_the_scene) != _counts(
                not_the_scene, of=kept_lock.changes
            ):
                # The loop was locked on a scene that is no longer there. A
                # capture with settle time left settles on the new one; past
                # it, or with the loop refused, the picture is taken under
                # the lock it has.
                _deadline_expired()
                if not _settle_time_is_spent() and self._camera._resume_auto_gain_impl(
                    lock, to_settle_again=True
                ):
                    lock = kept_lock = None
                    recheck_cycles += 1
                    continue
                lock = _not_settled(lock)
            if dirtied:
                recheck_cycles += 1
                continue
            break

        # The chunks are the first frame's own, the frame the record names;
        # a capture that got no frame has none.
        chunks = dict(grabbed.earliest.chunks or {}) if isinstance(grabbed, _Grabbed) else {}
        record: FrameRecord | None = None
        failed = grabbed if isinstance(grabbed, _NoFrame) else None
        if failed is not None:
            logger.warning(
                f'[SCOPE API ] capture_still: nothing captured -- {failed.reason} at the '
                f'{failed.leg} (drained={drain_iterations}, rechecks={recheck_cycles})'
            )
        # A camera found gone is refused, and its refusal is the report: a
        # locked auto-gain arm is re-armed on every other exit, and on that
        # one there is nothing to re-arm.
        removed = failed is not None and failed.removed
        try:
            if failed is None:
                # A frame is kept only with its record: a gain, exposure or
                # black level read the camera does not answer fails the
                # capture, in the capture failure's words, so every caller
                # that handles a failed capture handles this one; one that
                # failed because the camera left between the grab and the
                # read is that removal.
                judgments = self._frame_validity.judgments(grabbed.earliest)
                # Its time is the first frame's start on the camera's clock,
                # through the mapping its cycle took before the drain, the one
                # its record carries; a camera without a latch, or a
                # frame that came without its tick, states its arrival.
                captured_at = (
                    camera_frame_time(grabbed.earliest, mapping) if mapping is not None else None
                )
                if captured_at is None:
                    captured_at = arrival_time(grabbed.earliest)
                try:
                    record = self._build_frame_record(
                        chunks=chunks,
                        lit=lit,
                        captured_at=captured_at,
                        clock_mapping=mapping,
                        judgments=judgments,
                        saturated_fraction=grabbed.saturated_fraction,
                        dark=grabbed.dark,
                        auto_gain_convergence=lock.state if lock is not None else None,
                    )
                except CameraReadFailedError as unread:
                    _record_capture_info()
                    if not self._camera.camera_removed:
                        logger.warning(
                            f'[SCOPE API ] capture_still: record read failed -- {unread}'
                        )
                        raise CaptureFailedError('record_read_failed') from unread
                    removed = True
                    raise _camera_not_connected(member) from unread
            if failed is None:
                with self._state_lock:
                    previous_seq = self._last_line_seq
                    self._last_line_seq = grabbed.frame.seq
                _api_log.log(VERBOSE, _capture_line(grabbed, record, previous_seq))
            _record_capture_info()
        finally:
            if not removed:
                _release_the_lock(kept=record is not None)
        if failed is not None:
            raise failed.error(member)
        return CapturedStill(image=grabbed.image, record=record)

    def submit_still(
        self,
        body: Callable[..., object],
        member: str,
        *,
        args: tuple = (),
        waiter: concurrent.futures.Future,
        ended: concurrent.futures.Future,
        timeout_s: float,
        frames_summed: int,
        sum_delay_s: float,
        write_bound_s: float,
    ) -> concurrent.futures.Future:
        """Put a still's camera stage on the camera lane, and bound the still's end as its capture is.

        For a module whose still is one camera-lane task from the grab to
        the reads beside it, with its files written after it on another lane
        (``ManualCaptureController``), so no camera write lands between the
        grab and what is read about it; the body captures through
        ``capture_holding_channel_on_lane``. Not part of the L2 surface: a
        client takes a still through ``capture_still``. The task is admitted
        or refused on the calling thread, under the caller's taking, and its
        outcome settles ``waiter``, a Future the caller made and marked
        running.

        ``ended`` is the still's end, a Future the caller made and marked
        running, settled once its files are written or it has failed. The
        caller is told it within the capture's own bound for ``timeout_s``,
        ``frames_summed`` and ``sum_delay_s`` (as ``capture_still`` bounds
        it), plus the camera's hold of the shown channel, plus
        ``write_bound_s``, the write's own bound.

        Returns:
            The caller's outcome: ``ended``'s, or ``LaneCallStillRunningError``
            once the bound runs out first.

        Raises:
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``, a
                ``frames_summed`` that is not a whole number of at least 1,
                or one above ``SUM_COUNT_RANGE``'s 100; ``'not_a_number'`` or
                ``'out_of_range'``, a ``timeout_s`` or ``sum_delay_s`` that is
                no wait.
            HardwareCommandRefusedError: the lane is closed, or a run, a
                diagnostic or a home holds the scope and this call is not made
                under its taking.
        """
        grab_s = self._capture_wait_s(
            (), timeout_s, frames_summed, sum_delay_s, exposed_after_call=False
        )
        # The hold's writes run in the same task, ahead of the capture.
        cost_s = grab_s + self._camera._CAMERA_WRITE_TIMEOUT_S
        lane = self._camera._submit_camera(body, member, args=args, waiter=waiter, cost_s=cost_s)
        return lane.bounded(ended, member, cost_s + write_bound_s)

    def capture_holding_channel_on_lane(
        self, channel: str, member: str, **capture
    ) -> CapturedStill:
        """``_capture_still_impl``, with the camera holding ``channel``'s stored settings.

        Not part of the L2 surface: the capture a ``submit_still`` body takes.
        For a capture that is already its own camera-lane task (the still):
        the camera's hold for a capture (``CameraAPI._hold_channel_for_capture``)
        runs inline, as the capture body does, so neither is admitted again
        against whatever holds the scope now. ``capture`` is the capture
        body's keyword arguments. The settings held are the channel's stored
        ones (``CameraAPI._channel_request``), never a caller's.

        Raises:
            As ``CameraAPI._channel_request`` says, and as
            ``_capture_holding`` says.
        """
        request = self._camera._channel_request(channel, member)
        return self._capture_holding(channel, request, member, **capture)

    def _capture_holding(
        self, channel: str, request: ChannelCameraRequest, member: str, **capture
    ) -> CapturedStill:
        """The capture with the camera holding ``request``, built from ``channel``'s store.

        A frame named and set for ``channel`` is lit by no other LED, so
        another one lit refuses it before the hold.

        Raises:
            HardwareCommandRefusedError: ``'other_led_lit'``, an LED other
                than ``channel``'s is lit; nothing was written or captured. As
                ``_hold_channel_for_capture`` says, and whatever the capture
                raises.
            CameraSettingFailedError: as ``_hold_channel_for_capture`` says.
        """
        if lit_other_than(self._scope.illumination, channel):
            raise HardwareCommandRefusedError('other_led_lit', member)
        self._camera._hold_channel_for_capture(channel, request, member)
        return self._capture_still_impl(member=member, **capture)

    def _build_frame_record(
        self,
        *,
        chunks: dict[str, int | float],
        lit: frozenset[tuple[int, float]],
        captured_at: FrameTime,
        clock_mapping: ClockMapping | None,
        judgments: tuple[Judgment, ...],
        saturated_fraction: float | None,
        dark: bool | None,
        auto_gain_convergence: AutoGainConvergence | None,
    ) -> FrameRecord:
        """The instrument's account of the frame just grabbed, on the grab's lane.

        Exposure and gain come from the frame's own chunk values where the
        camera stamps them (Pylon ace 2 / dart, the simulated camera), which
        are what frame validity checked the frame against. A frame without
        them (IDS, FX2, a Basler frame whose chunk was not delivered) takes
        a fresh read here, beside the grab -- the nearest the frame has to
        its own account, and nothing queued behind the grab on this lane can
        reach it. A read the camera does not answer raises
        ``CameraReadFailedError`` and fails the capture, as a failed black
        level read does, rather than saving a frame whose exposure or gain
        is unknown. The record says which each is (``SettingSource``).
        """
        camera = self._scope.capabilities
        with self._state_lock:
            frames_summed, frame_significant_bits, frame_white_bits = self._last_frame_summing
        return grab_record(
            captured_at=captured_at,
            chunks=chunks,
            read_exposure_ms=lambda: self._camera._read_fresh('exposure_ms'),
            read_gain_db=lambda: self._camera._read_fresh('gain_db'),
            black_level=self._black_level_for_record(),
            high_conversion_gain=self._camera.high_conversion_gain,
            lit=dict(lit),
            frames_summed=frames_summed,
            frame_significant_bits=frame_significant_bits,
            frame_white_bits=frame_white_bits,
            binning=self._camera._held_or_read('binning'),
            camera_model=camera.camera_model,
            camera_timestamp_tick_hz=camera.camera_timestamp_tick_hz,
            clock_mapping=clock_mapping,
            judgments=judgments,
            saturated_fraction=saturated_fraction,
            dark=dark,
            held_channel=self._camera.get_held_channel(),
            auto_gain_convergence=auto_gain_convergence,
        )

    def map_camera_clock(self) -> ClockMapping | None:
        """The camera's clock mapped onto the host's steady and wall clocks, now.

        The latch is a command to the camera, so it runs on the camera's
        lane, as a capture's own latch does: a latch and the read of what it
        latched never interleave with another's. A recording takes one as it
        starts and maps every frame's tick through it.

        Returns:
            ClockMapping | None: The mapping; None for a camera without a
                latch (``capabilities.camera_has_clock_latch``), and when
                the latch probe failed as the camera came up.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected; ``'scope_disconnected'`` after
                the scope's shutdown.
            CameraReadFailedError: The latch or the read of what it latched
                failed.
        """
        return self._camera._dispatch_camera(
            self._clock_mapping_for_record,
            'map_camera_clock',
            timeout_s=self._camera._CAMERA_WRITE_TIMEOUT_S,
        )

    def _clock_mapping_for_record(self) -> ClockMapping | None:
        """The camera's clock mapped onto the host's, taken at the top of each
        capture cycle, before its drain: the latch alone is bracketed by the
        host's steady clock, and the read of what it latched follows outside
        the bracket; the wall clock is read just before it, outside it too
        (``host_clock.wall_ns``, ``ClockMapping.wall_ns``). None for a camera
        without a latch. A failed latch or read raises ``HardwareError`` and
        fails the capture, as a failed black level read does.
        """
        camera = self._scope.capabilities
        if not camera.camera_has_clock_latch:
            return None
        wall_ns = host_clock.wall_ns()
        before = host_clock.steady_ns()
        self._driver.latch_clock()
        after = host_clock.steady_ns()
        host_ns = (before + after) // 2
        return ClockMapping(
            host_ns=host_ns,
            camera_ticks=self._driver.latched_clock_ticks(),
            tick_hz=camera.camera_timestamp_tick_hz,
            uncertainty_ns=(after - before + 1) // 2,
            wall_ns=wall_ns + (host_ns - before),
        )

    def _settle_budget(
        self, exclude_sources: tuple[FrameValiditySource, ...], frame_cost_s: float
    ) -> tuple[int, float]:
        """The frames the changes are owed, and the seconds a capture budgets for them.

        The one settle term the capture's deadline and the public
        dispatcher's wait both read: the frames owed (``FrameValidity.owed``),
        each at ``frame_cost_s`` and the deadline's margin.
        """
        owed = self._frame_validity.owed(exclude_sources=exclude_sources)
        return owed.frames, owed.frames * frame_cost_s * self._CAPTURE_DEADLINE_MARGIN

    def _settle_limit(
        self, exclude_sources: tuple[FrameValiditySource, ...], frame_cost_s: float
    ) -> tuple[int, float]:
        """The frames the changes are owed, and how long they may take to come into force.

        The settle term (``_settle_budget``) plus the deadline's floor: the
        part of a capture's deadline that is the wait for its changes, and
        the whole of a recording's (``changes_in_force_limit_s``).
        """
        n, settle_s = self._settle_budget(exclude_sources, frame_cost_s)
        return n, self._CAPTURE_DEADLINE_FLOOR_S + settle_s

    def changes_in_force_limit_s(
        self, exclude_sources: tuple[FrameValiditySource, ...] = ()
    ) -> float:
        """How long the changes now recorded may take to come into force, in seconds.

        The capture's own limit for its wait (``capture_still``), so a
        recording that waits for ``changes_in_force`` gives up when a capture
        would: the frames owed, each at the exposure in force or the slowest
        frame period, with a margin, and a floor for one grab's timeout.

        Args:
            exclude_sources: The sources (``FrameValiditySource``) whose
                changes are not waited for, as for ``changes_in_force``.

        Returns:
            float: Seconds, measured from now.

        Raises:
            Nothing.
        """
        frame_cost_s = max(
            self._camera._grab_sizing_exposure_s(),
            self._CAPTURE_DEADLINE_MIN_FRAME_PERIOD_S,
        )
        return self._settle_limit(exclude_sources, frame_cost_s)[1]

    @api(reads=True)
    def changes_in_force(self, exclude_sources: tuple[FrameValiditySource, ...] = ()) -> bool:
        """Whether every change recorded is in force, so a frame arriving now counts.

        A capture waits for it before it keeps a frame, and a recording
        before its first frame. It asks the camera nothing.

        Args:
            exclude_sources: The sources (``FrameValiditySource``) whose
                changes are not waited for, such as
                ``FrameValiditySource.LED`` for a caller that does not need
                the light settled.

        Returns:
            bool: True when a frame arriving now counts for every change.

        Raises:
            Nothing.
        """
        return self._frame_validity.owed(exclude_sources=exclude_sources).frames == 0

    def _black_level_for_record(self) -> float | None:
        """The black level a frame's record carries: a fresh read beside the
        grab, None when the camera reports none. A setter makes it a capture
        variable, so a frame states it as it states its gain; a failed read
        raises ``CameraReadFailedError`` and fails the capture rather than
        saving a frame whose black level is unknown.
        """
        return self._camera._read_black_level_impl()

    @api(in_process=True, engineering=True, admitted_by=(Admission.LANE_CALL,))
    def capture_still(
        self,
        channel: str | None = None,
        *,
        force_to_8bit: bool = True,
        accept_dark: bool = False,
        exclude_sources: tuple[FrameValiditySource, ...] = (),
        measure_saturation: bool = False,
        timeout_s: float = 0.0,
        frames_summed: int = 1,
        sum_delay_s: float = 0.0,
        sum_iteration_callback: Callable[[SumProgress], None] | None = None,
        exposed_after_call: bool = False,
    ) -> CapturedStill:
        """Capture a frame-valid image on the camera worker, and hand it back with its record.

        A frame guaranteed to reflect the hardware as it is now: the capture
        passes over stale frames until every change since the last one (an
        LED, the gain, the exposure, a move) is met by its source's rule
        (``ScopeCapabilities.frame_rules``) -- a frame count, time on the
        camera's clock, an axis settling -- and keeps only a frame that
        counts for every change it does not exclude. A change landing while
        the capture runs is seen, and the capture starts its wait again,
        within a deadline; the deadline stands still while a commanded move
        is settling. The capture is one command on the camera's lane, and
        this returns once it has run, with the frame's record beside the
        image (``CapturedStill``), so the record is the frame's and no later
        capture's; a caller that needs only the pixels reads ``.image``.

        Given ``channel``, the camera holds that channel's stored settings for
        the grab, read from its store (``CameraAPI.hold_channel``), in the same
        camera-lane task, so a still is held at no settings but its channel's;
        given None, it captures with the camera as set.

        A ``frames_summed`` above 100 (``SUM_COUNT_RANGE``) sums 100 frames, the
        record's ``frames_summed`` says 100, and the capture, once taken,
        reports one ``'value_clamped'`` notice.

        Args:
            channel: The channel whose stored settings the camera holds for
                the grab, or None for the camera as set.
            force_to_8bit: True for an 8-bit image; False for the camera's
                own depth, in a uint16 array for a 12- or 16-bit camera.
            accept_dark: While a channel is lit (at a current above 0 mA), an
                image with essentially no lit pixel is recorded dark; it is
                kept either way. True skips that judgment (the record's
                ``dark`` None), for a caller whose dark frames are legitimate
                while lit, such as an autofocus sweep.
            exclude_sources: Changes not to wait for, e.g.
                ``(FrameValiditySource.Z_MOVE,)``. The frame can then predate
                such a change, so a frame that is measured or saved never
                excludes one.
            measure_saturation: Measure the frame's saturation, on its record;
                a blown frame is kept like any other.
            timeout_s: Seconds the grab, and each summed frame, keeps taking
                frames for one that every change counts and whose own
                exposure and gain match the values set; 0, the default, gives
                each one try.
            frames_summed: Frames summed into the image, for noise reduction; a
                sum's array is uint16. Above 1 only on a channel that sums
                (fluorescence, luminescence): the one named, or the one the
                camera holds.
            sum_delay_s: Seconds between summed frames.
            sum_iteration_callback: Called after each summed frame with how
                far the sum has got (``SumProgress``), on the camera's lane.
            exposed_after_call: True to keep only a frame exposed after this
                call, for a caller that changed what the camera sees
                outside LVP (a light or a shutter of its own) and has
                waited for it to settle: the capture records a change
                (``FrameValiditySource.CALLER``) as it starts on the
                camera's lane, waited out by the LED's count, and a
                capture refused before it starts records none. False, the
                default, waits for the changes LVP
                recorded only, so after a change made outside LVP the frame
                kept can have been exposed before it.

        Returns:
            The frame's ``CapturedStill``: its image, (H, W) for a mono
            camera and (H, W, 3) for a color one, and its record.

        Raises:
            ArgumentRefusedError: ``'out_of_range'``, ``frames_summed`` is not a
                whole number of at least 1; ``'not_offered'``, it is above 1
                and the channel the frame is taken under (``channel``, else
                the one the camera holds) does not sum, before any frame;
                ``'not_a_number'`` or
                ``'out_of_range'``, a time is not a wait from 0 to 30 days, or
                the wait for the capture and every frame of its sum together
                is longer; given ``channel``, ``'channel_unknown'``,
                ``channel`` is no channel, or its stored auto-gain bounds are
                ones the arm cannot read. Nothing reached the camera.
            CaptureFailedError: ``'no_frame'``, the camera delivered none
                within its grab window; ``'deadline_expired'``, changes kept
                landing until the deadline passed; ``'no_fresh_frame'``,
                frames came but none within the grab's bound counted for the
                ``setting`` changed; ``'chunk_rejected'``, frames counted but
                none at the ``setting`` asked; ``'record_read_failed'``, a
                frame came but the camera did not answer a read of the gain,
                exposure or black level its record needs, so it was not kept,
                chained from the ``CameraReadFailedError``.
            CameraReadFailedError: The camera did not answer whether it is
                grabbing, asked before the capture; nothing was captured.
            HardwareCommandRefusedError: ``'not_connected'``, naming this
                member, with no camera at the call or removed during the
                capture; ``'camera_not_streaming'``, connected but not
                grabbing; or, given ``channel``, ``'not_on_this_scope'``, this
                scope has no ``channel``, a run, a diagnostic or a home holds
                the scope, or ``'other_led_lit'``, an LED other than its
                channel's is lit.
            ConfigurationDefectError: given ``channel``,
                ``'channels_unresolved'``, this scope's channels could not be
                resolved. Nothing reached the camera.
            CameraSettingFailedError: given ``channel``, the camera did not take
                one of its settings: ``'camera_rejected'``, it refused one or
                its driver raised from the write (chained);
                ``'camera_no_answer'``, it answered neither of two tries, so
                whether it took it is not known; ``'camera_read_failed'``, the
                camera's gain and exposure range could not be read, so none
                was sent. Nothing was captured.
        """
        refuse_unless_count(frames_summed, 'frames_summed')
        asked_sum, sum_count = frames_summed, self._sum_held_to_range(frames_summed)
        wait_s = self._capture_wait_s(
            exclude_sources,
            timeout_s,
            sum_count,
            sum_delay_s,
            exposed_after_call=exposed_after_call,
        )
        capture = {
            'force_to_8bit': force_to_8bit,
            'accept_dark': accept_dark,
            'exclude_sources': exclude_sources,
            'measure_saturation': measure_saturation,
            'timeout_s': timeout_s,
            'sum_count': sum_count,
            'sum_delay_s': sum_delay_s,
            'sum_iteration_callback': sum_iteration_callback,
            'exposed_after_call': exposed_after_call,
        }
        if channel is None:
            still = self._camera._dispatch_camera(
                self._capture_still_impl,
                'capture_still',
                kwargs={'member': 'capture_still', **capture},
                timeout_s=wait_s,
            )
        else:
            request = self._camera._channel_request(channel, 'capture_still')
            # The hold's writes run in the same task, ahead of the capture.
            still = self._camera._dispatch_camera(
                self._capture_holding,
                'capture_still',
                args=(channel, request, 'capture_still'),
                kwargs=capture,
                timeout_s=wait_s + self._camera._CAMERA_WRITE_TIMEOUT_S,
            )
        self._tell_clamped_sum(asked_sum, sum_count)
        return still

    @staticmethod
    def _sum_held_to_range(sum_count: int) -> int:
        """A caller's ``sum_count``, at most ``SUM_COUNT_RANGE``'s 100.

        ``sum_count`` is judged by then (``refuse_unless_count``), so it is
        a whole number of at least 1, and the 100 keeps it one.
        """
        return cap_stored_value(sum_count, None, SUM_COUNT_RANGE[1])[1]

    def _tell_clamped_sum(self, asked: int, summed: int) -> None:
        """Report, once its capture is taken, a caller's sum held at 100.

        Solicited: it answers the call that asked. A capture that raised
        tells nothing, as a refused write does not.
        """
        if summed != asked:
            notifications.report_outcome(
                ValueClampedNotice(
                    [('camera', 'frames_summed', float(asked), float(summed))],
                    self._scope.channel_identity,
                ),
                solicited=True,
                category='Camera',
            )

    def _capture_wait_s(
        self,
        exclude_sources: tuple[FrameValiditySource, ...],
        timeout_s: float,
        sum_count: int,
        sum_delay_s: float,
        *,
        exposed_after_call: bool,
    ) -> float:
        """How long a public capture waits for its camera-lane task.

        Args:
            exposed_after_call: The capture records the caller's change
                (``FrameValiditySource.CALLER``) on the lane, so its frames
                are budgeted here, before they are owed.

        Raises:
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``, as
                ``submit_still`` says.
        """
        refuse_unless_count(sum_count, 'frames_summed')
        refuse_outside(sum_count, 'frames_summed', SUM_COUNT_RANGE)
        for name, value in (('timeout_s', timeout_s), ('sum_delay_s', sum_delay_s)):
            refuse_unless_wait_s(value, name)
        # The executor wait is a liveness bound, not a budget, so it scales
        # with the work the caller declared: the grab's timeout window
        # runs inside the body, and each summed frame costs an exposure plus
        # the configured inter-frame delay. A flat bound times out a healthy
        # long capture (large sum_count at long exposure -- luminescence)
        # while the worker is still legitimately grinding. It also scales
        # with the settle work already pending at submit, and must dominate
        # the body's own drain-and-recheck deadline -- otherwise a deep
        # legitimate drain (a 60-frame auto-gain settle at the luminescence
        # exposure ceiling) surfaces to the caller as an executor
        # TimeoutError instead of the body's own 'deadline_expired'. Under
        # auto-gain it allows for a whole settle whether one is owed yet or
        # not: a kept lock that has gone stale, or the caller's own change,
        # owes one only once the capture is on the lane.
        settle_ahead_s = self._camera._settle_ahead_exposure_s()
        frame_cost_s = max(
            self._camera._grab_sizing_exposure_s(),
            settle_ahead_s or 0.0,
            self._CAPTURE_DEADLINE_MIN_FRAME_PERIOD_S,
        )
        _, settle_s = self._settle_budget(exclude_sources, frame_cost_s)
        if settle_ahead_s is not None:
            ceiling = self._frame_validity.rules()[FrameValiditySource.AUTO_GAIN].skip
            settle_s = max(settle_s, ceiling * frame_cost_s * self._CAPTURE_DEADLINE_MARGIN)
        if exposed_after_call:
            caller = self._frame_validity.rules()[FrameValiditySource.CALLER].skip
            settle_s += caller * frame_cost_s * self._CAPTURE_DEADLINE_MARGIN
        wait_s = (
            self._CAPTURE_WAIT_TIMEOUT_S
            + timeout_s
            + sum_count * (frame_cost_s + sum_delay_s)
            + settle_s
        )
        # Each time in range, a long sum can still make a wait no host holds.
        refuse_unless_wait_s(wait_s, 'The wait for the capture and every frame of its sum')
        return wait_s

    # A pixel at or above this fraction of full scale is saturated; how many
    # of them make a frame blown is the record's (``BLOWN_FRACTION``).
    _SATURATION_NEAR_MAX_FRACTION = 0.99

    @api(in_process=True, engineering=True)
    @staticmethod
    def saturated_fraction(arr: np.ndarray | None, significant_bits: int) -> float:
        """Fraction of pixels at or above the near-full-scale threshold.

        Full scale comes from the frame's payload depth, not the container
        dtype: a 12-bit frame in a uint16 container tops out at 4095, so
        measuring against 65535 would report a fully blown frame as 0%
        saturated and let it slip past the evidence check.

        Public because clipping is a property of the frame that callers
        outside this class have to be able to ask about: a whole-frame mean
        cannot distinguish an evenly lit field from one half blown out and
        half black, so any caller judging whether an exposure is usable needs
        the pixel count, not a summary statistic. `significant_bits` is
        required rather than defaulted -- a caller that has to guess the
        payload depth is the case this measures wrong.

        Args:
            arr: The frame's pixels; None or an empty array answers 0.
            significant_bits: The frame's payload depth in bits, 1 to 16, from which
                full scale is taken.

        Raises:
            ArgumentRefusedError: ``'out_of_range'``, ``significant_bits`` is
                outside 1 to 16, the depths a frame's 16-bit container holds.
        """
        image_utils.refuse_unusable_depth(significant_bits)
        if arr is None or arr.size == 0:
            return 0.0
        return ImagingAPI._fraction_near(arr, (1 << significant_bits) - 1)

    @staticmethod
    def _fraction_near(arr: np.ndarray, full_scale: int) -> float:
        """The fraction of ``arr``'s pixels at or near ``full_scale``."""
        # The smallest whole count at or above the fraction: the same pixels
        # as the fractional threshold, compared as integers. Against a float
        # numpy converts the whole frame first, several times the cost.
        near_max = math.ceil(full_scale * ImagingAPI._SATURATION_NEAR_MAX_FRACTION)
        return float(np.count_nonzero(arr >= near_max)) / arr.size

    # The saturation measure's counterpart: an image with essentially no
    # pixel above the dark floor carries no signal, and is recorded dark.
    # Field causes: an LED that did not light, a genuinely dark sample, and
    # an external camera consumer starving the feed so black frames are
    # delivered -- which the pixels cannot tell apart, so darkness is a fact
    # on the record and never chooses the frame. The metric is lit-pixel
    # COUNT, never mean/median -- a sparse fluorescence field (a few bright
    # cells on a 99%-black background) must pass, and a handful of hot
    # pixels must not fake signal (a 3.5 MP frame needs ~350 lit pixels).
    _DARK_FLOOR_FRACTION = 0.03  # pixel <= 3% of full scale carries no signal
    _DARK_MIN_LIT_FRACTION = 1e-4  # < 0.01% of pixels lit = dark frame

    @staticmethod
    def _lit_fraction(arr: np.ndarray | None, significant_bits: int) -> float:
        """Fraction of pixels above the dark-floor threshold.

        Measured against one frame's payload depth, not the container
        dtype -- the same depth rule as ``saturated_fraction``, and the same
        refusal of a depth no frame has. A sum is measured against one
        frame's depth too, so a sum whose total clears one frame's floor is
        lit.
        """
        image_utils.refuse_unusable_depth(significant_bits)
        if arr is None or arr.size == 0:
            return 0.0
        full_scale = (1 << significant_bits) - 1
        # The largest whole count at or below the fraction: the same pixels
        # as the fractional floor, compared as integers (see
        # ``saturated_fraction``).
        floor = math.floor(full_scale * ImagingAPI._DARK_FLOOR_FRACTION)
        return float(np.count_nonzero(arr > floor)) / arr.size

    def _get_image_impl(
        self,
        force_to_8bit: bool = True,
        timeout_s: float = 5.0,
        measure_saturation: bool = False,
        dark_floor_check: bool = False,
        sum_count: int = 1,
        sum_delay_s: float = 0.0,
        sum_iteration_callback: Callable[[SumProgress], None] | None = None,
        new_capture_timeout_s: float = 5.0,
        verify_chunk_targets: bool = False,
        judged: _Judged | None = None,
    ) -> np.ndarray | _NoFrame:
        """Grab and return an image from the camera.

        Waits for a frame the camera captures after the call. Multiple
        frames can be summed for noise reduction via sum_count.

        This is the ungated primitive: it does NOT wait for frame validity,
        so the returned frame may not reflect a just-changed gain, exposure,
        LED, or stage position. For any frame you will SAVE or MEASURE as
        truth, call capture_still, which drains the camera pipeline until
        the validity marker is GREEN before grabbing.

        Args:
            force_to_8bit: Convert 12-bit images to 8-bit output.
            timeout_s: Max seconds to wait for a valid frame.
            measure_saturation: Measure each kept frame's saturation, and a
                sum's total, the most saturated recorded
                (``_Grabbed.saturated_fraction``); a blown frame is kept
                like any other.
            dark_floor_check: Judge whether the kept image -- the frame, or
                a sum against one frame's depth -- has essentially no pixel
                above the dark floor (``_Grabbed.dark``); it is kept either
                way. Internal transport of the value
                capture_still derives from commanded LED state; the
                public capture_image never sets it (probes and diagnostics
                must see what the camera sees, dark or not).
            sum_count: Number of frames to sum for noise reduction.
            sum_delay_s: Delay in seconds between summed frames.
            sum_iteration_callback: Called after each summed frame with how
                far the sum has got (``SumProgress``).
            new_capture_timeout_s: Max seconds to wait for the new-capture
                grab (passed positionally to driver.grab_new_capture). The
                historical bare name `new_capture_timeout` claimed "ms" in
                docs while the value flowed unchanged into a seconds API;
                the unit-suffix rename closes the contract ambiguity.
            verify_chunk_targets: Reject frames whose per-frame chunk
                metadata (ChunkExposureTime / ChunkGain) does not match the
                most recently requested exposure / gain targets, retrying
                until a matching frame arrives or timeout_s expires. This is
                the deterministic backstop against saving a frame that was
                still exposing when the settings changed. No-op for cameras
                without chunk support or when no target is recorded (e.g.
                hardware auto-gain owns the value).
            judged: The capture's judgment of each frame (``_Judged``): a
                frame is passed over, before any other check, until one
                counts for every change it does not exclude, and when its
                bound passes the grab ends ``'no_fresh_frame'`` naming the
                change. None for the ungated grab, which judges nothing.

        Returns:
            numpy.ndarray | _NoFrame: The captured image, or the record of
                a grab that got none, which the caller raises once its own
                cleanup has run (``_NoFrame.error``). Nothing is raised or
                reported here.

                Shape is (H, W) 2D mono for mono-native cameras and
                (H, W, 3) RGB for color-native cameras. Probe
                `scope.capabilities.camera_is_color` to disambiguate.
                This method does NOT apply channel false-color -- apply
                at the display / encode boundary via
                `image_utils.mono_to_rgb_falsecolor(img, color)`.

                Dtype is uint8 when force_to_8bit=True, and for a single
                frame from an 8-bit camera; uint16 when force_to_8bit=False
                for 12/16-bit cameras (uint16 container holds the native bit
                width), and for a sum on every camera (its counts pass one
                frame's range). ``capture_still`` hands back the depth the
                frame carries (``CapturedStill.significant_bits``).
        """

        if not self._scope.camera_connected:
            return _NoFrame('removed', 'entry')

        # The first and last frames kept, for the capture's record, and a
        # sum's running total: each frame is added as it is kept, so a sum
        # holds one total and two frames whatever its count, never every
        # frame until the last.
        first: Frame | None = None
        last: Frame | None = None
        combined: np.ndarray | None = None
        # The most saturated of the kept frames, and of a sum's total once it
        # is whole, for the capture's record; None where the check was not
        # asked. Darkness is judged once, on the
        # image kept, after the loop.
        kept_saturation = 0.0 if measure_saturation else None
        # Arrival ordinal of the frame most recently taken into the sum; None
        # until the first one lands. Local by construction: a bound that
        # outlived one capture would reject the next capture's frames.
        earliest_seq = None
        timeout_ns = int(timeout_s * 1e9)
        for frame_index in range(sum_count):
            # Waiting for a sum's next frame is its own leg, for the log.
            leg = 'sum' if frame_index else 'grab'
            # Timed on the clock the frames' arrivals carry, so a give-up
            # line's wait and the last frame's age are on one clock.
            mark = _FeedMark.read(self._driver)
            stop_ns = mark.at_ns + timeout_ns

            while True:
                frame = self._driver.grab_new_capture(new_capture_timeout_s)
                if frame is not None:
                    self._frame_validity.count_frame(frame, by=Counter.GRAB)

                if frame is None:
                    # A camera that is gone will not deliver; don't retry for
                    # the whole timeout. The removal latch is set the moment a
                    # removal is seen; ``active`` is released later, off-thread,
                    # so it alone would miss a failure in between.
                    if not self._scope.camera_connected:
                        logger.error('[SCOPE API ] capture_image: camera disconnected')
                        return _NoFrame('removed', leg)
                    if host_clock.steady_ns() > stop_ns:
                        logger.error(
                            f'[SCOPE API ] capture_image timeout ({timeout_s:.1f}s) exceeded; '
                            f'{mark.account(self._driver)}'
                        )
                        return _NoFrame('no_frame', leg)
                    logger.debug('[SCOPE API ] capture_image grab failed, retrying')
                    time.sleep(0.05)
                    continue

                # A frame the one judgment does not count for some change was
                # exposed before that change reached it: the next frame is
                # taken, and every later check sees only a frame that counts.
                unmet = judged.unmet(self._frame_validity, frame) if judged is not None else None
                if unmet is not None:
                    source = unmet.change.source
                    if host_clock.steady_ns() > stop_ns:
                        logger.warning(
                            f'[SCOPE API ] capture_image: no frame counted for the {source} '
                            f'change within the grab bound (last frame seq={frame.seq}, '
                            f'{unmet.frames_after} frames after it, its count '
                            f'{unmet.change.rule.skip}) -- capture rejected. '
                            f'{mark.account(self._driver)}'
                        )
                        return _NoFrame('no_fresh_frame', leg, source=source)
                    logger.debug(
                        f'[SCOPE API ] capture_image: frame seq={frame.seq} does not count '
                        f'for the {source} change; waiting for the next'
                    )
                    continue

                if verify_chunk_targets:
                    # The frame must prove its own settings: its chunk
                    # exposure / gain must match the requested targets.
                    # Skip-count settling is a heuristic; a frame that
                    # started exposing before a long->short exposure change
                    # can arrive after the counter says valid, and saving it
                    # produces a saturated or mis-exposed image. Targets are
                    # set by the same thread that captures, so they are
                    # stable for the duration of this call -- a newer frame
                    # racing in here was exposed under the same settings and
                    # is equally acceptable.
                    stale_source = self._chunk_target_mismatch(frame.chunks)
                    if stale_source is not None:
                        if host_clock.steady_ns() > stop_ns:
                            chunks = frame.chunks or {}
                            chunk_key = self._frame_validity.CHUNK_KEY_FOR_SOURCE.get(stale_source)
                            logger.warning(
                                f'[SCOPE API ] capture_image: frame chunk for '
                                f'{stale_source} never matched the requested '
                                f'target within {timeout_s:.1f}s '
                                f'(chunk={chunks.get(chunk_key)}, '
                                f'target={self._frame_validity.target(stale_source)}) -- '
                                f'either the camera is still delivering frames '
                                f'exposed under the previous settings, or it '
                                f'clamped the requested value. Capture rejected. '
                                f'{mark.account(self._driver)}'
                            )
                            return _NoFrame('chunk_rejected', leg, source=stale_source)
                        logger.debug(
                            f'[SCOPE API ] capture_image: rejecting frame exposed '
                            f'under stale {stale_source}; waiting for a frame '
                            f'matching the requested value'
                        )
                        continue

                # Accept the frame. Each frame of a sum must be NEWER than the
                # one before it, judged by arrival ordinal: frame numbers only
                # go up, while wall time runs backwards across a DST fall-back,
                # an NTP correction or a host resume -- and a sum ordered on a
                # clock that jumped forward rejects every genuinely new frame
                # until it times out, losing the capture. The first frame of a
                # sum has nothing to be newer than.
                if earliest_seq is None or frame.seq > earliest_seq:
                    if first is None:
                        first = frame
                    last = frame
                    if sum_count > 1:
                        if combined is None:
                            combined = np.zeros_like(frame.image, dtype=np.uint32)
                        combined += frame.image
                    if measure_saturation:
                        # Against the frame's own payload depth, never the
                        # container dtype -- a 12-bit frame in a uint16
                        # container is blown at 4095, not 65535. A blown frame
                        # is kept like any other, a fact on the record that
                        # whoever took the capture tells (a run once per
                        # step, a still once).
                        kept_saturation = max(
                            kept_saturation,
                            self.saturated_fraction(frame.image, frame.significant_bits),
                        )
                    break

                # The expected path for a buffered camera, not a fault: the
                # driver returned the frame we already summed, so poll again.
                logger.debug(
                    f'[SCOPE API ] capture_image: frame {frame.seq} already summed '
                    f'(need > {earliest_seq}); waiting for the next arrival'
                )

                # Timestamp not met -- check timeout then retry
                if host_clock.steady_ns() > stop_ns:
                    logger.error(
                        f'[SCOPE API ] capture_image timeout ({timeout_s:.1f}s) exceeded; '
                        f'{mark.account(self._driver)}'
                    )
                    return _NoFrame('no_frame', leg)
                time.sleep(0.05)

            if sum_count > 1:
                earliest_seq = frame.seq
                if sum_iteration_callback is not None:
                    sum_iteration_callback(SumProgress(kept=frame_index + 1, of=sum_count))

                time.sleep(sum_delay_s)

        # Chain via a local variable instead of self.image_buffer. The old
        # field was a permanent shadow copy of the latest capture_image result,
        # only ever read by capture_image itself -- shadow state that pinned a
        # frame indefinitely between calls. The _state_lock around per-write
        # didn't actually serialize concurrent capture_image calls anyway (chained
        # writes from different threads could still interleave).
        # The depth the frames were delivered at, carried by the frames
        # themselves: with the count, it is the sum's whole account.
        frame_bits = first.significant_bits
        white_bits = first.white_bits
        with self._state_lock:
            self._last_frame_summing = (sum_count, frame_bits, white_bits)

        if sum_count == 1:
            image = first.image
        else:
            # A sum is stored in a 16-bit container on every camera, an 8-bit
            # one included: its counts pass any one frame's range, and the
            # container is where they saturate.
            container_max = np.iinfo(np.uint16).max
            image = np.minimum(combined, container_max).astype(np.uint16)
            if measure_saturation:
                # Frames none of which is near its own full scale can still
                # total past the container, and those pixels lost counts as a
                # blown frame's did.
                kept_saturation = max(
                    kept_saturation,
                    self._fraction_near(
                        image, image_utils.summed_full_scale(sum_count, frame_bits)
                    ),
                )

        # The caller declared illumination ON: whether the image kept carries
        # any signal is a fact for its record, judged before the scale bar's
        # white is drawn on it. A sum is judged as summed, against one
        # frame's white, so a dim sample summed for its signal is lit
        # once its total clears the floor. Darkness says nothing about the
        # LED -- only tracked illumination state does -- so it chooses no
        # frame; whoever took the capture tells it, as a blown frame.
        kept_dark = None
        if dark_floor_check:
            lit = self._lit_fraction(first.image if sum_count == 1 else combined, white_bits)
            kept_dark = lit < self._DARK_MIN_LIT_FRACTION
            if kept_dark:
                logger.debug(
                    f'[SCOPE API ] capture_image: kept a dark image -- {lit:.6f} of '
                    f"pixels above {self._DARK_FLOOR_FRACTION:.0%} of one frame's "
                    f'white (minimum {self._DARK_MIN_LIT_FRACTION}) with illumination '
                    f'expected ON'
                )

        need_8bit = force_to_8bit and image.dtype != np.uint8

        # A sum carries the bits it can reach; a single frame carries the
        # camera's native payload depth. The scale bar's white value follows
        # that depth so the bar is full white in the file, and the 8-bit
        # rendering scales a frame and a sum alike against one
        # frame's white -- a sum is rendered brighter, which is what summing
        # is for.
        image = self._draw_scale_bar(
            image, frames_summed=sum_count, frame_bits=frame_bits, white_bits=white_bits
        )

        if need_8bit:
            image = image_utils.convert_sum_to_8bit(
                image, sum_count, frame_bits, white_bits=white_bits
            )

        # Read-only whichever path made it, as the camera's own frame is: the
        # capture's image is the instrument's account, not a scratch buffer.
        image.flags.writeable = False
        return _Grabbed(
            image=image,
            frame=last,
            earliest=first,
            saturated_fraction=kept_saturation,
            dark=kept_dark,
        )

    @api(in_process=True)
    def judge_frame(self, frame: Frame) -> tuple[Judgment, ...]:
        """Whether ``frame`` counts for each source's last change, as a capture waits on it.

        Asked of every change
        recorded so far (gain, exposure, black level, LED, a move, ...), by
        each change's source's count (``capabilities.frame_rules``): a
        capture's record carries it for the frame it returns, and a frame
        listener can ask it of any frame it receives. Each ``Judgment``
        carries the change it was judged against: the last frame the driver
        had been handed when it was recorded, when it was recorded, its rule,
        the frames it needed and who counted them, and for a move when its
        axis settled.

        Args:
            frame: A frame the camera delivered (a frame listener's ``Frame``).

        Returns:
            One ``Judgment`` per source with a recorded change: whether
            ``frame`` counts for it (``counts``), and the facts that decided
            it.

        Raises:
            Nothing.
        """
        return self._frame_validity.judgments(frame)

    @api(in_process=True)
    def recorded_changes(self) -> dict[FrameValiditySource, Change]:
        """Each source's last recorded change, settled or not, by source.

        What a frame is judged against (``judge_frame``): when the change was
        recorded, the last frame the driver had been handed then, its rule,
        and for a move when its axis settled. A change stays its source's until the
        next one replaces it.

        Raises:
            Nothing.
        """
        return self._frame_validity.changes()

    @api(in_process=True, engineering=True, admitted_by=(Admission.GUARDED_WRITE,))
    @contextlib.contextmanager
    def held_frame_rules(self, record: dict) -> Iterator[None]:
        """Judge the changes recorded inside the ``with`` block by counts not yet on disk.

        Use as ``with scope.imaging.held_frame_rules(record): ...``. The
        rules are built from ``record`` as bring-up builds them from the
        camera's timing record file (``capabilities.frame_rules``), and are
        handed to the gate for the block: each change recorded inside it
        waits its held count. When the block ends, however it ends, the
        installation's rules are back, and each change recorded after it
        waits the installation's count. A change keeps the rule it was
        recorded under, on either side. For a characterization's verify
        phase, which captures under the counts it just measured before they
        are saved; ``capabilities.frame_rules`` still publishes the
        installation's.

        Args:
            record: A camera timing record, schema 3, checked as a timing
                file is when the scope comes up.

        Raises:
            ArgumentRefusedError: ``'wrong_kind'``, a record this release
                cannot take as measured; nothing was held.
            ControlSessionRefusedError: ``'control_session_held'``, a control
                session is held by someone else; nothing was held.
        """
        try:
            if not isinstance(record, dict):
                raise ValueError('not a dictionary')
            FrameValidity.check_timing_record(record)
        except ValueError as refused:
            raise ArgumentRefusedError(
                'wrong_kind',
                argument='record',
                value=record,
                takes=f'a camera timing record this release reads ({refused})',
            ) from refused
        rules = FrameValidity.rules_from_record(record)
        with a_guarded_write(self._scope._activity_claim):
            self._frame_validity.use_rules(rules)
        try:
            yield
        finally:
            self._frame_validity.use_rules(self._scope.capabilities.frame_rules)

    @api(in_process=True, engineering=True, admitted_by=(Admission.LANE_CALL,))
    def capture_image(
        self,
        force_to_8bit: bool = True,
        timeout_s: float = 5.0,
        frames_summed: int = 1,
        sum_delay_s: float = 0.0,
        sum_iteration_callback: Callable[[SumProgress], None] | None = None,
        new_capture_timeout_s: float = 5.0,
        verify_chunk_targets: bool = False,
    ) -> np.ndarray:
        """Grab and return an image from the camera -- the UNGATED primitive.

        It judges nothing of the frame's pixels: liveness probes and
        diagnostics see what the camera sees. For any frame you will SAVE or MEASURE as
        truth, call capture_still, which drains the camera pipeline until
        the validity marker is GREEN and records the frame's saturation and,
        while a channel is lit, its darkness.

        Explicit parameters, never a **kwargs forward: the signature is a
        pinned contract (introspected by tests), and a silent kwarg
        pass-through would re-open the door this split closed.

        It waits for a frame the camera captures after the call; the last
        buffered frame is ``buffered_image``'s. The grab is one command
        on the camera's lane, waited for. It does not wait for frame validity,
        so the frame may not reflect a just-changed gain, exposure, LED or
        stage position.

        A ``frames_summed`` above 100 (``SUM_COUNT_RANGE``) sums 100 frames, and
        the grab, once taken, reports one ``'value_clamped'`` notice.

        Args:
            force_to_8bit: True for an 8-bit image; False for the camera's
                own depth, in a uint16 array for a 12- or 16-bit camera.
            timeout_s: Seconds to wait for a frame.
            frames_summed: Frames summed into the image, for noise reduction; a
                sum's array is uint16.
            sum_delay_s: Seconds between summed frames.
            sum_iteration_callback: Called after each summed frame with how
                far the sum has got (``SumProgress``), on the camera's lane.
            new_capture_timeout_s: Seconds to wait for the new frame.
            verify_chunk_targets: Pass over frames whose own record of
                exposure and gain (the camera's chunk data) differs from the
                last values asked for, until one matches or ``timeout_s``
                passes; no effect on a camera without chunk data, or while
                hardware auto-gain owns the values.

        Returns:
            The image: (H, W) for a mono camera, (H, W, 3) for a color one,
            with no channel's false color applied.

        Raises:
            ArgumentRefusedError: ``'out_of_range'``, ``frames_summed`` is not a
                whole number of at least 1; ``'not_a_number'`` or
                ``'out_of_range'``, a time is not a wait from 0 to 30 days, or
                the wait for every frame of the sum together is longer.
                Nothing reached the camera.
            CaptureFailedError: ``'no_frame'``, no frame within the timeouts;
                ``'chunk_rejected'``, frames came but none at the ``setting``
                asked (``verify_chunk_targets``).
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, absent at the call or removed during the grab.
        """
        refuse_unless_count(frames_summed, 'frames_summed')
        asked_sum, sum_count = frames_summed, self._sum_held_to_range(frames_summed)
        for name, value in (
            ('timeout_s', timeout_s),
            ('sum_delay_s', sum_delay_s),
            ('new_capture_timeout_s', new_capture_timeout_s),
        ):
            refuse_unless_wait_s(value, name)
        # A liveness bound, not a budget: each frame of a sum may wait out its
        # timeout window and then its last grab's own wait, plus its delay.
        wait_s = self._CAPTURE_WAIT_TIMEOUT_S + sum_count * (
            timeout_s + new_capture_timeout_s + sum_delay_s
        )
        # Each time in range, a long sum can still make a wait no host holds.
        refuse_unless_wait_s(wait_s, 'The wait for every frame of the sum')
        grabbed = self._camera._dispatch_camera(
            self._get_image_impl,
            'capture_image',
            kwargs={
                'force_to_8bit': force_to_8bit,
                'timeout_s': timeout_s,
                'sum_count': sum_count,
                'sum_delay_s': sum_delay_s,
                'sum_iteration_callback': sum_iteration_callback,
                'new_capture_timeout_s': new_capture_timeout_s,
                'verify_chunk_targets': verify_chunk_targets,
            },
            timeout_s=wait_s,
        )
        if isinstance(grabbed, _NoFrame):
            raise grabbed.error('capture_image')
        self._tell_clamped_sum(asked_sum, sum_count)
        return grabbed.image

    def buffered_image(
        self,
        force_to_8bit: bool = True,
        out_8bit: np.ndarray | None = None,
        unless_seq: int | None = None,
        stride: int = 1,
    ) -> tuple:
        """Grab the latest buffered frame from the camera without forcing a new capture.

        Copy budget (per frame):
          - grab(): 0 copies (returns the read-only stored frame)
          - add_scale_bar(): 1 copy when the bar is drawn (the stored frame
            is shared with every other consumer and is never written)
          - convert_to_8bit(): 1 copy (LUT indexing creates new array),
            or 0 fresh allocations when the caller supplies out_8bit.
          - Total without the bar: 0 copies (8-bit) or 1 copy (12-bit with
            force_to_8bit); the bar adds 1
          The caller adds 1 more copy via tobytes() for GPU blit.

        Args:
            force_to_8bit: Convert 12-bit images to 8-bit output.
            out_8bit: Optional caller-owned (H, W) uint8 buffer reused as the
                12->8 LUT destination, avoiding a fresh per-frame allocation
                on the 30 fps preview path. Each caller must supply its OWN
                buffer (the preview thread and the histogram run on different
                threads); a None / mismatched buffer falls back to a fresh
                allocation. The returned array is the buffer itself when used,
                so the caller must copy (e.g. tobytes()) before the next call
                overwrites it.
            unless_seq: The ``seq`` of the frame the caller already has. When
                the buffer still holds that frame, nothing is drawn or
                converted: a poll faster than the camera delivers costs no
                conversion.
            stride: Take every ``stride``-th pixel of every ``stride``-th
                row, 1 or more. A read with a stride above 1 samples the
                raw frame and converts only the sample, and draws no scale
                bar, whose size would be wrong on a sample: the pixels are
                the image's own.

        Returns:
            tuple: (image, frame) where image is numpy.ndarray and frame is
                   the store's record of the frame it was read from
                   (``Frame``: its ``seq``, ``stored`` count and
                   ``arrived_ns`` among it), the same record for every read
                   of one frame; (None, frame) when the buffered frame is
                   ``unless_seq``'s; or (None, None) if unavailable.
                   Per the Sentinel-return contract: `if image is None: ...`.

        Raises:
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``,
                a ``stride`` that is not a whole number of at least 1, as
                ``refuse_unless_count`` judges a count.
            ConfigurationDefectError: ``'scope_not_composed'``, a read with
                no stride when no session has bound this scope, so it has
                no scale-bar setting to read.
        """
        refuse_unless_count(stride, 'stride')
        if not self._scope.camera_connected:
            return None, None

        frame = self._driver.grab()
        if frame is None:
            return None, None
        if frame.seq == unless_seq:
            return None, frame
        tmp = frame.image

        if stride > 1:
            tmp = tmp[::stride, ::stride]
        else:
            tmp = self._draw_scale_bar(
                tmp,
                frames_summed=1,
                frame_bits=frame.significant_bits,
                white_bits=frame.white_bits,
            )

        if force_to_8bit and tmp.dtype != np.uint8:
            tmp = image_utils.convert_to_8bit(
                tmp, frame.significant_bits, out=out_8bit, white_bits=frame.white_bits
            )

        return tmp, frame

    @api
    @property
    def histogram(self) -> FrameHistogram | None:
        """The newest buffered frame's histogram, for a window to draw; no camera read.

        Every fourth pixel of every fourth row, converted to 8 bits as the
        live picture is and with no scale bar, counted in 128 equal bins over
        0-255, two 8-bit values to a bin. Binned at
        each read; whether to read it, and how to draw the counts, are the
        window's.

        Returns:
            FrameHistogram | None: The counts and the frame binned; None with
                no camera, or no frame stored yet.

        Raises:
            FrameDepthError: ``'frame_depth_exceeded'``, the frame holds a
                value above the significant bits it states, so it cannot be
                converted; a fault in what wrote it.
        """
        sample, frame = self.buffered_image(force_to_8bit=True, stride=HISTOGRAM_STRIDE)
        if sample is None:
            return None
        counts, _edges = np.histogram(sample, bins=HISTOGRAM_BINS, range=(0, 256))
        return FrameHistogram(counts=tuple(int(n) for n in counts), frame_seq=frame.seq)

    @api(reads=True)
    def frame_measures(self, focus_score: bool = False) -> FrameMeasures | None:
        """The newest buffered frame's statistics and focus score, for a window to show; no camera read.

        The statistics are of the pixels ``histogram`` counts: every fourth
        pixel of every fourth row, converted to 8 bits as the live picture is
        and with no scale bar. The focus score is autofocus's own, of every
        pixel of the frame's center quarter, and costs several times the
        statistics, so it is worked out only when asked for. Measured at each
        read; how often to read it is the window's.

        Args:
            focus_score: Whether to work out the focus score too.

        Returns:
            FrameMeasures | None: The measures and the frame they are of;
                None with no camera, or no frame stored yet.

        Raises:
            FrameDepthError: ``'frame_depth_exceeded'``, the frame holds a
                value above the significant bits it states, so it cannot be
                converted; a fault in what wrote it.
        """
        sample, frame = self.buffered_image(force_to_8bit=True, stride=HISTOGRAM_STRIDE)
        if sample is None:
            return None
        score = self._live_focus_score(frame) if focus_score else None
        return FrameMeasures(
            statistics=image_utils.image_statistics(sample),
            focus_score=score,
            frame_seq=frame.seq,
        )

    @staticmethod
    def _live_focus_score(frame: Frame) -> float | None:
        """Autofocus's score of a live frame, None where its center shows nothing."""
        # Cropped before it is converted: the same pixels as autofocus's own
        # crop of a converted frame, without converting the rest. Kept out of
        # the autofocus log, which records what a sweep scored.
        center = autofocus_functions.scored_region(frame.image)
        if center.dtype != np.uint8:
            center = image_utils.convert_to_8bit(
                center, frame.significant_bits, white_bits=frame.white_bits
            )
        score = float(autofocus_functions.focus_function(center, skip_score_logging=True))
        return None if math.isnan(score) else score

    @api
    @property
    def significant_bits(self) -> int:
        """The depth of the frames the camera delivers now, in bits.

        12 for a 12-bit pixel format, 8 for an 8-bit one; 14 for a 12-bit
        2x2 on a camera whose sensor averages the four pixels (an IDS
        U3-34L), delivered as their sum. It follows
        ``CameraAPI.set_image_mode``, answered from the pixel format the camera last
        reported or took, with no camera read. A frame states its own
        (``Frame.significant_bits``), and so does a summed still
        (``CapturedStill.significant_bits``). The depth a full-depth image
        mode keeps is ``capabilities.camera_full_depth_bits``.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, the scope has no
                camera connected, so no frames have a depth.
        """
        if not self._scope.camera_connected:
            raise _camera_not_connected('significant_bits')
        driver = self._driver
        # The held format through the driver's own depth rule, never a live
        # read: a transient format-read failure once made a 12-bit camera
        # report 16 here, so a blown frame passed the saturation check at 0%
        # and files were stamped at the wrong depth. The driver's rule keeps
        # a constant-depth camera (the FX2) its own answer.
        return driver.delivered_significant_bits(self._camera.pixel_format)

    # --- Streaming control ---
    @api(admitted_by=(Admission.LANE_CALL,))
    def enable_streaming(self) -> None:
        """Start the camera's live feed, and wait.

        The scope's bring-up starts the feed; this restarts one that was
        stopped (``disable_streaming``) and leaves one already running as it
        is. A start the camera does not take with the device still present
        raises its fault (``CameraStreamStartFailedError``, with the camera
        library's words), the camera left connected and not streaming; a
        later call tries again. The start is one command on the camera's
        lane, waited for up to 30 s, since a start has been measured near
        11 s on a Pylon body.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected or one the start finds removed.
            CameraStreamStartFailedError: the camera did not take the start
                with the device still present; the camera is left connected
                and not streaming.
        """
        return self._camera._dispatch_camera(
            self._enable_streaming_impl,
            'enable_streaming',
            timeout_s=self._camera._CAMERA_GEOMETRY_TIMEOUT_S,
        )

    def _enable_streaming_impl(self) -> None:
        driver = self._driver
        if driver is None:
            return
        # open_and_start reports whether it just fired the one-time start;
        # the restart poll runs only when the gate was ALREADY open (a feed
        # deliberately stopped earlier). This keeps the two ensure-running
        # mechanisms from stacking: a just-attempted start that failed is
        # not immediately retried against the same failed device.
        if not driver.open_and_start() and not driver.is_grabbing():
            driver.start_grabbing()

    @api(admitted_by=(Admission.LANE_CALL,))
    def disable_streaming(self) -> None:
        """Stop camera streaming, and wait.

        After this, ``ScopeSession.capture_still`` is refused
        ``'camera_not_streaming'`` until ``enable_streaming``. Satisfied with
        no camera connected: nothing is streaming. Dispatched as
        ``enable_streaming`` is.

        Raises:
            CameraStreamStopFailedError: the camera did not take the stop
                with the device still present: it may still be acquiring.
                The stop was asked for, so the stream is no longer watched,
                and this raise is the failure's one report, never told
                again as a stall.
        """
        return self._camera._dispatch_camera(
            self._disable_streaming_impl,
            'disable_streaming',
            timeout_s=self._camera._CAMERA_GEOMETRY_TIMEOUT_S,
            satisfied_when_absent=None,
        )

    def _disable_streaming_impl(self) -> None:
        driver = self._driver
        if driver is None:
            return
        driver.stop_grabbing()

    @api(reads=True)
    def read_streaming(self) -> bool:
        """Whether the camera is currently acquiring frames.

        Asked of the camera's driver now, not queued behind camera
        commands: while a binning or frame-size write restarts the feed,
        it answers False until the restart ends. False when no
        camera is attached, or one its driver declared removed.

        Raises:
            CameraReadFailedError: The camera did not answer its grab state,
                a camera pulled during the read included; the next ask of a
                pulled camera answers False.
        """
        driver = self._driver
        if driver is None:
            return False
        return driver.is_grabbing()

    def read_streaming_once_settled(self) -> bool:
        """Whether the camera is acquiring once the camera commands queued ahead have run.

        A consult seam for a gate that must not refuse a camera mid-way
        through a change: a frame-size or binning change stops the grab and
        starts it again on the camera lane, so the direct read says "not
        grabbing" for its length. The direct read answers first; only when
        it says "not grabbing" is the question put on the lane, behind what
        is queued, so a streaming camera costs nothing. The lane read
        changes nothing a holder depends on, so it is admitted whatever
        holds the scope (``CameraAPI._read_on_lane``). False when no camera
        is attached.

        Raises:
            CameraReadFailedError: The camera did not answer its grab state.
            HardwareCommandRefusedError: ``'scope_disconnected'``, the lane
                closed as the question was put.
            LaneCallStillRunningError: ``'call_overran'``, the camera work
                ahead is stuck, or the read ran past the restore's bound,
                170 s.
        """
        if self.read_streaming():
            return True
        return self._camera._read_on_lane(
            self.read_streaming, 'read_streaming_once_settled', satisfied_when_absent=False
        )

    # --- Operation flags ---
    @property
    def is_focusing(self) -> bool:
        """True while the microscope is running autofocus.

        Internal coordination flag -- set and read by the autofocus
        machinery and not part of the L2 API surface (clients read the
        session's run-state derivations).

        Returns:
            bool: True if an autofocus run is in progress.
        """
        return self._focusing_event.is_set()

    @is_focusing.setter
    def is_focusing(self, value: bool) -> None:
        """Set the autofocus-in-progress flag.

        Internal coordination flag -- set and read by the autofocus
        machinery and not part of the L2 API surface (clients read the
        session's run-state derivations).
        """
        if value:
            self._focusing_event.set()
        else:
            self._focusing_event.clear()

    @api(in_process=True, engineering=True)
    @property
    def last_capture_info(self) -> dict | None:
        """How the most recent capture on this scope waited, frame or not.

        What a capture leaves whether or not it returned a frame: the
        protocol file writer's log line, the manual still's retake bound
        and a measure of the hold and drain read it.
        What a frame is -- its exposure and gain and where each came from,
        its auto-gain outcome, its judgments -- is its ``FrameRecord``,
        handed back with it (``capture_still``), never this slot.

        Returns:
            dict | None: ``{'hold_ms', 'drained', 'rechecks', 'deadline_s',
                'n_entry', 'active_s'}`` for the latest capture past its
                call, whether it returned a frame or raised why it got none;
                None before the first. A capture refused at its call (no
                camera, or one not streaming) records nothing, so read this
                only after a capture that returned or raised
                ``CaptureFailedError``. Why a capture got no frame is what it
                raised, never this record. The next capture replaces it.

        Raises:
            Nothing.
        """
        with self._state_lock:
            return dict(self._last_capture_info) if self._last_capture_info else None

    # --- Scale bar ---
    @api(in_process=True)
    def pixels_with_scale_bar(self, frame: Frame) -> np.ndarray:
        """``frame``'s pixels with the scale bar drawn, as a capture of it would carry it.

        The bar a capture of the frame draws, in the same place, length, text
        and black or white, at the frame's own depth: a window that shows the
        bar calls it as it uploads a new live frame and draws the result
        through its levels and color as it would the frame. When
        ``session.scale_bar_enabled`` is False, or no objective is known, or
        no pixel size, it is the frame's own pixels (``frame.image``). Either
        way the result is read-only, and the frame is never written. The
        bar's length is for the camera's binning at the call.

        Args:
            frame: A frame the camera delivered, as a frame listener is
                given it.

        Raises:
            ConfigurationDefectError: ``'scope_not_composed'``, no session
                has bound this scope, so it has no scale-bar setting to read.
        """
        return self._draw_scale_bar(
            frame.image,
            frames_summed=1,
            frame_bits=frame.significant_bits,
            white_bits=frame.white_bits,
        )

    def _draw_scale_bar(
        self, image: np.ndarray, *, frames_summed: int, frame_bits: int, white_bits: int
    ) -> np.ndarray:
        """``image`` with the scale bar drawn when the setting asks and the objective is known.

        The one drawing of a frame's bar, for a capture, the buffered read and
        a window's live frame; ``image`` itself when no bar is drawn.

        Raises:
            ConfigurationDefectError: ``'scope_not_composed'``, as
                ``read_setting``.
        """
        objective = self._scope.runtime_state.get_current_objective()
        if not self._resolve_use_scale_bar(
            self._scope.read_setting('scale_bar.enabled'), objective
        ):
            return image
        return image_utils.add_scale_bar(
            image=image,
            objective=objective,
            binning_size=self._camera.binning,
            frames_summed=frames_summed,
            frame_bits=frame_bits,
            white_bits=white_bits,
            capabilities=self._scope.capabilities,
        )

    def _resolve_use_scale_bar(self, enabled: bool, objective) -> bool:
        """Whether to draw the scale bar, loud once when it cannot be drawn.

        The no-objective skip is by design -- without an objective there is
        no pixel size, and a bar of invented length is a false measurement
        claim -- but a user who ENABLED the bar deserves one log line saying
        why it is not appearing. Latched once per no-objective episode
        because the callers run per displayed frame.
        """
        if objective is not None:
            self._scale_bar_objective_skip_logged = False
            return enabled
        if enabled and not self._scale_bar_objective_skip_logged:
            self._scale_bar_objective_skip_logged = True
            logger.warning(
                '[SCOPE API ] Scale bar is enabled but the objective in the '
                'light path is unknown; skipping the bar until it is known.'
            )
        return False

    # --- Camera diagnostics (live in-flight only; data source = DiagnosticsAPI) ---
    def _log_camera_temps(self) -> None:
        """Emit one INFO line per camera temperature sensor.

        No-op when no camera is connected. Called once on startup and
        periodically by ``start_camera_temp_logging``. Reads temperatures
        through `scope.diagnostics.read_camera_temperatures_degc` -- the canonical
        camera-temp probe (cold probes live on DiagnosticsAPI).

        Raises:
            HardwareError: The read failed. On the first sample and on each
                tick the session's scheduler reports it and keeps the schedule.
        """
        temps = self._scope.diagnostics.read_camera_temperatures_degc()
        if temps is None:
            return
        for source, temp in temps.items():
            logger.info(f'[CAM Class ] Camera {source} Temperature : {temp:.2f} degC')

    def start_camera_temp_logging(
        self,
        schedule_interval_fn: Callable[[Callable[..., None], float], object],
        unschedule_fn: Callable[[object], None],
        *,
        schedule_once_fn: Callable[[Callable[[], None], float], object],
        interval_s: float = 14400.0,
    ) -> None:
        """Own the periodic camera-temp logging schedule.

        Internal metrics scheduling -- not part of the L2 API surface
        (clients read ``read_camera_temperatures_degc`` and schedule their
        own logging).

        Was previously a Clock.schedule_interval registered by the App
        and stored as a fresh attribute on the MainDisplay widget -- if
        MainDisplay was ever recreated (LS850/LS620 scope swap), the
        Clock event became orphaned and continued logging temps from a
        now-disconnected camera.

        Args:
            schedule_interval_fn: Callable matching ``Clock.schedule_interval(func, interval)``.
                Passed in so this module stays GUI-agnostic.
            unschedule_fn: Callable matching ``Clock.unschedule(event)``,
                used by ``stop_camera_temp_logging``.
            schedule_once_fn: The scheduler's ``schedule_once``, which takes
                the immediate sample on the scheduler's thread.
            interval_s: Seconds between log emissions; default 4 hours.
        """
        # Defensive: if a previous logger is already running, stop it
        # before starting a new one (idempotent -- safe to call repeatedly).
        # No unschedule_fn arg: the OLD event must be cancelled with the
        # scheduler it was registered on (the stored fn), not the one
        # being handed in for the new schedule.
        if getattr(self, '_camera_temp_event', None) is not None:
            self.stop_camera_temp_logging()

        self._camera_temp_unschedule_fn = unschedule_fn
        # One immediate sample, on the scheduler's thread like every tick: the
        # caller is the host bringing metrics up -- the GUI's main thread at
        # start -- which must not wait on the camera's lane for it, and a
        # failed read is reported by the scheduler, as a tick's is.
        schedule_once_fn(self._log_camera_temps, 0)

        def _tick(_dt=0):
            # camera_connected is an instantaneous poll and a False can be
            # transient (a single flaky connectivity query), so the tick
            # skips the sample (_log_camera_temps guards internally) but
            # STAYS SCHEDULED -- self-unscheduling here permanently ended
            # temperature logging for the rest of a multi-day soak on one
            # transient False. Teardown belongs to the explicit owners:
            # stop_camera_temp_logging via the metrics logger stop and the
            # scope-swap path.
            self._log_camera_temps()

        self._camera_temp_event = schedule_interval_fn(_tick, interval_s)
        logger.info(f'[SCOPE API ] start_camera_temp_logging: interval={interval_s}s')

    def stop_camera_temp_logging(self, unschedule_fn=None) -> None:
        """Cancel the periodic camera-temp logger if active.

        Internal metrics scheduling -- pair of
        ``start_camera_temp_logging``; not part of the L2 API surface.

        Idempotent -- safe to call when no logger is running. The
        unschedule_fn arg is optional; falls back to the function passed
        at start_camera_temp_logging time.
        """
        ev = getattr(self, '_camera_temp_event', None)
        if ev is None:
            return
        try:
            (unschedule_fn or self._camera_temp_unschedule_fn)(ev)
        except Exception as e:
            logger.warning(f'[SCOPE API ] stop_camera_temp_logging unschedule failed: {e}')
        self._camera_temp_event = None

    # --- Stream check ---
    # How often the stream check looks at the frame count. Well inside the
    # shortest stall bound (video_cadence.STALL_FLOOR_S), so a stall is seen
    # within a second of the bound passing.
    _STREAM_CHECK_INTERVAL_S = 1.0
    # A camera stop is told as slow past the camera's maximum exposure by
    # this much: the stalled stops of 1.1.0 daA3840s took 11.0-11.7 s at
    # 15-134 ms exposure, and healthy stops at most 0.61 s
    # (PERFORMANCE_BUDGETS.md, camera_stop_s).
    _SLOW_STOP_MARGIN_S = 5.0

    def start_stream_check(self, scheduler: Scheduler) -> None:
        """Watch the camera stream, and report a stall when frames stop arriving.

        A camera can stall without being removed: it stays connected and
        grabbing and no frame arrives. Nobody is waiting on the stream then,
        so the imaging API watches its own frame count on the session's
        scheduler, in every host, and reports ``CameraStreamStalledError``
        unsolicited once per stall. A stall is the count standing still
        while the camera is connected and its grab is wanted (the driver's
        ``grab_wanted``, which a grab that stopped on its own keeps), for ten
        times the longest exposure the camera may be using
        (``longest_exposure_ms``, the sensor's maximum while the exposure is
        unknown) and never less than 5 s (``prologue_stall_threshold_s``).
        A stop someone asked for -- a
        frame-size, format or binning change restarts it -- starts the watch
        again from the next frame.

        Internal scheduling -- the session arms it at bring-up and the
        scope's disconnect stops it; not part of the L2 API surface.

        Args:
            scheduler: The session's scheduler (``schedule_interval`` /
                ``unschedule``).
        """
        self.stop_stream_check()
        self._stream_check_scheduler = scheduler
        self._stream_watch = None
        self._stream_stall_reported = False
        self._stream_check_handle = scheduler.schedule_interval(
            self._check_stream, self._STREAM_CHECK_INTERVAL_S
        )

    def stop_stream_check(self) -> None:
        """Stop the stream check. Idempotent.

        Internal scheduling -- pair of ``start_stream_check``, called by the
        scope's disconnect; not part of the L2 API surface.
        """
        handle = self._stream_check_handle
        self._stream_check_handle = None
        if handle is not None:
            self._stream_check_scheduler.unschedule(handle)

    @api
    @property
    def delivered_rate(self) -> DeliveredRate:
        """Read the rate the camera delivered frames, and their bytes on the link.

        Measured once a second over the second before, from the frames the
        camera delivered, so it is the camera's rate whether a display is
        drawing, paused or absent. It reads 0, never the last rate seen,
        when the newest measurement is over 2 s old (the camera stopped
        streaming or was disconnected), and before the first measurement
        after the feed starts.

        Returns:
            DeliveredRate: Frames and link bytes per second; both 0 when
                nothing was delivered in the last window.

        Raises:
            Nothing.
        """
        published = self._delivered_rate
        if published is None:
            return NOT_DELIVERING
        rate, measured_at = published
        if time.monotonic() - measured_at > 2 * self._STREAM_CHECK_INTERVAL_S:
            return NOT_DELIVERING
        return rate

    def wait_for_delivered_rate(self, wait_s: float) -> DeliveredRate:
        """Read the delivered rate, waiting up to ``wait_s`` for one to be measured.

        A stream that has just started has no window measured yet: the rate
        is measured over the stream check's 1 s ticks, so the first one is
        published up to two ticks after the stream starts, and
        ``delivered_rate`` reads 0 until then. A caller that needs the
        rate, not the absence of one, waits here for it.

        In-process: it blocks the caller's thread.

        Args:
            wait_s: The longest to wait, in seconds.

        Returns:
            DeliveredRate: The rate as ``delivered_rate`` answers it once
                one is measured; ``NOT_DELIVERING`` when none is measured
                within ``wait_s``.

        Raises:
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``,
                ``wait_s`` is not a wait every host can hold.
        """
        refuse_unless_wait_s(wait_s, 'The wait for a measured delivered rate')
        deadline = time.monotonic() + wait_s
        with self._delivered_rate_published:
            while True:
                rate = self.delivered_rate
                remaining = deadline - time.monotonic()
                if rate.frame_rate_fps > 0 or remaining <= 0:
                    return rate
                self._delivered_rate_published.wait(remaining)

    def _sample_delivery(self, streaming: bool) -> None:
        """Take the delivered rate over the window since the last reading."""
        driver = self._driver
        if not streaming or driver is None:
            # Nothing is delivered by design; the next window starts from the
            # stream's next reading.
            self._delivery_reading = None
            self._delivered_rate = None
            return
        now = time.monotonic()
        frames, wire_bytes = driver.delivered_counts
        previous = self._delivery_reading
        if (
            previous is not None
            and frames >= previous[0]
            and now - previous[2] < self._STREAM_CHECK_INTERVAL_S / 2
        ):
            # The scheduler ran this check again straight after the last one;
            # the window is measured from the earlier reading, over a full tick.
            return
        self._delivery_reading = (frames, wire_bytes, now)
        if previous is None or frames < previous[0]:
            # The first reading, or a rebuilt handler (a reconnect, a driver
            # swap) whose count started again from 0: no window yet.
            return
        interval_s = now - previous[2]
        with self._delivered_rate_published:
            self._delivered_rate = (
                DeliveredRate(
                    frame_rate_fps=(frames - previous[0]) / interval_s,
                    bytes_per_s=(wire_bytes - previous[1]) / interval_s,
                ),
                now,
            )
            self._delivered_rate_published.notify_all()

    def _check_stream(self) -> None:
        # The grab the driver wants, not the SDK's grab state: the watch asks
        # the camera nothing, so it never waits out a grab stop that holds the
        # SDK's lock, and a read that fails cannot blind it or report itself
        # every second. A grab that is wanted and not running stopped when
        # nobody asked, and is watched as a stall like a grab that delivers
        # nothing; a stop someone asked for is not wanted.
        driver = self._driver
        self._judge_stop(driver)
        streaming = self._scope.camera_connected and driver is not None and driver.grab_wanted
        self._sample_delivery(streaming)
        if not streaming:
            # A camera that is not streaming delivers nothing by design; the
            # watch starts again from the stream's next frame.
            self._stream_watch = None
            self._stream_watch_bound_s = None
            self._stream_stall_reported = False
            return
        self._camera._resume_after_a_run_of_stills()
        failed_restart = driver.failed_restart
        if failed_restart is not None:
            # A restart after a configuration write that did not take: told
            # once, in the start's own words, as this stream's report, so it is
            # never told again as a stall; the watch starts again from the
            # next start that takes.
            self._stream_watch = None
            self._stream_watch_bound_s = None
            self._stream_stall_reported = True
            if failed_restart is not self._failed_restart_told:
                self._failed_restart_told = failed_restart
                notifications.report_outcome(failed_restart, solicited=False, category='Camera')
            return
        exposure_s = max(0.0, self._camera.longest_exposure_ms or 0.0) / 1000.0
        bound_s = prologue_stall_threshold_s(exposure_s)
        # Frames stored, not handed over: a store stage that has wedged while
        # the camera still hands frames over (Pylon's worker, the IDS unpack
        # worker, the FX2 grab loop) delivers nothing a reader can have. A
        # stream that is wanted has a driver (``streaming`` above).
        stored, _ = driver.delivered_counts
        held_s = self._stream_watch_bound_s
        if held_s is not None and bound_s < held_s:
            # A shorter exposure: the frames already in the camera's pipeline
            # were exposed at the longer one, so the longer bound holds until
            # as many frames as the camera's measured exposure change takes
            # to reach its output have been handed over since the change.
            # Counted from the change, never from when this check first sees
            # the shorter bound: ``longest_exposure_ms`` answers the longer
            # exposure for a while after the write, and frames counted only
            # from its end hold the longer bound over a stall that begins
            # after the old frames have all come.
            change = self._frame_validity.changes().get(FrameValiditySource.EXPOSURE)
            if change is not None and driver.frames_delivered - change.at_seq < change.rule.skip:
                bound_s = held_s
        watch = self._stream_watch
        if watch is None or self._stream_watch_bound_s != bound_s:
            # A new exposure changes how long a healthy frame can take; the
            # bound is set from it and the window starts again.
            watch = self._stream_watch = StallWatch(bound_s)
            self._stream_watch_bound_s = bound_s
        now = time.monotonic()
        if not watch.stalled(stored, now):
            if self._stream_stall_reported:
                logger.info(f'[CAM Class ] Camera stream resumed: frames_stored={stored}')
            self._stream_stall_reported = False
            return
        if self._stream_stall_reported:
            return
        self._stream_stall_reported = True
        seconds = watch.quiet_for_s(now)
        logger.info(
            f'[CAM Class ] Camera stream stalled: frames_stored={stored} unchanged '
            f'for {seconds:.1f} s (bound {bound_s:.1f} s at exposure {exposure_s * 1000.0:.1f} ms)'
        )
        notifications.report_outcome(
            CameraStreamStalledError(seconds), solicited=False, category='Camera'
        )

    def _judge_stop(self, driver: Camera | None) -> None:
        """Tell, once a session, a camera stop that outlasted every exposure the camera takes by the margin.

        Judged against the camera's maximum exposure, fixed for the body,
        never the exposure in force now: the stop may have waited out a
        longer exposure set before it. Read streaming or not, so a stall at
        bring-up, before the first tick, is told at that tick.
        """
        if self._slow_camera_stop is not None or driver is None:
            return
        stop_s = driver.longest_stop_s
        limits = self._camera.known_setting_limits
        if stop_s is None or limits is None or limits.max_exposure_ms is None:
            return
        if stop_s <= limits.max_exposure_ms / 1000.0 + self._SLOW_STOP_MARGIN_S:
            return
        stop = SlowCameraStop(stop_s=stop_s, resets_at_connect=driver.resets_at_connect)
        self._slow_camera_stop = stop
        notifications.report_outcome(
            CameraStopStalledNotice(stop), solicited=False, category='Camera'
        )

    @property
    def slow_camera_stop(self) -> SlowCameraStop | None:
        """The camera's slow stop the stream check told this session; None until one is told.

        Read by ``ScopeSession.status`` (``Status.slow_camera_stop``), so a
        client that was not listening when it was told still learns of it.

        Raises:
            Nothing.
        """
        return self._slow_camera_stop

    @api(in_process=True, event=Frame)
    def add_frame_listener(
        self,
        listener: Callable[[Frame], None],
        name: str | None = None,
    ) -> None:
        """Call ``listener(frame)`` with every frame the camera delivers.

        ``frame`` is the camera's ``Frame`` record. The listener runs on the
        camera's delivery thread and must not block: hand heavy work to a
        thread of your own. Each call has 24 ms. A listener that overruns
        it 30 calls in a row, or raises 30 calls in a row, is removed and
        reported once (``'handler_over_budget'`` or ``'handler_raised'``).

        The record is shared across all listeners, the preview and a
        capture, and is read-only: ``frame.image`` refuses a write
        (``ValueError``) and ``frame.chunks`` is a read-only mapping. Never
        set the image writeable again: every other holder would see the
        change. Draw on your own copy. Keeping the record is safe: no later
        frame changes it.

        Adding a listener already added is a no-op: its first name is kept.

        Args:
            listener: Called as ``listener(frame)``.
            name: The listener's name in the log and in the report of its
                removal; None, the default, names it by its qualified name.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera; ``'scope_disconnected'`` after the scope's shutdown.
                Nothing is registered.
        """
        self._camera.refuse_camera_not_connected('add_frame_listener')
        if name is None:
            name = getattr(listener, '__qualname__', None) or repr(listener)
        with self._frame_listener_lock:
            if listener in self._frame_listener_wrappers:
                return  # idempotent
            wrapper = _BudgetedHandler(self, listener, name)
            self._frame_listener_wrappers[listener] = wrapper
        try:
            self._driver.register_frame_callback(wrapper)
        except BaseException:
            # Rolled back so a later registration can retry.
            with self._frame_listener_lock:
                self._frame_listener_wrappers.pop(listener, None)
            raise

    @api(in_process=True)
    def remove_frame_listener(self, listener: Callable[[Frame], None]) -> None:
        """Remove a listener registered via ``add_frame_listener``.

        No new call reaches the handler once this returns (a call already
        running completes), whatever the camera driver does: the wrapper is
        marked removed before the driver is asked, so a driver that fails to
        unregister it goes on calling a wrapper that no longer calls through.
        No-op when the listener was never registered.

        Args:
            listener: The listener given to ``add_frame_listener``.

        Raises:
            Nothing.
        """
        with self._frame_listener_lock:
            wrapper = self._frame_listener_wrappers.pop(listener, None)
        if wrapper is None:
            return
        wrapper.retire()
        if not self._driver:
            return
        try:
            self._driver.unregister_frame_callback(wrapper)
        except Exception as ex:
            logger.warning(
                f'[SCOPE API ] remove_frame_listener: the driver did not unregister '
                f"'{wrapper._name}' ({type(ex).__name__}: {ex}); it is no longer called"
            )

    @api(in_process=True)
    @staticmethod
    def display_pixels(frame: Frame, max_width: int | None = None) -> np.ndarray:
        """``frame`` as the live view shows it: 2-D 8-bit gray, for a window to draw.

        The same pixels the REST live view encodes: the frame shrunk to
        ``max_width`` first, then scaled from its own white
        (``frame.white_bits``) to 0-255. A color frame is shown as
        the mean of its channels, so the result is always 2-D (height,
        width), ``uint8``. An 8-bit frame already no wider than
        ``max_width`` comes back as the frame's own read-only pixels: a
        window that draws on the result copies it first
        (``pixels.copy()``).

        Call it off the window's thread, in a frame listener
        (``add_frame_listener``) or a thread it hands to, and draw the
        result on the window's thread. Tk's ``PhotoImage`` reads it as a
        PGM with no imaging library::

            pixels = session.scope.imaging.display_pixels(frame, max_width=800)
            height, width = pixels.shape
            pgm = b'P5 %d %d 255\\n' % (width, height) + pixels.tobytes()
            photo = tkinter.PhotoImage(data=pgm)  # on the window's thread

        Args:
            frame: A frame the camera delivered, as a frame listener is
                given it.
            max_width: The widest the result may be, in pixels; never
                wider than the frame. None, the default, is half the
                frame's width.

        Raises:
            ArgumentRefusedError: ``'out_of_range'``, a ``max_width`` below 1.
            FrameDepthError: ``'frame_depth_exceeded'``, the frame holds a
                value above the significant bits it states, so it cannot be
                scaled; a fault in what wrote it.
        """
        if max_width is not None:
            refuse_unless_count(max_width, 'max_width')
        return image_utils.preview_pixels(
            frame.image, frame.significant_bits, max_width, white_bits=frame.white_bits
        )

    def _remove_wrapper(self, wrapper: _BudgetedHandler) -> None:
        """Internal: auto-removal path. Called by _BudgetedHandler when
        K consecutive over-budget or raising calls trigger the drop. Idempotent --
        callable safely from the SDK callback thread."""
        with self._frame_listener_lock:
            cb_to_remove = None
            for cb, w in self._frame_listener_wrappers.items():
                if w is wrapper:
                    cb_to_remove = cb
                    break
            if cb_to_remove is None:
                return
            self._frame_listener_wrappers.pop(cb_to_remove, None)
        if self._driver:
            try:
                self._driver.unregister_frame_callback(wrapper)
            except Exception as ex:
                # The wrapper is already marked removed, so it no longer
                # calls through whatever the driver goes on doing.
                logger.warning(
                    f'[SCOPE API ] _remove_wrapper: the driver did not unregister '
                    f"'{wrapper._name}' ({type(ex).__name__}: {ex}); it is no longer called"
                )
