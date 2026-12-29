# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Stub-testable units for the rebuilt IDS driver (no SDK / no camera).

Covers the Mac-authorable pieces of the native-depth rebuild:
  - significant_bits derived from the wire format name (the depth that pairs
    with each delivered frame, replacing the old pinned-8 behavior)
  - the IPL conversion target that unpacks each wire format to native depth
  - the frame-rate crash-stop cap (soft AcquisitionFrameRateTarget), which
    replaced the USB-saturating maximize path

The live grab loop and real conversion are bench-gated.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import ids_peak_ipl
import numpy as np
import pytest
from ids_peak import ids_peak

from _lumascope.drivers import host_clock
from _lumascope.drivers.camera import HandOver
from _lumascope.drivers.camera_profiles import CameraProfile
from _lumascope.drivers.idscamera import (
    IDSCamera,
    _ids_delivery_significant_bits,
    _ids_delivery_target,
)
from _lumascope.drivers.exceptions import (
    CameraReadFailedError,
    CameraSetupFailedError,
    CameraStreamStartFailedError,
    CameraStreamStopFailedError,
    CameraWriteFailedError,
)
from _lumascope.modules.lumascope_api.camera import ImageMode
from tests.camera_fakes import bare_ids_camera
from tests.log_capture import records_of


def _time_at(now):
    """The driver's own name for time, its clock stopped at ``now``.

    Patching time.monotonic through it would stop the clock of every thread
    in the process.
    """
    return SimpleNamespace(monotonic=lambda: now, perf_counter=time.perf_counter, sleep=time.sleep)


def _cam_lines(caplog, level):
    """The lines at ``level`` the driver wrote to its camera log."""
    from _lumascope.drivers import idscamera

    return [
        r.getMessage()
        for r in records_of(caplog, idscamera)
        if r.name == idscamera._cam_log.name and r.levelno == level
    ]


class _RecordingNode(ids_peak.FloatNode):
    """Node that records writes and serves configured min/max/value, for
    asserting SetValue calls and exercising range-dependent logic."""

    _UNSET = object()

    def __init__(self, value=_UNSET, minimum=None, maximum=None):
        super().__init__()
        self.value = value
        self._min = minimum
        self._max = maximum
        self.entry = None

    def SetValue(self, v):
        self.value = v

    def Value(self):
        return self.value

    def Minimum(self):
        return self._min

    def Maximum(self):
        return self._max

    def SetCurrentEntry(self, entry):
        self.entry = entry


class _RecordingNodemap:
    """Minimal nodemap: distinct recording node per name (MagicMock collapses
    them all to one return_value, so a real fake is needed to tell them apart).
    Pre-seed specific nodes via `preset`; unknown names auto-create."""

    def __init__(self, preset=None):
        self.nodes: dict[str, _RecordingNode] = dict(preset or {})

    def HasNode(self, name):
        # Holds every name: FindNode makes the node it is asked for.
        return True

    def FindNode(self, name):
        return self.nodes.setdefault(name, _RecordingNode())


class TestDeliveryTarget:
    """The production unpack delivers Mono10 (the 8-bit-mode wire) straight to
    8-bit in one ConvertTo pass; Mono12 (the 12-bit modes) stays native uint16."""

    def test_mono10_delivers_mono8_directly(self):
        # The win: no uint16 intermediate + no host downconvert in 8-bit mode.
        assert _ids_delivery_target('Mono10g40IDS') is ids_peak_ipl.PixelFormatName_Mono8

    def test_mono12_keeps_native_uint16(self):
        assert _ids_delivery_target('Mono12g24IDS') is ids_peak_ipl.PixelFormatName_Mono12

    def test_mono8_stays_mono8(self):
        assert _ids_delivery_target('Mono8') is ids_peak_ipl.PixelFormatName_Mono8

    def test_delivered_significant_bits(self):
        assert _ids_delivery_significant_bits('Mono10g40IDS') == 8
        assert _ids_delivery_significant_bits('Mono12g24IDS') == 12
        assert _ids_delivery_significant_bits('Mono8') == 8


class TestDepthContract:
    """The container is the inherited 16-bit width, and the payload depth is
    what the driver delivers for the active format: the 8-bit-mode Mono10
    wire arrives as 8 bits, so its depth is 8, as its frames' stamp says."""

    def test_native_bit_depth_is_container_width_16(self):
        assert IDSCamera.native_bit_depth == 16

    def test_the_delivered_depth_follows_the_wire_format(self):
        cam = bare_ids_camera()
        expected = {'Mono12g24IDS': 12, 'Mono10g40IDS': 8, 'Mono8': 8}
        assert {wire: cam.significant_bits_for_format(wire) for wire in expected} == expected


class TestFrameRateCap:
    """set_max_acquisition_frame_rate is the manual rate-limiter lever (char
    tool / API video cap). The driver itself free-runs and only ever calls this
    with enabled=False; these cover the lever's own enable/disable behavior."""

    def test_enable_writes_target_and_enable(self):
        cam = bare_ids_camera()
        cam.remote_nodemap = _RecordingNodemap()
        cam.set_max_acquisition_frame_rate(True, 16.0)
        nodes = cam.remote_nodemap.nodes
        assert nodes['AcquisitionFrameRateTargetEnable'].value is True
        assert nodes['AcquisitionFrameRateTarget'].value == 16.0

    def test_disable_skips_target_write(self):
        cam = bare_ids_camera()
        cam.remote_nodemap = _RecordingNodemap()
        cam.set_max_acquisition_frame_rate(False)
        nodes = cam.remote_nodemap.nodes
        assert nodes['AcquisitionFrameRateTargetEnable'].value is False
        # Target is only written when enabled.
        assert 'AcquisitionFrameRateTarget' not in nodes

    def test_an_inactive_camera_raises_and_writes_nothing(self):
        cam = bare_ids_camera()
        cam.active = False
        cam.remote_nodemap = _RecordingNodemap()
        with pytest.raises(CameraWriteFailedError, match='no camera is open'):
            cam.set_max_acquisition_frame_rate(True, 16.0)
        assert cam.remote_nodemap.nodes == {}


class TestFreeRunConfig:
    """_configure_free_run lifts every throttle so the camera free-runs: the
    link limit to its max, the rate-target limiter off, and
    AcquisitionFrameRate to its max unbinned, 1 ms of frame time under it
    binned. DeviceLinkThroughputLimitComponent is a read-only report of the
    limiting component, never written."""

    def _cam(self, binning=1):
        cam = bare_ids_camera()
        cam.remote_nodemap = _RecordingNodemap(
            {
                'DeviceLinkThroughputLimit': _RecordingNode(maximum=400_000_000),
                'AcquisitionFrameRate': _RecordingNode(maximum=45.0),
                'BinningVertical': _RecordingNode(value=binning),
                'BinningHorizontal': _RecordingNode(value=binning),
            }
        )
        return cam

    def test_writes_nothing_to_the_reported_limiter(self):
        cam = self._cam()
        cam._configure_free_run()
        assert 'DeviceLinkThroughputLimitComponent' not in cam.remote_nodemap.nodes

    def test_maximizes_throughput_limit(self):
        cam = self._cam()
        cam._configure_free_run()
        assert cam.remote_nodemap.nodes['DeviceLinkThroughputLimit'].value == 400_000_000

    def test_disables_the_rate_target_limiter(self):
        cam = self._cam()
        cam._configure_free_run()
        assert cam.remote_nodemap.nodes['AcquisitionFrameRateTargetEnable'].value is False

    def test_unbinned_runs_at_the_acquisition_frame_rate_maximum(self):
        cam = self._cam(binning=1)
        cam._configure_free_run()
        assert cam.remote_nodemap.nodes['AcquisitionFrameRate'].value == 45.0

    def test_binned_runs_1_ms_of_frame_time_under_the_maximum(self):
        # Binned at the exact maximum the U3-34L skips sensor slots.
        cam = self._cam(binning=2)
        cam._configure_free_run()
        rate = cam.remote_nodemap.nodes['AcquisitionFrameRate'].value
        assert 1.0 / rate == pytest.approx(1.0 / 45.0 + 0.001)

    def test_inactive_camera_writes_nothing(self):
        cam = self._cam()
        cam.active = False
        cam._configure_free_run()
        assert cam.remote_nodemap.nodes['AcquisitionFrameRate'].value is _RecordingNode._UNSET

    def test_a_rate_write_the_camera_refuses_is_a_warning_naming_it(self, caplog):
        # A refused write leaves the rate where it was, which can be clamped
        # low by an earlier long exposure: a bundle must say so.
        class _RefusingNode(_RecordingNode):
            def SetValue(self, v):
                raise ids_peak.Exception('OUT_OF_RANGE')

        cam = self._cam()
        cam.remote_nodemap.nodes['AcquisitionFrameRate'] = _RefusingNode(maximum=45.0)
        with caplog.at_level(logging.WARNING):
            assert cam._set_free_run_frame_rate() is None
        message = _cam_lines(caplog, logging.WARNING)[-1]
        assert 'AcquisitionFrameRate' in message and 'OUT_OF_RANGE' in message

    def test_a_camera_without_the_rate_node_is_not_a_warning(self, caplog):
        class _NoRateNodemap(_RecordingNodemap):
            def HasNode(self, name):
                return name != 'AcquisitionFrameRate'

        cam = self._cam()
        cam.remote_nodemap = _NoRateNodemap()
        with caplog.at_level(logging.WARNING):
            assert cam._set_free_run_frame_rate() is None
        assert _cam_lines(caplog, logging.WARNING) == []


class TestGainDbConversion:
    """The IDS Gain node is a linear multiplier; LVP drives gain in dB. The
    driver converts dB <-> factor so 0 dB maps to the node's 1.0x unity floor
    (the previous unconverted 0.0 write was rejected as out-of-range)."""

    def _cam_with_gain_node(self, value=1.0, minimum=1.0, maximum=31.62):
        cam = bare_ids_camera()
        cam.remote_nodemap = _RecordingNodemap(
            {
                'Gain': _RecordingNode(value=value, minimum=minimum, maximum=maximum),
                'GainSelector': _RecordingNode(),
            }
        )
        # Connect resolves the analog selector from the live GainSelector enum
        # and caches it here; the simple _RecordingNode has no AvailableEntries,
        # so seed the cached value as connect would (the body exposes AnalogAll).
        cam._gain_selector = 'AnalogAll'
        return cam

    def test_zero_db_maps_to_unity_factor(self):
        cam = self._cam_with_gain_node()
        assert cam.gain(0.0) == pytest.approx(0.0)
        assert cam.remote_nodemap.nodes['Gain'].value == pytest.approx(1.0)

    def test_twenty_db_maps_to_ten_x(self):
        cam = self._cam_with_gain_node()
        assert cam.gain(20.0) == pytest.approx(20.0)
        assert cam.remote_nodemap.nodes['Gain'].value == pytest.approx(10.0)

    def test_thirty_db_maps_to_full_scale_factor(self):
        cam = self._cam_with_gain_node()
        assert cam.gain(30.0) == pytest.approx(30.0, abs=0.01)
        assert cam.remote_nodemap.nodes['Gain'].value == pytest.approx(31.62, abs=0.05)

    def test_the_reported_maximum_is_written_as_the_node_maximum(self):
        """The gain the camera reports as its maximum, 20 * log10(Maximum()),
        converts back to a factor a float epsilon off Gain.Maximum(), which
        the camera refuses past its cap (OUT_OF_RANGE). That round trip is
        written as the node's own maximum."""
        maximum = 31.622776
        cam = self._cam_with_gain_node(maximum=maximum)
        cam.gain(20.0 * math.log10(maximum))
        assert cam.remote_nodemap.nodes['Gain'].value == maximum

    def test_a_gain_past_the_maximum_reaches_the_camera_as_asked(self):
        """The driver encodes; the API judges. A factor past the node's range
        by more than the round trip is not clamped: the camera refuses it."""
        maximum = 31.622776
        cam = self._cam_with_gain_node(maximum=maximum)
        cam.gain(20.0 * math.log10(maximum) + 0.5)
        written = cam.remote_nodemap.nodes['Gain'].value
        assert written == pytest.approx(maximum * 10.0 ** (0.5 / 20.0))

    def test_selects_analog_all(self):
        cam = self._cam_with_gain_node()
        cam.gain(6.0)
        assert cam.remote_nodemap.nodes['GainSelector'].entry == 'AnalogAll'

    def test_get_gain_returns_db(self):
        cam = self._cam_with_gain_node(value=10.0)
        assert cam.get_gain() == pytest.approx(20.0)  # 20*log10(10)

    def test_capability_range_reported_in_db(self):
        cam = bare_ids_camera()
        cam.profile = CameraProfile()
        cam.remote_nodemap = _RecordingNodemap(
            {
                'Gain': _RecordingNode(value=1.0, minimum=1.0, maximum=31.62),
                'ExposureTime': _RecordingNode(value=1e4, minimum=20.0, maximum=2e6),
            }
        )
        assert cam.min_gain == pytest.approx(0.0, abs=0.01)
        assert cam.max_gain == pytest.approx(30.0, abs=0.1)
        assert (cam.min_exposure, cam.max_exposure) == (0.02, 2000.0)

    def test_an_exposure_below_the_floor_reaches_the_camera_as_asked(self):
        """The driver encodes; the API judges. A request below the node's
        minimum is written as asked, never raised to the floor: the range is
        ``CameraAPI.set_exposure_ms``'s to refuse."""
        cam = bare_ids_camera()
        cam.profile = CameraProfile()
        cam.active = MagicMock()
        cam.cam_image_handler = None
        cam.remote_nodemap = _RecordingNodemap(
            {'ExposureTime': _RecordingNode(value=1e4, minimum=31.245791, maximum=2e6)}
        )
        cam.exposure_t(0.01)
        assert cam.remote_nodemap.nodes['ExposureTime'].value == pytest.approx(10.0)

    def test_an_exposure_the_camera_refuses_is_raised_refused(self):
        """A value the camera will not take is refused by the SDK and raised,
        the camera keeping the exposure it had: the caller records no
        chunk-match target for a value the camera never took."""

        class _RangedNode(_RecordingNode):
            # a stand-in by design: the SDK's own range check, which no
            # simulated IDS body runs.
            def SetValue(self, v):
                if not self._min <= v <= self._max:
                    raise ids_peak.Exception('OUT_OF_RANGE')
                super().SetValue(v)

        cam = bare_ids_camera()
        cam.profile = CameraProfile()
        cam.active = MagicMock()
        cam.cam_image_handler = None
        cam.remote_nodemap = _RecordingNodemap(
            {'ExposureTime': _RangedNode(value=1e4, minimum=31.245791, maximum=2e6)}
        )
        for refused_ms in (0.01, 3000.0):
            with pytest.raises(CameraWriteFailedError, match='OUT_OF_RANGE'):
                cam.exposure_t(refused_ms)
        assert cam.remote_nodemap.nodes['ExposureTime'].value == pytest.approx(1e4)

    def test_exposure_above_live_min_passes_through(self):
        cam = bare_ids_camera()
        cam.profile = CameraProfile()
        cam.active = MagicMock()
        cam.cam_image_handler = None
        cam.remote_nodemap = _RecordingNodemap(
            {'ExposureTime': _RecordingNode(value=1e4, minimum=31.245791, maximum=2e6)}
        )
        # 10ms = 10000us, well above the floor: applied value == request.
        assert cam.exposure_t(10.0) == pytest.approx(10000.0)
        node = cam.remote_nodemap.nodes['ExposureTime']
        assert node.value == pytest.approx(10000.0)


class _FakeBuffer:
    """A finished/incomplete GenTL buffer stand-in (identity == the buffer)."""

    def __init__(self, tag, complete=True, frame_id=0):
        self.tag = tag
        self._frame_id = frame_id
        self._complete = complete

    def IsIncomplete(self):
        return not self._complete

    def FrameID(self):
        return self._frame_id

    # The ids_peak Buffer's own members, and no others: a fake that answered a
    # name the SDK lacks (SizeFilled) hid that the incomplete-buffer warning
    # never read the fill.
    def Size(self):
        return 2

    def ExpectedDataSize(self):
        return 4

    def DeliveredDataSize(self):
        # The bytes this buffer carried on the link; the store counts them.
        return 3

    def __repr__(self):
        return f'<FakeBuffer {self.tag}>'


class TestLatestBufferSlot:
    """The newest-wins buffer handoff: a put() that lands on an unconsumed
    buffer displaces the older one and re-queues it (so the converter only ever
    unpacks the freshest buffer and no displaced buffer leaks from the pool),
    and stop() re-queues a still-held buffer before reporting the sentinel."""

    def _slot(self):
        from _lumascope.drivers.idscamera import _LatestBufferSlot

        requeued = []
        return _LatestBufferSlot(requeued.append), requeued

    def test_put_then_get_returns_buffer_and_its_hand_over_without_requeue(self):
        slot, rq = self._slot()
        handed_over = HandOver(1, 0, 0)
        slot.put('a', handed_over)
        assert slot.get(timeout=0) == ('a', handed_over)
        assert rq == []  # nothing displaced -> nothing re-queued

    def test_newest_wins_requeues_the_displaced_buffer(self):
        slot, rq = self._slot()
        slot.put('old', HandOver(1, 0, 0))
        slot.put('new', HandOver(2, 0, 0))
        assert slot.get(timeout=0) == ('new', HandOver(2, 0, 0))
        assert rq == ['old']  # the stale buffer went back to the pool
        assert slot.get(timeout=0) is None

    def test_get_on_empty_returns_none_on_timeout(self):
        slot, _rq = self._slot()
        assert slot.get(timeout=0) is None

    def test_stop_empty_returns_stop_sentinel(self):
        from _lumascope.drivers.idscamera import _LatestBufferSlot

        slot, rq = self._slot()
        slot.stop()
        assert slot.get(timeout=0) is _LatestBufferSlot._STOP
        assert rq == []

    def test_stop_requeues_a_held_buffer(self):
        from _lumascope.drivers.idscamera import _LatestBufferSlot

        slot, rq = self._slot()
        slot.put('held', HandOver(1, 0, 0))
        slot.stop()
        # The held buffer goes back to the pool (not to the worker), then STOP.
        assert rq == ['held']
        assert slot.get(timeout=0) is _LatestBufferSlot._STOP

    def test_get_blocks_until_put(self):
        slot, _rq = self._slot()
        out = []

        def consume():
            out.append(slot.get(timeout=2.0))

        t = threading.Thread(target=consume)
        t.start()
        time.sleep(0.05)  # let the consumer park in get()
        slot.put('arrived', HandOver(1, 0, 0))
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert out == [('arrived', HandOver(1, 0, 0))]


class _FakeDataStream:
    """A scripted buffer source for the two-stage pipeline lifecycle tests.

    WaitForFinishedBuffer yields each scripted buffer in turn, then blocks until
    KillWait/stop releases it (mirroring the real blocking poll). Records
    QueueBuffer / KillWait so teardown + re-queue counts are assertable;
    QueueBuffer is called from both the poll and worker threads, so its record
    is lock-guarded.
    """

    def __init__(self, buffers):
        self._pending = list(buffers)
        self._gate = threading.Event()
        self._lock = threading.Lock()
        self.requeued = []
        self.kill_wait_calls = 0

    def WaitForFinishedBuffer(self, timeout):
        if self._pending:
            return self._pending.pop(0)
        # Out of scripted buffers: park until KillWait releases us, then signal
        # the abort the real SDK raises so the poll loop tears down cleanly.
        self._gate.wait(timeout=5)
        raise ids_peak.AbortedException('aborted: KillWait')

    def QueueBuffer(self, buffer):
        with self._lock:
            self.requeued.append(buffer)

    def KillWait(self):
        self.kill_wait_calls += 1
        self._gate.set()


def _ids_handler(data_stream):
    """An ImageHandler with the SDK unpack seam replaced by a deterministic
    fake, so the tests cover the threading/handoff/buffer-lifecycle (the
    Mac-testable core) without the real ids_peak SDK."""
    from _lumascope.drivers import idscamera

    handler = idscamera.ImageHandler(data_stream, MagicMock())
    handler.timeout_ms = 50
    return handler


class TestADroppedHandlerFreesItsStream:
    """ids_peak releases a data stream only when its last reference goes, so a
    handler dropped at a disconnect must hold the stream in no reference cycle:
    a cycle keeps the stream, and the USB3 endpoint under it, open until a
    garbage collection runs, whenever that is. Run with the collector off."""

    def _freed_after_drop(self, *, started):
        from _lumascope.drivers import idscamera

        stream = _FakeDataStream([])
        stream_ref = weakref.ref(stream)
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            # A stand-in by design: the parent camera is the handler's
            # collaborator, not what holds the stream.
            handler = idscamera.ImageHandler(stream, parent_cam=MagicMock())
            if started:
                handler.start()
                handler.stop()
            del handler, stream
            return stream_ref() is None
        finally:
            if was_enabled:
                gc.enable()

    def test_a_handler_never_started(self):
        assert self._freed_after_drop(started=False)

    def test_a_handler_started_and_stopped(self):
        assert self._freed_after_drop(started=True)


class TestSpuriousAbortKeepsPolling:
    """_handle_wait_error is reached only AFTER _poll_loop checks the stop event,
    so an AbortedException here is never our own teardown -- it is a KillWait
    left by a previous stop() that landed on a freshly (re)started poll
    thread's first wait (rapid binning toggles). The handler must keep polling,
    not kill the thread, which stranded the live view with no frames after fast
    toggles."""

    def test_abort_without_stop_request_continues(self):
        h = _ids_handler(MagicMock())
        assert not h._stop_event.is_set()  # stop was NOT requested

        should_stop = h._handle_wait_error(ids_peak.AbortedException('WaitForFinishedBuffer'))

        assert should_stop is False  # keep polling -- do NOT break the loop


class TestStallNotRemoval:
    """Recovery contract: a poll-loop STALL (timeout / incomplete) is never
    promoted to a disconnect by a count, and an error's words never declare a
    removal: the DeviceLost callback, the presence check's confirmed absence
    and the dead-stream ceilings do. The old 'N consecutive failures =
    removed' heuristic mislabeled a host stall as a removal; this pins that it
    no longer does."""

    def test_timeout_stall_never_marks_disconnected(self):
        ds = MagicMock()
        h = _ids_handler(ds)
        # Far more than any old consecutive-failure threshold.
        for _ in range(50):
            should_stop = h._handle_wait_error(ids_peak.TimeoutException('WaitForFinishedBuffer'))
            assert should_stop is False  # keep polling
        h._parent._mark_disconnected.assert_not_called()
        h._parent._handle_device_lost.assert_not_called()

    def test_generic_fault_keeps_polling_without_disconnect(self):
        ds = MagicMock()
        h = _ids_handler(ds)
        should_stop = h._handle_wait_error(ids_peak.InternalErrorException('malformed buffer'))
        assert should_stop is False
        h._parent._mark_disconnected.assert_not_called()
        h._parent._handle_device_lost.assert_not_called()

    def test_an_error_whose_words_name_a_removal_does_not_declare_one(self):
        # The SDK has no removal class; an error of another class whose words
        # hold 'device' or 'removed' is no evidence the camera left, so the
        # camera is kept.
        ds = MagicMock()
        h = _ids_handler(ds)
        for classify in (h._handle_wait_error, h._handle_buffer_error):
            should_stop = classify(ids_peak.InternalErrorException('device removed'))
            assert should_stop is False
        h._parent._mark_disconnected.assert_not_called()
        h._parent._handle_device_lost.assert_not_called()


class TestSustainedStallPresenceProbe:
    """While the camera grabs, the presence check runs only on a SUSTAINED
    stall: its probe's Update holds the GIL, so it never runs while frames
    flow. A single timeout arms the stall clock and starts the check's
    absence count afresh; past _PRESENCE_PROBE_STALL_S each timeout asks the
    camera's check (``_check_presence``, which owns the rate limit and the
    confirm-twice debounce); past the ceiling the stall is routed to the
    removal drop whatever enumeration says."""

    def _stalled(self, base, *, check_returns=False):
        ds = MagicMock()
        h = _ids_handler(ds)
        h._parent._check_presence.return_value = check_returns
        with patch('_lumascope.drivers.idscamera.time', _time_at(base)):
            h._handle_wait_error(ids_peak.TimeoutException('WaitForFinishedBuffer'))
        # First timeout only arms the stall clock; it never checks.
        h._parent._check_presence.assert_not_called()
        assert h._stall_started == base
        return h

    def _timeout_at(self, h, when, error=None):
        with patch('_lumascope.drivers.idscamera.time', _time_at(when)):
            return h._handle_wait_error(error or ids_peak.TimeoutException('WaitForFinishedBuffer'))

    def test_first_timeout_arms_and_starts_the_absence_count_afresh(self):
        h = self._stalled(100.0)
        h._parent._reset_presence_streak.assert_called_once()

    def test_short_stall_does_not_check(self):
        from _lumascope.drivers import idscamera

        h = self._stalled(100.0)
        self._timeout_at(h, 100.0 + idscamera._PRESENCE_PROBE_STALL_S - 0.5)
        h._parent._check_presence.assert_not_called()

    def test_sustained_stall_asks_the_presence_check(self):
        from _lumascope.drivers import idscamera

        h = self._stalled(100.0)
        stop = self._timeout_at(h, 100.0 + idscamera._PRESENCE_PROBE_STALL_S + 0.1)
        h._parent._check_presence.assert_called_once()
        assert stop is False

    def test_a_removal_the_check_routes_stops_the_poll_loop(self):
        from _lumascope.drivers import idscamera

        h = self._stalled(100.0, check_returns=True)
        stop = self._timeout_at(h, 100.0 + idscamera._PRESENCE_PROBE_STALL_S + 0.1)
        assert stop is True

    def test_ghost_present_stall_escalates_at_the_hard_ceiling(self):
        # The producer can keep a PHANTOM entry enumerated after a physical
        # unplug, so the probe reads "present" forever and removal never
        # latches -- teardown then treats dead hardware as live and the app
        # hangs on close. The hard ceiling routes the stall to the removal
        # drop regardless of what enumeration claims.
        from _lumascope.drivers import idscamera

        h = self._stalled(100.0)
        stop = self._timeout_at(h, 100.0 + idscamera._PRESENCE_PROBE_STALL_S + 0.1)
        assert stop is False  # the check routed nothing -> keep polling (pre-ceiling)
        stop = self._timeout_at(h, 100.0 + idscamera._STALL_ESCALATION_CEILING_S + 0.1)
        assert stop is True
        h._parent._handle_device_lost.assert_called_once()

    def test_a_wait_error_other_than_a_timeout_runs_the_stall_clock(self):
        # An unplug can raise InternalError or IO on every wait rather than a
        # timeout: those stall the stream too, so the presence check is asked
        # once the stall is sustained, and the ceiling still ends it.
        from _lumascope.drivers import idscamera

        h = self._stalled(100.0)
        stop = self._timeout_at(
            h,
            100.0 + idscamera._PRESENCE_PROBE_STALL_S + 0.1,
            ids_peak.InternalErrorException('WaitForFinishedBuffer'),
        )
        assert stop is False
        h._parent._check_presence.assert_called_once()
        stop = self._timeout_at(
            h,
            100.0 + idscamera._STALL_ESCALATION_CEILING_S + 0.1,
            ids_peak.IOException('WaitForFinishedBuffer'),
        )
        assert stop is True
        h._parent._handle_device_lost.assert_called_once()

    def test_an_abort_does_not_run_the_stall_clock(self):
        # A KillWait left from a stop is no stall: the presence check is
        # never asked for it.
        from _lumascope.drivers import idscamera

        h = _ids_handler(MagicMock())
        for when in (100.0, 100.0 + idscamera._PRESENCE_PROBE_STALL_S + 0.1):
            stop = self._timeout_at(h, when, ids_peak.AbortedException('WaitForFinishedBuffer'))
            assert stop is False
        assert h._stall_started is None
        h._parent._check_presence.assert_not_called()

    def test_a_stall_tells_its_first_wait_error_once(self, caplog):
        # A wait that fails at once on every call must not fill the log: the
        # stall's first error other than a timeout is told, the rest are not.
        h = self._stalled(100.0)
        with caplog.at_level(logging.WARNING):
            for when in (101.0, 101.1, 101.2):
                self._timeout_at(h, when, ids_peak.InternalErrorException('WaitForFinishedBuffer'))
        assert len(_cam_lines(caplog, logging.WARNING)) == 1

    def test_present_stall_below_the_ceiling_keeps_polling(self):
        from _lumascope.drivers import idscamera

        h = self._stalled(100.0)
        stop = self._timeout_at(h, 100.0 + idscamera._STALL_ESCALATION_CEILING_S - 1.0)
        assert stop is False
        h._parent._handle_device_lost.assert_not_called()

    def test_ceiling_scales_with_the_wait_window(self):
        # At a long exposure the wait window stretches; the ceiling requires
        # several consecutive empty windows, so a stall that would cross the
        # floor after two waits on a long exposure must NOT escalate yet.
        from _lumascope.drivers import idscamera

        h = self._stalled(100.0)
        h.timeout_ms = 40000  # very long exposure -> effective ceiling 200s
        stop = self._timeout_at(h, 100.0 + idscamera._STALL_ESCALATION_CEILING_S + 10.0)
        assert stop is False  # past the floor but not the scaled ceiling
        h._parent._handle_device_lost.assert_not_called()
        stop = self._timeout_at(h, 100.0 + 201.0)
        assert stop is True
        h._parent._handle_device_lost.assert_called_once()

    def test_stall_age_reads_zero_once_threads_quiesced(self):
        # The stall clock is only meaningful while a poll thread should be
        # delivering; a clock armed by a blip before a clean stop must not
        # keep aging and misclassify a healthy stopped camera as dead at a
        # much later teardown.
        h = _ids_handler(MagicMock())
        h._stall_started = 100.0  # armed mid-stall...
        assert h.stall_age_s() == 0.0  # ...but no live threads -> void

    def test_stall_age_is_live_while_threads_run(self):
        h = _ids_handler(MagicMock())
        h._stall_started = 100.0
        alive = type('AliveThread', (), {'is_alive': lambda self: True})()
        h._poll_thread = alive
        with patch('_lumascope.drivers.idscamera.time', _time_at(112.0)):
            assert h.stall_age_s() == 12.0

    def test_frame_arrival_resets_the_stall_clock(self):
        # A finished buffer means the device is delivering: the poll loop clears
        # the stall clock, so a later isolated timeout starts fresh rather than
        # inheriting stale accrual.
        ds = MagicMock()
        h = _ids_handler(ds)
        h._stall_started = 999.0  # as if mid-stall

        buf = _FakeBuffer('f1', complete=True)

        def _wait(_timeout):
            h._stop_event.set()  # break the loop right after the post-success reset
            return buf

        ds.WaitForFinishedBuffer.side_effect = _wait
        h._poll_loop()
        assert h._stall_started is None

    def test_start_resets_a_stale_stall_clock(self):
        # The handler is reused across stop/start; a stale stall clock would make
        # the first post-restart timeout check immediately. start() clears it.
        # The poll/worker loops are no-oped so start() only spawns instantly-
        # returning threads -- this exercises the field reset, not live polling.
        ds = MagicMock()
        h = _ids_handler(ds)
        h._stall_started = 12345.0
        h._poll_loop = lambda: None
        h._worker_loop = lambda: None
        h.start()
        try:
            assert h._stall_started is None
        finally:
            h.stop()


class TestProbeDevicePresence:
    """The presence probe is a PURE present/absent/inconclusive query: it never
    latches removal or calls _handle_device_lost (the caller's confirm-twice
    debounce owns routing). It returns None (inconclusive) while a reset is in
    flight or teardown has begun and on an enumeration fault, and restores the
    update timeout so a later connect() never inherits the tightened value."""

    def _cam(self, *, serial='SN123'):
        cam = bare_ids_camera()
        cam._async_teardown_started = False
        cam._device_serial = serial
        cam.device_manager = MagicMock()
        cam._handle_device_lost = MagicMock()
        return cam

    def _descriptor(self, serial):
        d = MagicMock()
        d.SerialNumber.return_value = serial
        return d

    def test_present_device_returns_true(self):
        cam = self._cam(serial='SN123')
        cam.device_manager.Devices.return_value = [self._descriptor('SN123')]
        assert cam._probe_device_presence() is True
        cam._handle_device_lost.assert_not_called()

    def test_absent_device_returns_false_without_routing(self):
        cam = self._cam(serial='SN123')
        cam.device_manager.Devices.return_value = [self._descriptor('OTHER')]
        assert cam._probe_device_presence() is False
        cam._handle_device_lost.assert_not_called()

    def test_empty_enumeration_returns_false(self):
        cam = self._cam(serial='SN123')
        cam.device_manager.Devices.return_value = []
        assert cam._probe_device_presence() is False

    def test_descriptor_read_fault_is_inconclusive_not_absent(self):
        # Our device may BE present but its descriptor's SerialNumber() raises; a
        # read fault without a clean match must be inconclusive (None), never
        # absent (False) -- otherwise two such faults would false-tear-down a
        # present camera despite the confirm-twice debounce.
        cam = self._cam(serial='SN123')
        bad = MagicMock()
        bad.SerialNumber.side_effect = ids_peak.Exception('GenTL descriptor read failed')
        cam.device_manager.Devices.return_value = [bad]
        assert cam._probe_device_presence() is None
        cam._handle_device_lost.assert_not_called()

    def test_restores_update_timeout_after_probe(self):
        from _lumascope.drivers import idscamera

        cam = self._cam(serial='SN123')
        cam.device_manager.Devices.return_value = [self._descriptor('SN123')]
        cam._probe_device_presence()
        # Last SetDeviceUpdateTimeout call restores the generous default, so a
        # later connect() Update() does not inherit the 500ms probe timeout and
        # miss a present-but-slow camera.
        cam.device_manager.SetDeviceUpdateTimeout.assert_called_with(
            idscamera._DEVICE_UPDATE_TIMEOUT_MS
        )

    def test_skipped_while_a_disconnect_runs(self):
        cam = self._cam()
        cam._disconnecting = True
        assert cam._probe_device_presence() is None
        cam.device_manager.Update.assert_not_called()

    def test_skipped_when_teardown_started(self):
        cam = self._cam()
        cam._async_teardown_started = True
        assert cam._probe_device_presence() is None
        cam.device_manager.Update.assert_not_called()

    def test_update_fault_is_inconclusive(self):
        # An Update/enumeration fault is not proof of removal; inconclusive.
        cam = self._cam()
        cam.device_manager.Update.side_effect = ids_peak.Exception('GenTL update failed')
        assert cam._probe_device_presence() is None
        cam._handle_device_lost.assert_not_called()


class TestCheckPresence:
    """The camera's one presence check, which a grab's sustained stall runs:
    it probes at most once per _PRESENCE_PROBE_INTERVAL_S, routes to the
    single removal owner only after
    _PRESENCE_PROBE_CONFIRMATIONS absent answers in a row (a truncated Update
    on a present USB3 stack can omit the device once), resets the count on a
    present or inconclusive answer, and never probes a closed library."""

    @pytest.fixture(autouse=True)
    def _library_open(self, monkeypatch):
        from _lumascope.drivers import idscamera

        monkeypatch.setattr(idscamera, '_ids_library_initialized', True)

    def _cam(self, *answers):
        cam = bare_ids_camera()
        # a stand-in by design: the IDS SDK is not simulated, so the probe's
        # answers are given.
        cam._probe_device_presence = MagicMock(side_effect=list(answers))
        cam._handle_device_lost = MagicMock()
        return cam

    def _check_at(self, cam, when):
        with patch('_lumascope.drivers.idscamera.time', _time_at(when)):
            return cam._check_presence()

    def test_one_absent_answer_does_not_route(self):
        cam = self._cam(False)
        assert self._check_at(cam, 100.0) is False
        cam._handle_device_lost.assert_not_called()

    def test_consecutive_absent_answers_route_to_removal(self):
        from _lumascope.drivers import idscamera

        cam = self._cam(*[False] * idscamera._PRESENCE_PROBE_CONFIRMATIONS)
        t = 100.0
        routed = []
        for _ in range(idscamera._PRESENCE_PROBE_CONFIRMATIONS):
            routed.append(self._check_at(cam, t))
            t += idscamera._PRESENCE_PROBE_INTERVAL_S + 0.1
        assert routed[-1] is True and not any(routed[:-1])
        cam._handle_device_lost.assert_called_once()

    def test_a_check_within_the_interval_does_not_probe(self):
        from _lumascope.drivers import idscamera

        cam = self._cam(True, True)
        self._check_at(cam, 100.0)
        self._check_at(cam, 100.0 + idscamera._PRESENCE_PROBE_INTERVAL_S - 0.5)
        assert cam._probe_device_presence.call_count == 1
        self._check_at(cam, 100.0 + idscamera._PRESENCE_PROBE_INTERVAL_S + 0.1)
        assert cam._probe_device_presence.call_count == 2

    @pytest.mark.parametrize('between', [True, None], ids=['present', 'inconclusive'])
    def test_a_present_or_inconclusive_answer_restarts_the_count(self, between):
        # parametrize-justified: the two answers are two clauses of the reset.
        from _lumascope.drivers import idscamera

        cam = self._cam(False, between, False)
        step = idscamera._PRESENCE_PROBE_INTERVAL_S + 0.1
        for i in range(3):
            assert self._check_at(cam, 100.0 + i * step) is False
        cam._handle_device_lost.assert_not_called()

    def test_a_stall_after_frames_starts_the_count_afresh(self):
        from _lumascope.drivers import idscamera

        cam = self._cam(False, False)
        self._check_at(cam, 100.0)
        cam._reset_presence_streak()
        assert self._check_at(cam, 100.0 + idscamera._PRESENCE_PROBE_INTERVAL_S + 0.1) is False
        cam._handle_device_lost.assert_not_called()

    def test_a_closed_library_is_never_probed(self, monkeypatch):
        from _lumascope.drivers import idscamera

        monkeypatch.setattr(idscamera, '_ids_library_initialized', False)
        cam = self._cam(False)
        assert self._check_at(cam, 100.0) is False
        cam._probe_device_presence.assert_not_called()


class TestWedgedBufferBreaksLoop:
    """A finished buffer whose handle is invalid (the data stream wedged out from
    under the live consumer) makes buffer.IsIncomplete() raise. That access is
    NOT inside the WaitForFinishedBuffer try, so the raise used to escape
    _poll_loop and kill the IDSPoll thread with a traceback. The handler must
    classify the invalid handle as a wedge: break the loop (no hot-spin on a dead
    stream), route the log through the camera log, and route to the uniform
    removal drop -- the wedge exits as a clean disconnect the user recovers by
    reconnecting."""

    def test_invalid_buffer_access_breaks_poll_loop_without_propagating(self):
        bad = MagicMock()
        bad.IsIncomplete.side_effect = ids_peak.InvalidInstanceException('bufferHandle is invalid')
        ds = _FakeDataStream([bad])
        h = _ids_handler(ds)
        # Direct (synchronous) poll: the invalid-handle raise must be caught and
        # break the loop, so the call RETURNS instead of propagating the error.
        h._poll_loop()
        assert ds.requeued == []  # never touch an invalid handle to re-queue it
        h._parent._handle_device_lost.assert_called_once()  # the uniform removal drop

    def test_handle_buffer_error_breaks_logs_and_routes_to_removal(self, caplog):
        ds = MagicMock()
        h = _ids_handler(ds)
        with caplog.at_level(logging.WARNING):
            should_stop = h._handle_buffer_error(
                ids_peak.InvalidInstanceException('bufferHandle is invalid')
            )
        assert should_stop is True  # break the loop -- do NOT catch-and-continue
        assert len(_cam_lines(caplog, logging.ERROR)) == 1  # routed through the camera log
        h._parent._handle_device_lost.assert_called_once()  # the uniform removal drop

    def test_handle_wait_error_invalid_stream_handle_breaks_and_routes(self, caplog):
        # The SAME invalid-handle fault can surface from WaitForFinishedBuffer
        # itself (the data stream revoked during the wait), not only from buffer
        # access. The wait-path classifier must stop the loop and escalate the
        # wedge -- NOT fall through to keep-polling, which hot-spins on the dead
        # stream (a single wedge produced tens of thousands of identical warnings
        # on the bench before this case existed).
        ds = MagicMock()
        h = _ids_handler(ds)
        with caplog.at_level(logging.WARNING):
            should_stop = h._handle_wait_error(
                ids_peak.InvalidInstanceException('dataStreamHandle is invalid!')
            )
        assert should_stop is True  # stop the loop -- do NOT keep polling (no hot-spin)
        # routed through the camera log as a wedge
        assert len(_cam_lines(caplog, logging.ERROR)) == 1
        h._parent._handle_device_lost.assert_called_once()  # same drop as the buffer path

    def test_a_lost_stream_line_names_its_thread_and_tells_an_earlier_streams_apart(self, caplog):
        """The line names the thread that met the lost stream, and its stream
        beside the camera's current one, so a thread left from an earlier
        connection reads apart from the live one."""
        ds = MagicMock()
        h = _ids_handler(ds)
        h._parent.data_stream = MagicMock()
        for classify in (h._handle_wait_error, h._handle_buffer_error):
            caplog.clear()
            with caplog.at_level(logging.WARNING):
                classify(ids_peak.InvalidInstanceException('dataStreamHandle is invalid!'))
            (line,) = _cam_lines(caplog, logging.ERROR)
            assert f'thread={threading.current_thread().name} ' in line
            assert f'stream={id(ds):#x} ' in line
            assert f'camera stream={id(h._parent.data_stream):#x} ' in line
            assert 'since start=never' in line

    def test_generic_buffer_error_keeps_polling(self):
        # An unknown, non-wedge fault must not tear the poll thread down for
        # good: keep polling.
        ds = MagicMock()
        h = _ids_handler(ds)
        should_stop = h._handle_buffer_error(ids_peak.InternalErrorException('transient fault'))
        assert should_stop is False
        h._parent._mark_disconnected.assert_not_called()
        h._parent._handle_device_lost.assert_not_called()


class TestIncompleteFrameEscalation:
    """A frame that arrives but yields no usable image (incomplete OR an
    unreadable handle) is absorbed -- logged, re-queued, keep streaming. But a
    stream delivering ONLY bad frames never times out, so the presence probe never
    fires and it would freeze forever; a SUSTAINED run escalates to the Category-2
    drop path (_handle_device_lost), and a complete frame resets the run."""

    @staticmethod
    def _incomplete():
        b = MagicMock()
        b.IsIncomplete.return_value = True
        return b

    @staticmethod
    def _unreadable():
        # Arrives, but the handle raises a NON-removal, non-wedge fault on access
        # (classified keep-polling by _handle_buffer_error) -- also a bad frame.
        b = MagicMock()
        b.IsIncomplete.side_effect = ids_peak.InternalErrorException('transient fault')
        return b

    @staticmethod
    def _complete():
        b = MagicMock()
        b.IsIncomplete.return_value = False
        return b

    def test_sustained_incompletes_escalate_to_category2_drop(self, monkeypatch):
        from _lumascope.drivers import idscamera

        monkeypatch.setattr(idscamera.ImageHandler, 'MAX_CONSECUTIVE_FAILURES', 3)
        ds = _FakeDataStream([self._incomplete(), self._incomplete(), self._incomplete()])
        h = _ids_handler(ds)
        h._slot = MagicMock()
        h._poll_loop()  # breaks when it escalates on the 3rd consecutive
        h._parent._handle_device_lost.assert_called_once()

    def test_sustained_unreadable_handles_also_escalate(self, monkeypatch):
        # The buffer-access keep-polling path must accrue toward the ceiling too,
        # or a stream whose handles keep raising freezes forever.
        from _lumascope.drivers import idscamera

        monkeypatch.setattr(idscamera.ImageHandler, 'MAX_CONSECUTIVE_FAILURES', 3)
        ds = _FakeDataStream([self._unreadable(), self._unreadable(), self._unreadable()])
        h = _ids_handler(ds)
        h._slot = MagicMock()
        h._poll_loop()
        h._parent._handle_device_lost.assert_called_once()

    def test_a_single_incomplete_below_threshold_keeps_streaming(self, monkeypatch):
        from _lumascope.drivers import idscamera

        monkeypatch.setattr(idscamera.ImageHandler, 'MAX_CONSECUTIVE_FAILURES', 3)
        good = self._complete()
        seq = [self._incomplete(), good]
        ds = MagicMock()
        h = _ids_handler(ds)
        h._slot = MagicMock()

        def _next(*a):
            if seq:
                return seq.pop(0)
            h._stop_event.set()
            return good

        ds.WaitForFinishedBuffer.side_effect = _next
        h._poll_loop()
        h._parent._handle_device_lost.assert_not_called()  # one blip is absorbed
        h._slot.put.assert_called_once()  # the complete frame reached the worker
        assert h._slot.put.call_args.args[0] is good

    def test_a_complete_frame_resets_the_bad_frame_run(self, monkeypatch):
        from _lumascope.drivers import idscamera

        monkeypatch.setattr(idscamera.ImageHandler, 'MAX_CONSECUTIVE_FAILURES', 3)
        good = self._complete()
        # bad, bad, GOOD (reset), bad, bad -> never 3 consecutive, so no escalation.
        seq = [
            self._incomplete(),
            self._incomplete(),
            good,
            self._incomplete(),
            self._incomplete(),
        ]
        ds = MagicMock()
        h = _ids_handler(ds)
        h._slot = MagicMock()

        def _next(*a):
            if seq:
                return seq.pop(0)
            h._stop_event.set()
            return good

        ds.WaitForFinishedBuffer.side_effect = _next
        h._poll_loop()
        h._parent._handle_device_lost.assert_not_called()  # reset kept it under the ceiling

    def test_stop_racing_the_ceiling_breaks_without_teardown(self, monkeypatch):
        # A stop() set just as the ceiling frame arrives must break the loop, not
        # tear the camera down -- a plain stop/reconfigure is not a disconnect.
        from _lumascope.drivers import idscamera

        monkeypatch.setattr(idscamera.ImageHandler, 'MAX_CONSECUTIVE_FAILURES', 3)
        h = _ids_handler(MagicMock())
        h._bad_frames_since_complete = 2  # next bad frame crosses the ceiling
        h._stop_event.set()  # ...but a stop is already requested
        assert h._note_bad_frame() is True  # break
        h._parent._handle_device_lost.assert_not_called()  # no spurious teardown


class TestStartGrabbingRollback:
    """start_grabbing() brackets acquisition with TLParamsLocked 1/0 and announces
    a buffer pool. If a step raises partway, it must roll back to a clean stopped
    state: otherwise TLParamsLocked stays set (disconnect() skips stop_grabbing()
    because is_grabbing() is still False) and the announced buffers leak, growing
    the pool on every retry."""

    def _cam(self):
        cam = bare_ids_camera()
        cam.is_grabbing = MagicMock(return_value=False)
        cam._configure_free_run = MagicMock()
        cam.cam_image_handler = MagicMock()
        cam.data_stream.NumBuffersAnnouncedMinRequired.return_value = 1
        return cam

    def test_acquisition_failure_rolls_back_lock_and_buffers(self):
        cam = self._cam()
        announced = [MagicMock(), MagicMock()]
        # Entry reclaim sees an empty pool (no prior stale pool); the rollback
        # after the failure sees the pool this start announced.
        cam.data_stream.AnnouncedBuffers.side_effect = [[], announced]
        cam.data_stream.StartAcquisition.side_effect = ids_peak.Exception('start failed')
        with pytest.raises(CameraStreamStartFailedError, match='start failed'):
            cam.start_grabbing()
        # Transport lock released after it was taken (SetValue(1) then SetValue(0)).
        lock_node = cam.remote_nodemap.FindNode('TLParamsLocked')
        assert call(0) in lock_node.SetValue.call_args_list
        # Announced buffers revoked, not left to leak into the next start.
        assert cam.data_stream.RevokeBuffer.call_count == len(announced)
        # Handler quiesced (before any revoke) and acquisition stopped.
        cam.cam_image_handler.stop.assert_called_once()
        cam.data_stream.StopAcquisition.assert_called()

    def test_alloc_failure_revokes_announced_pool(self):
        cam = self._cam()
        announced = [MagicMock()]
        # Entry reclaim sees an empty pool; rollback sees the announced pool.
        cam.data_stream.AnnouncedBuffers.side_effect = [[], announced]
        cam.data_stream.AllocAndAnnounceBuffer.side_effect = ids_peak.Exception('alloc failed')
        with pytest.raises(CameraStreamStartFailedError, match='alloc failed'):
            cam.start_grabbing()
        assert cam.data_stream.RevokeBuffer.call_count == len(announced)

    def test_start_grabbing_declines_on_a_camera_that_never_connected(self):
        # The bring-up start gate (and the API streaming restart) fire
        # start_grabbing even when connect() failed; with no device bound there
        # is no start to attempt and no rollback to run -- entering the body
        # would dress the None handles up as a failed start + rollback.
        cam = self._cam()
        cam.active = None
        cam._rollback_failed_start = MagicMock()
        cam.start_grabbing()
        cam.data_stream.AllocAndAnnounceBuffer.assert_not_called()
        cam._rollback_failed_start.assert_not_called()

    def test_stop_grabbing_declines_on_a_camera_that_never_connected(self):
        cam = self._cam()
        cam.active = None
        cam.stop_grabbing()
        cam.cam_image_handler.stop.assert_not_called()
        cam.data_stream.StopAcquisition.assert_not_called()

    def test_rollback_with_no_bound_handles_undoes_nothing(self):
        # A rollback reached with no device bound (torn-down camera) has no
        # acquisition to stop, no lock to release, and no pool to revoke; each
        # undo step keys off its own handle existing.
        cam = self._cam()
        cam.data_stream = None
        cam.remote_nodemap = None
        cam.cam_image_handler = None
        cam._rollback_failed_start()  # must not raise


class TestStartTakesTheTransportLockFirst:
    """A stream start takes the transport lock (TLParamsLocked = 1) after the
    free-run set-up and before it reads the payload size and announces its
    buffers, the order IDS's firmware 4.0 asks for; a camera that refuses the
    lock fails the start there, before AcquisitionStart, which firmware 4.0
    refuses without the lock."""

    # A stand-in by design: the simulated scope does not run the IDS driver,
    # so the SDK's node map and data stream stand for the camera, one node per
    # name, each call on them recorded in the order the camera would see it.
    def _cam(self, lock_refused=False):
        cam = bare_ids_camera()
        cam.is_grabbing = MagicMock(return_value=False)
        cam.cam_image_handler = MagicMock()
        cam.cam_image_handler.threads_quiesced.return_value = True
        cam.data_stream.NumBuffersAnnouncedMinRequired.return_value = 1
        cam.data_stream.AnnouncedBuffers.return_value = []
        seen = []
        nodes = {}

        def node(name):
            if name not in nodes:
                n = MagicMock(name=name)
                n.Minimum.return_value = 1
                n.Maximum.return_value = 100

                def set_value(value, name=name):
                    seen.append((name, value))
                    if lock_refused and name == 'TLParamsLocked' and value == 1:
                        raise ids_peak.Exception('access denied')

                n.SetValue.side_effect = set_value
                n.Execute.side_effect = lambda name=name: seen.append((name, 'run'))
                n.Value.side_effect = lambda name=name: seen.append((name, 'read')) or 1000
                nodes[name] = n
            return nodes[name]

        cam.remote_nodemap.HasNode.side_effect = lambda name: True
        cam.remote_nodemap.FindNode.side_effect = node
        cam.data_stream.AllocAndAnnounceBuffer.side_effect = lambda size: (
            seen.append(('stream', 'announce')) or MagicMock()
        )
        cam.data_stream.StartAcquisition.side_effect = lambda *args: seen.append(
            ('stream', 'start')
        )
        return cam, seen

    def test_a_refused_lock_fails_the_start_before_acquisition_starts(self):
        cam, seen = self._cam(lock_refused=True)
        with pytest.raises(CameraStreamStartFailedError, match='TLParamsLocked = 1'):
            cam.start_grabbing()
        assert ('AcquisitionStart', 'run') not in seen
        assert ('stream', 'announce') not in seen
        assert ('stream', 'start') not in seen

    def test_the_lock_follows_the_free_run_set_up_and_precedes_the_buffers(self):
        cam, seen = self._cam()
        cam.start_grabbing()
        order = [
            seen.index(('DeviceLinkThroughputLimit', 100)),
            seen.index(('TLParamsLocked', 1)),
            seen.index(('PayloadSize', 'read')),
            seen.index(('stream', 'announce')),
            seen.index(('stream', 'start')),
            seen.index(('AcquisitionStart', 'run')),
        ]
        assert order == sorted(order), seen


class _StreamKeepingItsKillWaits(_FakeDataStream):
    """The data stream's KillWait rules as an LS820's U3-34LxXLS-M answered
    them (bench, 2026-12-22): a KillWait no wait has met stays pending across
    a stop and a start and aborts the next wait, and FlushPendingKillWaits is
    taken only while the stream is stopped."""

    def __init__(self, *, pending_kill_waits):
        super().__init__([])
        self.pending_kill_waits = pending_kill_waits
        self.started = False
        self.first_wait = None
        self.waited = threading.Event()

    def IsGrabbing(self):
        return self.started

    def StartAcquisition(self):
        self.started = True

    def StopAcquisition(self):
        self.started = False

    def FlushPendingKillWaits(self):
        if self.started:
            raise ids_peak.BadAccessException('Stream is started!')
        self.pending_kill_waits = 0

    def WaitForFinishedBuffer(self, timeout):
        aborted = self.pending_kill_waits > 0
        if self.first_wait is None:
            self.first_wait = 'aborted' if aborted else 'waiting'
            self.waited.set()
        if aborted:
            self.pending_kill_waits -= 1
            raise ids_peak.AbortedException('WaitForFinishedBuffer')
        return super().WaitForFinishedBuffer(timeout)

    def NumBuffersAnnouncedMinRequired(self):
        return 1

    def AnnouncedBuffers(self):
        return []

    def AllocAndAnnounceBuffer(self, size):
        return _FakeBuffer('pool')


class TestAStartClearsWhatAStopLeft:
    # A stand-in by design: the simulated scope does not run the IDS driver,
    # so the stream above stands for the SDK's.
    def test_a_kill_wait_left_by_a_stop_does_not_abort_the_next_starts_first_wait(self):
        from _lumascope.drivers import idscamera

        stream = _StreamKeepingItsKillWaits(pending_kill_waits=1)
        cam = bare_ids_camera()
        cam._configure_free_run = MagicMock()
        cam.data_stream = stream
        cam.cam_image_handler = idscamera.ImageHandler(stream, parent_cam=cam)
        cam.start_grabbing()
        try:
            assert stream.waited.wait(timeout=5)
        finally:
            cam.stop_grabbing()
        assert stream.first_wait == 'waiting'


class TestBufferPoolReclaim:
    """The announced buffer pool must not grow across stop/start cycles. A stop
    that could not quiesce its grab threads leaves its pool announced (revoking
    under a live consumer is unsafe); the next start reclaims that stale pool
    BEFORE announcing a fresh one, and never restarts on top of a live consumer
    -- the leak that grows the pool every cycle until the stream wedges."""

    def _cam(self):
        cam = bare_ids_camera()
        cam.is_grabbing = MagicMock(return_value=False)
        cam._configure_free_run = MagicMock()
        cam.cam_image_handler = MagicMock()
        cam.cam_image_handler.threads_quiesced.return_value = True
        cam.data_stream.NumBuffersAnnouncedMinRequired.return_value = 1
        return cam

    def test_start_reclaims_stale_pool_before_announcing_fresh(self):
        cam = self._cam()
        stale = [MagicMock(), MagicMock(), MagicMock()]
        cam.data_stream.AnnouncedBuffers.return_value = stale  # left by a prior unclean stop
        cam.start_grabbing()
        # Stale pool flushed + revoked before the fresh pool was announced...
        cam.data_stream.Flush.assert_called()
        assert cam.data_stream.RevokeBuffer.call_count == len(stale)
        # ...and a fresh pool (min+5) was still announced afterward.
        assert cam.data_stream.AllocAndAnnounceBuffer.call_count == 1 + 5

    def test_start_aborts_without_stacking_when_threads_not_quiesced(self):
        cam = self._cam()
        cam.cam_image_handler.threads_quiesced.return_value = False  # prior threads still live
        with pytest.raises(CameraStreamStartFailedError, match='have not quiesced'):
            cam.start_grabbing()
        # Nothing stacked: no fresh pool announced, no acquisition started.
        cam.data_stream.AllocAndAnnounceBuffer.assert_not_called()
        cam.data_stream.StartAcquisition.assert_not_called()

    def test_stop_skips_revoke_and_breadcrumbs_when_not_quiesced(self):
        cam = bare_ids_camera()
        cam.cam_image_handler = MagicMock()
        cam.cam_image_handler.timeout_ms = 2000
        cam.cam_image_handler.stall_age_s.return_value = 0.0  # healthy stream
        cam.cam_image_handler.stop.return_value = False  # threads did not quiesce
        cam.data_stream.AnnouncedBuffers.return_value = [MagicMock(), MagicMock()]
        cam.stop_grabbing()
        # Revoke skipped (would strand a live consumer); pool left announced for
        # the next clean start to reclaim.
        cam.data_stream.RevokeBuffer.assert_not_called()
        cam.data_stream.Flush.assert_not_called()

    def test_stop_skips_remote_writes_on_a_long_stalled_stream(self):
        # Remote-device writes against an unplugged-but-still-enumerated device
        # block the calling thread ~10s per write before failing -- on the
        # app-close path that is a frozen UI ending in a force-quit. Past the
        # assume-dead threshold, stop skips ONLY the remote writes; everything
        # host-side still runs, including the local StopAcquisition that keeps
        # is_grabbing() honest so a later start_grabbing can restart a
        # merely-stalled camera instead of declining as already-grabbing.
        from _lumascope.drivers import idscamera

        cam = bare_ids_camera()
        cam.cam_image_handler = MagicMock()
        cam.cam_image_handler.timeout_ms = 2000
        cam.cam_image_handler.stall_age_s.return_value = (
            idscamera._TEARDOWN_ASSUME_DEAD_STALL_S + 1.0
        )
        cam.cam_image_handler.stop.return_value = True
        cam.data_stream.AnnouncedBuffers.return_value = [MagicMock()]
        cam.stop_grabbing()
        cam.cam_image_handler.stop.assert_called_once()  # quiesce still runs
        cam.remote_nodemap.FindNode.assert_not_called()  # no remote writes
        cam.data_stream.StopAcquisition.assert_called_once()  # host stop still runs
        assert cam.data_stream.RevokeBuffer.call_count == 1  # local pool cleanup too

    def test_stop_below_the_assume_dead_threshold_stops_remotely(self):
        from _lumascope.drivers import idscamera

        cam = bare_ids_camera()
        cam.cam_image_handler = MagicMock()
        cam.cam_image_handler.timeout_ms = 2000
        cam.cam_image_handler.stall_age_s.return_value = (
            idscamera._TEARDOWN_ASSUME_DEAD_STALL_S - 1.0
        )
        cam.cam_image_handler.stop.return_value = True
        cam.stop_grabbing()
        cam.data_stream.StopAcquisition.assert_called_once()
        # The remote AcquisitionStop ran (device answered recently enough).
        assert any(
            c.args == ('AcquisitionStop',) for c in cam.remote_nodemap.FindNode.call_args_list
        )

    def test_assume_dead_threshold_scales_with_the_wait_window(self):
        # The poll wait is exposure-scaled; a fixed threshold would misread a
        # single healthy long-exposure inter-frame gap as a dead device.
        from _lumascope.drivers import idscamera

        cam = bare_ids_camera()
        cam.cam_image_handler = MagicMock()
        cam.cam_image_handler.timeout_ms = 40000  # very long exposure
        assert cam._assume_dead_stall_s() == 120.0  # 3 wait windows
        cam.cam_image_handler.timeout_ms = 2000  # default
        assert cam._assume_dead_stall_s() == idscamera._TEARDOWN_ASSUME_DEAD_STALL_S

    def test_stop_revokes_the_pool_when_quiesced(self):
        cam = bare_ids_camera()
        cam.cam_image_handler = MagicMock()
        cam.cam_image_handler.timeout_ms = 2000
        cam.cam_image_handler.stall_age_s.return_value = 0.0  # healthy stream
        cam.cam_image_handler.stop.return_value = True
        cam.data_stream.AnnouncedBuffers.return_value = [MagicMock(), MagicMock()]
        cam.stop_grabbing()
        assert cam.data_stream.RevokeBuffer.call_count == 2

    def _stopping_cam(self, announced=2):
        cam = bare_ids_camera()
        cam.cam_image_handler = MagicMock()
        cam.cam_image_handler.timeout_ms = 2000
        cam.cam_image_handler.stall_age_s.return_value = 0.0  # frames arriving: not suspect
        cam.cam_image_handler.stop.return_value = True
        cam.data_stream.AnnouncedBuffers.return_value = [MagicMock() for _ in range(announced)]
        return cam

    def test_a_refused_acquisition_stop_still_stops_the_host_stream_and_revokes_and_raises(self):
        # The camera's own stop refused: the host stream is still stopped and
        # the pool revoked, so the next start finds a stopped stream, and the
        # stop raises, since the sensor may still be acquiring. It used to
        # answer stopped.
        cam = self._stopping_cam()
        refused = MagicMock()
        refused.Execute.side_effect = ids_peak.IOException('AcquisitionStop refused')
        nodes = cam.remote_nodemap.FindNode
        default_node = nodes.return_value
        nodes.side_effect = lambda name: refused if name == 'AcquisitionStop' else default_node

        with pytest.raises(CameraStreamStopFailedError, match='AcquisitionStop refused'):
            cam.stop_grabbing()

        cam.data_stream.StopAcquisition.assert_called_once()
        assert cam.data_stream.RevokeBuffer.call_count == 2

    def test_a_revoke_that_fails_makes_the_next_start_refuse_rather_than_announce_a_fresh_pool(
        self,
    ):
        # The stop stands (the stream is stopped), but the pool is not known
        # clear, so the next start reclaims it first and refuses when it
        # cannot, never stacking a fresh pool on the old.
        cam = self._stopping_cam()
        cam.data_stream.RevokeBuffer.side_effect = ids_peak.BadAccessException('revoke refused')

        cam.stop_grabbing()
        cam.is_grabbing = MagicMock(return_value=False)
        cam._configure_free_run = MagicMock()
        cam.cam_image_handler.threads_quiesced.return_value = True
        with pytest.raises(CameraStreamStartFailedError, match='could not be reclaimed'):
            cam.start_grabbing()

        cam.data_stream.AllocAndAnnounceBuffer.assert_not_called()
        cam.data_stream.StartAcquisition.assert_not_called()

    def test_a_defect_in_the_poll_loop_ends_the_thread_with_its_traceback_logged(self, caplog):
        # The poll thread's boundary: a defect of ours is not the camera's
        # failure, so it is not classified as a wait error and polled past; it
        # ends the thread, its traceback in the log where it happened.
        handler = _ids_handler(MagicMock())
        handler._parent._identity.return_value = 'IDS test body'
        handler.data_stream.WaitForFinishedBuffer.side_effect = TypeError('a defect in the poll')

        with caplog.at_level(logging.ERROR):
            handler._poll_loop()

        failed = [r for r in caplog.records if 'poll thread failed' in r.getMessage()]
        assert len(failed) == 1
        assert failed[0].exc_info[0] is TypeError

    def test_threads_quiesced_true_when_no_threads(self):
        h = _ids_handler(MagicMock())
        assert h.threads_quiesced() is True  # both refs None

    def test_threads_quiesced_false_when_a_thread_is_alive(self):
        h = _ids_handler(MagicMock())
        alive = MagicMock()
        alive.is_alive.return_value = True
        h._poll_thread = alive
        assert h.threads_quiesced() is False

    def test_threads_quiesced_true_when_ref_set_but_dead(self):
        # A stop() that could not join leaves the ref set; once the thread has
        # actually exited, the next start must see it as safe to reclaim/restart.
        h = _ids_handler(MagicMock())
        dead = MagicMock()
        dead.is_alive.return_value = False
        h._poll_thread = dead
        assert h.threads_quiesced() is True

    def test_start_restarts_after_a_stale_dead_ref(self):
        # A prior stop() left a non-None but DEAD poll-thread ref; start() must
        # clear it and spawn fresh threads rather than early-return forever.
        h = _ids_handler(MagicMock())
        dead = MagicMock()
        dead.is_alive.return_value = False
        h._poll_thread = dead
        with patch('_lumascope.drivers.idscamera.threading.Thread') as Thread:
            h.start()
        assert Thread.call_count == 2  # worker + poll spawned
        assert h._poll_thread is not dead  # stale dead ref replaced

    def test_start_is_a_noop_while_a_thread_is_alive(self):
        h = _ids_handler(MagicMock())
        alive = MagicMock()
        alive.is_alive.return_value = True
        h._poll_thread = alive
        with patch('_lumascope.drivers.idscamera.threading.Thread') as Thread:
            h.start()
        Thread.assert_not_called()  # no second consumer launched
        assert h._poll_thread is alive  # unchanged

    def test_rollback_skips_revoke_when_threads_not_quiesced(self):
        # Mirror stop_grabbing: rollback must NOT revoke the pool if handler.stop()
        # could not join the grab threads -- revoking under a live consumer strands
        # it with an invalid handle. Leave the pool for the next clean reclaim.
        cam = self._cam()
        cam.cam_image_handler.stop.return_value = False  # threads did not quiesce
        cam.data_stream.AnnouncedBuffers.return_value = [MagicMock(), MagicMock()]
        cam._rollback_failed_start()
        cam.data_stream.RevokeBuffer.assert_not_called()

    def test_rollback_revokes_when_threads_quiesced(self):
        cam = self._cam()
        cam.cam_image_handler.stop.return_value = True
        cam.data_stream.AnnouncedBuffers.return_value = [MagicMock(), MagicMock()]
        cam._rollback_failed_start()
        assert cam.data_stream.RevokeBuffer.call_count == 2

    def test_start_aborts_when_stale_pool_query_fails(self):
        # If the stale pool cannot be queried, start_grabbing must abort rather
        # than announce a fresh pool on top of an unknown/un-reclaimed one (the
        # swallowed-error stacking leak).
        cam = self._cam()
        cam.data_stream.AnnouncedBuffers.side_effect = ids_peak.Exception('stream unhappy')
        with pytest.raises(CameraStreamStartFailedError, match='could not be reclaimed'):
            cam.start_grabbing()
        cam.data_stream.AllocAndAnnounceBuffer.assert_not_called()
        cam.data_stream.StartAcquisition.assert_not_called()

    def test_breadcrumb_survives_a_query_failure(self):
        # The un-revoked-pool breadcrumb must still emit even if AnnouncedBuffers()
        # raises -- its whole purpose is to be visible in a bench log.
        cam = bare_ids_camera()
        cam.data_stream.AnnouncedBuffers.side_effect = ids_peak.Exception('stream unhappy')
        cam._breadcrumb_unrevoked_pool()  # must not raise

    def test_flush_and_revoke_snapshots_before_revoking(self):
        # Snapshot with list() so revoking cannot mutate the announced collection
        # mid-iteration and skip buffers. Simulate a live view: revoke removes from
        # the same list AnnouncedBuffers returns; every buffer must still be revoked.
        cam = bare_ids_camera()
        announced = [MagicMock(), MagicMock(), MagicMock()]
        cam.data_stream.AnnouncedBuffers.return_value = announced
        cam.data_stream.RevokeBuffer.side_effect = lambda buf: announced.remove(buf)
        revoked = cam._flush_and_revoke_pool()
        assert revoked == 3
        assert cam.data_stream.RevokeBuffer.call_count == 3


def _ids_lifecycle_cam():
    cam = bare_ids_camera()
    cam._device_key = 'KEY-OURS'
    cam._device_serial = 'SN-OURS'
    cam._device_lost_callback = None
    cam._device_lost_callback_handle = None
    cam.cam_image_handler = MagicMock()
    return cam


def _descriptor(serial, key='KEY-NEW'):
    d = MagicMock()
    d.SerialNumber.return_value = serial
    d.Key.return_value = key
    return d


class TestBinningReadSentinel:
    def test_a_failed_binning_read_raises_and_keeps_the_camera(self):
        # 1 is a LEGAL binning factor, so no value can tell a failed read: it
        # raises, and the camera is kept (removal is the DeviceLost callback's).
        cam = bare_ids_camera()
        cam.remote_nodemap.FindNode.side_effect = ids_peak.Exception('node read failed')
        with pytest.raises(CameraReadFailedError, match='node read failed'):
            cam.get_binning_size()
        cam._mark_disconnected.assert_not_called()


class TestDeviceLostCallback:
    """The DeviceLost callback is the single owner of camera removal: registered
    with both wrapper + handle kept alive, filtered to our device key, marking
    disconnected inline and deferring close/destroy to a daemon thread."""

    def test_register_stores_wrapper_and_handle(self):
        cam = _ids_lifecycle_cam()
        cam.device_manager = MagicMock()
        cam._register_device_callbacks()
        cam.device_manager.DeviceLostCallback.assert_called_once_with(cam._on_device_lost)
        cam.device_manager.RegisterDeviceLostCallback.assert_called_once_with(
            cam._device_lost_callback
        )
        assert cam._device_lost_callback is not None  # wrapper kept alive
        assert cam._device_lost_callback_handle is not None  # handle kept alive

    def test_unregister_uses_handle_and_clears_refs(self):
        cam = _ids_lifecycle_cam()
        cam.device_manager = MagicMock()
        handle = object()
        cam._device_lost_callback = object()
        cam._device_lost_callback_handle = handle
        cam._unregister_device_callbacks()
        cam.device_manager.UnregisterDeviceLostCallback.assert_called_once_with(handle)
        assert cam._device_lost_callback is None
        assert cam._device_lost_callback_handle is None

    def test_unregister_is_idempotent_with_nothing_registered(self):
        cam = _ids_lifecycle_cam()
        cam.device_manager = MagicMock()
        cam._unregister_device_callbacks()  # no handle -> no SDK call, no raise
        cam.device_manager.UnregisterDeviceLostCallback.assert_not_called()

    def test_device_lost_for_our_key_triggers_removal(self):
        cam = _ids_lifecycle_cam()
        cam._handle_device_lost = MagicMock()
        cam._on_device_lost('KEY-OURS')
        cam._handle_device_lost.assert_called_once()

    def test_device_lost_for_other_key_is_ignored(self):
        cam = _ids_lifecycle_cam()
        cam._handle_device_lost = MagicMock()
        cam._on_device_lost('SOME-OTHER-CAMERA')
        cam._handle_device_lost.assert_not_called()

    def test_handle_device_lost_marks_and_schedules_teardown(self):
        cam = _ids_lifecycle_cam()
        cam._schedule_async_teardown = MagicMock()
        cam._handle_device_lost()
        cam._mark_disconnected.assert_called_once()
        cam._schedule_async_teardown.assert_called_once()

    def test_async_teardown_is_one_shot(self):
        cam = _ids_lifecycle_cam()
        cam.disconnect = MagicMock()
        cam._schedule_async_teardown()
        cam._schedule_async_teardown()  # second is a no-op via the latch
        deadline = time.monotonic() + 2.0
        while cam.disconnect.call_count < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert cam.disconnect.call_count == 1  # exactly once despite two schedules

    def test_disconnect_on_removed_device_skips_nodemap_stop(self):
        cam = _ids_lifecycle_cam()
        cam.device_manager = MagicMock()
        cam.active = MagicMock()
        cam._device_removed = True
        cam.stop_grabbing = MagicMock()
        cam.is_grabbing = MagicMock(return_value=True)
        handler = cam.cam_image_handler  # captured before disconnect nulls it
        cam.disconnect()
        cam.stop_grabbing.assert_not_called()  # nodemap stops skipped on dead handle
        handler.stop.assert_called_once()  # safe teardown still runs before release

    def test_disconnect_on_live_device_uses_stop_grabbing(self):
        cam = _ids_lifecycle_cam()
        cam.device_manager = MagicMock()
        cam.active = MagicMock()
        cam._device_removed = False
        cam.stop_grabbing = MagicMock()
        cam.is_grabbing = MagicMock(return_value=True)
        handler = cam.cam_image_handler
        cam.disconnect()
        cam.stop_grabbing.assert_called_once()
        # stop_grabbing() joins the grab threads itself; disconnect must not
        # stack a second join ceiling on top (a wedged stream that cannot be
        # joined would stall the disconnect for two full ceilings).
        handler.stop.assert_not_called()

    def test_disconnect_quiesces_handler_even_when_not_grabbing(self):
        # is_grabbing() reads the ACQUISITION state, which a failed-start
        # rollback can leave False while the grab threads are still alive. A
        # disconnect that skips the handler stop on that reading drops live
        # threads that pin the data stream -- the device's exclusive Control
        # claim then outlives the disconnect and the next OpenDevice(Control)
        # collides with our own zombie hold.
        cam = _ids_lifecycle_cam()
        cam.device_manager = MagicMock()
        cam.active = MagicMock()
        cam._device_removed = False
        cam.stop_grabbing = MagicMock()
        cam.is_grabbing = MagicMock(return_value=False)  # threads may still live
        handler = cam.cam_image_handler  # captured before disconnect nulls it
        cam.disconnect()
        cam.stop_grabbing.assert_not_called()
        handler.stop.assert_called_once()  # quiesced anyway

    def test_disconnect_nulls_handler_to_release_stream(self):
        # disconnect() must drop cam_image_handler: it was constructed with the
        # data stream and ids_peak has no explicit Close() -- release happens by
        # dropping the last Python ref. Leaving the handler pinned keeps the USB3
        # endpoint bound, so a reconnect rebinds the same (possibly wedged) stream.
        cam = _ids_lifecycle_cam()
        cam.device_manager = MagicMock()
        cam.active = MagicMock()
        cam._device_removed = False
        cam.stop_grabbing = MagicMock()
        cam.is_grabbing = MagicMock(return_value=True)
        cam.disconnect()
        assert cam.cam_image_handler is None

    def test_disconnect_on_removed_device_also_nulls_handler(self):
        cam = _ids_lifecycle_cam()
        cam.device_manager = MagicMock()
        cam.active = MagicMock()
        cam._device_removed = True
        cam.disconnect()
        assert cam.cam_image_handler is None


class TestConnectFailureUnregistersCallback:
    """connect() registers the DeviceLost callback partway through, before the
    profile load / handler build. If a later step fails, the failure-cleanup
    path must unregister that callback -- otherwise the self-bound callback
    outlives the aborted connect and can fire a spurious teardown on the next
    removal event of any device in the system."""

    def _drive_connect(self, monkeypatch, dm):
        from _lumascope.drivers import idscamera

        devices = dm.Devices.return_value
        devices.empty.return_value = False
        devices.__getitem__.return_value = _descriptor('SN-OURS')
        monkeypatch.setattr(idscamera.ids_peak.DeviceManager, 'Instance', lambda: dm, raising=False)

        cam = bare_ids_camera()
        # Only the attrs bare_ids_camera() does NOT seed: the DeviceLost
        # registration refs and the teardown latch that connect() would set.
        cam._device_lost_callback = None
        cam._device_lost_callback_handle = None
        cam._async_teardown_started = False
        # bare_ids_camera() seeds a live camera; these tests drive a REAL
        # connect(), which is idempotent on an already-connected instance and
        # would short-circuit before the paths under test.
        cam.active = None
        return cam

    def test_failure_after_register_unregisters_callback(self, monkeypatch):
        dm = MagicMock()
        cam = self._drive_connect(monkeypatch, dm)
        # _load_profile runs AFTER _register_device_callbacks(): force it to fail
        # so the connect aborts with a live registration in place.
        cam._load_profile = MagicMock(side_effect=ids_peak.IOException('profile load boom'))

        # A found camera that fails after its open is raised as its set-up's
        # failure, not told as no camera.
        with pytest.raises(CameraSetupFailedError):
            cam.connect()
        # The callback registered during the aborted connect was torn down.
        dm.UnregisterDeviceLostCallback.assert_called_once()
        assert cam._device_lost_callback is None
        assert cam._device_lost_callback_handle is None

    def test_a_driver_read_fault_after_register_also_unregisters(self, monkeypatch):
        # The driver's own read fault raised AFTER registration is a found
        # camera's failure, not the no-camera case: it is raised as the
        # set-up's, and the cleanup still unregisters -- otherwise the live
        # callback leaks past the aborted connect.
        dm = MagicMock()
        cam = self._drive_connect(monkeypatch, dm)
        cam._load_profile = MagicMock(
            side_effect=CameraReadFailedError("SensorWidth's value was not read")
        )

        with pytest.raises(CameraSetupFailedError):
            cam.connect()
        dm.UnregisterDeviceLostCallback.assert_called_once()
        assert cam._device_lost_callback_handle is None

    def test_a_defect_of_ours_leaves_the_connect_as_itself(self, monkeypatch):
        # Only the camera's failures are told as the camera's: a defect in
        # LVP's own set-up leaves as itself, and the cleanup still unregisters.
        dm = MagicMock()
        cam = self._drive_connect(monkeypatch, dm)
        # a stand-in by design: a defect, which no input produces
        cam._load_profile = MagicMock(side_effect=TypeError('a defect in the set-up'))

        with pytest.raises(TypeError, match='a defect in the set-up'):
            cam.connect()
        dm.UnregisterDeviceLostCallback.assert_called_once()
        assert cam._device_lost_callback_handle is None

    def test_a_serial_read_that_raises_fails_the_connect(self, monkeypatch):
        # The serial is what the presence check finds the camera by: a read of
        # it that fails fails the connect as the camera's identity, never
        # brings the camera up on a stale or generic one.
        dm = MagicMock()
        cam = self._drive_connect(monkeypatch, dm)
        dm.Devices.return_value.__getitem__.return_value.SerialNumber.side_effect = (
            ids_peak.IOException('serial read failed')
        )

        with pytest.raises(CameraSetupFailedError, match='its identity failed'):
            cam.connect()

    def test_a_firmware_read_that_fails_leaves_it_unknown_and_the_connect_goes_on(
        self, monkeypatch
    ):
        # The firmware version is stated, never relied on: its read failing
        # leaves it unknown and the connect goes on to the set-up, as a
        # Basler's does. The set-up fails here only to stop the connect where
        # it can be seen to have passed the identity.
        dm = MagicMock()
        cam = self._drive_connect(monkeypatch, dm)
        real_read = cam.read_node

        def firmware_unreadable(name, node_map='device'):
            if name == 'DeviceFirmwareVersion':
                raise CameraReadFailedError('DeviceFirmwareVersion was not read')
            return real_read(name, node_map)

        cam.read_node = firmware_unreadable
        cam._load_profile = MagicMock(side_effect=ids_peak.IOException('profile load boom'))

        with pytest.raises(CameraSetupFailedError, match='its set-up failed'):
            cam.connect()
        assert cam._device_firmware is None

    def test_no_device_returns_false_and_registers_nothing(self, monkeypatch):
        # No device present: the camera is absent, before anything is opened or
        # registered, so the connect answers False and leaves no callback.
        dm = MagicMock()
        cam = self._drive_connect(monkeypatch, dm)
        dm.Devices.return_value.empty.return_value = True  # no camera found

        assert cam.connect() is False
        assert cam.found is False
        assert cam._device_lost_callback_handle is None


class TestOpenControlRetry:
    """Control access is exclusive on the camera and stays claimed for a short
    window after a prior holder lets go (our own just-released handle on a rapid
    reconnect, a vendor tool, a device re-enumerating). connect() must ride
    out that window with a bounded retry instead of failing the whole bring-up
    on the first denial -- while any NON-denial open fault still propagates
    immediately."""

    _DENIAL = 'Error-Code: 4 (PEAK_RETURN_CODE_BAD_ACCESS): control access denied'

    def _no_sleep(self, monkeypatch):
        from _lumascope.drivers import idscamera

        monkeypatch.setattr(
            idscamera,
            'time',
            SimpleNamespace(
                monotonic=time.monotonic, perf_counter=time.perf_counter, sleep=lambda _s: None
            ),
        )

    def test_denial_then_success_retries(self, monkeypatch):
        self._no_sleep(monkeypatch)
        cam = bare_ids_camera()
        device = MagicMock()
        descriptor = MagicMock()
        descriptor.OpenDevice.side_effect = [ids_peak.BadAccessException(self._DENIAL), device]
        opened, used = cam._open_device_with_retry(descriptor)
        assert opened is device
        assert used is descriptor
        assert descriptor.OpenDevice.call_count == 2

    def test_open_already_variant_also_retries(self, monkeypatch):
        self._no_sleep(monkeypatch)
        cam = bare_ids_camera()
        device = MagicMock()
        descriptor = MagicMock()
        descriptor.OpenDevice.side_effect = [
            ids_peak.BadAccessException('Module 1409...U3-34LxXLS-M-0 is open already!'),
            device,
        ]
        opened, _used = cam._open_device_with_retry(descriptor)
        assert opened is device

    def test_not_available_variant_also_retries(self, monkeypatch):
        # Right after a DeviceReset the device can re-enumerate a beat before
        # its kernel endpoint is openable (IFOpenDevice NOT_AVAILABLE on the
        # driver file); that shape is transient like an access denial.
        self._no_sleep(monkeypatch)
        cam = bare_ids_camera()
        device = MagicMock()
        descriptor = MagicMock()
        descriptor.OpenDevice.side_effect = [
            ids_peak.NotAvailableException(
                'Error-Code: 14 (PEAK_RETURN_CODE_NOT_AVAILABLE): '
                "Opening driver file '\\\\.\\ids_u3vcore-10' failed!"
            ),
            device,
        ]
        opened, _used = cam._open_device_with_retry(descriptor)
        assert opened is device

    def test_non_denial_fault_propagates_without_retry(self, monkeypatch):
        self._no_sleep(monkeypatch)
        cam = bare_ids_camera()
        descriptor = MagicMock()
        descriptor.OpenDevice.side_effect = ids_peak.InternalErrorException(
            'no GenTL producer found'
        )
        with pytest.raises(ids_peak.InternalErrorException):
            cam._open_device_with_retry(descriptor)
        assert descriptor.OpenDevice.call_count == 1

    def test_exhausted_budget_raises_the_denial(self, monkeypatch):
        from _lumascope.drivers import idscamera

        self._no_sleep(monkeypatch)
        cam = bare_ids_camera()
        descriptor = MagicMock()
        descriptor.OpenDevice.side_effect = ids_peak.BadAccessException(self._DENIAL)
        with pytest.raises(ids_peak.BadAccessException):
            cam._open_device_with_retry(descriptor)
        assert descriptor.OpenDevice.call_count == 1 + idscamera._OPEN_CONTROL_RETRIES

    def test_refresh_swaps_in_a_fresh_descriptor_and_returns_it(self, monkeypatch):
        # A denied open can mean the prior holder's release re-enumerated the
        # device; each retry gets the chance to re-resolve the descriptor, and
        # the descriptor actually opened must travel back to the caller -- the
        # serial/key reads that follow must come from the LIVE descriptor, not
        # the stale one passed in (a stale read leaves _device_serial unset,
        # silently disabling unplug detection, which re-matches by serial).
        self._no_sleep(monkeypatch)
        cam = bare_ids_camera()
        device = MagicMock()
        stale = MagicMock()
        stale.OpenDevice.side_effect = ids_peak.BadAccessException(self._DENIAL)
        fresh = MagicMock()
        fresh.OpenDevice.return_value = device
        opened, used = cam._open_device_with_retry(stale, refresh=lambda: fresh)
        assert opened is device
        assert used is fresh
        fresh.OpenDevice.assert_called_once()

    def test_refresh_raise_propagates_and_stops_the_retry(self, monkeypatch):
        # A refresh callback may raise to abort the retry ladder (e.g. a
        # caller bailing on a user disconnect); the helper must let that
        # escape rather than eat it as one more retry round.
        self._no_sleep(monkeypatch)
        cam = bare_ids_camera()
        descriptor = MagicMock()
        descriptor.OpenDevice.side_effect = ids_peak.BadAccessException(self._DENIAL)

        def _abort():
            raise RuntimeError('aborted by disconnect')

        with pytest.raises(RuntimeError, match='aborted by disconnect'):
            cam._open_device_with_retry(descriptor, refresh=_abort)
        assert descriptor.OpenDevice.call_count == 1

    def test_connect_on_a_live_camera_is_idempotent(self):
        # A second connect() would collide with our own exclusive Control
        # handle, and its failure path would then tear down healthy state --
        # so it must decline as an already-connected success, touching nothing.
        cam = bare_ids_camera()
        nodemap_before = cam.remote_nodemap
        assert cam.connect() is True
        assert cam.remote_nodemap is nodemap_before
        assert cam.active is not None

    def _bringup_cam(self, monkeypatch, dm):
        from _lumascope.drivers import idscamera

        monkeypatch.setattr(idscamera.ids_peak.DeviceManager, 'Instance', lambda: dm, raising=False)
        cam = bare_ids_camera()
        cam._device_lost_callback = None
        cam._device_lost_callback_handle = None
        cam._async_teardown_started = False
        return cam

    def test_first_connect_with_initial_active_false_runs_bringup(self, monkeypatch):
        # Before the first connect the base class holds active = False (its
        # documented not-connected initial state), NOT None and NOT a handle.
        # The idempotence guard must read that as not-connected -- otherwise
        # the very first connect() of every session is a silent no-op that
        # reports success while no device was ever opened.
        dm = MagicMock()
        dm.Devices.return_value.empty.return_value = True  # no camera found
        cam = self._bringup_cam(monkeypatch, dm)
        cam.active = False
        assert cam.connect() is False  # ran the bring-up and honestly failed

    def test_device_list_index_race_reads_as_no_camera(self, monkeypatch):
        # The producer can report a phantom device entry that then fails to
        # index (list non-empty, [0] raises) -- observed with no camera
        # attached. That is the no-camera outcome and must be reported as
        # such, not surfaced as a raw IndexError.
        dm = MagicMock()
        devices = dm.Devices.return_value
        devices.empty.return_value = False  # phantom entry listed...
        devices.__getitem__.side_effect = IndexError('index out of range')  # ...gone on index
        cam = self._bringup_cam(monkeypatch, dm)
        cam.active = None
        assert cam.connect() is False  # clean no-camera failure, no raise

    def test_connect_during_teardown_window_runs_bringup(self, monkeypatch):
        # Between a removal being latched and the async teardown nulling the
        # handles, active is still a (dead) handle. connect() in that window
        # must run the full bring-up -- short-circuiting would report success
        # on the dead handle and leave the stale teardown flags set.
        dm = MagicMock()
        dm.Devices.return_value.empty.return_value = True
        cam = self._bringup_cam(monkeypatch, dm)
        cam.active = MagicMock()  # dead-but-not-yet-nulled handle
        cam._async_teardown_started = True
        assert cam.connect() is False  # fell through the guard into bring-up

    def test_a_connected_idle_camera_runs_no_thread(self, monkeypatch):
        # DeviceManager.Update() stops every Python thread while it runs
        # (0.6 s on a present U3-34L), so nothing may call it on a timer
        # while no grab is running: a connect that is not grabbing leaves no
        # thread behind.
        dm = MagicMock()
        dm.Devices.return_value.empty.return_value = False
        cam = self._bringup_cam(monkeypatch, dm)
        cam.active = None
        # a stand-in by design: the IDS SDK is not simulated, so the
        # camera's set-up answers are given.
        for step in ('_load_profile', '_query_dynamic_capabilities', 'init_camera_config'):
            monkeypatch.setattr(cam, step, MagicMock())
        before = set(threading.enumerate())
        assert cam.connect() is True
        started = [t.name for t in threading.enumerate() if t not in before]
        assert started == []


class TestPipelineLifecycle:
    """Stage A (poll -> slot) / Stage B (unpack -> store -> re-queue) wiring, with
    the key invariant: EVERY finished buffer is re-queued exactly once -- the
    worker re-queues what it unpacks, the slot re-queues what newest-wins
    displaces, the poll loop re-queues an incomplete buffer. stop() unblocks the
    parked poll via KillWait and joins both threads. _unpack is faked so these
    cover the threading + buffer lifecycle without the SDK."""

    @staticmethod
    def _wait_until(pred, timeout=2.0):
        deadline = time.monotonic() + timeout
        while not pred() and time.monotonic() < deadline:
            time.sleep(0.01)

    def test_complete_buffer_stored_and_requeued_once(self):
        b0 = _FakeBuffer('b0')
        ds = _FakeDataStream([b0])
        h = _ids_handler(ds)
        stored = []
        h._unpack = lambda buf: (buf.tag, None, 12, 12)
        h._store_frame = (
            lambda img, *, chunks, cut_to, handed_over, significant_bits, white_bits, wire_bytes: (
                stored.append((img, significant_bits, wire_bytes))
            )
        )
        h.start()
        self._wait_until(lambda: stored)
        h.stop()
        # The wire bytes are the buffer's own delivered size, not the array's.
        assert stored == [('b0', 12, 3)]
        assert ds.requeued.count(b0) == 1  # re-queued once, by the worker
        # stop() unblocked the parked poll. The count is >= 1, not == 1: stop() is
        # designed for multiple KillWait+join rounds (_STOP_JOIN_CEILING_S), so the
        # exact number is scheduling-dependent, not a correctness property.
        assert ds.kill_wait_calls >= 1
        assert h._poll_thread is None and h._worker_thread is None

    def test_incomplete_buffer_requeued_once_not_stored(self):
        bad = _FakeBuffer('bad', complete=False)
        ds = _FakeDataStream([bad])
        h = _ids_handler(ds)
        stored = []
        h._unpack = lambda buf: (buf.tag, None, 12, 12)
        h._store_frame = lambda *a, **k: stored.append(a)
        h.start()
        self._wait_until(lambda: bad in ds.requeued)
        h.stop()
        assert stored == []  # nothing stored for an incomplete buffer
        assert ds.requeued.count(bad) == 1  # re-queued once, by the poll loop

    def test_an_incomplete_buffer_is_logged_with_what_it_delivered_against_what_it_expected(
        self, caplog
    ):
        with caplog.at_level(logging.WARNING):
            _ids_handler(_FakeDataStream([]))._log_incomplete(_FakeBuffer('bad', complete=False))
        line = _cam_lines(caplog, logging.WARNING)[-1]
        assert 'delivered=3 expected=4 capacity=2' in line

    def test_a_size_the_sdk_cannot_give_is_named_and_the_others_still_logged(self, caplog):
        # IDS peak 26.06 on the U3-34L answers one of an incomplete buffer's
        # sizes with GC_ERR_NOT_AVAILABLE (bench, 2026-10-20); the sizes it can
        # give still describe the loss.
        class _ExpectedUnavailable(_FakeBuffer):
            def ExpectedDataSize(self):
                raise ids_peak.NotAvailableException('GC_ERR_NOT_AVAILABLE')

        with caplog.at_level(logging.WARNING):
            _ids_handler(_FakeDataStream([]))._log_incomplete(
                _ExpectedUnavailable('bad', complete=False)
            )
        line = _cam_lines(caplog, logging.WARNING)[-1]
        assert 'delivered=3' in line
        assert 'capacity=2' in line
        assert 'expected=<not available: NotAvailableException>' in line

    def _stream(self, buffers, unpack):
        """Run the handler's own threads over ``buffers``, then stop it."""
        ds = _FakeDataStream(list(buffers))
        h = _ids_handler(ds)
        h._unpack = unpack
        h._store_frame = lambda *a, **k: None
        h.start()
        self._wait_until(lambda: len(ds.requeued) == len(buffers))
        h.stop()
        assert len(ds.requeued) == len(buffers)

    def test_incomplete_frames_among_good_ones_are_counted_not_logged_each(self, caplog):
        """An IDS that loses packets steadily wrote a WARNING for every incomplete frame."""
        buffers = [_FakeBuffer(f'b{i}', complete=bool(i % 2)) for i in range(200)]
        with caplog.at_level(logging.WARNING):
            self._stream(buffers, lambda buf: (buf.tag, None, 12, 12))
        lines = _cam_lines(caplog, logging.WARNING)
        assert len(lines) == 2, lines
        assert 'delivered=3 expected=4' in lines[0]
        assert '100 in ' in lines[1] and '(70-80% arrived x100)' in lines[1], lines[1]

    def test_unreadable_buffers_among_good_ones_are_counted_not_logged_each(self, caplog):
        class _Unreadable(_FakeBuffer):
            def IsIncomplete(self):
                raise ids_peak.InternalErrorException('transient fault')

        buffers = [(_FakeBuffer if i % 2 else _Unreadable)(f'b{i}') for i in range(200)]
        with caplog.at_level(logging.WARNING):
            self._stream(buffers, lambda buf: (buf.tag, None, 12, 12))
        lines = _cam_lines(caplog, logging.WARNING)
        assert len(lines) == 2, lines
        assert '(InternalErrorException x100)' in lines[1], lines[1]

    def test_unpack_failures_are_counted_not_logged_each(self, caplog):
        def unpack(buf):
            raise ValueError(f'no pixels in {buf.tag}')

        ds = _FakeDataStream([])
        h = _ids_handler(ds)
        h._unpack = unpack
        h.start()
        with caplog.at_level(logging.WARNING):
            for i in range(20):
                h._slot.put(_FakeBuffer(f'b{i}'), HandOver(i, 0, 0))
                self._wait_until(lambda n=i: len(ds.requeued) == n + 1)
            h.stop()
        lines = _cam_lines(caplog, logging.WARNING)
        assert len(lines) == 2, lines
        assert 'no pixels in b0' in lines[0]
        assert '(ValueError x20)' in lines[1], lines[1]

    def test_newest_wins_requeues_every_buffer_exactly_once(self):
        bufs = [_FakeBuffer(f'b{i}') for i in range(3)]
        ds = _FakeDataStream(list(bufs))
        h = _ids_handler(ds)
        release = threading.Event()
        stored = []

        def slow_unpack(buf):
            release.wait(timeout=5)  # hold the worker so a backlog forms
            return buf.tag, None, 12, 12

        h._unpack = slow_unpack
        h._store_frame = (
            lambda img, *, chunks, cut_to, handed_over, significant_bits, white_bits, wire_bytes: (
                stored.append(img)
            )
        )
        h.start()
        time.sleep(0.3)  # all three drain while the worker is held on b0
        release.set()
        time.sleep(0.3)
        h.stop()
        # b0 was in-flight when the stall hit; b1 is displaced by b2 in the slot,
        # so the worker stores b0 then the freshest (b2), never b1.
        assert 'b2' in stored
        assert 'b1' not in stored
        # The invariant: every buffer returned to the pool exactly once, whether
        # unpacked (worker) or displaced (slot).
        for b in bufs:
            assert ds.requeued.count(b) == 1

    def test_a_frame_replaced_before_the_worker_is_a_gap_in_the_stored_frames_ids(self):
        # The recorder counts a camera's lost frames by the gaps in its frames'
        # FrameID, so each stored frame carries its own buffer's.
        ds = _FakeDataStream([_FakeBuffer(f'b{i}', frame_id=i) for i in (30, 31, 32)])
        h = _ids_handler(ds)
        first_held, last_in_slot, last_stored = (threading.Event() for _ in range(3))
        wait_for_buffer = ds.WaitForFinishedBuffer

        def wait(timeout):
            # 31 and 32 finish while the worker holds 30, so 32 replaces 31.
            if len(ds._pending) == 2:
                assert first_held.wait(timeout=5)
            elif not ds._pending:
                last_in_slot.set()
            return wait_for_buffer(timeout)

        ds.WaitForFinishedBuffer = wait

        def slow_unpack(buf):
            first_held.set()
            assert last_in_slot.wait(timeout=5)
            return np.zeros((2, 2), dtype=np.uint8), None, 8, 8

        h._unpack = slow_unpack
        h.frame_window = None
        stored = []

        def keep(frame):
            stored.append(frame)
            if len(stored) == 2:
                last_stored.set()

        h.register_frame_callback(keep)
        h.start()
        try:
            assert last_stored.wait(timeout=5)
        finally:
            h.stop()
        assert [(frame.chunks or {}).get('FrameID') for frame in stored] == [30, 32]

    def test_worker_survives_unpack_exception_and_still_requeues(self):
        boom = _FakeBuffer('boom')
        good = _FakeBuffer('good')
        ds = _FakeDataStream([boom, good])
        h = _ids_handler(ds)
        stored = []

        def flaky_unpack(buf):
            if buf.tag == 'boom':
                raise ValueError('synthetic unpack failure')
            return buf.tag, None, 12, 12

        h._unpack = flaky_unpack
        h._store_frame = (
            lambda img, *, chunks, cut_to, handed_over, significant_bits, white_bits, wire_bytes: (
                stored.append(img)
            )
        )
        h.start()
        self._wait_until(lambda: 'good' in stored)
        h.stop()
        assert 'good' in stored  # the exception on 'boom' didn't kill the worker
        assert ds.requeued.count(boom) == 1  # re-queued via finally despite raising

    def test_a_frame_is_numbered_and_timed_where_the_poll_thread_hands_it_over(self):
        """The ordinal and steady time are the poll thread's, before the worker's unpack.

        The worker is held in its unpack, as a host that has fallen behind
        holds it: the frame is already numbered, and the time it carries is
        from before the worker was let go. Numbered at the store instead, a
        frame waiting for the worker when a write went out would be placed
        after the write.
        """
        ds = _FakeDataStream([_FakeBuffer('b0')])
        h = _ids_handler(ds)
        release = threading.Event()

        def held_unpack(buf):
            release.wait(timeout=5)
            return np.zeros((2, 2), dtype=np.uint16), None, 12, 12

        h._unpack = held_unpack
        h.start()
        try:
            self._wait_until(lambda: h.frames_delivered == 1)
            assert h.frames_delivered == 1, (
                'the poll thread did not number the frame it handed over'
            )
            assert h.delivered_counts[0] == 0  # the worker has stored nothing yet
            released_ns = host_clock.steady_ns()
            release.set()
            self._wait_until(lambda: h.get_last_image() is not None)
        finally:
            release.set()
            h.stop()
        frame = h.get_last_image()
        assert frame.seq == 1
        assert frame.arrived_ns < released_ns

    def test_stop_is_idempotent_and_joins(self):
        ds = _FakeDataStream([])
        h = _ids_handler(ds)
        h._unpack = lambda buf: (buf.tag, None, 12, 12)
        h.start()
        time.sleep(0.05)
        h.stop()
        h.stop()  # second stop must not raise
        assert h._poll_thread is None and h._worker_thread is None


class TestANewCaptureWaitsForAStoredFrame:
    """grab_new_capture returns a frame the worker stored after the call.

    A frame the worker unpacks but does not store -- one made under another
    window -- is not a new frame: a capture woken by it would hand back the
    frame stored before it asked.
    """

    def _streaming(self):
        from _lumascope.drivers.camera import FrameWindow

        h = _ids_handler(_FakeDataStream([]))
        h._unpack = lambda buf: (buf.tag, None, 12, 12)
        h.frame_window = FrameWindow(acquired_width=8, acquired_height=8, crop=None)
        cam = bare_ids_camera()
        cam.cam_image_handler = h
        stored = threading.Event()
        h.register_frame_callback(lambda frame: stored.set())
        h.start()
        h._slot.put(_FakeBuffer(np.zeros((8, 8), np.uint16)), h.hand_over())
        assert stored.wait(2.0), 'the worker stored no first frame'
        return cam, h

    @staticmethod
    def _new_capture_while_feeding(cam, h, shape):
        # Frames keep arriving through the whole wait, as a stream's do; the
        # 10 ms paces the feed and decides nothing.
        result = []
        waiter = threading.Thread(target=lambda: result.append(cam.grab_new_capture(0.5)))
        waiter.start()
        while waiter.is_alive():
            h._slot.put(_FakeBuffer(np.zeros(shape, np.uint16)), h.hand_over())
            time.sleep(0.01)
        waiter.join()
        return result[0]

    def test_a_frame_of_another_window_does_not_end_the_wait(self):
        cam, h = self._streaming()
        before = cam.grab()
        try:
            got = self._new_capture_while_feeding(cam, h, (4, 4))
        finally:
            h.stop()
        assert got is None, (
            f'returned seq={got.seq}, the frame stored before the call (seq={before.seq})'
        )

    def test_a_frame_stored_after_the_call_ends_it(self):
        cam, h = self._streaming()
        before = cam.grab()
        try:
            got = self._new_capture_while_feeding(cam, h, (8, 8))
        finally:
            h.stop()
        assert got is not None
        assert got.seq > before.seq


class TestANewCaptureLeavesTheStreamToTheWorker:
    """grab_new_capture waits on the store, never on the data stream itself
    (the QueueBuffer-race fix)."""

    def test_grab_new_capture_does_not_drive_data_stream(self):
        # Structural guard: the fix is only safe if grab_new_capture never calls
        # data_stream.WaitForFinishedBuffer / QueueBuffer directly -- those belong
        # to the poll thread / _requeue, the single owners of the SDK stream.
        import ast
        import inspect
        import textwrap

        src = textwrap.dedent(inspect.getsource(IDSCamera.grab_new_capture))
        tree = ast.parse(src)
        bad = [
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and node.attr in ('WaitForFinishedBuffer', 'QueueBuffer')
        ]
        assert bad == [], (
            'grab_new_capture must not drive the data stream directly; route '
            f'through the handler store instead. Found: {bad}'
        )


class TestLiveExposureMinimum:
    """min_exposure must report the camera's LIVE ExposureTime node
    minimum, not the value cached in the profile at connect.

    The node minimum moves from the connect-time value as the readout
    changes (it falls at binning 2 on the U3-34LxXLS-M), so the accessor
    reads the live node and callers get the floor the camera honours now.
    """

    def test_reports_live_node_minimum_not_cached_profile(self):
        from types import SimpleNamespace

        cam = bare_ids_camera()
        # Live node floor (us) has risen above the connect-time cache.
        cam.remote_nodemap = _RecordingNodemap(
            preset={'ExposureTime': _RecordingNode(minimum=37.171717, maximum=2e6)}
        )
        cam.profile = SimpleNamespace(exposure_min_us=31.0)

        # ms: live 0.037171717, NOT the cached 0.031.
        assert cam.min_exposure == pytest.approx(0.037171717)

    def test_falls_back_to_cached_floor_when_inactive(self):
        from types import SimpleNamespace

        cam = bare_ids_camera()
        cam.active = False
        cam.profile = SimpleNamespace(exposure_min_us=31.0)

        assert cam.min_exposure == pytest.approx(0.031)

    def test_a_failed_node_read_raises_rather_than_answering_the_cached_floor(self):
        """The cached floor answered in its place would be told as the live
        one, and can be the stale value the live read exists to replace."""
        from types import SimpleNamespace

        from _lumascope.drivers.exceptions import CameraReadFailedError

        class _MinimumFails(_RecordingNode):
            def Minimum(self):
                raise ids_peak.IOException('peak: read failed')

        cam = bare_ids_camera()
        cam.remote_nodemap = _RecordingNodemap(preset={'ExposureTime': _MinimumFails()})
        cam.profile = SimpleNamespace(exposure_min_us=31.0)

        with pytest.raises(CameraReadFailedError, match="ExposureTime's range"):
            _ = cam.min_exposure


def _unanswered() -> Exception:
    """The SDK's timeout, as the camera not answering raises it.

    The suite's ``ids_peak`` stand-in carries the SDK's exception classes, so
    this is the type a real body raises: a getter turns it into
    ``CameraReadFailedError``, and a writer's classifier reads it as no answer.
    """
    # The node is not named, so a writer's words must name its setting themselves.
    return ids_peak.TimeoutException('GC_ERR_TIMEOUT: timeout waiting for the device')


class _SdkNode:
    """One remote node: a value, its range, and the accesses the camera does
    not answer.

    ``unanswered`` names the methods that time out, ``refused`` the ones
    the camera refuses. ``unanswered_reads`` times the value reads out only
    ``'before'`` the node is first written or only ``'after'`` it, to tell a
    read ahead of a write from a read-back. ``resets`` is a node a write of
    this one turns False, as a readout write resets the U3-34L's
    HighConversionGain; which readout node does it on the body is not
    recorded, so a test names it, and none does it by default.
    """

    def __init__(
        self,
        name,
        value=1,
        minimum=1,
        maximum=4096,
        increment=1,
        entries=(),
        unanswered=(),
        unanswered_reads=None,
        refused=(),
        resets=None,
    ):
        self.name = name
        self.value = value
        self._range = {'Minimum': minimum, 'Maximum': maximum, 'Increment': increment}
        self._entries = entries
        self.unanswered = set(unanswered)
        self.unanswered_reads = unanswered_reads
        self.refused = set(refused)
        self.resets = resets
        self.writes = []

    def _ask(self, method):
        if method in self.unanswered:
            raise _unanswered()
        if method in self.refused:
            raise ids_peak.BadAccessException(f'GC_ERR_ACCESS_DENIED: {self.name} refused')

    def _written(self, v):
        self.writes.append(v)
        self.value = v
        if self.resets is not None:
            self.resets.value = False

    def _read(self, method):
        self._ask(method)
        when = 'after' if self.writes else 'before'
        if self.unanswered_reads == when:
            raise _unanswered()

    def Value(self):
        self._read('Value')
        return self.value

    def CurrentEntry(self):
        self._read('CurrentEntry')
        return SimpleNamespace(SymbolicValue=lambda: self.value)

    def AvailableEntries(self):
        self._read('AvailableEntries')
        return [SimpleNamespace(SymbolicValue=lambda e=e: e) for e in self._entries]

    def Minimum(self):
        self._read('Minimum')
        return self._range['Minimum']

    def Maximum(self):
        self._read('Maximum')
        return self._range['Maximum']

    def Increment(self):
        self._read('Increment')
        return self._range['Increment']

    def SetValue(self, v):
        self._ask('SetValue')
        self._written(v)

    def SetCurrentEntry(self, entry):
        self._ask('SetCurrentEntry')
        self._written(entry)

    def IsReadable(self):
        return True


class _SdkEnumNode(_SdkNode, ids_peak.EnumerationNode):
    """An enumeration node: its value read is its current entry's name."""


class _SdkNodemap:
    def __init__(self, nodes):
        self.nodes = {node.name: node for node in nodes}

    def FindNode(self, name):
        return self.nodes[name]

    def HasNode(self, name):
        return name in self.nodes


def _camera_answering_except(*overrides: _SdkNode):
    """A connected IDS body whose nodes answer, but for the ones overridden."""
    cam = bare_ids_camera()
    cam.profile = CameraProfile()
    cam._gain_selector = 'AnalogAll'
    nodes = {
        node.name: node
        for node in (
            _SdkNode('ExposureTime', value=10000.0, minimum=20.0, maximum=2e6),
            _SdkNode('Gain', value=1.0, minimum=1.0, maximum=31.62),
            _SdkEnumNode('GainSelector', value='AnalogAll'),
            _SdkNode('Width', value=3504, minimum=48, maximum=3504, increment=48),
            _SdkNode('Height', value=3544, minimum=4, maximum=3544, increment=4),
            _SdkNode('OffsetX', value=0, minimum=0, increment=8),
            _SdkNode('OffsetY', value=0, minimum=0, increment=2),
            _SdkNode('BinningVertical', value=1, maximum=2),
            _SdkNode('BinningHorizontal', value=1, maximum=2),
            _SdkEnumNode('PixelFormat', value='Mono8', entries=('Mono8', 'Mono12')),
            _SdkNode('BlackLevel', value=3.0, minimum=0.0, maximum=255.0),
            _SdkEnumNode('BlackLevelAuto', value='Off'),
        )
    }
    nodes.update({node.name: node for node in overrides})
    cam.remote_nodemap = _SdkNodemap(nodes.values())
    return cam


# writer: (the node whose write decides it, that write's method, the call,
# the setting its words name)
_DECIDING_WRITES = {
    'gain': ('Gain', 'SetValue', lambda cam: cam.gain(6.0), 'Gain'),
    'exposure_t': ('ExposureTime', 'SetValue', lambda cam: cam.exposure_t(20.0), 'Exposure'),
    'set_frame_size': (
        'Width',
        'SetValue',
        lambda cam: cam.set_frame_size(1900, 1900),
        'Width',
    ),
    'set_binning_size': (
        'BinningVertical',
        'SetValue',
        lambda cam: cam.set_binning_size(2),
        'Binning',
    ),
    'set_pixel_format': (
        'PixelFormat',
        'SetCurrentEntry',
        lambda cam: cam.set_pixel_format('Mono12'),
        'PixelFormat',
    ),
    'set_black_level': (
        'BlackLevel',
        'SetValue',
        lambda cam: cam.set_black_level(3.0),
        'BlackLevel',
    ),
}


class TestASettingWriteTheCameraDoesNotAnswer:
    """A setting write the camera does not answer is told apart from one it
    refused: the refusal raises CameraWriteFailedError, the unanswered write
    raises CameraNoAnswerError so the API can send it once more, and the camera is not
    taken for removed (a timeout is a camera still on the bus).

    A read the write cannot be computed without is a no-answer too: nothing
    was written, and the write may be sent again. A read that is only a
    short-cut ahead of the write, or a read-back after it, does not turn an
    applied write into a failed one.

    Of the setting writers the API reaches, the IDS driver writes six nodes.
    Its auto-gain and auto-exposure members refuse before touching the
    camera (no hardware auto mode), and it has no conversion-gain or
    line-noise-reduction member.
    """

    def test_every_unanswered_deciding_write_raises_no_answer_and_keeps_the_camera(self):
        from _lumascope.drivers.exceptions import CameraNoAnswerError

        offenders = []
        for writer, (node_name, method, write, setting) in _DECIDING_WRITES.items():
            cam = _camera_answering_except()
            cam.remote_nodemap.nodes[node_name].unanswered.add(method)
            try:
                result = write(cam)
            except CameraNoAnswerError as e:
                if e.reason != 'camera_no_answer':
                    offenders.append(f'{writer}: reason {e.reason!r}')
                if setting not in str(e):
                    offenders.append(f'{writer}: words {str(e)!r} do not name {setting}')
                if 'GC_ERR_TIMEOUT' not in str(e):
                    offenders.append(f"{writer}: words {str(e)!r} drop the SDK's text")
            except Exception as e:
                offenders.append(f'{writer}: raised {type(e).__name__}({e})')
            else:
                offenders.append(f'{writer}: returned {result!r}')
            if cam._mark_disconnected.called or cam._device_removed:
                offenders.append(f'{writer}: took the camera for removed')
        assert offenders == []

    def test_an_unanswered_frame_size_leaves_no_window_the_camera_may_not_have(self):
        from _lumascope.drivers.exceptions import CameraNoAnswerError

        cam = _camera_answering_except()
        cam.remote_nodemap.nodes['Height'].unanswered.add('SetValue')
        with pytest.raises(CameraNoAnswerError):
            cam.set_frame_size(1900, 1900)
        assert cam._frame_window is None

    def test_an_unanswered_read_the_write_needs_writes_nothing(self):
        """A range or entry list the write reads in its own body (``_bounds``,
        ``_entries``) is a no-answer (sent again by the API); a getter the
        write reads first (the frame grid, the auto black level) raises its
        read failure, refused by the API as a write not sent. Either way
        nothing is written."""
        from _lumascope.drivers.exceptions import CameraNoAnswerError

        # writer: (the node read ahead of the write, that read, the call, the
        # setting's own node, what it raises). Gain's selector is written before
        # its range is read, since the range is the selected amplifier's; Gain
        # is not.
        # exposure_t reads nothing ahead of its write: the request is written
        # as asked.
        reads = {
            'gain': ('Gain', 'Maximum', lambda cam: cam.gain(6.0), 'Gain', CameraNoAnswerError),
            'set_frame_size': (
                'Width',
                'Increment',
                lambda cam: cam.set_frame_size(1900, 1900),
                'Width',
                CameraReadFailedError,
            ),
            'set_black_level': (
                'BlackLevelAuto',
                'CurrentEntry',
                lambda cam: cam.set_black_level(3.0),
                'BlackLevel',
                CameraReadFailedError,
            ),
            'set_pixel_format': (
                'PixelFormat',
                'AvailableEntries',
                lambda cam: cam.set_pixel_format('Mono12'),
                'PixelFormat',
                CameraNoAnswerError,
            ),
            # The selector left unresolved at connect is resolved by the write.
            'gain (its selector)': (
                'GainSelector',
                'AvailableEntries',
                lambda cam: (setattr(cam, '_gain_selector', None), cam.gain(6.0))[1],
                'Gain',
                CameraNoAnswerError,
            ),
        }
        offenders = []
        for writer, (node_name, method, write, setting_node, raises) in reads.items():
            cam = _camera_answering_except()
            cam.remote_nodemap.nodes[node_name].unanswered.add(method)
            try:
                result = write(cam)
            except (CameraNoAnswerError, CameraReadFailedError) as e:
                if type(e) is not raises:
                    offenders.append(f'{writer}: raised {type(e).__name__}, not {raises.__name__}')
                elif 'GC_ERR_TIMEOUT' not in str(e):
                    offenders.append(f"{writer}: words {str(e)!r} drop the SDK's text")
            except Exception as e:
                offenders.append(f'{writer}: raised {type(e).__name__}({e})')
            else:
                offenders.append(f'{writer}: returned {result!r}')
            if cam.remote_nodemap.nodes[setting_node].writes:
                offenders.append(f'{writer}: wrote {setting_node} after the read failed')
        assert offenders == []

    def test_a_binning_write_whose_binning_read_is_not_answered_writes_nothing(self):
        # Binning reads the current factor ahead of its write, to know whether
        # the window still fits; a read that fails sends nothing.
        cam = _camera_answering_except(
            _SdkNode('BinningVertical', value=1, maximum=2, unanswered_reads='before')
        )
        with pytest.raises(CameraReadFailedError, match='GC_ERR_TIMEOUT'):
            cam.set_binning_size(2)
        assert cam.remote_nodemap.nodes['BinningVertical'].writes == []

    def test_a_read_back_the_camera_does_not_answer_is_the_write_applied(self):
        """The write took; only the level in effect is unknown, so nothing is answered."""
        cam = _camera_answering_except(
            _SdkNode('BlackLevel', value=0.0, minimum=0.0, maximum=255.0, unanswered_reads='after')
        )
        assert cam.set_black_level(3.0) is None
        assert cam.remote_nodemap.nodes['BlackLevel'].writes == [3.0]


def _ids_with(nodes: dict):
    """An IDS camera whose remote nodemap holds exactly ``nodes``."""
    cam = bare_ids_camera()
    cam.remote_nodemap.HasNode.side_effect = lambda name: name in nodes
    cam.remote_nodemap.FindNode.side_effect = nodes.__getitem__
    return cam


class TestConversionGain:
    """``supports_conversion_gain_mode`` and ``set_conversion_gain_mode`` on the
    IDS body: the node is ``HighConversionGain``, a boolean where the
    firmware has it (3.95, read on a U3-34L); a body without it is
    unsupported, and a node of another type is reported, not driven."""

    def test_a_boolean_node_is_supported_and_high_and_low_reach_it_as_true_and_false(self):
        node = ids_peak.BooleanNode(False)
        cam = _ids_with({'HighConversionGain': node})
        assert cam.supports_conversion_gain_mode() is True
        cam.set_conversion_gain_mode('High')
        assert node.Value() is True
        cam.set_conversion_gain_mode('Low')
        assert node.Value() is False

    def test_a_body_without_the_node_is_unsupported_and_a_write_is_refused(self):
        cam = _ids_with({})
        assert cam.supports_conversion_gain_mode() is False
        with pytest.raises(CameraWriteFailedError, match='does not offer it'):
            cam.set_conversion_gain_mode('High')

    def test_a_node_that_is_not_a_boolean_is_reported_and_not_written(self):
        node = ids_peak.EnumerationNode('HCG')
        node.SetCurrentEntry = MagicMock()
        node.SetValue = MagicMock()
        cam = _ids_with({'HighConversionGain': node})
        with pytest.raises(CameraWriteFailedError, match=r"reads 'HCG', not a boolean"):
            cam.set_conversion_gain_mode('High')
        node.SetCurrentEntry.assert_not_called()
        node.SetValue.assert_not_called()

    def test_a_node_with_no_value_to_read_is_reported_and_not_written(self):
        node = ids_peak.BooleanNode(False, readable=False)
        node.SetValue = MagicMock()
        cam = _ids_with({'HighConversionGain': node})
        with pytest.raises(CameraWriteFailedError, match='holds no value to read'):
            cam.set_conversion_gain_mode('High')
        node.SetValue.assert_not_called()

    def test_a_probe_that_fails_raises_a_failed_read(self):
        cam = bare_ids_camera()
        cam.remote_nodemap.HasNode.side_effect = ids_peak.Exception('peak: probe failed')
        with pytest.raises(CameraReadFailedError, match='HighConversionGain probe failed'):
            cam.supports_conversion_gain_mode()


def _ids_scope(*overrides: _SdkNode):
    """The camera API over the real IDS driver on a U3-34L body whose nodes
    answer, but for the ones overridden, bound to the template's settings."""
    from _lumascope.drivers import camera_profiles
    from _lumascope.modules.lumascope_api import Lumascope
    from tests.scope_fakes import (
        bind_settings_like_a_session,
        give_camera_and_imaging,
        give_camera_capabilities,
        give_stub_lanes,
    )

    cam = _camera_answering_except(
        _SdkEnumNode('PixelFormat', value='Mono10g40IDS', entries=('Mono10g40IDS', 'Mono12g24IDS')),
        *overrides,
    )
    cam.profile = camera_profiles.lookup_profile('U3-34L0XCP-M')
    cam.cam_image_handler = None
    cam._device_removed = False
    # A readout write that resets the conversion gain is the U3-34L's.
    # a stand-in by design: a fault the simulated camera cannot produce (a simulator gap)
    scope = Lumascope.__new__(Lumascope)
    scope._camera_driver = cam
    give_stub_lanes(scope)
    give_camera_capabilities(scope, cam)
    camera = give_camera_and_imaging(scope)
    bind_settings_like_a_session(scope)
    return camera, cam


# The readout writes, each with the nodes it writes: the binning frames
# after it, so it writes the window's nodes too.
_READOUT_WRITES = {
    'set_image_mode': (
        lambda camera: camera.set_image_mode(ImageMode.SCIENTIFIC),
        ('PixelFormat',),
    ),
    'set_binning': (
        lambda camera: camera.set_binning(2),
        ('OffsetX', 'OffsetY', 'BinningVertical', 'BinningHorizontal', 'Width', 'Height'),
    ),
    'set_frame_size': (
        lambda camera: camera.set_frame_size(1000, 1000),
        ('OffsetX', 'OffsetY', 'Width', 'Height'),
    ),
}


def test_binning_by_the_factor_held_keeps_the_frame_where_it_is_on_the_sensor():
    """``set_binning`` keeps the framed region: by the factor the camera
    already holds, the IDS body's centering offsets stay where the frame put
    them (its binning write zeroes them, and a frame of an unchanged size is
    not written again to re-center it)."""
    camera, cam = _ids_scope()
    camera.set_frame_size(1900, 1900)
    nodes = cam.remote_nodemap.nodes
    centered = (nodes['OffsetX'].value, nodes['OffsetY'].value)

    camera.set_binning(1)

    assert centered != (0, 0)
    assert (nodes['OffsetX'].value, nodes['OffsetY'].value) == centered
    assert (camera.frame_size.width, camera.frame_size.height) == (1900, 1900)


def test_binning_left_on_one_axis_by_a_refused_write_is_written_again_by_that_factor():
    """A binning write refused between its axes leaves the camera at one
    factor vertically and another horizontally; ``set_binning`` by that
    factor again writes both, so the camera is not left binned by halves."""
    from _lumascope.modules.exceptions import CameraSettingFailedError

    camera, cam = _ids_scope()
    nodes = cam.remote_nodemap.nodes
    nodes['BinningHorizontal'].refused.add('SetValue')
    with pytest.raises(CameraSettingFailedError):
        camera.set_binning(2)
    nodes['BinningHorizontal'].refused.clear()

    camera.set_binning(2)

    assert (nodes['BinningVertical'].value, nodes['BinningHorizontal'].value) == (2, 2)


class TestHighConversionGainAcrossAReadoutWrite:
    """``CameraAPI`` on the IDS driver: an image-mode, binning or frame write
    leaves high conversion gain as it was, on a body that resets the mode
    when a readout node is written (the U3-34L, firmware 4.0, ids_peak 1.17);
    where the mode cannot be put back, the write is refused and the API holds
    the mode not known."""

    def test_every_readout_write_keeps_the_mode_whichever_node_resets_it(self):
        offenders = []
        for writer, (write, nodes) in _READOUT_WRITES.items():
            for node_name in nodes:
                hcg = _SdkNode('HighConversionGain', value=False)
                camera, cam = _ids_scope(hcg)
                cam.remote_nodemap.nodes[node_name].resets = hcg
                camera.set_high_conversion_gain(True)
                write(camera)
                if hcg.value is not True:
                    offenders.append(
                        f'{writer}, reset by {node_name}: the camera holds {hcg.value}'
                    )
                if camera.high_conversion_gain is not True:
                    offenders.append(
                        f'{writer}, reset by {node_name}: the API holds '
                        f'{camera.high_conversion_gain}'
                    )
        assert offenders == []

    def test_a_readout_write_refused_or_not_put_back_holds_the_mode_not_known(self):
        """Refused at its own node, a readout write may have reset the mode
        before it; landed and the mode refused after it, the mode is off."""
        from _lumascope.modules.exceptions import CameraSettingFailedError

        offenders = []
        for case, refused_node, method in (
            ('the binning refused', 'BinningHorizontal', 'SetValue'),
            ('the mode not put back', 'HighConversionGain', 'SetValue'),
        ):
            hcg = _SdkNode('HighConversionGain', value=False)
            camera, cam = _ids_scope(hcg)
            cam.remote_nodemap.nodes['BinningVertical'].resets = hcg
            camera.set_high_conversion_gain(True)
            cam.remote_nodemap.nodes[refused_node].refused.add(method)
            try:
                camera.set_binning(2)
            except CameraSettingFailedError as refused:
                if refused.reason != 'camera_rejected':
                    offenders.append(f'{case}: reason {refused.reason!r}')
            else:
                offenders.append(f'{case}: not refused')
            if camera.high_conversion_gain is not None:
                offenders.append(f'{case}: the API holds {camera.high_conversion_gain}')
        assert offenders == []

    def test_a_refused_readout_write_on_a_body_without_the_mode_keeps_it_off(self):
        from _lumascope.modules.exceptions import CameraSettingFailedError

        camera, cam = _ids_scope()
        # Off held, as bring-up applies the stored setting.
        camera.set_high_conversion_gain(False)
        assert camera.high_conversion_gain is False
        cam.remote_nodemap.nodes['BinningHorizontal'].refused.add('SetValue')
        with pytest.raises(CameraSettingFailedError) as refused:
            camera.set_binning(2)
        assert refused.value.reason == 'camera_rejected'
        assert camera.high_conversion_gain is False


# The IDS library's close at exit. Each close runs in a fresh interpreter: the
# watchdog it arms is the process's one faulthandler timer, which would replace
# pytest's own, and its exit ends the process it fires in. The child takes the
# suite's SDK stand-ins, closes as the exit hook does, and prints what it saw.
_CLOSE_CHILD = r"""
import json, logging, re, sys
from tests.conftest import install_mock_deps
install_mock_deps()
from _lumascope.lib import log_helpers
from _lumascope.drivers import idscamera

mode, crash_path, log_path = sys.argv[1:4]
log_helpers.crash_file = open(crash_path, 'w')
handler = logging.FileHandler(log_path)
logging.getLogger('LVP').addHandler(handler)
logging.getLogger('LVP').setLevel(logging.INFO)

def close_that_never_returns():
    # A C call that keeps the GIL, as the binding's Library_Close does: the
    # regular expression engine never releases it.
    re.match(r'(a+)+$', 'a' * 64 + 'b')

def close_that_fails():
    raise idscamera.ids_peak.Exception('close failed')

idscamera.ids_peak.Library.Close = (
    close_that_never_returns if mode == 'hang' else close_that_fails
)
idscamera._LIBRARY_CLOSE_BOUND_S = 1.0
idscamera._ids_library_initialized = True
try:
    idscamera._ids_library_cleanup()
    raised = None
except Exception as e:
    raised = repr(e)
print(json.dumps({'raised': raised, 'still_open': idscamera._ids_library_initialized}))
"""


def _close_at_exit(mode, tmp_path):
    """Close the library in a child; its exit code, what it printed, its crash file and log."""
    crash, log = tmp_path / 'fatal_errors.log', tmp_path / 'lumaviewpro.log'
    try:
        result = subprocess.run(
            [sys.executable, '-c', _CLOSE_CHILD, mode, str(crash), str(log)],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired as hung:
        pytest.fail(f'the close held the process past its bound: {hung.stderr!r}')
    return result, crash.read_text(), log.read_text()


@pytest.mark.slow
def test_a_close_that_never_returns_ends_the_process_with_its_place_recorded(tmp_path):
    result, crash, log = _close_at_exit('hang', tmp_path)
    assert result.returncode == 1, (result.stdout, result.stderr)
    assert '_ids_library_cleanup' in crash, crash
    assert 'Closing the IDS library' in log, log


@pytest.mark.slow
def test_a_close_that_fails_is_raised_to_the_exit_report(tmp_path):
    result, _crash, log = _close_at_exit('fail', tmp_path)
    assert result.returncode == 0, (result.stdout, result.stderr)
    seen = json.loads(result.stdout.splitlines()[-1])
    assert seen == {'raised': "Exception('close failed')", 'still_open': False}, seen
    assert 'IDS library closed in' not in log, log


def test_the_ids_library_is_opened_once_a_process(monkeypatch):
    from _lumascope.drivers import idscamera

    initialize = MagicMock()
    monkeypatch.setattr(idscamera.ids_peak.Library, 'Initialize', initialize, raising=False)
    monkeypatch.setattr(idscamera, '_ids_library_initialized', False)
    dm = MagicMock()
    dm.Devices.return_value.empty.return_value = False
    dm.Devices.return_value.__getitem__.return_value = _descriptor('SN-OURS')
    monkeypatch.setattr(idscamera.ids_peak.DeviceManager, 'Instance', lambda: dm, raising=False)

    bare_ids_camera()._find_device()
    bare_ids_camera()._find_device()

    assert initialize.call_count == 1
