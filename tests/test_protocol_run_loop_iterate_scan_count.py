"""Regression: the scan_started event must report the remaining-scan count
from the scan that sent it, not whatever the run loop has advanced to by the
time Kivy runs the deferred delivery.

The run loop delivers scan_started through the UI dispatcher (Kivy
Clock.schedule_once), which defers the call to the UI thread while the worker
loop continues into a multi-second scan. If the delivery read the loop's
state when it ran instead of carrying its values, every deferred handler
would read the final remaining-scan count, so a multi-scan run reports the
same number (or zero) for every scan instead of counting down.

This test defers the scheduled deliveries (captures them without running
them), drives two scans, then runs them and asserts they counted down.
"""

import threading
import time
from types import MethodType, SimpleNamespace
from unittest import mock

from _lumascope.modules.protocol_run_loop import ProtocolRunLoop
from _lumascope.modules.protocol_state_machine import ProtocolState
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.run_outcome import PendingRunOutcome
from _lumascope.modules.sequenced_capture_runner import SequencedCaptureRunner


def _make_two_scan_parent():
    p = SimpleNamespace()
    p._n_scans = 2
    p._scan_count = 0
    # Real remaining-scan semantics: n_scans - scan_count, counting down as
    # scans complete (scan_count is incremented inside the loop).
    p._remaining_scans = lambda: p._n_scans - p._scan_count
    p._aborted = threading.Event()
    p._state = ProtocolState.RUNNING
    # The production predicate over the stub's own state, so the stub
    # cannot answer 'is a run live' differently from the runner.
    p._is_run_live = MethodType(SequencedCaptureRunner._is_run_live, p)
    # The loop takes the camera first; a stub with a mock scope has no lane to wait for.
    p._take_camera = lambda: None
    p._scope = mock.MagicMock()
    p._protocol = mock.MagicMock()
    p._protocol.period_s = 0.0
    p._parent_dir = None  # skip the disk-space branch
    # _start_t is a monotonic timestamp (seconds); set it an hour in the past so
    # the period-0 pacing check fires immediately.
    p._start_t = time.monotonic() - 3600.0
    p._curr_step = 0
    p._af_future = None
    p._scan_first_capture_t = None

    # The run loop drives per-scan state + the scan-count increment through the
    # runner's own methods now (single-owner counters); the stub resets the
    # per-scan state to match.
    def _reset_scan_state():
        p._curr_step = 0
        p._af_future = None
        p._scan_first_capture_t = None

    p._reset_scan_state = _reset_scan_state
    p._is_scanning = False
    # The scan count, the schedule and the period the events report are the
    # runner's own members over the stub's state.
    for member in (
        'advance_scan_count',
        '_begin_scan',
        '_end_failed_scan',
        '_scan_schedule',
        '_protocol_period_s',
    ):
        setattr(p, member, MethodType(getattr(SequencedCaptureRunner, member), p))
    p._step_executor = mock.MagicMock()
    p._scan_in_progress = mock.MagicMock()
    p._set_state = mock.MagicMock()
    p.end_scan = mock.MagicMock()
    p.end_run_fatally = mock.MagicMock()
    p._cleanup = mock.MagicMock()
    p._protocol_state_lock = threading.Lock()
    p._auto_gain_armed_step = -1
    p.LOGGER_NAME = 'TEST'
    # A GUI's events, which the tests below defer as the Kivy clock would.
    p._events = RunEvents(scan_started=mock.MagicMock(), on_ui_thread=True)
    # The run loop itself increments _scan_count once per completed scan, so
    # remaining_scans() counts down across iterations without extra help here.
    return p


def test_iterate_callback_reports_per_scan_remaining_count():
    p = _make_two_scan_parent()
    loop = ProtocolRunLoop(p)

    deferred = []

    def _capture(callback, *_a, **_k):
        # Simulate Kivy deferral: stash the callback, run it later.
        deferred.append(callback)

    with mock.patch('_lumascope.modules.run_events.schedule_ui', _capture):
        loop._run_loop_inner(PendingRunOutcome())

    # Two scans ran, so two scan_started deliveries were scheduled.
    assert len(deferred) == 2

    # Run the deferred deliveries now (as the Kivy clock would, after the loop
    # advanced) and capture what remaining-scan count each reported.
    for cb in deferred:
        cb(0)

    reported = [call.args[0].scans_remaining for call in p._events.scan_started.call_args_list]
    assert reported == [2, 1]


def test_each_scan_event_names_its_scan_by_its_index_from_0():
    p = _make_two_scan_parent()
    p._events = RunEvents(scan_started=mock.MagicMock(), scan_ended=mock.MagicMock())

    ProtocolRunLoop(p)._run_loop_inner(PendingRunOutcome())

    started = [call.args[0].scan_index for call in p._events.scan_started.call_args_list]
    ended = [call.args[0].scan_index for call in p._events.scan_ended.call_args_list]
    assert (started, ended) == ([0, 1], [0, 1])


def test_scan_pacing_waits_on_monotonic_period():
    """Inter-scan pacing compares a MONOTONIC elapsed against the period in
    seconds. With _start_t set to 'now' and a 100 s period, the loop must WAIT on
    the second scan (only ~0 s of monotonic time has elapsed) rather than firing
    it. A wall-clock _start_t in the past, or a backward clock jump, must not be
    able to rush or stall the schedule.
    """
    p = _make_two_scan_parent()
    p._protocol.period_s = 100.0
    p._start_t = time.monotonic()  # just started: ~0 s elapsed

    loop = ProtocolRunLoop(p)

    # The pacing branch waits on the Stop event for the unmet period; a Stop
    # at the first wait ends the loop instead of waiting the period out.
    class _StopAtTheWait(threading.Event):
        def wait(self, timeout=None):
            self.set()
            return True

    p._aborted = _StopAtTheWait()

    deferred = []
    with mock.patch('_lumascope.modules.run_events.schedule_ui', lambda cb: deferred.append(cb)):
        loop._run_loop_inner(PendingRunOutcome())

    for cb in deferred:
        cb(0)

    # Scan 0 fired (its scan_started was scheduled); scan 1 hit the pacing wait
    # and aborted, so exactly one scan_started delivery fired -- the period gated
    # on monotonic time, not on a stale wall-clock _start_t (which sat an hour in
    # the past in the helper and would have fired immediately).
    assert p._events.scan_started.call_count == 1
