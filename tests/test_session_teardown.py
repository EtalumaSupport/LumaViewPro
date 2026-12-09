# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""shutdown() tears down what the session owns, by the two ownership facts.

A headless host used to get a session whose shutdown() left the camera
streaming and the motion monitor alive: the hardware half of the
teardown (the LED drain through the io lane, motion stopped, the scope
disconnected) lived only in the GUI's close handler. Now shutdown() runs
that half for a scope a factory built, and leaves a caller's scope
alone, lanes running. The bundle the session holds always stops. The
rows below are the construction paths, each with the teardown it must
get.
"""

import atexit
import logging
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from _lumascope.modules.live_work import SessionLifecycle
import _lumascope.modules.scope_session as scope_session_module
from _lumascope.modules.exceptions import ScopeDisconnectFailedError
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.sequential_io_executor import IOTask
from tests.log_capture import messages, records_of
from tests.scope_fakes import build_scope
from tests.settings_fixtures import complete_settings


def _wait_dead(thread, seconds=2.0):
    end = time.monotonic() + seconds
    while thread is not None and thread.is_alive() and time.monotonic() < end:
        time.sleep(0.02)


def _record_unregister(monkeypatch):
    seen = []
    real = atexit.unregister

    def record(fn):
        seen.append(getattr(fn, '__qualname__', repr(fn)))
        return real(fn)

    monkeypatch.setattr(atexit, 'unregister', record)
    return seen


def _spy_lane(lane):
    """The order of LED-drain submissions and the lane's own shutdown."""
    events = []
    real_put, real_shutdown = lane.put, lane.shutdown

    def put(task, *args, **kwargs):
        events.append(('put', getattr(getattr(task, 'action', None), '__name__', '?')))
        return real_put(task, *args, **kwargs)

    def shutdown(*args, **kwargs):
        events.append(('shutdown',))
        return real_shutdown(*args, **kwargs)

    lane.put, lane.shutdown = put, shutdown
    return events


def _drain_before_lane_shutdown(events):
    puts = [i for i, e in enumerate(events) if e[0] == 'put' and e[1] == 'force_off']
    shuts = [i for i, e in enumerate(events) if e[0] == 'shutdown']
    return bool(puts) and bool(shuts) and puts[0] < shuts[0]


@pytest.fixture
def session_log(caplog):
    """What the session module has logged so far in the test."""
    caplog.set_level(logging.DEBUG)
    return lambda: records_of(caplog, scope_session_module)


class TestAFactoryBuiltScopeIsTornDown:
    def test_over_the_factorys_own_bundle(self, tmp_path, monkeypatch):
        unregistered = _record_unregister(monkeypatch)
        session = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
        scope = session.scope
        stop_motion = MagicMock(wraps=scope.motion._stop)
        monkeypatch.setattr(scope.motion, '_stop', stop_motion)
        events = _spy_lane(session.executor_bundle.io_executor)
        try:
            session.shutdown()
            monitor = scope.motion._motion_monitor_thread
            _wait_dead(monitor)
            assert scope.imaging.read_streaming() is False, 'shutdown() left the camera streaming'
            assert monitor is None or not monitor.is_alive(), (
                'shutdown() left the motion monitor alive'
            )
            assert 'Lumascope._emergency_shutdown' in unregistered, (
                'the atexit hook is still registered'
            )
            assert scope.motor_connected is False
            stop_motion.assert_called()
            assert _drain_before_lane_shutdown(events), f'LED drain / lane order: {events}'
        finally:
            scope.disconnect()

    def test_a_fenced_lane_is_logged_and_the_hardware_half_still_runs(
        self, tmp_path, monkeypatch, session_log
    ):
        session = ScopeSession.create(
            settings=complete_settings(live_folder=str(tmp_path)),
            simulate=True,
            warn_pre_release=False,
        )
        scope = session.scope
        monkeypatch.setattr(session.io_executor, 'put', lambda *a, **k: None)
        try:
            session.shutdown()
            assert any(
                'io lane refused the shutdown leds_off' in m for m in messages(session_log())
            )
            assert scope.motor_connected is False
        finally:
            scope.disconnect()

    def test_a_pass_that_raised_can_be_retried(self, tmp_path, monkeypatch, session_log):
        session = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
        scope = session.scope
        monkeypatch.setattr(scope.motion, '_stop', MagicMock(side_effect=RuntimeError('bus gone')))
        try:
            with pytest.raises(ScopeDisconnectFailedError) as excinfo:
                session.shutdown()
            assert isinstance(excinfo.value.__cause__, RuntimeError)
            assert session.live_work.lifecycle == SessionLifecycle.OPEN, (
                'a pass that raised is not a completed pass'
            )
            monkeypatch.setattr(scope.motion, '_stop', MagicMock())
            session.shutdown()
            assert session.live_work.lifecycle == SessionLifecycle.CLOSED
            assert scope.motor_connected is False
            assert not any('called again' in m for m in messages(session_log()))
        finally:
            scope.disconnect()


class TestASecondShutdown:
    def test_a_second_shutdown_logs_and_touches_nothing(self, session_log, tmp_path):
        session = ScopeSession.create(
            complete_settings(live_folder=str(tmp_path)), simulate=True, warn_pre_release=False
        )
        session.shutdown()
        session.executor_bundle.shutdown = MagicMock()
        session.shutdown()
        session.executor_bundle.shutdown.assert_not_called()
        assert any('shutdown() called again' in m for m in messages(session_log())), (
            'the second shutdown() must log its no-op'
        )


class TestDisconnectShutsTheLanesFirst:
    def test_a_queued_led_on_does_not_run_after_the_off(self):
        # An LED on still waiting on the io lane behind work in flight must
        # not run after disconnect()'s off: the scope would read as
        # disconnected with a channel lit. Shutting the lanes first drops it.
        scope = build_scope(simulate=True, warn_pre_release=False)
        lane = scope.io_lane()
        in_flight, release = threading.Event(), threading.Event()

        def hold():
            # Released only by the teardown below (or the finally), never by
            # a clock: a hold that let go on its own would run the led_on
            # before the disconnect on a slow host.
            in_flight.set()
            release.wait()

        lane.put(IOTask(action=hold))
        assert in_flight.wait(2.0)
        outcome = {}
        # The board the queued led_on would reach: disconnect() replaces it
        # and clears the state store, so it is asked directly.
        board_on = []
        board = scope._led_driver
        real_board_on = board.led_on
        board.led_on = lambda *a, **kw: (board_on.append(a), real_board_on(*a, **kw))[1]

        def turn_on():
            try:
                outcome['result'] = scope.illumination.led_on_by_address(0, 10.0)
            except BaseException as ex:
                outcome['error'] = ex

        caller = threading.Thread(target=turn_on)
        caller.start()
        deadline = time.monotonic() + 2.0
        while lane.queue.qsize() == 0 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert lane.queue.qsize() == 1, 'the led_on never queued behind the task in flight'

        # The work in flight finishes during the teardown, just after the
        # off: with the lanes still open the worker would take the queued
        # led_on next and light the channel.
        real_off = scope.illumination._leds_off_emergency

        def off_then_finish():
            real_off()
            release.set()
            time.sleep(0.3)

        try:
            with patch.object(scope.illumination, '_leds_off_emergency', off_then_finish):
                scope.disconnect()
        finally:
            release.set()
        caller.join(3.0)

        assert 'error' in outcome, f'the queued led_on was not cancelled: {outcome}'
        assert board_on == [], f'the board was lit after disconnect: {board_on}'


def _a_disconnect_that_reports_then_fail(scope, words):
    """Make the motor board's disconnect report an outcome under the category *words*, as work cut off by a teardown does, then fail."""
    from _lumascope.modules.notification_center import notifications

    def report_then_fail():
        notifications.report_outcome(RuntimeError(words), solicited=False, category=words)
        raise RuntimeError('port gone')

    # a stand-in by design: the simulated motor board has no failed-disconnect
    # injection (a simulator gap); the session's close is the subject.
    scope._motion_driver.disconnect = MagicMock(side_effect=report_then_fail)


class TestTheCloseShowsNothingWhileItRuns:
    """``shutdown``: no outcome is shown while it runs, its listeners are removed though the disconnect raised, and its end shows outcomes again."""

    def test_a_failing_disconnect_is_heard_unshown_and_its_listener_removed(self, tmp_path):
        heard = []
        session = ScopeSession.create(
            complete_settings(live_folder=str(tmp_path)),
            simulate=True,
            warn_pre_release=False,
            outcome_listener=heard.append,
        )
        _a_disconnect_that_reports_then_fail(session.scope, 'cut off by the close')
        try:
            with pytest.raises(ScopeDisconnectFailedError):
                session.shutdown()
            during = [n for n in heard if n.category == 'cut off by the close']
            assert [n.shown for n in during] == [False], (
                f'the teardown outcome must be heard once and not shown: {during}'
            )
            from _lumascope.modules.notification_center import notifications

            notifications.report_outcome(
                RuntimeError('after the close'), solicited=True, category='after the close'
            )
            assert not any(n.category == 'after the close' for n in heard), (
                'a close whose disconnect raised left its outcome listener registered'
            )
        finally:
            session.scope._motion_driver.disconnect = MagicMock()
            session.shutdown()

    def test_a_close_that_raised_leaves_a_later_sessions_outcomes_shown(self, tmp_path):
        first = ScopeSession.create(
            complete_settings(live_folder=str(tmp_path)), simulate=True, warn_pre_release=False
        )
        _a_disconnect_that_reports_then_fail(first.scope, 'cut off by the first close')
        with pytest.raises(ScopeDisconnectFailedError):
            first.shutdown()
        heard = []
        second = ScopeSession.create(
            complete_settings(live_folder=str(tmp_path)),
            simulate=True,
            warn_pre_release=False,
            outcome_listener=heard.append,
        )
        try:
            from _lumascope.modules.notification_center import notifications

            notifications.report_outcome(
                RuntimeError('the second session'), solicited=True, category='the second session'
            )
            assert [n.shown for n in heard if n.category == 'the second session'] == [True]
        finally:
            second.shutdown()
            first.scope._motion_driver.disconnect = MagicMock()
            first.shutdown()

    def test_a_close_sent_through_the_door_reports_its_failed_disconnect_to_the_log_alone(
        self, tmp_path, caplog
    ):
        """A window's close: its listener is gone by the raise, so the log is the one record."""
        heard = []
        session = ScopeSession.create(
            complete_settings(live_folder=str(tmp_path)),
            simulate=True,
            warn_pre_release=False,
            outcome_listener=heard.append,
        )
        _a_disconnect_that_reports_then_fail(session.scope, 'cut off by the close')
        try:
            close = session.start_request(session.shutdown, label='CLOSE')

            raised = close.exception(timeout=60)
            assert isinstance(raised, ScopeDisconnectFailedError)
            assert not [n for n in heard if n.category == 'UI:CLOSE'], (
                "the close's own report reached the window's listener"
            )
            logged = [r for r in caplog.records if r.exc_info and r.exc_info[1] is raised]
            assert len(logged) == 1, f'the failed disconnect must be logged once: {logged}'
        finally:
            session.scope._motion_driver.disconnect = MagicMock()
            session.shutdown()
