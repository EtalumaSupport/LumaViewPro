# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Scheduler protocol + reference implementation.

ThreadingTimerScheduler is the one scheduler every host uses (the API
layer deliberately carries no UI-clock scheduler).

The interesting properties:
- schedule_interval fires the callback periodically
- unschedule stops a single scheduled interval cleanly
- shutdown stops every scheduled interval AND refuses new schedules
- schedule_interval after shutdown raises RuntimeError
- callbacks that raise don't end the schedule
- a schedule goes on while no new thread can start
- daemon threads -- interpreter exit doesn't hang on a pending timer
"""

import threading
import time

import pytest

from _lumascope.modules.scheduler import (
    Scheduler,
    ThreadingTimerScheduler,
)


class TestThreadingTimerScheduler:
    """Behavioral contract for the production REST scheduler."""

    def test_schedule_once_fires_once_on_the_schedulers_thread(self):
        sched = ThreadingTimerScheduler()
        fired_on = []
        fired = threading.Event()

        def _cb():
            fired_on.append(threading.current_thread())
            fired.set()

        try:
            sched.schedule_once(_cb, 0.01)
            assert fired.wait(timeout=2.0), 'the one-shot never fired'
            # Twenty of its delays: a timer that re-armed would have fired again.
            time.sleep(0.2)
        finally:
            sched.shutdown()
        assert len(fired_on) == 1
        assert fired_on[0] is not threading.current_thread()

    def test_a_raising_one_shot_is_reported_once(self):
        reported = []
        seen = threading.Event()

        def _cb():
            raise RuntimeError('the first sample failed')

        def _on_error(error):
            reported.append(error)
            seen.set()

        sched = ThreadingTimerScheduler(on_callback_error=_on_error)
        try:
            sched.schedule_once(_cb, 0.01)
            assert seen.wait(timeout=2.0), 'the failure was never reported'
            # Twenty of its delays: a timer that re-armed would have failed again.
            time.sleep(0.2)
        finally:
            sched.shutdown()
        assert [str(e) for e in reported] == ['the first sample failed']

    def test_an_unscheduled_one_shot_never_fires(self):
        sched = ThreadingTimerScheduler()
        fired = threading.Event()
        try:
            handle = sched.schedule_once(fired.set, 0.2)
            sched.unschedule(handle)
            assert not fired.wait(timeout=0.4)
        finally:
            sched.shutdown()

    def test_schedule_once_after_shutdown_is_refused(self):
        sched = ThreadingTimerScheduler()
        sched.shutdown()
        with pytest.raises(RuntimeError, match='shutdown'):
            sched.schedule_once(lambda: None, 0.0)

    def test_schedule_interval_fires_callback(self):
        sched = ThreadingTimerScheduler()
        try:
            counter = {'n': 0}
            evt = threading.Event()

            def _cb():
                counter['n'] += 1
                if counter['n'] >= 3:
                    evt.set()

            sched.schedule_interval(_cb, 0.05)
            assert evt.wait(timeout=2.0), 'callback should have fired >=3 times within 2s'
            assert counter['n'] >= 3
        finally:
            sched.shutdown()

    def test_unschedule_cancels_a_single_interval(self):
        sched = ThreadingTimerScheduler()
        try:
            counter = {'a': 0, 'b': 0}

            def _a():
                counter['a'] += 1

            def _b():
                counter['b'] += 1

            handle_a = sched.schedule_interval(_a, 0.05)
            sched.schedule_interval(_b, 0.05)

            time.sleep(0.2)  # let both fire ~3-4 times
            a_before = counter['a']
            sched.unschedule(handle_a)
            # Wait for b to overtake instead of sleeping a fixed 300 ms: on a
            # loaded runner the 50 ms interval can slip enough that b has not
            # passed a's frozen count yet, which fails for scheduling reasons
            # rather than because unschedule() misbehaved.
            #
            # Still hold the floor at 300 ms. Polling alone can exit as soon
            # as b overtakes, which would SHRINK the window in which a stray
            # _a callback -- the thing the next assertion looks for -- has a
            # chance to fire. Keeping the original floor means this change
            # makes the b assertion robust without weakening the a assertion.
            started = time.monotonic()
            deadline = started + 5.0
            while time.monotonic() < deadline and counter['b'] <= a_before:
                time.sleep(0.01)
            remaining_floor = 0.3 - (time.monotonic() - started)
            if remaining_floor > 0:
                time.sleep(remaining_floor)
            assert counter['a'] == a_before, '_a should NOT fire after unschedule'
            assert counter['b'] > a_before, '_b should keep firing after _a is unscheduled'
        finally:
            sched.shutdown()

    def test_shutdown_cancels_all_intervals(self):
        sched = ThreadingTimerScheduler()
        counter = {'n': 0}

        def _cb():
            counter['n'] += 1

        sched.schedule_interval(_cb, 0.05)
        sched.schedule_interval(_cb, 0.05)
        time.sleep(0.15)
        before = counter['n']
        assert before > 0, 'intervals never fired, so this proves nothing about shutdown'

        sched.shutdown()
        # Asserted as "nothing fires once shutdown has SETTLED" rather than
        # "at most N more ticks", which is the same invariant stated in a way
        # that does not depend on runner speed. The old form allowed a fixed
        # +2 for in-flight callbacks, so a loaded runner that landed three
        # failed for scheduling reasons; this form tolerates any number of
        # in-flight ticks and is stricter afterwards -- exact equality, where
        # the old assertion permitted two extra forever.
        time.sleep(0.5)
        after_settle = counter['n']
        time.sleep(0.3)
        assert counter['n'] == after_settle, (
            f'a callback fired after shutdown settled: {after_settle} -> '
            f'{counter["n"]}; intervals were not cancelled'
        )

    def test_schedule_after_shutdown_raises(self):
        sched = ThreadingTimerScheduler()
        sched.shutdown()
        with pytest.raises(RuntimeError):
            sched.schedule_interval(lambda: None, 0.1)

    def test_callback_exception_doesnt_kill_timer(self):
        """A callback that raises must not stop the scheduler -- the
        next tick should still fire (matches Kivy Clock semantics)."""
        sched = ThreadingTimerScheduler()
        try:
            counter = {'n': 0}
            evt = threading.Event()

            def _cb():
                counter['n'] += 1
                if counter['n'] == 1:
                    raise RuntimeError('simulated callback failure')
                if counter['n'] >= 3:
                    evt.set()

            sched.schedule_interval(_cb, 0.05)
            assert evt.wait(timeout=2.0), 'scheduler should keep firing after a callback raises'
            assert counter['n'] >= 3
        finally:
            sched.shutdown()

    def test_a_schedule_goes_on_while_no_new_thread_can_start(self, monkeypatch):
        """Windows holds up a new thread's start while it loads a library; a schedule already made is not late for it."""
        starts_may_go = threading.Event()
        real_start = threading.Thread.start

        # a stand-in by design: only Windows, loading a large library for the
        # first time, holds a start up, and no test can ask it to.
        def _held_start(thread):
            starts_may_go.wait(30)
            real_start(thread)

        fired = threading.Semaphore(0)
        sched = ThreadingTimerScheduler()
        try:
            sched.schedule_interval(fired.release, 0.05)
            assert fired.acquire(timeout=5), 'the schedule never fired'
            monkeypatch.setattr(threading.Thread, 'start', _held_start)
            for _ in range(3):
                assert fired.acquire(timeout=5), 'the schedule waited for a new thread'
        finally:
            starts_may_go.set()
            sched.shutdown()

    def test_unschedule_idempotent(self):
        sched = ThreadingTimerScheduler()
        try:
            handle = sched.schedule_interval(lambda: None, 0.05)
            sched.unschedule(handle)
            sched.unschedule(handle)  # should not raise
            sched.unschedule(None)  # None is allowed
        finally:
            sched.shutdown()

    def test_satisfies_scheduler_protocol(self):
        sched = ThreadingTimerScheduler()
        try:
            assert isinstance(sched, Scheduler)
        finally:
            sched.shutdown()


class TestACallbacksOwnTypeErrorIsItsOwn:
    """A scheduler calls a callback with no arguments, and nothing else.

    Both schedulers guessed a callback's signature by catching TypeError:
    a callback whose body raised one was called again with an argument, and
    the error reported was ``takes 0 positional arguments but 1 was given``.
    An API refusal of a wrong argument type is a TypeError, so an API call
    from a timer lost its refusal that way.
    """

    def test_the_timer_scheduler_reports_it_after_one_call(self):
        calls = []
        reported = []
        seen = threading.Event()

        def _cb():
            calls.append(None)
            raise TypeError('the real failure')

        def _on_error(error):
            reported.append(error)
            seen.set()

        sched = ThreadingTimerScheduler(on_callback_error=_on_error)
        try:
            handle = sched.schedule_interval(_cb, 0.05)
            assert seen.wait(timeout=2.0), 'the callback never ran'
            sched.unschedule(handle)
        finally:
            sched.shutdown()
        assert str(reported[0]) == 'the real failure'
        assert len(calls) == len(reported)
