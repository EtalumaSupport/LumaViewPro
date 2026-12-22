# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A waiting form called in a position listener is refused, and the move it heard still ends.

The motion monitor's thread is the one that ends a move, and it calls the
position listeners. A wait made in one held that thread, so the wait and
the program's own move both never returned, with nothing logged. Each
waiting form is refused there before it starts anything, as it is on the
UI thread, reason ``wait_on_motion_monitor``; a call that is no waiting form
is not refused; and a done-callback, whose thread is its own, may wait.

Every wait here is bounded, the session's close included, so a hang fails
its test and holds nothing after it.
"""

import contextlib
import threading

import pytest

from _lumascope.modules.exceptions import BlockingCallRefusedError
from tests.scope_fakes import drain_objective_question
from tests.test_a_waiting_form_on_the_ui_thread_starts_nothing import _WAITING_FORMS, _far_z
from tests.test_composite_run_e2e import headless_settings, open_composite_session

BOUND_S = 10.0


@contextlib.contextmanager
def _open_session(tmp_path):
    """``open_composite_session``, its close bounded: a held monitor holds the close too."""
    opened = open_composite_session(headless_settings(tmp_path))
    session_and_runner = opened.__enter__()
    try:
        yield session_and_runner
    finally:
        closing = threading.Thread(
            target=opened.__exit__, args=(None, None, None), name='close', daemon=True
        )
        closing.start()
        closing.join(BOUND_S)
        assert not closing.is_alive(), 'the session never closed'


def _in_a_listener(session, call):
    """What *call* did in a listener told on the monitor's thread that Z is idle.

    Returns ``(how, answer, started)`` once the program's own move, whose
    end the listener heard, has ended too.
    """
    motion = session.scope.motion
    answered = threading.Event()
    heard = []

    def on_position(changed):
        # The monitor's telling alone: a lane tells listeners too, and a
        # wait there is refused by the lane's own rule.
        on_monitor = threading.current_thread().name == 'motion-monitor'
        if heard or not on_monitor or changed.axis != 'Z':
            return
        if changed.axis_position.state != 'idle':
            return
        before = session.in_flight_named()
        heard.append(None)
        try:
            how, answer = 'returned', call()
        except Exception as e:
            how, answer = 'raised', e
        started = [work for work in session.in_flight_named() if work not in before]
        heard[0] = (how, answer, started)
        answered.set()

    motion.add_position_listener(on_position)
    try:
        moved = motion.start_move_z(_far_z(motion))
        assert answered.wait(BOUND_S), "the listener's call never returned"
        assert moved.result(BOUND_S) is None
    finally:
        motion.remove_position_listener(on_position)
    return heard[0]


# parametrize-justified: each form needs a scope nothing else has started on,
# since a form that did start would hold the scope the next one asks for.
@pytest.mark.parametrize('member', sorted(_WAITING_FORMS))
def test_a_waiting_form_there_is_refused_before_it_starts(member, tmp_path):
    with _open_session(tmp_path) as (session, runner):
        never_written = tmp_path / 'refused'
        drain_objective_question(session)

        how, answer, started = _in_a_listener(
            session, lambda: _WAITING_FORMS[member](session, runner, never_written)
        )

        assert how == 'raised' and isinstance(answer, BlockingCallRefusedError), (how, answer)
        assert (answer.reason, answer.member) == ('wait_on_motion_monitor', member)
        assert started == [], f'{member} started {started} before it was refused'
        assert not never_written.exists()


@pytest.mark.parametrize('wait', ['result', 'exception'])
def test_a_wait_on_a_started_move_there_is_refused(wait, tmp_path):
    with _open_session(tmp_path) as (session, _runner):
        motion = session.scope.motion
        moves = []

        def start_then_wait():
            moves.append(motion.start_move_z(4000.0))
            return getattr(moves[0], wait)()

        how, answer, _started = _in_a_listener(session, start_then_wait)

        assert how == 'raised' and isinstance(answer, BlockingCallRefusedError), (how, answer)
        assert (answer.reason, answer.member) == ('wait_on_motion_monitor', f'Operation.{wait}')
        # Only the wait was refused: the move it asked about goes on to its end.
        assert moves[0].result(BOUND_S) is None
        assert motion.get_current_position('Z') == pytest.approx(4000.0, abs=1.0)


def test_a_listener_that_lets_the_refusal_out_has_it_reported_once(tmp_path):
    with _open_session(tmp_path) as (session, _runner):
        motion = session.scope.motion
        told = []
        reported = threading.Event()

        def on_outcome(notification):
            if notification.reason == 'wait_on_motion_monitor':
                told.append(notification)
                reported.set()

        asked = []

        def on_position(changed):
            if changed.axis == 'Z' and changed.axis_position.state == 'idle' and not asked:
                asked.append(changed)
                motion.move_z(4000.0)

        session.add_outcome_listener(on_outcome)
        motion.add_position_listener(on_position)
        try:
            assert motion.start_move_z(_far_z(motion)).result(BOUND_S) is None
            assert reported.wait(BOUND_S)
        finally:
            motion.remove_position_listener(on_position)
            session.remove_outcome_listener(on_outcome)
        assert len(told) == 1


def test_a_call_that_is_no_waiting_form_there_is_not_refused(tmp_path):
    with _open_session(tmp_path) as (session, _runner):
        scope = session.scope

        def light_take_and_start():
            scope.illumination.led_on('BF', 5)
            session.capture_still()
            return scope.motion.start_move_z(4000.0)

        how, answer, _started = _in_a_listener(session, light_take_and_start)

        assert how == 'returned', answer
        assert answer.result(BOUND_S) is None


def test_a_done_callback_there_may_wait_for_the_next_move(tmp_path):
    with _open_session(tmp_path) as (session, _runner):
        motion = session.scope.motion
        chained = threading.Event()

        def then(_operation):
            motion.move_z(4000.0)
            chained.set()

        how, answer, _started = _in_a_listener(
            session, lambda: motion.start_move_z(3500.0).add_done_callback(then)
        )

        assert how == 'returned', answer
        assert chained.wait(BOUND_S)
        assert motion.get_current_position('Z') == pytest.approx(4000.0, abs=1.0)
