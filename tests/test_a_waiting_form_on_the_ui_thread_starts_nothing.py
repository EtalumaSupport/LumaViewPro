# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A waiting form called on the UI thread is refused before it starts anything.

A waiting form is its start followed by the started operation's
``result()``, and a ``result()`` on the UI thread for an operation not yet
done is refused ``wait_on_ui_thread`` (``src/_lumascope/modules/operation.py``). Asked
only at the wait, that refusal reached the caller after the start: the
caller was told "refused" while the stage drove on or the run went on. So
each waiting form refuses first, by the same reason, and the scope is left
as it was: nothing holds it, no lane has work, no axis moves. A wait that
starts nothing, ``wait_until_finished_moving``, is refused there by the same
reason: it would hold the UI thread for up to its whole timeout.
"""

import pytest

from _lumascope.modules import ui_queue
from _lumascope.modules.exceptions import BlockingCallRefusedError
from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import drain_objective_question
from tests.test_a_wait_returns_after_its_own_callbacks import _DeferringDispatcher
from tests.test_composite_run_e2e import headless_settings, open_composite_session
from tests.test_going_to_a_step_is_the_sessions_move import _PLATE, _protocol, _step


@pytest.fixture
def ui():
    stand_in = _DeferringDispatcher()
    ScopeSession.set_ui_dispatcher(
        ui_queue.UiDispatcher(schedule=stand_in.schedule, thread=stand_in.thread)
    )
    yield stand_in
    ScopeSession.set_ui_dispatcher(None)
    stand_in.stop()


def _far_x(motion) -> float:
    limits = motion.axis_limits('X')
    here = motion.get_current_position('X')
    return limits.max_um * 0.9 if here < (limits.min_um + limits.max_um) / 2 else limits.min_um


def _far_z(motion) -> float:
    limits = motion.axis_limits('Z')
    here = motion.get_current_position('Z')
    return limits.max_um * 0.9 if here < (limits.min_um + limits.max_um) / 2 else limits.min_um


def _far_step(session):
    objective = session.scope.runtime_state.get_current_objective_id()
    return _protocol(_PLATE, _step(20.0, 20.0, 5000.0, objective))


# Each form's call, given the session, its runner and a folder no run may write.
_WAITING_FORMS = {
    'move_xy': lambda s, r, d: s.scope.motion.move_xy(x_um=_far_x(s.scope.motion)),
    'move_xy_by': lambda s, r, d: s.scope.motion.move_xy_by(
        dx_um=_far_x(s.scope.motion) - s.scope.motion.get_current_position('X')
    ),
    'move_z': lambda s, r, d: s.scope.motion.move_z(_far_z(s.scope.motion)),
    'move_z_by': lambda s, r, d: s.scope.motion.move_z_by(
        _far_z(s.scope.motion) - s.scope.motion.get_current_position('Z')
    ),
    'go_to_step': lambda s, r, d: s.go_to_step(_far_step(s), 0),
    'start_go_to_step': lambda s, r, d: s.start_go_to_step(_far_step(s), 0),
    'home': lambda s, r, d: s.scope.motion.home('Z'),
    'move_turret': lambda s, r, d: s.scope.motion.move_turret(
        2 if s.scope.motion.turret_status.slot == 1 else 1
    ),
    'startup_motion': lambda s, r, d: s.startup_motion(),
    'save_still': lambda s, r, d: s.manual_capture.save_still(bullseye=False, crosshairs=False),
    'run_composite': lambda s, r, d: r.run_composite(parent_dir=str(d)),
    'run_single_scan': lambda s, r, d: r.run_single_scan(_far_step(s), parent_dir=str(d)),
    'run_protocol': lambda s, r, d: r.run_protocol(_far_step(s), parent_dir=str(d)),
    'run_autofocus': lambda s, r, d: r.run_autofocus('BF', parent_dir=str(d)),
    'run_autofocus_all_steps': lambda s, r, d: r.run_autofocus_all_steps(_far_step(s)),
    'run_zstack': lambda s, r, d: r.run_zstack('BF', parent_dir=str(d)),
    'wait_until_finished_moving': lambda s, r, d: s.scope.motion.wait_until_finished_moving(),
}


# parametrize-justified: each form needs a scope nothing else has started on,
# since a form that did start would hold the scope the next one asks for.
@pytest.mark.parametrize('member', sorted(_WAITING_FORMS))
def test_a_waiting_form_on_the_ui_thread_is_refused_before_it_starts(member, ui, tmp_path):
    with open_composite_session(headless_settings(tmp_path)) as (session, runner):
        # Seconds of travel, so a move that did start is still under way
        # when the refusal comes back.
        session.scope._motion_driver.set_timing_mode('realistic')
        never_written = tmp_path / 'refused'
        # Bring-up's own asks of the objective question are not the form's.
        drain_objective_question(session)

        how, answer = ui.call(lambda: _WAITING_FORMS[member](session, runner, never_written))
        started = session.in_flight_named()

        assert how == 'raised' and isinstance(answer, BlockingCallRefusedError), (how, answer)
        assert started == [], f'{member} started {started} before it was refused'
        assert (answer.reason, answer.member) == ('wait_on_ui_thread', member)
        assert not never_written.exists()


def test_bring_up_on_the_ui_thread_is_refused_before_it_builds_anything(ui, tmp_path):
    # create is bring-up's waiting form: start_window_bring_up is the UI thread's.
    never_written = tmp_path / 'current.json'
    heard = []

    how, answer = ui.call(
        lambda: ScopeSession.create(
            headless_settings(tmp_path),
            simulate=True,
            outcome_listener=heard.append,
            settings_file=str(never_written),
        )
    )

    assert how == 'raised' and isinstance(answer, BlockingCallRefusedError), (how, answer)
    assert (answer.reason, answer.member) == ('wait_on_ui_thread', 'create')
    # Reported, as every raise of create's is.
    assert [n.reason for n in heard] == ['wait_on_ui_thread']
    assert not never_written.exists()
