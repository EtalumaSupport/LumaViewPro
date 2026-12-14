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

The forms are every published member with a published ``start_`` twin,
read from the marks, so a pair added without its entry here fails.
"""

import pytest

from _lumascope.modules import ui_queue
from _lumascope.modules.coord_transformations import PlateLocation
from _lumascope.modules.wire_encoding import project_classes
from _lumascope.modules.exceptions import BlockingCallRefusedError
from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import drain_objective_question
from tests.test_a_wait_returns_after_its_own_callbacks import _DeferringDispatcher
from tests.test_composite_run_e2e import headless_settings, open_composite_session
from tests.guards.test_a_start_form_takes_what_its_waiting_form_takes import _pairs
from tests.marked_set import marked_set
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


def _go_to_far_step(session, start: bool = False):
    protocol = _far_step(session)
    go = session.start_go_to_step if start else session.go_to_step
    return go(protocol, 0, step_list_revision=protocol.step_list_revision)


def _other_objective(session) -> str:
    # Another slot's, so a pick that did start would turn the turret.
    current = session.scope.runtime_state.get_current_objective_id()
    held = session.scope.runtime_state.turret_config().values()
    return next(key for key in held if key not in (None, current))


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
    'move_to_plate': lambda s, r, d: s.scope.motion.move_to_plate(
        PlateLocation(x_mm=60.0, y_mm=40.0, z_um=None)
    ),
    'move_to_plate_nearest': lambda s, r, d: s.scope.motion.move_to_plate_nearest(
        PlateLocation(x_mm=60.0, y_mm=40.0, z_um=None)
    ),
    'move_to_well': lambda s, r, d: s.scope.motion.move_to_well('H12'),
    'go_to_step': lambda s, r, d: _go_to_far_step(s),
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
    'select_objective': lambda s, r, d: s.select_objective(_other_objective(s)),
    'make_logs_zip': lambda s, r, d: s.make_logs_zip(output_dir=str(d)),
    'make_support_report': lambda s, r, d: s.make_support_report(output_dir=str(d)),
    'build': lambda s, r, d: s.post_processing.build(str(d), composite=True),
    'count_cells': lambda s, r, d: s.post_processing.count_cells(
        str(d), method=s.post_processing.default_cell_count_method
    ),
    'enhance': lambda s, r, d: s.post_processing.enhance(str(d)),
    # A wait that starts nothing, with no start form: named here by hand.
    'wait_until_finished_moving': lambda s, r, d: s.scope.motion.wait_until_finished_moving(),
}


def test_every_waiting_form_with_a_start_form_is_held_here():
    forms = {waiting.rpartition('.')[2] for waiting, _ in _pairs(marked_set(project_classes()))}
    missing = sorted(forms - set(_WAITING_FORMS))
    assert missing == [], f'give each its entry in _WAITING_FORMS: {missing}'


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


def test_going_to_a_step_from_the_ui_thread_is_refused_before_it_moves(ui, tmp_path):
    # A start form, refused there all the same: it holds its lock across the
    # lanes' waits. Not a waiting form, so not in the set above.
    with open_composite_session(headless_settings(tmp_path)) as (session, _runner):
        session.scope._motion_driver.set_timing_mode('realistic')
        drain_objective_question(session)

        how, answer = ui.call(lambda: _go_to_far_step(session, start=True))
        started = session.in_flight_named()

        assert how == 'raised' and isinstance(answer, BlockingCallRefusedError), (how, answer)
        assert started == [], f'start_go_to_step started {started} before it was refused'
        assert (answer.reason, answer.member) == ('wait_on_ui_thread', 'start_go_to_step')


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
