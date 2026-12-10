# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""get_target_position answers the commanded target, or the polled position when none was reached; target_positions answers it for every axis.

The target used to live only in the move's ramp profile, cleared the moment
the axis went IDLE, so an arrived axis answered the polled position, a
microstep off the number commanded (100.00234 for a Z of 100.0 on the
simulator). The target is now the move's own and outlives the move; it
gives way to the poll only where no target was reached. An axis whose
position is not known has no target and answers None.
"""

import pytest
from fastapi.testclient import TestClient

from _lumascope.drivers.exceptions import HardwareError
from _lumascope.modules.exceptions import MoveNotCompletedError, PositionOutOfRangeError
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.axes import AxisState
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.app import build_app
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings
from tests.motion_moves import axis_move


@pytest.fixture
def session(tmp_path):
    s = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    try:
        home_sim_scope(s.scope)
        s.scope.motion._driver.set_timing_mode('fast')
        yield s
    finally:
        s.shutdown()
        s.scope.disconnect()


@pytest.fixture
def turret_session(tmp_path):
    s = ScopeSession.create(
        complete_settings(
            live_folder=str(tmp_path),
            microscope='LS850T',
            objective_confirmed=True,
            turret_objectives={'1': '4x Oly', '2': '10x Oly', '3': None, '4': None},
        ),
        simulate=True,
    )
    try:
        home_sim_scope(s.scope)
        s.scope.motion._driver.set_timing_mode('fast')
        yield s
    finally:
        s.shutdown()


def test_an_arrived_move_answers_its_commanded_target(session):
    motion = session.scope.motion
    motion.move_z(100.0)
    assert motion.target_positions['Z'] == 100.0
    # Proves the answer above is not the poll.
    assert motion.get_current_position('Z') != 100.0


def test_every_axis_answers_its_commanded_target(session):
    motion = session.scope.motion
    for axis, target in (('X', 100.0), ('Y', 200.0), ('Z', 300.0)):
        axis_move(motion, axis, target)
    assert motion.target_positions == {'X': 100.0, 'Y': 200.0, 'Z': 300.0}


def test_a_stopped_move_answers_the_poll(session):
    motion = session.scope.motion
    driver = motion._driver
    driver.set_timing_mode('realistic')
    held = session.scope.simulation.start_hold_axis('X')
    handle = motion.start_move_xy(x_um=60000.0)
    held.result(10.0)
    motion.stop_motion()
    with pytest.raises(MoveNotCompletedError):
        handle.result()
    assert motion.target_positions['X'] == motion.get_current_position('X')
    assert motion.target_positions['X'] != 60000.0


def _targets_told(motion, axis, start, on_moving=None):
    """``target_positions[axis]`` as each MOVING event of ``axis`` finds it while ``start()`` runs.

    A position listener reads the target as the GUI's slider and crosshair
    do, on the event that tells them the axis went MOVING: before the
    board has taken the new target. ``on_moving`` runs once, at the first
    such event, before that read.
    """
    seen = []
    pending = [on_moving] if on_moving is not None else []

    def heard(changed):
        if changed.axis != axis or changed.axis_position.state != AxisState.MOVING:
            return
        if pending:
            pending.pop()()
        seen.append(motion.target_positions[axis])

    motion.add_position_listener(heard)
    try:
        start()
    finally:
        motion.remove_position_listener(heard)
    return seen


@pytest.mark.parametrize('axis', ['X', 'Z'])
def test_a_move_that_replaces_a_moving_one_answers_the_old_target_until_its_own_is_sent(
    session, axis
):
    # parametrize-justified: X starts through the XY drive, Z through the jog: two paths.
    motion = session.scope.motion
    motion._driver.set_timing_mode('realistic')
    held = session.scope.simulation.start_hold_axis(axis)
    if axis == 'X':
        first = motion.start_move_xy(x_um=60000.0)
        old, new = 60000.0, 50000.0

        def second():
            return motion.start_move_xy(x_um=new)
    else:
        first = motion.start_move_z(5000.0)
        old = 5000.0
        new = old + motion.jog_step_um('Z', coarse=True)

        def second():
            return motion.start_jog('Z', 1, coarse=True)

    held.result(10.0)
    seen = _targets_told(motion, axis, lambda: second().result(30.0))
    with pytest.raises(MoveNotCompletedError):
        first.result()
    # Never the polled position, part way, between the two targets.
    assert seen[0] == old
    assert set(seen) <= {old, new}
    assert motion.target_positions[axis] == new


# The next two start from an arrived move, so the only MOVING events are the
# new move's, and the polled position (100.00234 on the simulator) tells
# itself from the arrived target (100.0).


def test_a_stop_while_a_move_is_being_sent_answers_the_poll(session):
    motion = session.scope.motion
    motion.move_z(100.0)
    polled = motion.get_current_position('Z')
    assert polled != 100.0
    seen = _targets_told(
        motion, 'Z', lambda: motion.start_move_z(200.0), on_moving=motion.stop_motion
    )
    assert seen[0] == polled
    assert motion.target_positions['Z'] == motion.get_current_position('Z')


def test_a_jog_after_a_stop_answers_the_poll_until_its_own_target_is_sent(session):
    motion = session.scope.motion
    motion.move_z(100.0)
    polled = motion.get_current_position('Z')
    motion.stop_motion()
    seen = _targets_told(motion, 'Z', lambda: motion.start_jog('Z', 1, coarse=True).result(30.0))
    # Where the move before the STOP was going is not where the stage is.
    assert seen[0] == polled


def test_a_home_answers_the_poll(session):
    motion = session.scope.motion
    motion.move_z(100.0)
    motion.home('Z')
    assert motion.target_positions['Z'] == motion.get_current_position('Z')


def test_a_refused_move_keeps_the_previous_target(session):
    motion = session.scope.motion
    motion.move_z(100.0)
    with pytest.raises(PositionOutOfRangeError):
        motion.move_z(10_000_000.0)
    assert motion.target_positions['Z'] == 100.0


def test_an_axis_whose_position_is_not_known_has_no_target(tmp_path):
    """Unhomed, no axis has been read: each answers None, in Python and over
    REST, as ``axis_positions`` does, never the cache's 0.0 seed."""
    s = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    try:
        assert s.scope.motion.target_positions == {'X': None, 'Y': None, 'Z': None}
        with TestClient(build_app(s)) as client:
            answer = client.get('/api/v1/scope/motion/target_positions')
        assert answer.json() == {'X': None, 'Y': None, 'Z': None}
    finally:
        s.shutdown()


def test_a_homing_axis_has_no_target(session):
    motion = session.scope.motion
    motion.move_z(100.0)
    # a stand-in by design: the simulator cannot hold a home part-way
    # (start_hold_axis holds a move), so the store is put where a home puts it.
    motion._set_axis_state('Z', AxisState.HOMING)
    assert motion.target_positions['Z'] is None


def test_a_lost_motor_board_leaves_no_axis_a_target(session):
    """The board's loss is found by an exchange, with nothing written into
    the axis store: every axis answers None, as ``axis_positions`` does."""
    motion = session.scope.motion
    motion.move_z(100.0)
    session.scope.simulation.unplug(Board.MOTOR)
    with pytest.raises(HardwareError):
        motion.read_actual_position('Z')

    assert motion.target_positions == {'X': None, 'Y': None, 'Z': None}


def test_an_objective_change_returns_z_to_the_commanded_target(turret_session):
    motion = turret_session.scope.motion
    motion.move_z(100.0)
    motion.move_turret(2)
    assert motion.target_positions['Z'] == 100.0
