# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The turret tells its own listeners its state and slot, whoever turned it.

The turret has a slot, not a position, so it is not on the position reads
or the position event (``MotionAPI.turret_status``, ``add_turret_listener``).
A turret change is three moves, Z down, the turret, Z back, and the turret's
own axis is at rest for two of them: its state is the command's, ``moving``
until the change has ended, and the last event says ``idle`` with the slot
reached. A REST client's turn reaches the listener as a person's does, which
is how the GUI's turret buttons follow it.
"""

from __future__ import annotations

import contextlib

import pytest
from fastapi.testclient import TestClient

from _lumascope.modules.exceptions import MoveStoppedError
from _lumascope.modules.lumascope_api import TurretStatus
from _lumascope.modules.lumascope_api.motion import TurretChanged
from _lumascope.modules.axes import AxisState
from _lumascope.rest.app import build_app

_WAIT_S = 10.0


@contextlib.contextmanager
def _heard(session):
    """What each position and turret event finds, in order: the axis, its state, the turret's status, whether STOP is lit.

    An arrival's event is told before the command's next move is started, so
    a Z event that says idle reads the scope in the gap between two moves.
    """
    motion = session.scope.motion
    events = []

    def position(changed):
        events.append(
            (
                changed.axis,
                changed.axis_position.state,
                motion.turret_status,
                session.something_to_stop,
            )
        )

    def turret(changed):
        events.append(('T', changed.status.state, changed.status, session.something_to_stop))

    motion.add_position_listener(position)
    motion.add_turret_listener(turret)
    try:
        yield events
    finally:
        motion.remove_position_listener(position)
        motion.remove_turret_listener(turret)


@pytest.fixture
def raised(sim_turreted_session):
    """The scope with the turret on slot 1 and Z up, so that a turret change lowers Z and puts it back."""
    motion = sim_turreted_session.scope.motion
    motion.move_turret(1)
    motion.move_z(3_000.0)
    return sim_turreted_session


def _z_at_rest(events):
    return [e for e in events if e[0] == 'Z' and e[1] == AxisState.IDLE]


def test_a_turret_change_says_moving_until_it_has_ended(raised):
    with _heard(raised) as events:
        raised.scope.motion.move_turret(2)

    told = [status for axis, _, status, _ in events if axis == 'T']
    assert {status.state for status in told[:-1]} == {AxisState.MOVING}
    assert told[-1] == TurretStatus(AxisState.IDLE, 2)
    assert _z_at_rest(events), 'no event was told between two moves'
    for _, _, status, stop_lit in _z_at_rest(events):
        assert (status.state, stop_lit) == (AxisState.MOVING, True)
    assert raised.something_to_stop is False


def test_a_turret_home_says_moving_or_homing_until_it_has_ended(raised):
    raised.scope.motion.move_turret(2)
    with _heard(raised) as events:
        raised.scope.motion.home('T')

    told = [status for axis, _, status, _ in events if axis == 'T']
    assert {status.state for status in told[:-1]} == {AxisState.MOVING, AxisState.HOMING}
    assert told[-1] == TurretStatus(AxisState.IDLE, 1)
    assert _z_at_rest(events), 'no event was told between two moves'
    for _, _, status, stop_lit in _z_at_rest(events):
        assert (status.state, stop_lit) == (AxisState.MOVING, True)


def test_a_whole_scope_home_that_puts_the_turret_back_says_idle_once_at_its_end(raised):
    raised.scope.motion.move_turret(2)
    raised.scope.motion.move_z(3_000.0)
    with _heard(raised) as events:
        raised.scope.motion.home('ALL', restore=True)

    told = [status for axis, _, status, _ in events if axis == 'T']
    assert [status for status in told if status.state == AxisState.IDLE] == [
        TurretStatus(AxisState.IDLE, 2)
    ]
    assert told[-1] == TurretStatus(AxisState.IDLE, 2)
    assert events[-1][0] == 'T', 'the turret said idle before Z was back'


def test_going_to_a_step_on_another_slot_leaves_no_gap_before_the_steps_moves(raised):
    session, motion = raised, raised.scope.motion
    session.set_channel_settings('BF', acquire='image')
    protocol = session.create_empty_protocol()
    motion.move_xy(x_um=20_000.0, y_um=20_000.0)
    session.add_step(protocol)
    motion.move_turret(2)
    motion.move_xy(x_um=23_000.0, y_um=24_000.0)
    with _heard(session) as events:
        session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)
        motion.wait_until_finished_moving()

    first_xy = next(i for i, e in enumerate(events) if e[0] in ('X', 'Y'))
    before = events[:first_xy]
    assert TurretStatus(AxisState.MOVING, 1) in [e[2] for e in before], (
        'the turret had not reached its slot before the step moved the stage'
    )
    assert {(status.state, stop_lit) for _, _, status, stop_lit in before} == {
        (AxisState.MOVING, True)
    }


def test_a_stopped_turret_change_ends_idle_with_no_slot(raised):
    motion = raised.scope.motion
    held = raised.scope.simulation.start_hold_axis('Z')
    with _heard(raised) as events:
        change = motion.start_move_turret(2)
        held.result(_WAIT_S)
        motion.stop_motion()
        with pytest.raises(MoveStoppedError):
            change.result(_WAIT_S)

    assert [e[2] for e in events if e[0] == 'T'][-1] == TurretStatus(AxisState.IDLE, None)
    assert motion.turret_status == TurretStatus(AxisState.IDLE, None)
    assert raised.something_to_stop is False


def test_a_rest_clients_turn_tells_the_listener_the_slot_it_reached(sim_turreted_session):
    session = sim_turreted_session
    motion = session.scope.motion
    motion.move_turret(1)
    heard = []
    motion.add_turret_listener(heard.append)
    try:
        with TestClient(build_app(session)) as client:
            started = client.post('/api/v1/scope/motion/start_move_turret', json={'slot': 2})
            assert started.status_code in (200, 202), started.text
            job = client.get(
                f'/api/v1/jobs/{started.json()["id"]}', headers={'Prefer': 'wait=60'}
            ).json()
    finally:
        motion.remove_turret_listener(heard.append)

    assert job['status'] == 'completed', job
    assert heard[-1] == TurretChanged(TurretStatus(AxisState.IDLE, 2))
    assert motion.turret_status == heard[-1].status
    assert session.status.turret_status == heard[-1].status


def test_the_position_reads_carry_the_stage_axes_alone(sim_turreted_session):
    motion = sim_turreted_session.scope.motion

    assert set(motion.axis_positions) == {'X', 'Y', 'Z'}
    assert set(motion.target_positions) == {'X', 'Y', 'Z'}
    assert set(sim_turreted_session.status.axis_positions) == {'X', 'Y', 'Z'}
