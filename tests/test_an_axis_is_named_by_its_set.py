# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An axis is named by its set, in what the scope answers as in what it takes.

The axis names are string enums (``_lumascope.modules.axes``): ``Axis`` (X, Y, Z, T)
and ``StageAxis`` (X, Y, Z), the axes with a position. What the scope
answers names its axes by those members -- the positions, the targets, the
unknown positions, the capabilities, the status, a position event -- so a
caller compares or keys by the member or its plain string alike. A member
that takes a stage axis refuses the turret as it refuses any other name:
the turret has a slot, not a position, and there is no bookmark of it.

An axis's state is an ``AxisState`` the same way: answered as the member,
and judged where a record holding one is built, so an ``AxisPosition`` or a
``TurretStatus`` a caller builds with a plain string holds the member and
one built with any other word is refused.

An outcome that names an axis holds the member the same way, whatever its
raiser passed: a refused, failed or stopped move, an ended hold, a home
that ended short (and what it homed, a ``HomeTarget``), and a move outside
the travel, each with the words it had.
"""

from __future__ import annotations

import pytest

from _lumascope.modules.axes import Axis, AxisState, HomeTarget, StageAxis
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    AxisMovingError,
    HoldEndedError,
    HomingFaultError,
    HomingStoppedError,
    MoveFaultError,
    MoveStoppedError,
    PositionOutOfRangeError,
)
from _lumascope.modules.lumascope_api import AxisPosition, TurretStatus
from tests.test_a_command_for_absent_motion_hardware_is_refused import _session


@pytest.fixture
def session(tmp_path):
    s = _session(tmp_path, 'LS850T')
    yield s
    s.shutdown()


def test_the_answers_name_their_axes_by_the_members(session):
    motion = session.scope.motion
    seen = []
    motion.add_position_listener(lambda changed: seen.append(changed.axis))
    motion.move_z(motion.target_positions['Z'] + 1.0)
    motion.wait_until_finished_moving()

    answered = {
        'axis_positions': list(motion.axis_positions),
        'target_positions': list(motion.target_positions),
        'Status.axis_positions': list(session.status.axis_positions),
        'position event': seen[:1],
    }
    assert {name: [(type(a), a) for a in axes] for name, axes in answered.items()} == {
        'axis_positions': [(StageAxis, a) for a in 'XYZ'],
        'target_positions': [(StageAxis, a) for a in 'XYZ'],
        'Status.axis_positions': [(StageAxis, a) for a in 'XYZ'],
        'position event': [(StageAxis, 'Z')],
    }
    assert [(type(a), a) for a in session.scope.capabilities.axes] == [(Axis, a) for a in 'XYZT']
    assert motion.axis_positions['Z'] == motion.axis_positions[StageAxis.Z]


def test_an_axis_without_a_position_is_answered_by_its_member(tmp_path):
    session = _session(tmp_path, 'LS850T', homed=False)
    try:
        unknown = session.scope.motion.axes_without_position
        assert [(type(a), a) for a in unknown] == [(Axis, a) for a in 'XYZT']
    finally:
        session.shutdown()


@pytest.mark.parametrize('member', ['save_bookmark', 'start_go_to_bookmark'])
def test_a_bookmark_of_the_turret_is_refused_and_nothing_is_written(session, member):
    before = dict(session.settings['bookmark'])

    with pytest.raises(ArgumentRefusedError) as refused:
        getattr(session, member)(['T'])

    assert (refused.value.reason, refused.value.argument, refused.value.offered) == (
        'not_offered',
        'axes[0]',
        ('X', 'Y', 'Z'),
    )
    assert session.settings['bookmark'] == before


def test_an_axis_state_is_answered_as_the_member(session):
    motion = session.scope.motion

    answered = [
        motion.get_axis_state('Z'),
        motion.axis_positions['Z'].state,
        motion.turret_status.state,
        session.status.turret_status.state,
    ]

    assert [(type(state), state) for state in answered] == [(AxisState, 'idle')] * 4


def test_a_position_record_built_with_a_plain_state_holds_the_member():
    built = [AxisPosition('idle', 1.0).state, TurretStatus('homing', None).state]
    assert [(type(state), state) for state in built] == [
        (AxisState, 'idle'),
        (AxisState, 'homing'),
    ]


def test_a_position_record_built_with_a_word_that_is_no_state_is_refused():
    states = ('unknown', 'idle', 'moving', 'homing')
    for build, argument in (
        (lambda: AxisPosition('parked', 1.0), 'AxisPosition.state'),
        (lambda: TurretStatus('parked', 2), 'TurretStatus.state'),
    ):
        with pytest.raises(ArgumentRefusedError) as refused:
            build()
        assert (refused.value.reason, refused.value.argument, refused.value.offered) == (
            'not_offered',
            argument,
            states,
        )


def test_an_outcome_built_with_a_plain_letter_holds_the_member():
    moving = AxisMovingError(['X', 'Z'])
    homed = HomingFaultError('ALL', 'driver_failed', ('Z', 'T'))
    built = {
        'AxisMovingError.axes': moving.axes,
        'AxisMovingError.axis': [moving.axis],
        'MoveFaultError.axis': [MoveFaultError('Z', 'stalled').axis],
        'MoveStoppedError.axis': [MoveStoppedError('T', 'stopped').axis],
        'HoldEndedError.axis': [HoldEndedError('Z', 'homed').axis],
        'HomingFaultError.home': [homed.home],
        'HomingFaultError.axes': list(homed.axes),
        'HomingStoppedError.home': [HomingStoppedError('Z', 'stopped', ('Z',)).home],
        'PositionOutOfRangeError.axis': [PositionOutOfRangeError('Y', 1e9, 0.0, 80000.0).axis],
    }

    assert {field: [(type(a), a) for a in held] for field, held in built.items()} == {
        'AxisMovingError.axes': [(Axis, 'X'), (Axis, 'Z')],
        'AxisMovingError.axis': [(Axis, 'X')],
        'MoveFaultError.axis': [(Axis, 'Z')],
        'MoveStoppedError.axis': [(Axis, 'T')],
        'HoldEndedError.axis': [(Axis, 'Z')],
        'HomingFaultError.home': [(HomeTarget, 'ALL')],
        'HomingFaultError.axes': [(Axis, 'Z'), (Axis, 'T')],
        'HomingStoppedError.home': [(HomeTarget, 'Z')],
        'PositionOutOfRangeError.axis': [(Axis, 'Y')],
    }
    assert [str(moving), str(homed)] == [
        'X and Z are still moving. Please wait for them to stop, then try again.',
        'Homing encountered an error: Z, T have no known position. '
        'Please home the microscope again.',
    ]
