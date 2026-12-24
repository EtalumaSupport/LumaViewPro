# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A full home of a scope on the 5.0 motor firmware is the API's sequence.

The board homes the axes it is given and leaves them at zero. Which home
first, where each goes afterwards, and what a home that ends short says of
each axis are ``MotionAPI``'s. Each test runs the motor build's own image on
the simulated wire, behind the real 5.0 driver.
"""

import pytest

from _lumascope.drivers.exceptions import AxesNotHomedError
from _lumascope.modules.axes import AxisState
from _lumascope.modules.exceptions import HomingFaultError, HomingStoppedError
from tests.scope_fakes import bind_settings_like_a_session, build_scope
from tests.wire_boards import motor_5_0_on_the_wire

pytestmark = pytest.mark.firmware_tier


@pytest.fixture
def scope():
    """A simulated LS850T whose motor board is the 5.0 build."""
    scope = build_scope(simulate=True, sim_model='LS850T')
    bind_settings_like_a_session(scope)
    board, _backend = motor_5_0_on_the_wire()
    scope._motion_driver.disconnect()
    scope._motion_driver = board
    return scope


@pytest.fixture
def homes(scope, monkeypatch):
    """The axes of each home the board is asked for, in order; ``fail`` ends
    one short as the board would state it.

    A stand-in by design for the failures: a switch that never trips costs
    the part's own 10 to 15 s timeout, which the driver's test pays once.
    """

    class Homes(list):
        def __init__(self):
            self.fail = {}
            self.after = lambda axes: None

    asked = Homes()
    real = scope._motion_driver.home_axes

    def home_axes(axes):
        asked.append(axes)
        if axes in asked.fail:
            raise AxesNotHomedError('scripted', asked.fail[axes])
        real(axes)
        asked.after(axes)

    monkeypatch.setattr(scope._motion_driver, 'home_axes', home_axes)
    return asked


def _states(scope):
    return {axis: scope.motion.get_axis_state(axis) for axis in 'XYZT'}


@pytest.mark.slow
def test_z_homes_then_the_turret_then_x_and_y_and_each_goes_to_its_position_after_home(
    scope, homes
):
    scope.motion.home('ALL', restore=False)

    assert homes == [('Z',), ('T',), ('X', 'Y')]
    at = scope.motion.get_current_positions()
    assert {axis: round(at[axis] / 1000, 1) for axis in 'XYZ'} == {'X': 60.6, 'Y': 40.6, 'Z': 4.0}
    assert scope.motion.turret_status.slot == 1
    assert _states(scope) == dict.fromkeys('XYZT', AxisState.IDLE)


@pytest.mark.slow
def test_z_goes_no_higher_than_the_mounted_objectives_safe_height(scope, homes, monkeypatch):
    monkeypatch.setattr(scope.runtime_state, 'get_current_objective_id', lambda: 'short')
    monkeypatch.setattr(scope.motion, 'max_safe_z_um', lambda objective_id: 3200.0)

    scope.motion.home('ALL', restore=False)

    assert scope.motion.get_current_positions()['Z'] == pytest.approx(3200.0, abs=0.1)


@pytest.mark.slow
def test_x_and_y_that_do_not_home_leave_z_and_the_turret_known_and_nothing_moves_on(scope, homes):
    homes.fail = {('X', 'Y'): {'X': 'timeout:approach', 'Y': 'timeout:approach'}}

    with pytest.raises(HomingFaultError) as raised:
        scope.motion.home('ALL', restore=False)

    assert (raised.value.reason, raised.value.axes, raised.value.homed) == (
        'driver_failed',
        ('X', 'Y'),
        ('Z', 'T'),
    )
    assert str(raised.value) == (
        'Homing encountered an error: X, Y have no known position; Z, T homed. '
        'Please home the microscope again.'
    )
    assert _states(scope) == {
        'X': AxisState.UNKNOWN,
        'Y': AxisState.UNKNOWN,
        'Z': AxisState.IDLE,
        'T': AxisState.IDLE,
    }
    assert scope.motion.turret_status.slot == 1
    assert scope._motion_driver.current_pos('Z') == 0, 'a failed home parked Z'


@pytest.mark.slow
def test_one_axis_of_two_homed_together_that_ends_short_is_the_one_named(scope, homes):
    def end_y_short(axes):
        if axes == ('X', 'Y'):
            raise AxesNotHomedError('scripted', {'Y': 'timeout:stop'})

    homes.after = end_y_short
    with pytest.raises(HomingFaultError) as raised:
        scope.motion.home('ALL', restore=False)

    assert (raised.value.axes, raised.value.homed) == (('Y',), ('Z', 'T', 'X'))


@pytest.mark.slow
def test_a_stop_between_two_homes_keeps_what_homed_and_runs_no_more(scope, homes):
    scope.motion.home('ALL', restore=False)
    homes.clear()
    homes.after = lambda axes: scope.motion.stop_motion() if axes == ('Z',) else None

    with pytest.raises(HomingStoppedError) as ended:
        scope.motion.home('ALL', restore=False)

    assert homes == [('Z',)]
    assert (ended.value.axes, ended.value.homed) == ((), ('Z',))
    assert 'before it began' not in str(ended.value)
    assert _states(scope) == dict.fromkeys('XYZT', AxisState.IDLE)
    assert scope.motion.turret_status.slot == 1


@pytest.mark.slow
def test_a_stop_after_the_last_home_leaves_every_axis_at_its_zero(scope, homes):
    homes.after = lambda axes: scope.motion.stop_motion() if axes == ('X', 'Y') else None

    with pytest.raises(HomingStoppedError) as ended:
        scope.motion.home('ALL', restore=False)

    assert (ended.value.axes, ended.value.homed) == ((), ('Z', 'T', 'X', 'Y'))
    assert {axis: scope._motion_driver.current_pos(axis) for axis in 'XYZ'} == dict.fromkeys(
        'XYZ', 0
    )


@pytest.mark.slow
def test_a_move_after_the_home_that_the_board_does_not_take_is_the_homes_fault(
    scope, homes, monkeypatch
):
    """A stand-in by design: the simulated board has no fault that refuses
    one axis's MOVE alone."""
    real = scope._motion_driver.move_abs_pos

    def move_abs_pos(axis, pos):
        if axis == 'X':
            raise AxesNotHomedError('scripted', {})
        real(axis, pos)

    monkeypatch.setattr(scope._motion_driver, 'move_abs_pos', move_abs_pos)

    with pytest.raises(HomingFaultError) as raised:
        scope.motion.home('ALL', restore=False)

    assert (raised.value.reason, raised.value.axes) == ('driver_failed', ('X',))
    assert set(raised.value.homed) == {'Y', 'Z', 'T'}


@pytest.mark.slow
def test_a_board_lost_between_two_homes_leaves_no_axis_named_as_homed(scope, homes):
    """With the board gone no axis has a known position, those already homed included."""
    homes.after = lambda axes: scope._motion_driver.disconnect() if axes == ('T',) else None

    with pytest.raises(HomingFaultError) as raised:
        scope.motion.home('ALL', restore=False)

    assert (raised.value.reason, set(raised.value.axes), raised.value.homed) == (
        'board_lost',
        set('XYZT'),
        (),
    )
    assert 'Please check the USB cable, then restart LumaViewPro.' in str(raised.value)
