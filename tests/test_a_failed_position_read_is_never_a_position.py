# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A position the board does not report is never answered with a number.

The drivers' position reads answered None on a failed exchange (the
simulator 0, the null board 0.0), and each reader took the stand-in for
a position: the Z move decided "not above the target" and skipped its
backlash leg, reporting arrived with the backlash taken the wrong way;
``read_actual_position`` answered 0.0. The reads now raise, and each
reader decides where it owns the decision.
"""

import logging
import time

import pytest

from _lumascope.drivers.exceptions import HardwareError
from _lumascope.modules.exceptions import HardwareCommandRefusedError, MoveNotCompletedError
from _lumascope.modules.axes import AxisState
from tests.scope_fakes import build_scope, home_sim_scope


@pytest.fixture
def scope():
    scope = home_sim_scope(build_scope(simulate=True))
    yield scope
    scope.motion._disconnect()


@pytest.mark.parametrize('read', ['current_pos', 'target_pos', 'current_pos_steps'])
def test_a_failed_read_raises(scope, read):
    driver = scope._motion_driver
    register = 'ACTUAL_RX' if read.startswith('current') else 'TARGET_RX'
    scope.simulation.drop_replies('motor', count=None, command=register)
    with pytest.raises(HardwareError):
        getattr(driver, read)('X')


def test_a_z_move_whose_position_cannot_be_read_is_refused_with_nothing_written(scope):
    """Row 7: one failed ACTUAL_R skipped the backlash leg and the move
    reported arrived, approaching from the wrong side. Z holds no arrival
    after its own home, so the leg is decided from the board's position."""
    motion = scope.motion
    motion.home('Z', restore=False)
    driver = scope._motion_driver
    sent = []
    real = driver.exchange_command

    def recorded(command, *args, **kwargs):
        sent.append(command)
        return real(command, *args, **kwargs)

    driver.exchange_command = recorded
    scope.simulation.drop_replies('motor', count=None, command='ACTUAL_RZ')

    with pytest.raises(HardwareCommandRefusedError) as exc:
        motion.move_z(1000.0, approach_from_below=True)

    assert exc.value.reason == 'position_unread'
    assert not [c for c in sent if c.startswith('TARGET_W')]
    assert motion.get_axis_state('Z') == AxisState.IDLE


def test_the_actual_position_raises_when_the_board_does_not_report_it(scope):
    scope.simulation.drop_replies('motor', count=None, command='ACTUAL_RZ')
    with pytest.raises(HardwareError):
        scope.motion.read_actual_position('Z')


def test_the_actual_position_is_refused_with_no_board(scope):
    scope.motion._disconnect()
    scope._motion_driver.disconnect()
    with pytest.raises(HardwareCommandRefusedError) as exc:
        scope.motion.read_actual_position('Z')
    assert exc.value.reason == 'not_connected'


def _move_x_and_lose_its_position(scope):
    """Start a 20 mm X move on the realistic simulator and fail every
    position read until the board has long reported it arrived; return the
    move and its target."""
    motion = scope.motion
    driver = scope._motion_driver
    driver.set_timing_mode('realistic')
    target = motion.get_current_position('X') - 20000.0
    handle = motion.start_move_xy(x_um=target)
    scope.simulation.drop_replies('motor', count=None, command='ACTUAL_RX')
    deadline = time.monotonic() + 5.0
    while not driver.target_status('X'):
        assert time.monotonic() < deadline, 'the simulated move never arrived'
        time.sleep(0.02)
    time.sleep(0.2)  # ten monitor polls past the arrival
    return handle, target


def test_an_arrival_whose_position_was_not_read_is_not_written(scope):
    """The monitor wrote IDLE on the reached bit whatever its position read
    did, so the axis was 'known' at a number nobody read."""
    motion = scope.motion
    handle, target = _move_x_and_lose_its_position(scope)

    assert motion.get_axis_state('X') == AxisState.MOVING

    scope.simulation.clear()
    handle.result()
    assert motion.get_axis_state('X') == AxisState.IDLE
    assert motion.get_current_position('X') == pytest.approx(target, abs=0.1)


@pytest.mark.slow
def test_an_arrival_never_read_is_given_up_as_that(scope, monkeypatch):
    motion = scope.motion
    monkeypatch.setattr(motion, '_MOVE_STALL_WINDOW_S', 1.0)
    handle, _ = _move_x_and_lose_its_position(scope)

    with pytest.raises(MoveNotCompletedError) as exc:
        handle.result()

    assert exc.value.reason == 'position_unread_after_move'
    assert exc.value.title == 'Motor Position Unknown'
    assert motion.get_axis_state('X') == AxisState.UNKNOWN
    scope.simulation.clear()


def test_a_read_that_keeps_failing_is_warned_of_once_per_move(scope, caplog):
    """The monitor logged each failed read at DEBUG, once a poll: invisible
    in a field log, and about fifty a second where it was shown."""
    with caplog.at_level(logging.DEBUG, logger='LVP.api'):
        _move_x_and_lose_its_position(scope)
        scope.simulation.clear()
        scope.motion.wait_until_finished_moving()

    unread = [r for r in caplog.records if r.name == 'LVP.api' and 'ACTUAL_RX' in r.getMessage()]
    assert [r.levelno for r in unread] == [logging.WARNING]
