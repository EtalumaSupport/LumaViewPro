# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A Z move is motion from its first target write, its backlash leg included.

A Z move down first drives below its target, then approaches it from below.
The leg is nearly the whole move: from 3000 um to 1000 um it runs to 975 um.
Before, the axis went MOVING only after the leg, so through it
``wait_until_finished_moving`` returned at once, the state and the positions
read idle at the start, and frame validity had no Z move pending -- a
capture made then was judged valid, and a recording stamped the idle start
position into its frames. Each reader is asked here, from another thread,
while the leg runs on the realistic-timing simulator.

The start writes the leg and returns; the monitor writes the final target
once the leg arrives. So during the leg the lane is free: where Z is going
reads the move's final target, a relative move adds to it, and a move that
takes Z is never followed by the old move's final target.
"""

import threading

import pytest

from _lumascope.modules.axes import AxisState
from _lumascope.modules.exceptions import MoveSupersededError
from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings


@pytest.fixture
def session(tmp_path):
    s = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    try:
        home_sim_scope(s.scope)
        yield s
    finally:
        s.shutdown()
        s.scope.disconnect()


@pytest.mark.slow
def test_every_reader_sees_the_leg_as_the_move(session):
    motion = session.scope.motion
    driver = motion._driver
    validity = session.scope.imaging._frame_validity
    driver.set_timing_mode('fast')
    motion.move_z(3000.0)
    driver.set_timing_mode('realistic')

    leg_um = 1000.0 - driver.backlash_um()
    leg_written = threading.Event()
    real_write = driver.move_abs_pos

    def recorded_write(axis, pos, *args, **kwargs):
        result = real_write(axis, pos, *args, **kwargs)
        if axis == 'Z' and pos == leg_um:
            leg_written.set()
        return result

    driver.move_abs_pos = recorded_write
    seen = {}

    def observe_the_leg():
        assert leg_written.wait(5.0)
        seen['state'] = motion.get_axis_state('Z')
        seen['position_state'] = motion.axis_positions['Z'].state
        seen['z_move_unsettled'] = 'z_move' in validity.owed().moving
        seen['stage_in_leg'] = driver.current_pos('Z')
        motion.wait_until_finished_moving(timeout_s=10.0)
        seen['state_after_wait'] = motion.get_axis_state('Z')
        seen['stage_after_wait'] = driver.current_pos('Z')

    observer = threading.Thread(target=observe_the_leg)
    observer.start()
    handle = motion.start_move_z(1000.0, approach_from_below=True)
    observer.join(15.0)
    handle.result()

    assert seen['stage_in_leg'] > 1000.0, 'the observer did not read during the leg'
    assert seen['state'] == AxisState.MOVING
    assert seen['position_state'] == AxisState.MOVING
    assert seen['z_move_unsettled'], 'a frame grabbed during the leg would be judged valid'
    assert seen['state_after_wait'] == AxisState.IDLE
    assert seen['stage_after_wait'] == pytest.approx(1000.0, abs=1.0), (
        'the wait returned before the move arrived'
    )


@pytest.mark.slow
def test_a_downward_start_returns_while_the_leg_is_still_travelling(session):
    """``start_move_z`` returns the started move, a move down's leg included.

    The start writes the leg's target and returns; the leg and the approach
    from below run after it. Before, the start polled the leg to its point
    on the io lane, so a downward start returned only after about nine
    tenths of the move (1.15 s of 1.3 s on the LS850 SN 12000 and on the
    realistic simulator), and everything queued behind it waited.
    """
    motion = session.scope.motion
    driver = motion._driver
    driver.set_timing_mode('fast')
    motion.move_z(3000.0)
    driver.set_timing_mode('realistic')
    leg_um = 1000.0 - driver.backlash_um()

    handle = motion.start_move_z(1000.0, approach_from_below=True)
    stage_at_return = driver.current_pos('Z')
    state_at_return = motion.get_axis_state('Z')
    handle.result(timeout=15.0)

    assert stage_at_return > leg_um + 1000.0, (
        f'the start returned with Z at {stage_at_return} um, after the leg had travelled'
    )
    assert state_at_return == AxisState.MOVING
    assert driver.current_pos('Z') == pytest.approx(1000.0, abs=1.0)


def _in_the_leg(session):
    """Z at 3000 um, then a move down to 1000 um held part of the way through its leg."""
    motion = session.scope.motion
    driver = motion._driver
    driver.set_timing_mode('fast')
    motion.move_z(3000.0)
    driver.set_timing_mode('realistic')
    held = session.scope.simulation.start_hold_axis('Z')
    handle = motion.start_move_z(1000.0, approach_from_below=True)
    held.result(10.0)
    return handle


def test_the_target_during_the_leg_is_the_moves_final_target(session):
    """Where Z is going, read during the leg, is the move's target, not the
    stage's place mid-leg nor the leg's point."""
    motion = session.scope.motion
    _in_the_leg(session)

    assert motion.target_positions['Z'] == pytest.approx(1000.0, abs=0.1)
    session.scope.simulation.clear()


@pytest.mark.slow
def test_a_relative_move_during_the_leg_adds_to_the_moves_target(session):
    """A relative move asked while another is in its leg takes Z from that
    move's target, not from the leg's point the board holds. Red at the
    parent only through the start, which waited out the leg the hold keeps
    from arriving."""
    motion = session.scope.motion
    driver = motion._driver
    first = _in_the_leg(session)

    motion.move_z_by(10.0)

    assert driver.current_pos('Z') == pytest.approx(1010.0, abs=0.1)
    with pytest.raises(MoveSupersededError) as ended:
        first.result(timeout=1.0)
    assert ended.value.reason == 'superseded'


def test_a_move_that_takes_z_during_the_leg_is_never_followed_by_the_old_final_target(session):
    """A move asked while another is in its leg supersedes it, and the old
    move's final target is never written after it: Z ends at the new move's
    target, and the board was sent the old one's final target never."""
    motion = session.scope.motion
    driver = motion._driver
    old_final = f'TARGET_WZ{driver.position_to_steps("Z", 1000.0)}'
    first = _in_the_leg(session)
    sent = []
    real = driver.exchange_command

    def recorded(command, *args, **kwargs):
        sent.append(command)
        return real(command, *args, **kwargs)

    driver.exchange_command = recorded

    motion.move_z(2000.0)

    assert driver.current_pos('Z') == pytest.approx(2000.0, abs=0.1)
    assert old_final not in sent, sent
    with pytest.raises(MoveSupersededError) as ended:
        first.result(timeout=1.0)
    assert ended.value.reason == 'superseded'
