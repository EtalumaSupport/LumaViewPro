# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An axis's run current held for a block (``MotionAPI.held_run_current``,
``MotionAPI.run_current_normal``).

The level is written before the block runs and the axis's normal after it,
however it ends; a level outside the motor driver's steps, an axis the scope
lacks, a controller that sets no run current and a write while another
client holds the control session are refused before anything is sent.
Pinned on the simulated 5.0 motor firmware with its register oracle on, so
what is asserted is the word the firmware wrote to the simulated TMC5072.
Nothing here has run on a board.
"""

import functools

import pytest

from _lumascope.drivers.sim_wire import backend as sim_backend
from _lumascope.drivers.exceptions import BoardNoReplyError
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    ControlSessionRefusedError,
    HardwareCommandRefusedError,
)
from _lumascope.modules.scope_parts import Board, Part
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings

# The TMC5072's IHOLD_IRUN, as an offset within one motor's registers, and
# its run-current field, bits 8 to 12.
_IHOLD_IRUN = 0x10
_IRUN_SHIFT, _IRUN_FIELD = 8, 0x1F << 8


def _session(tmp_path, firmware: str) -> ScopeSession:
    """A simulated LS850 (X, Y and Z, no turret) on the motor ``firmware``,
    its board's register oracle on."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            sim_backend,
            'MotorBoardSpec',
            functools.partial(sim_backend.MotorBoardSpec, oracle=True),
        )
        return ScopeSession.create(
            complete_settings(
                microscope='LS850',
                live_folder=str(tmp_path),
                simulator_tier='firmware',
                simulator_firmware=firmware,
            ),
            simulate=True,
        )


@pytest.fixture
def five_o(tmp_path):
    """(the session, its simulated 5.0 motor board, its writes since bring-up taken)."""
    session = _session(tmp_path, '5.0')
    board = session.scope._motion_driver._backend.motor_board
    board.take_writes()
    yield session, board
    session.shutdown()
    session.scope.disconnect()


def _levels(board, axis: str) -> list[int]:
    """The run currents written to ``axis`` since the last read of the oracle."""
    return [
        (write.value & _IRUN_FIELD) >> _IRUN_SHIFT
        for write in board.take_writes()
        if write.reg == _IHOLD_IRUN and write.axis == axis
    ]


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_the_level_holds_inside_the_block_and_the_normal_is_back_however_it_ends(five_o):
    session, board = five_o
    motion = session.scope.motion
    normal = motion.run_current_normal('Y')

    with motion.held_run_current('Y', 4):
        inside = _levels(board, 'Y')
    after_the_block = _levels(board, 'Y')
    with pytest.raises(RuntimeError), motion.held_run_current('Y', 6):
        raise RuntimeError('the measurement failed')
    after_a_raise = _levels(board, 'Y')

    assert (inside, after_the_block) == ([4], [normal])
    assert after_a_raise == [6, normal]
    assert normal != 4


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_level_write_the_board_took_unanswered_is_undone_and_its_failure_raised(five_o):
    """The board takes the level and its reply is lost: the write raises, and
    the normal is still written back, since the level may be set."""
    session, board = five_o
    motion = session.scope.motion
    normal = motion.run_current_normal('Y')
    entered = []

    session.scope.simulation.drop_replies(Board.MOTOR)
    with pytest.raises(BoardNoReplyError), motion.held_run_current('Y', 4):
        entered.append(True)

    assert entered == []
    assert _levels(board, 'Y') == [4, normal]


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_block_failure_is_raised_when_the_normal_is_not_written_back(five_o):
    """The block's failure is what the caller catches; the normal's lost
    write is noted on it, not raised in its place."""
    session, _board = five_o
    motion = session.scope.motion

    with pytest.raises(RuntimeError) as raised, motion.held_run_current('Y', 4):
        session.scope.simulation.drop_replies(Board.MOTOR)
        raise RuntimeError('the measurement failed')

    assert str(raised.value) == 'the measurement failed'
    assert any("Y's normal run current" in note for note in raised.value.__notes__)


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_level_an_axis_or_a_holder_the_write_cannot_take_is_refused_and_nothing_is_sent(
    five_o,
):
    session, board = five_o
    motion = session.scope.motion
    refused = {}
    for case, axis, level in (
        ('32', 'X', 32),
        ('-1', 'X', -1),
        ('no turret', 'T', 5),
    ):
        with (
            pytest.raises((ArgumentRefusedError, HardwareCommandRefusedError)) as raised,
            motion.held_run_current(axis, level),
        ):
            pass
        refused[case] = raised.value.reason
    session_id = session.take_control('plate reader').control_session_id
    try:
        with pytest.raises(ControlSessionRefusedError) as held, motion.held_run_current('X', 5):
            pass
    finally:
        session.end_control(session_id)

    assert refused == {
        '32': 'out_of_range',
        '-1': 'out_of_range',
        'no turret': 'axis_absent',
    }
    assert held.value.reason == 'control_session_held'
    assert _levels(board, 'X') == []


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_controller_that_sets_no_run_current_refuses_it_naming_the_part(tmp_path):
    """The field firmware's motor board: neither the normal nor a block."""
    session = _session(tmp_path, 'field')
    try:
        motion = session.scope.motion
        missing = {}
        for member, call in (
            ('run_current_normal', lambda: motion.run_current_normal('X')),
            ('held_run_current', lambda: motion.held_run_current('X', 5).__enter__()),
        ):
            with pytest.raises(HardwareCommandRefusedError) as raised:
                call()
            missing[member] = (raised.value.reason, raised.value.missing.part)
    finally:
        session.shutdown()
        session.scope.disconnect()

    assert missing == dict.fromkeys(
        ('run_current_normal', 'held_run_current'),
        ('not_on_this_scope', Part.MOTOR_RUN_CURRENT),
    )
