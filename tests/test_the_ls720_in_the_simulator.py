# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The LS720 in the simulator: the production drivers over a simulated FX2
and a simulated TMCM-6110, driven through the API as an integrator would.

The stage starts unknown, as every LS720 does, homes with Classic's
sequence, moves on all three axes, refuses X and Y with the lid open while
Z still moves, and runs a protocol with tiling and a Z-stack.
"""

import threading
import time

import pytest

from _lumascope.drivers.exceptions import BoardNoReplyError, HardwareError
from _lumascope.drivers.tmcm6110 import Tmcm6110Board
from _lumascope.modules.exceptions import (
    HardwareCommandRefusedError,
    MoveNotCompletedError,
)
from _lumascope.modules.notification_center import outcome_of
from tests.scope_fakes import bind_settings_like_a_session, build_scope
from tests.motion_moves import axis_move
from tests.test_integration import (  # noqa: F401 -- the fixtures are used by name
    _make_protocol,
    _run_and_wait,
    executor,
    executors,
)


@pytest.fixture
def scope():
    s = build_scope(simulate=True, sim_model='LS720', installation_path='.', register_atexit=False)
    # Bring-up asks which objective is mounted and writes the stage offset;
    # a bare scope skipped both, and a run reads each.
    # The shipped stage offset, which the bench LS720's index positions
    # were measured against.
    bind_settings_like_a_session(s, objective_id='10x Oly', stage_offset={'x': 5500.0, 'y': 4000.0})
    s.imaging.enable_streaming()
    yield s
    s.disconnect()


@pytest.fixture
def homed(scope):
    scope.motion.home()
    return scope


def _board(scope):
    return scope._motion_driver._backend.board


def test_the_ls720_runs_the_6110_driver_and_starts_unknown(scope):
    assert isinstance(scope._motion_driver, Tmcm6110Board)
    assert set(scope.capabilities.axes) == {'X', 'Y', 'Z'}
    assert scope.motion.axes_without_position.keys() - {'T'}


@pytest.mark.slow
def test_a_home_leaves_x_and_y_at_their_index_and_z_at_its_position_after_home(homed):
    assert not (homed.motion.axes_without_position.keys() - {'T'})
    assert homed.motion.get_current_positions() == pytest.approx(
        {'X': 117_690.0, 'Y': 950.0, 'Z': 2_000.0}, abs=0.1
    )


# Where the bench LS720's board stood with A1 and H12 centered by eye
# (2026-10-06, row 4a), in microsteps from its index: the API positions
# then were distances from the index, 6400 microsteps per mm.
BENCH_BOARD_USTEPS = {
    'A1': {'X': round(-9_760.0 * 6.4), 'Y': round(-69_203.6 * 6.4)},
    'H12': {'X': round(-108_860.0 * 6.4), 'Y': round(-6_380.0 * 6.4)},
}
# How closely a well was centered by eye on the bench: 0.3 mm.
BY_EYE_USTEPS = 0.3 * 6400


@pytest.mark.slow
@pytest.mark.parametrize('well', ['A1', 'H12'])
def test_a_move_to_a_well_drives_the_board_where_the_bench_found_it(homed, well):
    """The plate frame is the one every model shares; the LS720's index
    positions register its board against it, so a move to a well's center
    drives the board's registers to where the bench centered that well, X
    from the column-12 end as on an LS850. Read at the board: a plate
    position round-trips through any frame."""
    homed.motion.move_to_well(well)
    board = _board(homed)
    for axis in ('X', 'Y'):
        assert board.position(axis) == pytest.approx(
            BENCH_BOARD_USTEPS[well][axis], abs=BY_EYE_USTEPS
        ), axis


def _at(scope, axis):
    """Where the board says the axis is: the API's position at arrival is
    the one it read just before it saw the arrival."""
    return scope._motion_driver.current_pos(axis)


@pytest.mark.slow
def test_each_axis_moves_through_the_api(homed):
    homed.motion.move_xy(x_um=12_000)
    homed.motion.move_xy(y_um=8_000)
    homed.motion.move_z(3_000)
    homed.motion.move_z_by(-500)
    assert _at(homed, 'X') == pytest.approx(12_000, abs=0.2)
    assert _at(homed, 'Y') == pytest.approx(8_000, abs=0.2)
    assert _at(homed, 'Z') == pytest.approx(2_500, abs=0.1)


@pytest.mark.slow
def test_the_lid_refuses_x_and_y_and_lets_z_move(homed):
    homed.simulation.interlock(lid_open=True)
    assert homed.motion.read_interlocks() == {'lid_open'}
    for axis in ('X', 'Y'):
        with pytest.raises(HardwareCommandRefusedError) as refused:
            axis_move(homed.motion, axis, 1_000)
        assert refused.value.reason == 'lid_open_before_motion'
    homed.motion.move_z(1_000)
    assert _at(homed, 'Z') == pytest.approx(1_000, abs=0.1)
    assert _at(homed, 'X') == 117_690.0


def _ended(handle):
    with pytest.raises(MoveNotCompletedError) as raised:
        handle.result()
    return raised.value.reason


def _run_at_the_bench_speed(scope, monkeypatch):
    """Run the stage at the bench's speed from here, not sped up: a long move
    lasts seconds, not a fraction of one, so on a loaded host the lid still
    opens, and is read, while the axis moves."""
    board = _board(scope)
    board_s, wall_s = board._clock(), time.monotonic()
    monkeypatch.setattr(board, '_clock', lambda: board_s + time.monotonic() - wall_s)


@pytest.mark.slow
def test_a_lid_refusal_ends_a_waited_move_on_another_axis_naming_the_lid(homed, monkeypatch):
    """The stage stops all three axes in refusing an X move for the lid, so
    a Z move in flight learns the lid stopped it, instead of reading its halt
    as arrival or as a Stop someone pressed."""
    _run_at_the_bench_speed(homed, monkeypatch)
    z = homed.motion.start_move_z(8_000)
    homed.simulation.interlock(lid_open=True)
    with pytest.raises(HardwareCommandRefusedError):
        homed.motion.move_xy(x_um=1_000)
    assert _ended(z) == 'lid_open_mid_move'
    assert 0 < _at(homed, 'Z') < 8_000


@pytest.mark.slow
def test_a_home_asked_as_the_lid_stops_a_move_is_refused_for_the_lid(homed, monkeypatch):
    """The lid opening under an X move stops every axis, and a Z home asked
    in that moment is refused for the lid, not ended as a Stop someone asked
    for. The stage's stop landed after the home was asked and before it drove,
    which on a loaded host it does about one time in five: the home read it
    as a Stop pressed just after Home and said it was stopped."""
    _run_at_the_bench_speed(homed, monkeypatch)
    x = homed.motion.start_move_xy(x_um=100_000)
    homed.simulation.interlock(lid_open=True)
    x_ended = []
    frame_validity = homed.imaging._frame_validity
    invalidate = frame_validity.invalidate

    def _held_until_x_ends(source, *, began_ns):
        # A stand-in by design: the home is held after it was asked, until the
        # stage's lid stop has ended X, so that stop lands where the race puts it.
        if source == 'z_move' and not x_ended:
            x_ended.append(_ended(x))
        return invalidate(source, began_ns=began_ns)

    monkeypatch.setattr(frame_validity, 'invalidate', _held_until_x_ends)
    with pytest.raises(HardwareCommandRefusedError) as refused:
        homed.motion.home('Z')
    assert refused.value.reason == 'lid_open_before_motion'
    assert x_ended == ['lid_open_mid_move']
    # X was on its way from its index position down to 100 mm and never got
    # there; a lid opened at once can stop it before its first step.
    assert 100_000 < _at(homed, 'X') <= 117_690


def _the_lid_stopped_another_axis(homed, monkeypatch, *, halted, drive, held, refused):
    """How the command ends, and how ``halted`` does, when ``refused`` finds
    the lid open and its refusal waits at ``held`` until the monitor has
    ended ``halted``: a host that pauses as the driver's refusal leaves it."""
    homed.simulation.interlock(lid_open=False)
    move = drive()
    owner, name = held
    answers = getattr(owner, name)
    driver = homed._motion_driver
    at_target = driver.target_status
    stopped = threading.Event()

    def _not_read_before_the_refusal(axis):
        # The halted axis's own arrival read finds an open lid too; here the
        # refused command must be what finds it.
        return at_target(axis) if stopped.is_set() or axis != halted else False

    def _paused(*args, **kwargs):
        # A stand-in by design: only the pause is added, the member runs.
        if owner is not driver:
            stopped.set()
            move.exception(10)
            return answers(*args, **kwargs)
        try:
            return answers(*args, **kwargs)
        finally:
            stopped.set()
            move.exception(10)

    with monkeypatch.context() as patched:
        patched.setattr(driver, 'target_status', _not_read_before_the_refusal)
        patched.setattr(owner, name, _paused)
        homed.simulation.interlock(lid_open=True)
        with pytest.raises(HardwareCommandRefusedError) as raised:
            refused()
    ended = move.exception(0)
    return raised.value.reason, getattr(ended, 'reason', 'arrived')


@pytest.mark.slow
def test_a_move_the_lid_stopped_never_ends_as_arrived_however_late_the_refusal_is_heard(
    homed, monkeypatch
):
    """The stage's stop leaves every axis reading at its target. The monitor
    reads that while the refused command's error is still on its way up, and
    the halted move ends by the lid all the same."""
    _run_at_the_bench_speed(homed, monkeypatch)
    motion = homed.motion
    x_refused = _the_lid_stopped_another_axis(
        homed,
        monkeypatch,
        halted='Z',
        drive=lambda: motion.start_move_z(8_000),
        held=(motion, '_refuse_for_interlock'),
        refused=lambda: motion.move_xy(x_um=1_000),
    )
    z_home_refused = _the_lid_stopped_another_axis(
        homed,
        monkeypatch,
        halted='X',
        drive=lambda: motion.start_move_xy(x_um=100_000),
        held=(homed._motion_driver, 'zhome'),
        refused=lambda: motion.home('Z'),
    )
    by_the_lid = ('lid_open_before_motion', 'lid_open_mid_move')
    assert {'X move': x_refused, 'Z home': z_home_refused} == {
        'X move': by_the_lid,
        'Z home': by_the_lid,
    }


@pytest.mark.slow
def test_a_home_with_the_lid_open_is_refused_and_moves_nothing(homed):
    homed.motion.move_z(1_000)
    homed.simulation.interlock(lid_open=True)
    with pytest.raises(HardwareCommandRefusedError) as refused:
        homed.motion.home()
    assert refused.value.reason == 'lid_open_before_motion'
    assert _at(homed, 'Z') == pytest.approx(1_000, abs=0.1)
    assert not (homed.motion.axes_without_position.keys() - {'T'})


@pytest.mark.slow
def test_a_position_the_board_does_not_report_is_unread_not_none(homed):
    """A board that stays silent leaves the position unread: a relative
    move is refused before anything drives, and the read raises, as on an
    EL-0940. A None position reached the move's arithmetic as a TypeError."""
    homed.simulation.silence('motor')
    try:
        with pytest.raises(HardwareCommandRefusedError) as refused:
            homed.motion.move_xy_by(dx_um=-100)
        assert refused.value.reason == 'position_unread'
        with pytest.raises(HardwareError, match='no reply from the TMCM-6110'):
            homed.motion.read_actual_position('X')
    finally:
        homed.simulation.unsilence('motor')


@pytest.mark.slow
def test_a_run_whose_lid_read_fails_raises_the_boards_fault(homed, executor, tmp_path):
    """A board that does not answer the lid read leaves the stage's state
    unknown: the run is neither admitted nor refused, and what the read
    raised reaches the caller as itself -- the board's fault, with its title
    and the words a person is shown for it everywhere else, none of them
    advice to reconnect a part LumaViewPro sees again only after a
    restart. Nothing starts."""
    homed.simulation.silence('motor')
    try:
        with pytest.raises(BoardNoReplyError) as failed:
            _run_and_wait(executor, _make_protocol([_BF_STEP]), tmp_path)
    finally:
        homed.simulation.unsilence('motor')
    shown = outcome_of(failed.value)
    assert (failed.value.reason, shown.title) == ('board_no_reply', 'Board Did Not Answer')
    assert shown.shown_words == (
        "A controller board in the microscope did not answer. Please check the microscope's "
        'power and try again; if it still does not answer, restart LumaViewPro.'
    )
    assert not executor.run_in_progress()


_BF_STEP = {'color': 'BF', 'x': 10.0, 'y': 20.0, 'illumination_ma': 50.0}


@pytest.mark.slow
def test_a_protocol_with_tiling_and_a_z_stack_completes(homed, executor, tmp_path):
    tiles = [
        {
            'color': 'BF',
            'x': 10.0 + i * 1.0,
            'y': 20.0,
            'tile': f'T{i}',
            'tile_group_id': 1,
            'illumination_ma': 50.0,
        }
        for i in range(3)
    ]
    stack = [
        {'color': 'BF', 'z': z, 'z_slice': i, 'zstack_group_id': 2, 'illumination_ma': 50.0}
        for i, z in enumerate((1_000.0, 1_500.0, 2_000.0))
    ]
    completed, _ = _run_and_wait(executor, _make_protocol(tiles + stack), tmp_path)
    assert completed
    assert _at(homed, 'Z') == pytest.approx(2_000, abs=0.1)


def test_bring_up_on_an_ls720_host_finds_the_6110():
    """The bring-up's own selection: the EL-0940 motor board is tried first
    and finds none, then the 6110 is found by its identity."""
    from _lumascope.drivers.registry import motor_registry
    from _lumascope.drivers.simulated_tmcm6110 import SimulatedTmcm6110, SimulatedTmcm6110Backend
    from tests.motorconfig_fixtures import SHIPPED_MOTOR_DEFAULTS

    board, fallback = motor_registry.create_with_fallback(
        'auto',
        motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS,
        backend=SimulatedTmcm6110Backend(
            SimulatedTmcm6110(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS)
        ),
    )
    try:
        assert isinstance(board, Tmcm6110Board)
        assert fallback is None
    finally:
        board.disconnect()


@pytest.mark.slow
def test_a_simulated_ls720s_stage_runs_faster_than_the_bench(scope):
    """So a simulated home takes seconds, not the minute and a half the
    simulated board takes at real speed."""
    from _lumascope.drivers.simulated_tmcm6110 import SCOPE_SPEEDUP

    clock = _board(scope)._clock
    before, wall = clock(), time.monotonic()
    time.sleep(0.05)
    assert (clock() - before) / (time.monotonic() - wall) == pytest.approx(SCOPE_SPEEDUP, rel=0.2)
    assert SCOPE_SPEEDUP >= 10


def test_the_api_registers_the_6110_with_the_other_motor_drivers():
    """Bring-up tries only the drivers registered by the time it runs, which
    are the ones the API imports; a fresh interpreter shows it on its own."""
    import subprocess
    import sys

    names = subprocess.run(
        [
            sys.executable,
            '-c',
            'import _lumascope.modules.lumascope_api._lumascope\n'
            'from _lumascope.drivers.registry import motor_registry\n'
            'print(" ".join(motor_registry.registered_names()))',
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert 'tmcm6110' in names


@pytest.mark.slow
def test_a_z_move_down_drives_one_leg_on_a_stage_with_no_backlash(homed):
    # The motion API approaches a downward Z target from below on a board
    # with a backlash; the 6110 has none, so the move is the target alone,
    # not a leg to the same point first.
    from _lumascope.drivers.tmcm6110 import MOTORS, MVP

    homed.motion.move_z(3000)
    board = _board(homed)
    board.commands.clear()
    homed.motion.move_z(1500, approach_from_below=True)
    starts = [c for c in board.commands if c.command == MVP and c.motor == MOTORS['Z']]
    assert len(starts) == 1
    assert homed.motion.get_current_position('Z') == pytest.approx(1500, abs=1)
