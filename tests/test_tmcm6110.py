# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The LS720's stage driver, run against the simulated TMCM-6110 at the wire.

Every test drives the production ``Tmcm6110Board`` through a
``SimulatedTmcm6110Backend``: the datagrams are encoded, sent, answered and
decoded as on the bench, and the simulated board keeps time, so a move is
in flight until it arrives.
"""

import itertools
import logging
import sys
import threading
import time

import pytest

from _lumascope.drivers import tmcm6110
from _lumascope.drivers.exceptions import HardwareError, MotionInterlockError
from _lumascope.drivers.registry import DriverRegistry
from _lumascope.drivers.simulated_tmcm6110 import (
    SimulatedTmcm6110,
    SimulatedTmcm6110Backend,
    SimulatedTmcm6110Port,
)
from _lumascope.drivers.tmcm6110 import (
    AP_ACTUAL_VELOCITY,
    AP_TARGET_POSITION,
    FIRMWARE_VERSION,
    GAP,
    GIO,
    LID_INPUT,
    MST,
    MVP,
    POWER_INPUT,
    RFS,
    RFS_START,
    RFS_STATUS,
    ROR,
    SAP,
    SGP,
    SIO,
    STATUS_OK,
    USB_IDS,
    Tmcm6110Board,
    decode_command,
    decode_reply,
    encode_command,
    encode_reply,
    encode_version_reply,
)
from tests.motorconfig_fixtures import SHIPPED_MOTOR_DEFAULTS
from tests.case_walk import failing_cases

# How much faster than the wall clock the simulated board runs in these
# tests, so a millimetre's move takes milliseconds.
FAST = 50


def _fast_clock(factor=FAST):
    start = time.monotonic()
    return lambda: (time.monotonic() - start) * factor


def _clock_moved_by_each_command(seconds):
    """A board clock that moves ``seconds`` at each command and never between.

    The simulated board steps through all the board time that passed since the
    last command, so on a fast wall clock a host that steps slower than the
    clock runs has more to step through at every command, without end.
    """
    commands = itertools.count()
    return lambda: next(commands) * seconds


@pytest.fixture
def sim():
    return SimulatedTmcm6110(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, clock=_fast_clock())


@pytest.fixture
def board(sim):
    driver = Tmcm6110Board(
        motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=SimulatedTmcm6110Backend(sim)
    )
    yield driver
    driver.disconnect()


def _wait_arrival(board, axis, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not board.target_status(axis):
        assert time.monotonic() < deadline, f'{axis} did not arrive'
        time.sleep(0.005)


def _sent(sim):
    commands = list(sim.commands)
    sim.commands.clear()
    return commands


class RecordingBackend(SimulatedTmcm6110Backend):
    """Records every port it opens, so a test can see which were closed."""

    def __init__(self, sim):
        super().__init__(sim)
        self.opened = []

    def open(self, **kwargs):
        port = super().open(**kwargs)
        self.opened.append(port)
        return port


# --- The datagram ---------------------------------------------------------


def test_a_command_is_laid_out_as_tmcl_sends_it():
    """[address, command, type, motor, value big-endian, checksum of the eight]."""
    assert encode_command(MVP, 0, 1, -10000) == bytes(
        [1, 4, 0, 1, 0xFF, 0xFF, 0xD8, 0xF0, (1 + 4 + 0 + 1 + 0xFF + 0xFF + 0xD8 + 0xF0) & 0xFF]
    )
    assert decode_command(encode_command(MVP, 0, 1, -10000)) == (1, MVP, 0, 1, -10000)


def test_a_reply_logged_from_classic_decodes():
    """A GAP reply LumaView Classic logged: reply address 2, module 1, status 100, value 1."""
    reply = decode_reply(bytes([0x2, 0x1, 0x64, 0x6, 0x0, 0x0, 0x0, 0x1, 0x6E]))
    assert reply == (2, 1, STATUS_OK, GAP, 1)
    assert encode_reply(STATUS_OK, GAP, 1) == bytes([0x2, 0x1, 0x64, 0x6, 0x0, 0x0, 0x0, 0x1, 0x6E])


def test_a_reply_whose_checksum_fails_is_refused():
    bad = bytearray(encode_reply(STATUS_OK, GAP, 1))
    bad[8] ^= 0xFF
    with pytest.raises(ValueError, match='checksum'):
        decode_reply(bytes(bad))


def test_the_firmware_reply_is_ascii_with_no_checksum(board):
    """The board answers the firmware query with its version across bytes
    1-8; the last byte is a character, not a checksum, and is read as one."""
    reply = encode_version_reply('6110V135')
    assert reply == b'\x02' + b'6110V135'
    assert board.firmware_version == '6110V135'


# --- Finding the board ----------------------------------------------------


def test_either_usb_identity_is_found():
    def check(usb_id):
        sim = SimulatedTmcm6110(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, usb_id=usb_id)
        board = Tmcm6110Board(
            motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=SimulatedTmcm6110Backend(sim)
        )
        assert board.found
        assert board.is_connected()

    failed = failing_cases(USB_IDS, check)
    assert not failed, failed


def test_a_port_that_is_not_a_6110_is_closed_and_not_found():
    sim = SimulatedTmcm6110(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS)
    sim.version = '3110V100'
    backend = RecordingBackend(sim)
    board = Tmcm6110Board(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=backend)
    assert not board.found
    assert not board.is_connected()
    assert len(backend.opened) == 1
    assert not backend.opened[0].is_open


def test_a_port_with_another_usb_identity_is_never_opened():
    sim = SimulatedTmcm6110(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, usb_id=(0x2E8A, 0x0005))
    backend = RecordingBackend(sim)
    board = Tmcm6110Board(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=backend)
    assert not board.found
    assert backend.opened == []


def test_on_a_host_with_no_6110_the_fallback_is_not_detected():
    """Tried by the registry on a host without one, the constructor raises
    nothing and the registry falls back naming nothing found."""
    sim = SimulatedTmcm6110(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS)
    sim.plugged = False
    registry = DriverRegistry('motor')
    registry.register('tmcm6110', priority=80)(Tmcm6110Board)

    @registry.register('null', priority=0)
    class Null:
        def __init__(self, **kwargs):
            self.found = False

    instance, fallback = registry.create_with_fallback(
        'auto', motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=SimulatedTmcm6110Backend(sim)
    )
    assert isinstance(instance, Null)
    assert fallback.cause == 'not_detected'


def test_the_config_is_built_only_once_a_6110_is_found():
    """A host without a 6110 never reads the section, so a broken one
    cannot fail bring-up there; on an LS720 it is refused and the port closed."""
    sim = SimulatedTmcm6110(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS)
    sim.plugged = False
    assert not Tmcm6110Board(motorconfig_defaults={}, backend=SimulatedTmcm6110Backend(sim)).found

    sim = SimulatedTmcm6110(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS)
    backend = RecordingBackend(sim)
    with pytest.raises(ValueError, match='TMCM-6110'):
        Tmcm6110Board(motorconfig_defaults={}, backend=backend)
    assert not backend.opened[0].is_open


def test_the_limits_run_from_each_index_position_to_the_margin_inside_its_far_switch(board):
    """The section's travel is each far switch as the bench measured it,
    distance from the index; the limit the API refuses past is the margin
    inside that, for the units not measured (the bench LS720's Y switch at
    79.79 mm sat 0.21 mm inside the 80 mm the unmeasured limit admitted).
    The index position places the travel: X runs down from its index
    toward the plate's column-12 end, Y and Z up from theirs."""
    assert board.axis_limits('X') == {
        'min': pytest.approx(117_690 - 122_710),
        'max': pytest.approx(117_690),
    }
    assert board.axis_limits('Y') == {
        'min': pytest.approx(950),
        'max': pytest.approx(950 + 78_790),
    }
    assert board.axis_limits('Z') == {'min': 0.0, 'max': pytest.approx(10_830, abs=0.01)}


# --- The surface every motor driver provides ------------------------------


def test_the_members_the_api_reads(board):
    assert board.found is True
    assert board.firmware_responding is True
    assert board.firmware_date is None
    assert board.backlash_um() == 0.0
    assert board.detect_present_axes() == ['X', 'Y', 'Z']
    assert board.detect_homed_axes() == []
    assert board.get_microscope_model() == 'LS720'
    assert board.takes_text_commands is False
    assert not hasattr(board, 'exchange_command')
    assert not hasattr(board, 'exchange_multiline')
    assert board.axis_limits('Y') == {'min': 950.0, 'max': pytest.approx(79_740.0)}


# --- Moves, arrival, the lid ----------------------------------------------


def test_target_status_is_false_straight_after_mvp(board):
    board.move_abs_pos('X', 115_690)
    assert board.target_status('X') is False
    _wait_arrival(board, 'X')
    assert board.current_pos('X') == pytest.approx(115_690)
    assert board.target_pos('X') == pytest.approx(115_690)


def test_the_board_counts_from_the_index_position_by_each_axis_sign(board, sim):
    """The board's 0 is the index and its travel negative; the API places
    that 0 at the axis's index position, X (sign +1) running down from it
    and Y (sign -1) up: 1 mm from each index is -6400 microsteps."""
    board.move_abs_pos('X', 117_690 - 1000)
    board.move_abs_pos('Y', 950 + 1000)
    _wait_arrival(board, 'X')
    _wait_arrival(board, 'Y')
    assert sim.position('X') == -6400
    assert sim.position('Y') == -6400


@pytest.mark.parametrize('axis', ['X', 'Y'])
def test_the_lid_is_read_before_every_command_that_starts_x_or_y(board, sim, axis):
    _sent(sim)
    board.move_abs_pos(axis, 100)
    board.move(axis, 3200)
    sent = _sent(sim)
    starts = [i for i, c in enumerate(sent) if c.command == MVP]
    assert len(starts) == 2
    for i in starts:
        assert (sent[i - 1].command, sent[i - 1].type, sent[i - 1].motor) == (GIO, *LID_INPUT)


def _lid_gated_starts(sent):
    return [
        i
        for i, c in enumerate(sent)
        if c.motor in (0, 1)
        and (c.command in (ROR, MVP) or (c.command, c.type) == (RFS, RFS_START))
    ]


@pytest.mark.slow
def test_the_lid_is_read_before_every_command_of_a_home_that_starts_x_or_y(
    homing_board, homing_sim
):
    """A home's ROR, MVP and RFS starts on X and Y are read the same way as
    a move's MVP: in the one exchange path, under its lock."""
    _sent(homing_sim)
    assert homing_board.home() is None
    sent = _sent(homing_sim)
    starts = _lid_gated_starts(sent)
    assert len(starts) >= 7, starts
    for i in starts:
        assert (sent[i - 1].command, sent[i - 1].type, sent[i - 1].motor) == (GIO, *LID_INPUT), (
            i,
            sent[i - 1],
        )


def test_a_lid_opened_between_two_phases_of_a_home_is_refused_at_the_next_start():
    """Z has homed when the lid opens, just before X's search starts: the
    start is refused by the exchange path, nothing more is sent to X, and
    the refusal says the home had moved."""

    class OpensBeforeXStarts(SimulatedTmcm6110):
        def answer(self, datagram):
            reply = super().answer(datagram)
            # X's reference search mode is the last write before its start.
            if datagram[1:4] == bytes([SAP, 193, 0]):
                self.lid_open = True
            return reply

    sim = OpensBeforeXStarts(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, clock=_fast_clock(HOMING))
    board = Tmcm6110Board(
        motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=SimulatedTmcm6110Backend(sim)
    )
    told = []
    board.tell_interlock_stops(told.append)
    try:
        with pytest.raises(MotionInterlockError) as refused:
            board.home()
    finally:
        board.disconnect()
    assert (refused.value.reason, refused.value.moved, told) == ('lid_open', True, ['lid_open'])
    assert not any((c.command, c.type, c.motor) == (RFS, RFS_START, 0) for c in sim.commands)
    # Z homed: backed off 3643 microsteps above its switch.
    assert sim.axes['Z'].p == -3643


def test_an_open_lid_refuses_x_and_stops_all_three(board, sim):
    board.move_abs_pos('Z', 5000)
    x_before = board.current_pos('X')
    told = []
    board.tell_interlock_stops(told.append)
    sim.lid_open = True
    _sent(sim)
    with pytest.raises(MotionInterlockError) as refused:
        board.move_abs_pos('X', 1000)
    assert refused.value.reason == 'lid_open'
    assert refused.value.moved is False
    assert told == ['lid_open']
    sent = _sent(sim)
    assert not any(c.command == MVP for c in sent)
    assert sorted(c.motor for c in sent if c.command == MST) == [0, 1, 2]
    # The stopped Z stands where it stopped, its target there with it.
    assert board.target_status('Z')
    assert board.current_pos('X') == x_before


@pytest.mark.slow
def test_a_lid_refusal_whose_stop_did_not_settle_still_tells_of_the_stop(caplog):
    """An axis that ignores MST leaves the stop unsettled: the refusal is
    still the lid's, the stop told, the axis left moving for the
    monitor to fault, and the unsettled stop logged."""
    sim = SimulatedTmcm6110(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS)
    board = Tmcm6110Board(
        motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=SimulatedTmcm6110Backend(sim)
    )
    try:
        told = []
        board.tell_interlock_stops(told.append)
        board.move_abs_pos('Z', 10_000)
        time.sleep(0.05)
        sim.ignore_stop('Z')
        sim.lid_open = True
        with (
            caplog.at_level(logging.ERROR, logger='LVP.drivers.tmcm6110'),
            pytest.raises(MotionInterlockError) as refused,
        ):
            board.move_abs_pos('X', 1_000)
        assert (refused.value.reason, refused.value.moved, told) == (
            'lid_open',
            False,
            ['lid_open'],
        )
        assert any('the stop did not complete' in r.getMessage() for r in caplog.records)
        assert not board.target_status('Z')
    finally:
        sim.ignore_stop('Z', False)
        board.disconnect()


def test_z_moves_with_the_lid_open(board, sim):
    sim.lid_open = True
    board.move_abs_pos('Z', 200)
    _wait_arrival(board, 'Z')
    assert board.current_pos('Z') == pytest.approx(200, abs=0.1)


def test_interlocks_reads_the_lid_and_the_power(board, sim):
    assert board.interlocks() == frozenset()
    sim.lid_open = True
    assert board.interlocks() == {'lid_open'}
    sim.powered = False
    assert board.interlocks() == {'lid_open', 'stage_unpowered'}


# --- The one stop ---------------------------------------------------------


def test_a_stop_leaves_each_target_at_its_actual_written_with_sap_0(board, sim):
    board.move_abs_pos('X', 60_000)
    board.move_abs_pos('Y', 40_000)
    time.sleep(0.02)
    _sent(sim)
    assert board.motor_stop() is True
    sent = _sent(sim)
    assert sorted(c.motor for c in sent if (c.command, c.type) == (SAP, AP_TARGET_POSITION)) == [
        0,
        1,
        2,
    ]
    # Each target written only once its axis read velocity 0.
    for motor in (0, 1, 2):
        write = next(
            i
            for i, c in enumerate(sent)
            if (c.command, c.type, c.motor) == (SAP, AP_TARGET_POSITION, motor)
        )
        polls = [
            i
            for i, c in enumerate(sent[:write])
            if (c.command, c.type, c.motor) == (GAP, AP_ACTUAL_VELOCITY, motor)
        ]
        assert polls
    assert not any(c.command == MVP for c in sent)
    for axis in 'XYZ':
        assert board.target_status(axis)
    # X set out from its index position, down toward 60 mm.
    assert 60_000 < board.current_pos('X') < 117_690


def test_a_stop_works_with_the_lid_open(board, sim):
    board.move_abs_pos('X', 60_000)
    sim.lid_open = True
    assert board.motor_stop() is True
    assert board.target_status('X')


@pytest.mark.slow
def test_an_axis_that_keeps_moving_past_the_bound_makes_the_stop_raise():
    sim = SimulatedTmcm6110(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS)
    board = Tmcm6110Board(
        motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=SimulatedTmcm6110Backend(sim)
    )
    board.move_abs_pos('X', 110_000)
    time.sleep(0.05)
    sim.ignore_stop('X')
    _sent(sim)
    with pytest.raises(HardwareError, match='X still moving'):
        board.motor_stop()
    # Every axis that did stop still has its target written.
    written = [c.motor for c in _sent(sim) if (c.command, c.type) == (SAP, AP_TARGET_POSITION)]
    assert sorted(written) == [1, 2]


@pytest.mark.slow
def test_the_simulated_switches_sit_at_the_sections_measured_ends():
    """A move past the limits meets the far switch where the bench measured
    it, and a move short of the index meets the home switch a quarter
    millimetre beyond it, as on the bench LS720."""
    # An axis held against its switch is stepped for all the time that passes.
    sim = SimulatedTmcm6110(
        motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, clock=_clock_moved_by_each_command(5.0)
    )
    board = Tmcm6110Board(
        motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=SimulatedTmcm6110Backend(sim)
    )

    def reach_a_switch(axis):
        # Two commands a read: 200 s of board time, past any axis's full travel.
        assert any(board.limit_switch_status(axis) != (0, 0) for _ in range(20)), (
            f'{axis} reached no switch'
        )

    assert board.home() is None
    for axis in ('X', 'Y', 'Z'):
        index_um = board.motorconfig.index_position_um(axis)
        # Away from the index: down on X, up on Y and Z.
        away = -board.motorconfig.direction(axis)
        # The far switch's distance from the board's 0, not from the reference.
        far_um = board.motorconfig.travel_limit_um(
            axis
        ) - board.motorconfig.zero_above_reference_um(axis)
        board.move(axis, board.position_to_steps(axis, index_um + away * (far_um + 5_000)))
        reach_a_switch(axis)
        assert board.limit_switch_status(axis) == (1, 0), axis
        assert board.current_pos(axis) == pytest.approx(index_um + away * far_um, abs=1), axis
    board.move('X', board.position_to_steps('X', 117_690 + 1_000))
    reach_a_switch('X')
    assert board.limit_switch_status('X') == (0, 1)
    assert board.current_pos('X') == pytest.approx(117_690 + 250, abs=1)
    board.disconnect()


def test_the_limit_switches_read_left_then_right(board, sim):
    assert board.limit_switch_status('Z') == (0, 0)
    sim.axes['Z'].p = float(sim.axes['Z'].layout.right_switch_at)
    assert board.limit_switch_status('Z') == (0, 1)


def test_a_switch_read_the_board_does_not_answer_raises(board, sim):
    """Never a value standing in for the read: a client could not tell it from the switches."""
    sim.silent = True
    with pytest.raises(HardwareError):
        board.limit_switch_status('Z')


# --- Acceleration ---------------------------------------------------------


def test_an_acceleration_change_writes_the_speed_first_then_the_scaled_acceleration(board, sim):
    _sent(sim)
    board.set_acceleration_limits(40)
    sent = [(c.command, c.type, c.motor, c.value) for c in _sent(sim)]
    assert sent == [
        (SAP, 4, 0, 1000),
        (SAP, 5, 0, 200),
        (SAP, 4, 1, 1000),
        (SAP, 5, 1, 200),
    ]


def test_z_has_no_acceleration_limit(board):
    with pytest.raises(NotImplementedError):
        board.set_acceleration_limit_pct('Z', 'acceleration', 50)


# --- A board that goes away -----------------------------------------------


class _Garbling(SimulatedTmcm6110):
    """Spoils the reply to the first GAP after ``spoil`` is set, one way."""

    spoil = None

    def answer(self, datagram):
        reply = super().answer(datagram)
        if self.spoil and datagram[1] == GAP:
            how, self.spoil = self.spoil, None
            if how == 'checksum':
                reply = reply[:8] + bytes([reply[8] ^ 0xFF])
            elif how == 'command':
                reply = encode_reply(STATUS_OK, MVP, 0)
        return reply


@pytest.mark.parametrize(
    ('how', 'words'), [('checksum', 'checksum mismatch'), ('command', 'answers command 4')]
)
def test_a_reply_that_does_not_line_up_raises_and_keeps_the_port(how, words):
    """One bad reply is one failed command; the next starts clean on the
    same port, as on the EL-0940."""
    sim = _Garbling(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, clock=_fast_clock())
    board = Tmcm6110Board(
        motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=SimulatedTmcm6110Backend(sim)
    )
    port = board._serial
    sim.spoil = how
    with pytest.raises(HardwareError, match=words):
        board.target_status('X')
    assert board.is_connected() and board._serial is port
    assert board.target_status('X') is True


def test_a_refused_command_raises_naming_it_and_its_status(sim):
    class Refusing(SimulatedTmcm6110):
        def _execute(self, cmd):
            if cmd.command == MVP:
                return 6, 0
            return super()._execute(cmd)

    refusing = Refusing(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, clock=_fast_clock())
    board = Tmcm6110Board(
        motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=SimulatedTmcm6110Backend(refusing)
    )
    with pytest.raises(HardwareError, match=r'MVP 0, motor 2.*status 6 \(command not available\)'):
        board.move_abs_pos('Z', 100)
    assert board.is_connected()


@pytest.mark.slow
def test_a_silent_board_raises_naming_the_command_and_keeps_the_port(board, sim):
    """A board that stays plugged and silent is not a lost board: each
    command fails on its own and the port stays, so the monitor faults a
    moving axis as stalled, as it does on an EL-0940."""
    port = board._serial
    sim.silent = True
    with pytest.raises(HardwareError, match=r'GAP 3, motor 0.*no reply'):
        board.target_status('X')
    assert board.is_connected() and board._serial is port
    with pytest.raises(HardwareError, match=r'GAP 1, motor 0.*no reply'):
        board.current_pos('X')
    with pytest.raises(HardwareError, match=r'GAP 0, motor 0.*no reply'):
        board.target_pos('X')
    assert board._serial is port

    sim.silent = False
    assert board.current_pos('X') == 117_690
    assert board._serial is port


def test_one_withheld_reply_fails_one_command_and_the_next_succeeds_on_the_same_port():
    class WithholdsOne(SimulatedTmcm6110):
        withhold = True

        def answer(self, datagram):
            if self.withhold and datagram[1] == GAP:
                self.withhold = False
                return None
            return super().answer(datagram)

    sim = WithholdsOne(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, clock=_fast_clock())
    board = Tmcm6110Board(
        motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=SimulatedTmcm6110Backend(sim)
    )
    try:
        port = board._serial
        with pytest.raises(HardwareError, match=r'GAP 3, motor 0.*no reply'):
            board.target_status('X')
        assert board.target_status('X') is True
        assert board._serial is port
    finally:
        board.disconnect()


def test_a_port_that_raises_on_its_flush_is_dropped_whatever_the_error():
    """A flush on a vanished device raises the OS's error, not pyserial's,
    and on macOS and Linux pyserial's unwrapped ``tcflush`` raises
    ``termios.error``, which is no ``OSError``: any error of the port's
    family is a lost board."""
    from _lumascope.drivers.serial_backend import SERIAL_PORT_ERRORS

    raised = [OSError(6, 'Device not configured')]
    if sys.platform != 'win32':
        import termios

        raised.append(termios.error(9, 'Bad file descriptor'))
    assert all(isinstance(e, SERIAL_PORT_ERRORS) for e in raised)
    kept = []
    for error in raised:

        class VanishedPort(SimulatedTmcm6110Port):
            def reset_input_buffer(self, error=error):
                raise error

        class VanishingBackend(SimulatedTmcm6110Backend):
            def open(self, port_class=VanishedPort, **kwargs):
                return port_class(self.board, **kwargs)

        sim = SimulatedTmcm6110(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, clock=_fast_clock())
        board = Tmcm6110Board(
            motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=VanishingBackend(sim)
        )
        assert board.is_connected()
        with pytest.raises(HardwareError, match=rf'port failed.*{error.args[1]}'):
            board.target_status('X')
        if board.is_connected():
            kept.append(type(error).__name__)
    assert kept == [], f'the port was kept after: {kept}'


def test_an_unplugged_board_stays_disconnected_through_a_replug(board, sim):
    """Nothing reopens a board during a session: a replugged board's next
    command is refused, as the EL-0940's is."""
    sim.plugged = False
    with pytest.raises(HardwareError, match='port failed'):
        board.target_status('X')
    assert not board.is_connected()
    sim.plugged = True
    with pytest.raises(HardwareError, match='not connected'):
        board.target_status('X')
    assert not board.is_connected()


# --- The simulated board itself -------------------------------------------


def test_the_simulated_board_answers_the_firmware_query_as_the_bench_unit(sim):
    port = SimulatedTmcm6110Port(sim, port='sim:tmcm6110', timeout=0)
    port.write(encode_command(FIRMWARE_VERSION, 0, 0))
    assert port.read(9) == b'\x026110V135'


def test_a_relative_mvp_answers_the_absolute_target():
    """As the 2016-2018 wire logs show: MVP REL's reply carries the
    resulting absolute target; MVP ABS echoes. The board's clock stands
    still, so the axis has not moved between the two."""
    sim = SimulatedTmcm6110(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, clock=lambda: 0.0)
    port = SimulatedTmcm6110Port(sim, port='sim:tmcm6110', timeout=0)
    port.write(encode_command(SAP, 1, 0, 2000))
    port.read(9)
    port.write(encode_command(MVP, 1, 0, -500))
    assert decode_reply(port.read(9)).value == 1500
    port.write(encode_command(MVP, 0, 0, -700))
    assert decode_reply(port.read(9)).value == -700


def test_a_right_switch_search_stops_on_the_switch_and_zeroes_there(sim):
    port = SimulatedTmcm6110Port(sim, port='sim:tmcm6110', timeout=0)

    def send(command, type_, motor, value=0):
        port.write(encode_command(command, type_, motor, value))
        return decode_reply(port.read(9)).value

    send(SAP, 193, 2, 65)
    send(SAP, 194, 2, 2047)
    send(13, 0, 2)
    deadline = time.monotonic() + 5
    while send(13, 2, 2):
        assert time.monotonic() < deadline
        time.sleep(0.005)
    assert send(GAP, 1, 2) == 0
    assert send(GAP, 10, 2) == 1
    assert send(GAP, 3, 2) == 0


def test_an_axis_driven_into_its_switch_stops_there(sim):
    port = SimulatedTmcm6110Port(sim, port='sim:tmcm6110', timeout=0)

    def send(command, type_, motor, value=0):
        port.write(encode_command(command, type_, motor, value))
        return decode_reply(port.read(9)).value

    send(MVP, 0, 2, 10_000_000)
    deadline = time.monotonic() + 5
    while not send(GAP, 10, 2):
        assert time.monotonic() < deadline
        time.sleep(0.005)
    stopped_at = send(GAP, 1, 2)
    time.sleep(0.01)
    assert send(GAP, 3, 2) == 0
    assert send(GAP, 1, 2) == stopped_at
    assert stopped_at < 10_000_000


# --- The simulated LS720 --------------------------------------------------


@pytest.mark.parametrize('tier', ['fast', 'firmware'])
def test_a_simulated_row_naming_the_6110_gets_the_driver_on_the_simulated_board(tier):
    from _lumascope.modules.lumascope_api._lumascope import Lumascope

    board, simulated, fallback = Lumascope._build_simulated_motor_board(
        'LS720',
        frozenset('XYZ'),
        'TMCM-6110',
        tier,
        'field',
        SHIPPED_MOTOR_DEFAULTS,
        None,
        None,
        True,
    )
    assert fallback is None
    assert isinstance(board, Tmcm6110Board)
    assert isinstance(simulated, SimulatedTmcm6110)
    assert board.found
    board.move_abs_pos('Z', 10)
    assert board.target_pos('Z') == pytest.approx(10, abs=0.1)


# --- Homing ---------------------------------------------------------------

# Homing runs the board's slow index searches, so these run its clock faster.
HOMING = 200


@pytest.fixture
def homing_sim():
    return SimulatedTmcm6110(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, clock=_fast_clock(HOMING))


@pytest.fixture
def homing_board(homing_sim):
    driver = Tmcm6110Board(
        motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=SimulatedTmcm6110Backend(homing_sim)
    )
    yield driver
    driver.disconnect()


def _writes(commands):
    """The commands that change the board, without the reads a home polls with."""
    return [
        (c.command, c.type, c.motor, c.value)
        for c in commands
        if c.command not in (GAP, GIO) and not (c.command == RFS and c.type == RFS_STATUS)
    ]


def _init(motor, current, standby, speed, accel):
    """Classic's axis initialisation: switches enabled, hard stop, the
    currents, 32 microsteps, the divisors, then speed and acceleration."""
    values = ((12, 0), (13, 0), (149, 0), (6, current), (7, standby), (140, 5), (153, 9), (154, 3))
    return [(SAP, n, motor, v) for n, v in values] + [
        (SAP, 4, motor, speed),
        (SAP, 5, motor, accel),
    ]


POLARITIES = [(SGP, 77, 0, 0), (SGP, 79, 0, 0), (SIO, 0, 0, 1)]


def _index_search(motor, approach_first):
    """Classic's homeAxisToLimitSwitch(motor, 1000, 100, 4, 1): onto the right
    switch, back off 10000, back on at 100, then the mode-5 index search at
    acceleration 50, the normal ramp restored, and the position set to 0."""
    approach = [(ROR, 0, motor, 1000)] if approach_first else []
    return [
        *approach,
        (MVP, 1, motor, -10000),
        (ROR, 0, motor, 100),
        (SAP, 4, motor, 1000),
        (SAP, 5, motor, 50),
        (SAP, 193, motor, 5),
        (SAP, 194, motor, 4),
        (SAP, 195, motor, 1),
        (RFS, 0, motor, 0),
        (SAP, 4, motor, 1000),
        (SAP, 5, motor, 500),
        (SAP, 1, motor, 0),
    ]


END_SEARCHES = [(RFS, 1, 0, 0), (RFS, 1, 1, 0), (RFS, 1, 2, 0)]


@pytest.mark.slow
def test_a_home_sends_classics_sequence(homing_board, homing_sim):
    """Power and lid first, then fan, polarities, Z to its switch, X to its
    switch, Y then X to the index pulse, every target 0, every search ended."""
    _sent(homing_sim)
    assert homing_board.home() is None
    sent = _sent(homing_sim)
    assert (sent[0].command, sent[0].type, sent[0].motor) == (GIO, *POWER_INPUT)
    assert (sent[1].command, sent[1].type, sent[1].motor) == (GIO, *LID_INPUT)
    assert _writes(sent) == [
        (SIO, 1, 2, 1),
        *POLARITIES,
        # Z, to its right switch (StageController.cs InitializeZAxisToReferencePoint)
        *POLARITIES,
        *_init(2, 48, 8, 250, 2000),
        (SAP, 193, 2, 65),
        (SAP, 194, 2, 500),
        (RFS, 0, 2, 0),
        # then up off the switch, and 0 there (Classic's 0 was the switch)
        (MVP, 1, 2, -3643),
        (SAP, 1, 2, 0),
        # X, fast to its switch (PreInitializeXAxisToLimitSwitch)
        *_init(0, 16, 2, 2047, 500),
        (SAP, 193, 0, 65),
        (SAP, 194, 0, 1000),
        (SAP, 195, 0, 50),
        (RFS, 0, 0, 0),
        # Y (InitializeYAxisToReferencePoint)
        *POLARITIES,
        *_init(1, 16, 4, 1000, 500),
        *_index_search(1, approach_first=True),
        # X, already on its switch (InitializeXAxisToReferencePoint)
        *_init(0, 16, 2, 1000, 500),
        *_index_search(0, approach_first=False),
        (SAP, 0, 0, 0),
        (SAP, 0, 1, 0),
        (SAP, 0, 2, 0),
        *END_SEARCHES,
    ]


@pytest.mark.slow
def test_after_a_home_every_axis_is_at_its_index_position_and_arrived(homing_board, homing_sim):
    homing_board.move_abs_pos('X', 20_000)
    homing_board.move_abs_pos('Z', 2_000)
    homing_board.home()
    for axis, index_um in (('X', 117_690), ('Y', 950), ('Z', 0)):
        assert homing_board.current_pos(axis) == index_um
        assert homing_board.target_pos(axis) == index_um
        assert homing_board.target_status(axis)
    # X and Y at their index pulse; Z the back-off above its switch.
    assert homing_sim.axes['X'].p == pytest.approx(0)
    assert homing_sim.axes['Y'].p == pytest.approx(0)
    assert homing_sim.axes['Z'].p == pytest.approx(-3643)


@pytest.mark.slow
def test_after_a_home_z_reaches_0_clear_of_its_switch(homing_board, homing_sim):
    """The bench LS720 (2026-10-06): with 0 at Z's switch, a move to 0 met
    the switch at 9.39 um and stalled. Z's 0 is 200 um above the switch, so
    a move there arrives with the switch open."""
    homing_board.home()
    homing_board.move_abs_pos('Z', 2_000)
    _wait_arrival(homing_board, 'Z')
    homing_board.move_abs_pos('Z', 0)
    _wait_arrival(homing_board, 'Z')
    assert homing_board.current_pos('Z') == 0
    assert homing_board.limit_switch_status('Z') == (0, 0)
    assert homing_board.motorconfig.zero_above_reference_um('Z') == pytest.approx(200, abs=0.1)


@pytest.mark.slow
def test_a_home_reads_no_homing_value_the_config_does_not_check():
    """The config's homing schema and the driver's homing reads are two
    places that know the same keys: a section cut down to exactly the keys
    the schema checks must still home, or the driver reads a value the
    load check never saw and a home can fail in the middle again."""
    import copy

    from _lumascope.drivers.tmcm6110_config import SECTION, Tmcm6110Config

    defaults = copy.deepcopy(SHIPPED_MOTOR_DEFAULTS)
    section = defaults[SECTION]
    section['Homing'] = {
        axis: {
            phase: {
                name: section['Homing'][axis][phase][name]
                for name in (*Tmcm6110Config._PHASE_VALUES[phase], 'Approach Speeds')
                if name in section['Homing'][axis][phase]
            }
            for phase in Tmcm6110Config._HOMING_PHASES[axis]
        }
        for axis in Tmcm6110Config._HOMING_PHASES
    }
    sim = SimulatedTmcm6110(motorconfig_defaults=defaults, clock=_fast_clock(HOMING))
    board = Tmcm6110Board(motorconfig_defaults=defaults, backend=SimulatedTmcm6110Backend(sim))
    try:
        assert board.home() is None
    finally:
        board.disconnect()


@pytest.mark.slow
def test_the_driver_keeps_no_record_of_a_home(homing_board):
    """The board has none, so the driver answers none before and after: the
    API's axis state is the one record, and a Z-only home cannot be read
    here as X and Y homed."""
    assert homing_board.detect_homed_axes() == []
    assert homing_board.zhome() is None
    assert homing_board.detect_homed_axes() == []
    assert homing_board.home() is None
    assert homing_board.detect_homed_axes() == []


def test_a_z_home_homes_z_alone(homing_board, homing_sim):
    homing_board.move_abs_pos('X', 116_690)
    _wait_arrival(homing_board, 'X')
    _sent(homing_sim)
    assert homing_board.zhome() is None
    writes = _writes(_sent(homing_sim))
    assert {w[2] for w in writes if w[0] in (SAP, RFS, ROR, MVP) and w[:2] != (RFS, 1)} == {2}
    assert writes[-3:] == END_SEARCHES
    assert homing_board.current_pos('Z') == 0
    assert homing_board.target_status('Z')
    assert homing_board.current_pos('X') == pytest.approx(116_690)


def test_no_stage_power_refuses_the_home_before_anything_is_sent(homing_board, homing_sim):
    homing_sim.powered = False
    _sent(homing_sim)
    with pytest.raises(MotionInterlockError) as refused:
        homing_board.home()
    assert (refused.value.reason, refused.value.moved) == ('stage_unpowered', False)
    assert [(c.command, c.type, c.motor) for c in _sent(homing_sim)] == [(GIO, *POWER_INPUT)]


def test_an_open_lid_refuses_the_home_before_anything_moves(homing_board, homing_sim):
    homing_sim.lid_open = True
    _sent(homing_sim)
    with pytest.raises(MotionInterlockError) as refused:
        homing_board.home()
    assert (refused.value.reason, refused.value.moved) == ('lid_open', False)
    assert not any(w[0] in (RFS, ROR, MVP) for w in _writes(_sent(homing_sim)))


def _home_in_thread(board):
    outcome = {}

    def run():
        try:
            outcome['result'] = board.home()
        except Exception as e:
            outcome['error'] = e

    thread = threading.Thread(target=run)
    thread.start()
    return thread, outcome


def _wait_for(sim, command, type_, motor, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not any((c.command, c.type, c.motor) == (command, type_, motor) for c in sim.commands):
        assert time.monotonic() < deadline, f'never sent {command} {type_} {motor}'
        time.sleep(0.005)


def test_a_lid_opened_during_a_home_stops_all_three_and_fails_it(homing_board, homing_sim):
    told = []
    homing_board.tell_interlock_stops(told.append)
    thread, outcome = _home_in_thread(homing_board)
    _wait_for(homing_sim, RFS, RFS_START, 0)  # the X switch search under way
    homing_sim.lid_open = True
    thread.join(10)
    error = outcome['error']
    assert isinstance(error, MotionInterlockError)
    assert (error.reason, error.moved, told) == ('lid_open', True, ['lid_open'])
    sent = list(homing_sim.commands)
    assert sorted(c.motor for c in sent if c.command == MST) == [0, 1, 2]
    assert _writes(sent)[-3:] == END_SEARCHES


def test_a_stop_from_another_thread_ends_the_home(homing_board, homing_sim):
    thread, outcome = _home_in_thread(homing_board)
    _wait_for(homing_sim, ROR, 0, 1)  # Y driving onto its switch
    assert homing_board.motor_stop() is True
    thread.join(10)
    assert isinstance(outcome['error'], HardwareError)
    assert 'stopped' in str(outcome['error'])
    sent = list(homing_sim.commands)
    last_stop = max(i for i, c in enumerate(sent) if c.command == MST)
    # After the stop, nothing that moves an axis: the stop's own target
    # writes, then the home's ending of every search.
    after = _writes(sent[last_stop + 1 :])
    assert [w for w in after if w[:2] != (SAP, AP_TARGET_POSITION)] == END_SEARCHES
    for axis in 'XYZ':
        assert homing_board.target_status(axis)


def test_a_phase_that_never_completes_fails_the_home_naming_it(
    homing_board, homing_sim, monkeypatch
):
    monkeypatch.setattr(tmcm6110, 'HOME_PHASE_TIMEOUT_S', 0.5)
    homing_sim.break_right_switch('Z')
    _sent(homing_sim)
    with pytest.raises(HardwareError, match='homing Z to its switch did not complete'):
        homing_board.home()
    assert _writes(_sent(homing_sim))[-3:] == END_SEARCHES


def test_the_driver_is_a_motor_board():
    from _lumascope.drivers.protocols import MotorBoardProtocol

    board = Tmcm6110Board(
        motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS,
        backend=SimulatedTmcm6110Backend(
            SimulatedTmcm6110(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS)
        ),
    )
    assert isinstance(board, MotorBoardProtocol)


def test_a_stop_between_two_commands_of_a_home_lets_no_further_one_through():
    """A stop that lands while the home is sending, not polling: the home
    must not go on to start the search it was setting up."""

    class StopsMidSequence(SimulatedTmcm6110):
        board = None
        stopper = None

        def answer(self, datagram):
            reply = super().answer(datagram)
            # The X switch search's mode is written; its start comes after.
            if self.stopper is None and datagram[1:4] == bytes([SAP, 193, 0]):
                self.stopper = threading.Thread(target=self.board.motor_stop)
                self.stopper.start()
                assert self.board._home_abort.wait(5)
            return reply

    sim = StopsMidSequence(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, clock=_fast_clock(HOMING))
    board = Tmcm6110Board(
        motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=SimulatedTmcm6110Backend(sim)
    )
    sim.board = board
    with pytest.raises(HardwareError, match='stopped'):
        board.home()
    sim.stopper.join(5)
    assert (RFS, RFS_START, 0) not in [(c.command, c.type, c.motor) for c in sim.commands]


def test_a_board_left_idle_answers_at_once():
    """Time the board stood still is not stepped through: an idle hour at
    a simulated scope's speed-up took seconds to catch up, and the next
    command waited for it."""
    now = [0.0]
    sim = SimulatedTmcm6110(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, clock=lambda: now[0])
    port = SimulatedTmcm6110Port(sim, port='sim:tmcm6110', timeout=0)
    port.write(encode_command(MVP, 0, 0, -6400))
    port.read(9)
    while sim.position('X') != -6400:
        now[0] += 0.1
    now[0] += 180_000.0
    started = time.perf_counter()
    port.write(encode_command(GAP, 1, 0))
    assert decode_reply(port.read(9)).value == -6400
    assert time.perf_counter() - started < 0.05
