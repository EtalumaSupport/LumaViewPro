# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Hardware faults and the register-write oracle of the firmware-backed
simulator.

A test switches a fault on in the simulated hardware and the real firmware
meets it, so what comes back through the production driver is the
firmware's own failure. What is pinned: each fault is what the hardware
does, a fault set before a command is in effect from that command's first
SPI transfer, faults outlive a soft reset as hardware does, and the oracle
reports every register write in order without a byte of it reaching the
driver.
"""

import time

import pytest
from serial.serialutil import SerialException

from _lumascope.drivers.exceptions import BoardFirmwareStoppedError, HardwareError
from _lumascope.drivers.motorboard import MotorBoard
from _lumascope.drivers.sim_wire import port as sim_port
from _lumascope.drivers.sim_wire.backend import (
    DIALECTS,
    MOTOR_DEVICE,
    MotorBoardSpec,
    SimWireBackend,
)
from _lumascope.drivers.sim_wire.mp import channel, tmc5072
from _lumascope.drivers.sim_wire.port import EmulatedBoard, RegisterWrite
from tests.motorconfig_fixtures import SHIPPED_MOTOR_DEFAULTS
from tests.case_walk import failing_cases


def _motor(**kwargs) -> tmc5072.Motor:
    args = {
        'present': True,
        'usteps_per_mm': 1000.0,
        'travel_mm': 100.0,
        'flag_active_low': False,
        'start_usteps': 5000.0,
    }
    args.update(kwargs)
    motor = tmc5072.Motor(**args)
    motor.write(tmc5072.VMAX, 100_000)
    motor.write(tmc5072.AMAX, 10_000)
    motor.write(tmc5072.SW_MODE, tmc5072.STOP_L_ENABLE)
    return motor


def _go_to(motor: tmc5072.Motor, target: int) -> None:
    motor.write(tmc5072.RAMPMODE, tmc5072.MODE_POSITION)
    motor.write(tmc5072.XTARGET, target)
    motor.advance(0, lambda a, b: a - b, instant=True)
    motor.advance(1, lambda a, b: a - b, instant=True)


class TestTheChipModelsFaults:
    def test_a_move_into_the_flag_stops_at_the_switch(self):
        motor = _motor()
        start = motor.actual()
        _go_to(motor, start - 10_000)
        assert motor.actual() == start - 5000
        assert motor.read(tmc5072.RAMP_STAT) & tmc5072.EVENT_STOP_L

    def test_a_switch_that_never_trips_lets_the_move_run_through_the_flag(self):
        motor = _motor()
        motor.set_fault(tmc5072.SWITCH_NEVER_TRIPS, True)
        start = motor.actual()
        _go_to(motor, start - 10_000)
        assert motor.actual() == start - 10_000
        assert not motor.read(tmc5072.RAMP_STAT) & (tmc5072.STATUS_STOP_L | tmc5072.EVENT_STOP_L)

    @pytest.mark.parametrize('fault', [tmc5072.STALL, tmc5072.ABSENT])
    def test_a_motor_the_stage_does_not_follow_reaches_its_target_while_the_stage_stays(
        self, fault
    ):
        # Open loop: the chip counts the steps it sends, whether or not the
        # stage moves, so XACTUAL arrives and the switch never sees the flag.
        motor = _motor()
        motor.set_fault(fault, True)
        start = motor.actual()
        _go_to(motor, start - 10_000)
        assert motor.actual() == start - 10_000
        assert motor.read(tmc5072.RAMP_STAT) & tmc5072.POSITION_REACHED
        assert motor.stop_status() == (0, 0)

    def test_a_faulted_motor_has_no_flag_edge_ahead(self):
        def check(fault):
            # A stage that is not following, or a switch that never changes, can
            # meet no edge; offering one would walk a move to its goal an edge's
            # distance at a time, since the stalled stage never reaches it.
            motor = _motor(start_usteps=1.0)
            assert motor.next_edge(-1) == 0.0
            motor.set_fault(fault, True)
            assert motor.next_edge(-1) is None

        failed = failing_cases(tmc5072.FAULTS, check)
        assert not failed, failed

    def test_once_a_stall_clears_the_stage_moves_from_where_it_stalled(self):
        motor = _motor()
        motor.set_fault(tmc5072.STALL, True)
        start = motor.actual()
        _go_to(motor, start + 3000)
        motor.set_fault(tmc5072.STALL, False)
        # The stage is still 5000 from the flag, not the 8000 XACTUAL implies.
        _go_to(motor, start - 20_000)
        assert motor.actual() == start + 3000 - 5000

    def test_an_absent_motor_reads_open_load_on_both_coils(self):
        motor = _motor()
        assert not motor.drv_status() & (tmc5072.DRV_OLA | tmc5072.DRV_OLB)
        motor.set_fault(tmc5072.ABSENT, True)
        assert motor.drv_status() & tmc5072.DRV_OLA
        assert motor.drv_status() & tmc5072.DRV_OLB

    def test_an_unknown_fault_is_refused(self):
        with pytest.raises(ValueError, match='unknown fault'):
            _motor().set_fault('melted', True)


def _chip() -> tmc5072.Chip:
    return tmc5072.Chip((_motor(), _motor()), 16_000_000.0)


class TestAChip:
    def test_its_status_holds_the_reset_from_power_on_until_it_is_read(self):
        chip = _chip()
        assert [chip.read(tmc5072.GSTAT) for _ in range(2)] == [tmc5072.GSTAT_RESET, 0]
        assert chip.read(tmc5072.IOIN) >> 24 == 0x10

    def test_a_fault_of_its_status_is_read_every_time_until_it_clears(self):
        # A board with a failed charge pump read 0x09 and then 0x08.
        chip = _chip()
        chip.set_fault('uv_cp', True)
        assert [chip.read(tmc5072.GSTAT) for _ in range(3)] == [0x09, 0x08, 0x08]
        chip.set_fault('uv_cp', False)
        assert chip.read(tmc5072.GSTAT) == 0

    def test_a_driver_that_shut_down_and_recovered_is_stated_by_the_next_read_alone(self):
        chip = _chip()
        chip.read(tmc5072.GSTAT)
        chip.set_fault('drv_err2', True)
        chip.set_fault('drv_err2', False)
        assert [chip.read(tmc5072.GSTAT) for _ in range(2)] == [tmc5072.GSTAT_DRV_ERR2, 0]

    def test_a_chip_that_does_not_answer_reads_zero_at_every_register(self):
        chip = _chip()
        chip.set_fault(tmc5072.NO_ANSWER, True)
        assert {chip.read(address) for address in range(0x80)} == {0}

    def test_a_motors_fault_is_no_chips(self):
        with pytest.raises(ValueError, match='unknown chip fault'):
            _chip().set_fault(tmc5072.STALL, True)


class TestTheChannel:
    def test_a_fault_line_round_trips(self):
        for on in (True, False):
            assert channel.parse_fault_line(channel.fault_line(on, 'Z', tmc5072.STALL)) == (
                on,
                'Z',
                tmc5072.STALL,
            )

    def test_a_register_write_frame_round_trips(self):
        frame = channel.write_frame('ZT', 'Z', 0x0D, 0xFFB1E012).encode('latin-1')
        assert frame[0] == channel.ORACLE_START and frame[-1] == channel.ORACLE_END
        assert channel.parse_write(frame[1:-1]) == ('ZT', 'Z', 0x0D, 0xFFB1E012)
        frame = channel.write_frame('XY', None, 0x00, 1).encode('latin-1')
        assert channel.parse_write(frame[1:-1]) == ('XY', None, 0x00, 1)


def _quiet_board(oracle: bool) -> EmulatedBoard:
    """A booted motor board with nothing in flight: its firmware waits for a
    command, so only what a test hands its demux reaches the board's state."""
    backend = SimWireBackend(MotorBoardSpec('LS850T', frozenset('XYZT'), oracle=oracle))
    board = backend.motor_board
    # The open returns once the power-on boot is over.
    backend.open(port=MOTOR_DEVICE, baudrate=115200, timeout=0.5).close()
    if oracle:
        board.take_writes()
    return board


@pytest.mark.firmware_tier
class TestTheDemux:
    def test_a_frame_split_across_reads_is_taken_out_whole(self):
        board = _quiet_board(oracle=True)
        frame = channel.write_frame('XY', 'X', 0x0D, 1234).encode('latin-1')
        stream = b'Z home ' + frame + b'successful\r\n'
        with board._cond:
            to_driver = b''.join(board._demux(stream[i : i + 5]) for i in range(0, len(stream), 5))
        assert to_driver == b'Z home successful\r\n'
        assert board.take_writes() == [RegisterWrite('XY', 'X', 0x0D, 1234)]

    def test_a_frame_with_the_oracle_off_fails_the_board(self):
        board = _quiet_board(oracle=False)
        with board._cond:
            board._demux(channel.write_frame('XY', 'X', 0x0D, 1).encode('latin-1'))
            assert 'oracle off' in board._failure

    def test_untaken_writes_past_the_limit_fail_the_board(self, monkeypatch):
        board = _quiet_board(oracle=True)
        # Lowered after the boot, whose own writes the board took and dropped.
        monkeypatch.setattr(sim_port, 'WRITES_LIMIT', 3)
        with board._cond:
            board._demux(channel.write_frame('XY', 'X', 0x0D, 1).encode('latin-1') * 4)
            assert 'nothing is taking them' in board._failure
            assert len(board._writes) == 3

    def test_a_fault_needs_a_known_axis_and_name(self):
        board = _quiet_board(oracle=False)
        with pytest.raises(ValueError, match='unknown fault target'):
            board.inject('Q', tmc5072.STALL)
        with pytest.raises(ValueError, match='unknown fault'):
            board.inject('Z', 'melted')


@pytest.fixture
def scope(request):
    """(MotorBoard, the simulated EmulatedBoard behind it) for an LS850T on the
    requested dialect."""
    dialect, oracle = getattr(request, 'param', ('3.0', False))
    backend = SimWireBackend(
        MotorBoardSpec('LS850T', frozenset('XYZT'), dialect=dialect, oracle=oracle)
    )
    board = MotorBoard(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=backend)
    try:
        yield board, backend.motor_board
    finally:
        board.disconnect()


@pytest.mark.firmware_tier
class TestTheFirmwareMeetsTheFault:
    # parametrize-justified: each dialect boots its own firmware emulator
    @pytest.mark.slow
    @pytest.mark.parametrize('scope', [(d, False) for d in DIALECTS], indirect=True)
    def test_a_z_switch_that_never_trips_is_the_firmwares_home_timeout(self, scope):
        # Homed through the driver's own home calls, with the deadlines they
        # give the board: a faulted home runs the firmware's whole timeout in
        # instant time, about a second of real work unloaded, and a bare
        # exchange's default deadline lost that race under a loaded suite.
        board, sim = scope
        assert board.zhome() is None
        sim.inject('Z', tmc5072.SWITCH_NEVER_TRIPS)
        with pytest.raises(HardwareError, match='firmware error: ERROR: Z home timeout'):
            board.zhome()
        sim.clear('Z', tmc5072.SWITCH_NEVER_TRIPS)
        assert board.zhome() is None

    # parametrize-justified: each dialect boots its own firmware emulator
    @pytest.mark.slow
    @pytest.mark.parametrize('scope', [(d, False) for d in DIALECTS], indirect=True)
    def test_a_stalled_x_is_the_firmwares_xy_home_timeout(self, scope):
        board, sim = scope
        sim.inject('X', tmc5072.STALL)
        with pytest.raises(HardwareError, match='firmware error: ERROR: XY home timeout'):
            board.home()

    @pytest.mark.slow
    def test_a_fault_set_before_a_command_is_in_effect_from_its_first_transfer(self, scope):
        # DRVSTAT_Z is one register read; a fault picked up any later than
        # the command's first SPI transfer would miss it entirely.
        board, sim = scope
        for _ in range(50):
            sim.inject('Z', tmc5072.ABSENT)
            assert 'OPEN_A OPEN_B' in board.exchange_command('DRVSTAT_Z')
            sim.clear('Z', tmc5072.ABSENT)
            assert 'OPEN_A' not in board.exchange_command('DRVSTAT_Z')

    @pytest.mark.slow
    def test_an_absent_motor_is_not_detected_by_the_firmware(self, scope):
        board, sim = scope
        sim.inject('X', tmc5072.ABSENT)
        # X is the reply's first line.
        assert board.exchange_command('MOTORDETECT') == 'X: detected=False  configured=True'

    @pytest.mark.slow
    def test_a_fault_outlives_a_soft_reset(self, scope):
        board, sim = scope
        sim.inject('Z', tmc5072.ABSENT)
        board.driver.write(b'\x03\x04')
        deadline = time.monotonic() + 5
        while True:
            try:
                if board.exchange_command('INFO', timeout=0.5):
                    break
            except BoardFirmwareStoppedError:
                pass  # the prompt the Ctrl-C left, until the Ctrl-D starts the firmware again
            assert time.monotonic() < deadline, 'the board did not come back from the soft reset'
        assert 'OPEN_A OPEN_B' in board.exchange_command('DRVSTAT_Z')


@pytest.mark.firmware_tier
class TestTheOracle:
    @pytest.mark.slow
    @pytest.mark.parametrize('scope', [('3.0', True)], indirect=True)
    def test_every_z_home_makes_the_same_writes_before_its_reply(self, scope):
        board, sim = scope
        sim.take_writes()
        seen = []
        for _ in range(20):
            assert board.exchange_command('ZHOME') == 'Z home successful'
            seen.append(tuple(sim.take_writes()))
        assert seen[0] and all(writes == seen[0] for writes in seen[1:])
        # The firmware's own approach target: 30 mm toward the flag.
        assert RegisterWrite('ZT', 'Z', tmc5072.XTARGET, 0xFFB1E012) in seen[0]

    @pytest.mark.slow
    def test_with_the_oracle_off_there_are_no_writes_to_take(self, scope):
        _board, sim = scope
        with pytest.raises(SerialException, match='oracle is off'):
            sim.take_writes()
