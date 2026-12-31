# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The driver of a motor board on the 5.0 firmware (`drivers/el0940_motorboard.py`).

Pinned against the motor build's own image running in the simulator's
MicroPython 1.29.0, behind an emulated port and in front of the model of
its two TMC5072s: what the driver reads is what the firmware wrote, and a
move or a home is the firmware's. Nothing here has run on a board.
"""

import json
import logging
import re
import threading
import time

import pytest
from serial.tools.list_ports_common import ListPortInfo

from _lumascope.drivers import board_link
from _lumascope.drivers.board_link import take_check
from _lumascope.drivers.el0940_motorboard import El0940MotorBoard, read_drivers
from _lumascope.drivers.exceptions import (
    AxesNotHomedError,
    BoardPortFailedError,
    BoardReplyUnreadableError,
    BoardReportedError,
    MotionNotCompletedError,
)
from _lumascope.drivers.protocols import MotorDriverNow
from _lumascope.drivers.registry import DriverNotLiveError, motor_registry
from _lumascope.drivers.serial_backend import EL0940_MOTOR_USB_ID
from _lumascope.drivers.firmware_packages import (
    FACTORY_LED_BUILD,
    FIELD_LED_BUILD,
    MOTOR_BUILD,
    read_package,
)
from _lumascope.drivers.sim_wire.backend import (
    MOTOR_DEVICE,
    LedBoardSpec,
    MotorBoardSpec,
    SimWireBackend,
)
from _lumascope.drivers.sim_wire.mp.tmc5072 import (
    DRV_OLA,
    DRV_OLB,
    DRV_STATUS,
    DRV_STST,
    XACTUAL,
)
from _lumascope.drivers.sim_wire.port import EmulatedBoard, RegisterWrite
from _lumascope.drivers.unit_file import unit_file_bytes
from _lumascope.lib.fans import FanSpeed
from _lumascope.lib.motor_drivers import MotorDriverFault
from tests.language_lines import checked
from tests.motorconfig_fixtures import SHIPPED_MOTOR_DEFAULTS
from tests.scope_fakes import _TEARDOWNS
from tests.wire_boards import (
    led_by_auto_on_the_wire,
    motor_5_0_on_the_wire,
    motor_by_auto_on_the_wire,
)

# How long a move or a home may take before a test fails: a bound on a
# failure, never a wait a pass depends on.
_PATIENCE_S = 30.0

# The TMC5072's AMAX, DMAX, VSTOP and IHOLD_IRUN, as offsets within one
# motor's registers.
_AMAX, _DMAX, _VSTOP, _IHOLD_IRUN = 6, 8, 11, 0x10

# IHOLD_IRUN's run current, bits 8 to 12.
_IRUN_SHIFT, _IRUN_FIELD = 8, 0x1F << 8


def _arrived(board, axis):
    """Wait for ``axis`` to say it is at rest at its target."""
    ends = time.monotonic() + _PATIENCE_S
    while not board.target_status(axis):
        assert time.monotonic() < ends, f'{axis} had not arrived'
        time.sleep(0.01)


def _ramp_writes(simulated):
    """The AMAX, DMAX and VSTOP writes since the last read of the oracle."""
    return [write for write in simulated.take_writes() if write.reg in (_AMAX, _DMAX, _VSTOP)]


@pytest.mark.firmware_tier
def test_a_5_0_motor_board_is_found_with_the_unit_its_config_states():
    """The driver is the board's: its firmware version is ``INFO``'s, its
    axes ``CONFIG``'s, and each limit the part's travel less LVP's margin.
    Its model and serial number are its unit file's, and no axis is homed at
    power-on."""
    board, backend = motor_5_0_on_the_wire(axes='XYZ')
    unit = MotorBoardSpec('LS850T', frozenset('XYZ'), dialect='5.0').motorconfig()

    assert (board.found, board.is_connected(), board.firmware_responding) == (True, True, True)
    assert board.firmware_version == '5.0.0'
    assert board.detect_present_axes() == ['X', 'Y', 'Z']
    assert board.detect_homed_axes() == []
    assert (board.get_microscope_model(), board.get_serial_number()) == ('LS850T', 'SIM-0000')
    assert {axis: dict(board.axis_limits(axis)) for axis in 'XYZ'} == {
        axis: {
            'min': 0.0,
            'max': (
                unit['Axis Travel Limit'][axis] - SHIPPED_MOTOR_DEFAULTS['Axis Travel Margin'][axis]
            )
            * 1000.0,
        }
        for axis in 'XYZ'
    }
    assert (
        board.motorconfig.position_after_home_usteps('Y')
        == unit['Initial Position after home']['Y']
    )
    assert len(backend.opened) == 1


@pytest.mark.firmware_tier
def test_a_field_board_is_closed_and_not_found():
    """The field firmware answers ``INFO`` in another language: the port is
    closed and the driver says it found no board of its own."""
    backend = SimWireBackend(MotorBoardSpec('LS850T', frozenset('XYZT')))

    board = El0940MotorBoard(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=backend)

    assert (board.found, board.is_connected()) == (False, False)
    assert board.detect_present_axes() == []
    # The board takes one port at a time: this open is refused if the
    # driver left its own open.
    backend.open(port=MOTOR_DEVICE).close()


@pytest.mark.firmware_tier
def test_a_5_0_board_that_is_not_a_motor_board_is_closed_and_named_as_another_drivers():
    """A board that speaks the language and says ``board=led`` is another
    driver's: the port is closed and the driver says what it met."""
    backend = SimWireBackend(None)
    backend.motor_board = EmulatedBoard(
        LedBoardSpec('LS850T', firmware='5.0', build=FACTORY_LED_BUILD).image()
    )

    board = El0940MotorBoard(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=backend)

    assert (board.found, board.is_connected()) == (False, False)
    assert board.another_drivers_board == 'a 5.0 board stating board=led proto=2'
    backend.open(port=MOTOR_DEVICE).close()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_auto_hands_a_5_0_motor_board_from_the_field_driver_to_this_one(caplog):
    """The field driver meets every motor board first. A 5.0 board answers
    its ``INFO`` and none of its other commands, so it sends no more, and
    the board comes up on this driver with nothing logged as a failure."""
    spec = MotorBoardSpec('LS850T', frozenset('XYZT'), dialect='5.0')

    with caplog.at_level(logging.WARNING):
        board, fallback, backend = motor_by_auto_on_the_wire(spec)

    assert isinstance(board, El0940MotorBoard)
    assert fallback is None
    assert board.detect_present_axes() == ['X', 'Y', 'Z', 'T']
    field_port = backend.opened[0]
    assert field_port.written == [b'\n', b'INFO\n']
    assert [record.getMessage() for record in caplog.records] == []


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_5_0_motor_board_asked_for_by_the_field_drivers_name_is_refused_as_another_drivers():
    backend = SimWireBackend(MotorBoardSpec('LS850T', frozenset('XYZT'), dialect='5.0'))

    with pytest.raises(DriverNotLiveError, match=r"5\.0 firmware, which is another driver's"):
        motor_registry.create(
            'rp2040', backend=backend, motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS
        )

    # The refused driver left the port closed.
    backend.open(port=MOTOR_DEVICE).close()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_5_0_board_no_driver_takes_is_the_fallbacks_detail():
    """A working board on the motor port that is no motor board: each driver
    that met it passed it on, and the fallback says so, never that nothing
    was found."""
    led_build = EmulatedBoard(
        LedBoardSpec('LS850T', firmware='5.0', build=FACTORY_LED_BUILD).image()
    )

    _null, fallback, _backend = motor_by_auto_on_the_wire(led_build)

    assert fallback.cause == 'firmware_mismatch'
    assert fallback.detail == (
        'a working board no driver here takes: '
        "MotorBoard met a motor board on the 5.0 firmware, which is another driver's; "
        "El0940MotorBoard met a 5.0 board stating board=led proto=2, which is another driver's"
    )


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_5_0_board_in_another_language_version_falls_back_as_a_firmware_mismatch(monkeypatch):
    """A working 5.0 board of either kind whose language version LumaViewPro
    does not speak: the fallback says the firmware does not match, never that
    the connection failed, and its detail holds the version the board stated."""
    # a stand-in by design: the simulator runs only the builds LumaViewPro
    # carries, all in the version it speaks, so the version spoken is what
    # moves here (a simulator gap: no board states another).
    monkeypatch.setattr(board_link, 'PROTOCOL_VERSIONS', frozenset({'another'}))

    _null, motor, _backend = motor_by_auto_on_the_wire(
        MotorBoardSpec('LS850T', frozenset('XYZT'), dialect='5.0')
    )
    _null, led, _backend = led_by_auto_on_the_wire(
        LedBoardSpec('LS850T', firmware='5.0', build=FIELD_LED_BUILD)
    )

    assert {'motor': motor.cause, 'led': led.cause} == {
        'motor': 'firmware_mismatch',
        'led': 'firmware_mismatch',
    }
    assert 'board=motor proto=2' in motor.detail
    assert 'board=led proto=2' in led.detail


def test_auto_tries_it_after_the_field_driver_and_before_the_tmcm_6110s():
    """On a host with no board each driver finds nothing, in the order tried."""
    _null, fallback = motor_registry.create_with_fallback(
        'auto', backend=SimWireBackend(None), motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS
    )

    assert fallback.cause == 'not_detected'
    assert fallback.tried == ('MotorBoard', 'El0940MotorBoard', 'Tmcm6110Board')


@pytest.mark.firmware_tier
def test_a_board_with_no_unit_file_is_connected_with_no_axis_and_the_boards_words():
    """The board answers and will not move: its ``SAFETY`` refusal is kept,
    words and all, and what is not an axis still works."""
    image = MotorBoardSpec('LS850T', frozenset('XYZT'), dialect='5.0').image()
    del image.files['motorconfig2.json']
    backend = SimWireBackend(None)
    backend.motor_board = EmulatedBoard(image)

    board = El0940MotorBoard(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=backend)
    _TEARDOWNS.append(board.disconnect)

    assert (board.is_connected(), board.detect_present_axes()) == (True, [])
    assert (board.unit_fault.code, board.unit_fault.said) == ('SAFETY', 'no motorconfig2.json')
    assert board.firmware_build
    assert (board.get_serial_number(), board.motorconfig.board_config_read_ok) == (None, False)


@pytest.mark.firmware_tier
def test_the_units_own_facts_are_its_files_and_its_parts_figures_the_boards():
    """The file states a serial number, a focal length and a turret slot no
    default has, and a travel and a scale of its own that never count."""
    image = MotorBoardSpec('LS850T', frozenset('XYZT'), dialect='5.0').image()
    unit = json.loads(image.files['motorconfig2.json'])
    unit['Serial Number'] = '12074'
    unit['Optics'] = {'LensFocalLength': 47.572}
    unit['TurretPosition']['2'] = 80123
    unit['Axis Travel Limit'] = {'X': 5}
    unit['Axis Microsteps per mm / Objective'] = {'Y': 7}
    image.files['motorconfig2.json'] = unit_file_bytes(unit)
    backend = SimWireBackend(None)
    backend.motor_board = EmulatedBoard(image)

    board = El0940MotorBoard(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=backend)
    _TEARDOWNS.append(board.disconnect)

    config = board.motorconfig
    assert board.get_serial_number() == '12074'
    assert (config.lens_focal_length(), config.turret_position_usteps(2)) == (47.572, 80123)
    assert (config.travel_limit_mm('X'), config.usteps_per_mm('Y')) == (120.0, 20157)


@pytest.mark.firmware_tier
def test_axes_homed_together_are_each_left_homed_at_their_zero_and_no_other_is():
    board, _backend = motor_5_0_on_the_wire()

    board.home_axes(('X', 'Y'))

    assert board.detect_homed_axes() == ['X', 'Y']
    assert {axis: board.current_pos_steps(axis) for axis in 'XY'} == {'X': 0, 'Y': 0}


@pytest.mark.firmware_tier
def test_a_z_home_homes_z_alone_and_leaves_it_at_its_zero():
    board, _backend = motor_5_0_on_the_wire()

    board.zhome()

    assert board.detect_homed_axes() == ['Z']
    assert board.current_pos('Z') == 0


@pytest.mark.firmware_tier
def test_a_stop_from_another_thread_ends_the_home():
    """The home holds no lock between its exchanges, so the stop reaches the
    board, and the home raises that it was stopped."""
    board, backend = motor_5_0_on_the_wire()
    port = backend.opened[-1]
    raised = []

    def home():
        try:
            board.home_axes(('Z', 'T', 'X', 'Y'))
        except AxesNotHomedError as ex:
            raised.append(ex)

    lines_before = port.lines_landed()
    homing = threading.Thread(target=home)
    homing.start()
    # The home's own answer and its first POS: the board is homing.
    assert port.wait_for_lines(lines_before + 2, _PATIENCE_S)
    assert board.motor_stop() is True
    homing.join(_PATIENCE_S)

    assert not homing.is_alive()
    assert [(str(ex), ex.not_homed) for ex in raised] == [
        ('HOME Z T X Y: the home was stopped', dict.fromkeys('ZTXY', 'stopped'))
    ]
    assert board.supports_stopping_a_home() is True


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_home_that_fails_raises_naming_the_axis_and_the_move_the_board_states():
    """Z's switch never trips, so its approach runs out its part's 15 s."""
    board, backend = motor_5_0_on_the_wire()
    backend.motor_board.inject('Z', 'switch_never_trips')

    with pytest.raises(MotionNotCompletedError, match=r'Z timeout:approach.*not homed: Z'):
        board.zhome()

    assert board.detect_homed_axes() == []


class _AnsweringPort:
    """A port whose board answers each verb with the lines it was given."""

    def __init__(self, answers):
        self._answers = answers
        self._unread = bytearray()
        self.timeout = None
        self.asked = []
        self.closed = False

    @property
    def in_waiting(self):
        return len(self._unread)

    def write(self, data):
        checked_request = take_check(data[1:-1], 'the answering port')
        request, _, request_id = checked_request.decode().partition('#')
        verb = request.split()[0]
        self.asked.append(verb)
        *lines, status = self._answers[verb]
        self._unread += ''.join(
            f'{checked(line)}\n' for line in (*lines, f'{status} #{request_id}')
        ).encode()

    def read(self, size=1):
        taken = bytes(self._unread[:size])
        del self._unread[:size]
        return taken

    def close(self):
        self.closed = True


class _OnePortBackend:
    def __init__(self, port):
        self._port = port

    def comports(self):
        info = ListPortInfo('scripted:motor')
        info.vid, info.pid = EL0940_MOTOR_USB_ID
        return [info]

    def open(self, **kwargs):
        return self._port


def test_a_home_still_running_past_the_boards_bound_is_stopped_and_fails():
    # a stand-in by design: the firmware ends every home inside the bound it
    # states, so its simulated board cannot run one past it (a simulator gap:
    # no fault makes a home's job outlive its bound).
    port = _AnsweringPort(
        {
            'INFO': ['OK board=motor fw=5.0.0 proto=2 drivers=ok'],
            'CONFIG': [
                '+ X present=1 offset=0 usteps_per_mm=20157 travel=120 after_home=1221838 '
                'amax=30000 dmax=30000 vmax=800000 vstop=10 irun=17',
                'OK',
            ],
            'PARAM': ['OK'],
            'FAN': ['OK hilo=none pwm=none'],
            'HOME': ['OK bound_ms=100'],
            'POS': ['OK X=5,9,20'],
            'STOP': ['OK'],
        }
    )
    board = El0940MotorBoard(
        motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=_OnePortBackend(port)
    )

    with pytest.raises(MotionNotCompletedError, match=r'0\.1 s after it started.*stopped'):
        board.home_axes(('X',))

    assert port.asked[-1] == 'STOP'


def test_a_whole_answer_the_driver_cannot_read_is_raised_as_the_5_0_boards():
    """A line whose check held is the 5.0 language's, so a ``CONFIG``,
    ``POS`` or ``HOME`` answer in a shape the driver cannot read is raised
    stating the board writes the language."""
    # a stand-in by design: the motor build writes every answer in its
    # shape, so no simulated board can write another (a simulator gap: no
    # fault removes a key from a reply).
    unit = {
        'INFO': ['OK board=motor fw=5.0.0 proto=2 drivers=ok'],
        'CONFIG': [
            '+ X present=1 offset=0 usteps_per_mm=20157 travel=120 after_home=1221838 '
            'amax=30000 dmax=30000 vmax=800000 vstop=10 irun=17',
            'OK',
        ],
        'PARAM': ['OK'],
        'FAN': ['OK hilo=none pwm=none'],
        'HOME': ['OK bound_ms=100'],
        'POS': ['OK X=5,9,20'],
        'STOP': ['OK'],
    }
    unreadable = {'CONFIG': ['+ X present=1', 'OK'], 'POS': ['OK X=5'], 'HOME': ['OK']}
    told = {}
    for verb, answer in unreadable.items():
        port = _AnsweringPort({**unit, verb: answer})
        with pytest.raises(BoardReplyUnreadableError, match=verb) as raised:
            El0940MotorBoard(
                motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=_OnePortBackend(port)
            ).home_axes(('X',))
        told[verb] = raised.value.in_the_language

    assert told == dict.fromkeys(unreadable, True)


def test_a_shift_the_driver_cannot_read_is_raised_never_left_out():
    """An axis left out of the answer reads as one with no shift, so a
    ``SHIFT`` whose number is not one is raised, naming the reply."""
    # a stand-in by design: the motor build writes every answer in its
    # shape, so no simulated board can write another (a simulator gap: no
    # fault garbles a value the check covers).
    port = _AnsweringPort(
        {
            'INFO': ['OK board=motor fw=5.0.0 proto=2 drivers=ok'],
            'CONFIG': [
                '+ X present=1 offset=0 usteps_per_mm=20157 travel=120 after_home=1221838 '
                'amax=30000 dmax=30000 vmax=800000 vstop=10 irun=17',
                'OK',
            ],
            'PARAM': ['OK'],
            'FAN': ['OK hilo=none pwm=none'],
            'POS': ['OK X=5,9,20'],
            'SHIFT': ['OK X=-3 Y=none'],
        }
    )
    board = El0940MotorBoard(
        motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=_OnePortBackend(port)
    )

    with pytest.raises(BoardReplyUnreadableError, match=r"^SHIFT: .*'X=-3 Y=none'") as raised:
        board.home_shifts_now()

    assert raised.value.in_the_language


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_move_arrives_at_the_position_asked_and_one_into_a_switch_stops_short():
    board, _backend = motor_5_0_on_the_wire()
    board.home_axes(('X', 'Y', 'Z', 'T'))

    board.move_abs_pos('X', 60000.0)
    _arrived(board, 'X')
    assert (board.current_pos('X'), board.target_pos('X')) == (60000.0, 60000.0)
    assert board.limit_switch_status('X') == (0, 0)

    # Past the far switch, which the driver's ramp stops at: the motion
    # API's limits are what keep a move off it.
    board.move_abs_pos('X', 125000.0)
    ends = time.monotonic() + _PATIENCE_S
    while board.limit_switch_status('X') != (0, 1):
        assert time.monotonic() < ends, 'X had not reached its far switch'
        time.sleep(0.01)
    assert board.target_status('X') is False
    assert board.target_pos('X') == 125000.0


@pytest.mark.firmware_tier
def test_the_board_refuses_a_move_of_an_axis_the_unit_lacks():
    board, _backend = motor_5_0_on_the_wire(axes='Z')

    with pytest.raises(BoardReportedError) as refused:
        board.move_abs_pos('X', 1000.0)

    assert refused.value.code == 'NOT_PRESENT'


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_register_read_is_the_word_the_chip_holds():
    """``REG`` reads the chip itself: X's XACTUAL is the count ``POS`` states."""
    board, _backend = motor_5_0_on_the_wire()
    board.home_axes(('X', 'Y', 'Z', 'T'))
    board.move_abs_pos('X', 1000)
    _arrived(board, 'X')

    assert board.read_register('XY', 0x20 + XACTUAL) == board.current_pos_steps('X') > 0


@pytest.mark.firmware_tier
def test_the_positions_now_are_each_axis_the_unit_has_from_one_pos():
    """X driven past its far switch stops short on it: the read states the
    unit's three axes, X's count where it stopped, its target beyond, and
    its right switch made."""
    board, _backend = motor_5_0_on_the_wire(axes='XYZ')
    board.home_axes(('X', 'Y', 'Z'))
    board.move_abs_pos('X', 125000.0)
    ends = time.monotonic() + _PATIENCE_S
    while board.limit_switch_status('X') != (0, 1):
        assert time.monotonic() < ends, 'X had not reached its far switch'
        time.sleep(0.01)

    positions = board.positions_now()

    assert set(positions) == {'X', 'Y', 'Z'}
    x = positions['X']
    assert (x.left_switch, x.right_switch) == (False, True)
    assert x.count < x.target == board.position_to_steps('X', 125000.0)


@pytest.mark.firmware_tier
def test_a_register_past_the_chips_map_is_the_boards_refusal():
    board, _backend = motor_5_0_on_the_wire()
    with pytest.raises(BoardReportedError) as refused:
        board.read_register('XY', 128)
    assert refused.value.code == 'RANGE'


@pytest.mark.firmware_tier
def test_a_driver_status_is_the_word_the_axis_chip_holds():
    """``DRV`` names Z's word, the second motor of the ZT chip, at rest
    with its motor present; T, which this unit lacks, reads open load."""
    board, _backend = motor_5_0_on_the_wire(axes='XYZ')

    t_address, z_address = DRV_STATUS
    status = board.read_drv_status('Z')

    assert status == board.read_register('ZT', z_address)
    assert status != board.read_register('ZT', t_address)
    assert status & (DRV_STST | DRV_OLA | DRV_OLB) == DRV_STST


@pytest.mark.firmware_tier
def test_a_driver_status_of_an_axis_the_unit_lacks_is_the_boards_refusal():
    board, _backend = motor_5_0_on_the_wire(axes='XYZ')
    with pytest.raises(BoardReportedError) as refused:
        board.read_drv_status('T')
    assert refused.value.code == 'NOT_PRESENT'


@pytest.mark.firmware_tier
def test_the_board_states_its_build_its_chip_and_why_it_started():
    board, _backend = motor_5_0_on_the_wire(axes='XYZ')

    assert board.firmware_build == read_package(MOTOR_BUILD).build
    assert re.fullmatch('[0-9a-f]{16}', board.chip_uid)
    assert board.reset_cause == 'power'


@pytest.mark.firmware_tier
def test_a_board_with_a_failed_driver_chip_connects_with_its_other_axes_driven():
    """The connect writes each axis's normal run current, and the
    acceleration limit X's and Y's ramp, both of which the board refuses on
    an axis whose driver failed: neither is asked for one, so a bad XY chip
    leaves Z in use, and a move of X is the board's refusal, by its code."""
    first, backend = motor_5_0_on_the_wire(axes='XYZ')
    backend.motor_board.inject('XY', 'uv_cp')
    first.check_drivers()
    first.disconnect()

    board, _ = motor_5_0_on_the_wire(backend=backend)
    board.set_acceleration_limits(50)
    board.move_abs_pos('Z', 100.0)
    _arrived(board, 'Z')
    with pytest.raises(BoardReportedError) as refused:
        board.move_abs_pos('X', 100.0)

    uv_cp = (MotorDriverFault.UV_CP,)
    assert {axis: driver.faults for axis, driver in board.drivers.items()} == {
        'X': uv_cp,
        'Y': uv_cp,
        'Z': (),
        'T': (),
    }
    assert (refused.value.code, refused.value.said) == ('DRIVER_FAULT', 'X uv_cp')


@pytest.mark.firmware_tier
def test_a_check_on_asking_is_what_the_driver_states_from_then_on():
    """``DRV`` checks every driver whichever axis it is asked of, so a
    status read of Z finds T's driver shut down, and one check later, the
    fault gone, every driver is healthy. The chip's version is stated for the
    axes the answer named."""
    board, backend = motor_5_0_on_the_wire(axes='XYZ')
    simulated = backend.motor_board
    at_connect = dict(board.drivers)

    simulated.inject('ZT', 'drv_err1')
    board.read_drv_status('Z')
    found = dict(board.drivers)
    simulated.clear('ZT', 'drv_err1')
    after = board.check_drivers()

    assert at_connect == dict.fromkeys('XYZT', MotorDriverNow((), None))
    assert found == {
        **at_connect,
        'Z': MotorDriverNow((), 0x10),
        'T': MotorDriverNow((MotorDriverFault.DRV_ERR,), None),
    }
    assert after == {
        **dict.fromkeys('XYZ', MotorDriverNow((), 0x10)),
        'T': MotorDriverNow((), None),
    }
    assert board.drivers == after


def test_a_statement_of_the_drivers_is_read_whole_or_raised():
    """Two faults of one axis are both kept. A line with no ``drivers=``, as
    a motor build older than the driver writes, or with a word this driver
    does not know, is raised, never read as healthy."""
    assert read_drivers({'drivers': 'Y:uv_cp+drv_err'}, {})['Y'].faults == (
        MotorDriverFault.UV_CP,
        MotorDriverFault.DRV_ERR,
    )
    read = []
    for stated in ({'motors': 'XYZ'}, {'drivers': 'Y:melted'}, {'drivers': 'Q:uv_cp'}):
        try:
            read.append(read_drivers(stated, {}))
        except BoardReplyUnreadableError as raised:
            assert raised.in_the_language
    assert read == []


@pytest.mark.firmware_tier
def test_an_acceleration_is_the_same_figure_from_two_driver_starts():
    """The base is the part's value, which the board states, never what the
    board was last told: half is 15000 of X's and Y's 30000 both times."""
    half = [RegisterWrite('XY', axis, reg, 15000) for axis in 'XY' for reg in (_AMAX, _DMAX)]
    first, backend = motor_5_0_on_the_wire(oracle=True)
    backend.motor_board.take_writes()

    first.set_acceleration_limits(50)
    assert _ramp_writes(backend.motor_board) == half
    first.disconnect()
    second, _ = motor_5_0_on_the_wire(backend=backend)
    second.set_acceleration_limits(50)

    assert _ramp_writes(backend.motor_board) == half


@pytest.mark.firmware_tier
def test_precision_mode_writes_the_coarse_stop_velocity_and_then_the_parts():
    board, backend = motor_5_0_on_the_wire(oracle=True)
    backend.motor_board.take_writes()

    board.set_precision_mode('Z', False)
    board.set_precision_mode('Z', True)

    assert _ramp_writes(backend.motor_board) == [
        RegisterWrite('ZT', 'Z', _VSTOP, 1000),
        RegisterWrite('ZT', 'Z', _VSTOP, 100),
    ]


@pytest.mark.firmware_tier
def test_a_run_current_lasts_until_the_next_connect_writes_each_normal_back():
    """A level written is the run-current field of the axis's word, the
    hold current and its delay the part's; it lasts on the board, so the next
    driver's connect writes every axis's normal, the level ``CONFIG`` states,
    and a session that died inside a measurement leaves no axis reduced."""
    first, backend = motor_5_0_on_the_wire(oracle=True)
    simulated = backend.motor_board
    normal = {axis: first.run_current_normal(axis) for axis in first.detect_present_axes()}
    simulated.take_writes()

    first.set_run_current('X', 3)
    (reduced,) = [write for write in simulated.take_writes() if write.reg == _IHOLD_IRUN]
    first.disconnect()
    motor_5_0_on_the_wire(backend=backend)
    at_connect = {
        write.axis: write.value for write in simulated.take_writes() if write.reg == _IHOLD_IRUN
    }

    assert (reduced.axis, (reduced.value & _IRUN_FIELD) >> _IRUN_SHIFT) == ('X', 3)
    assert {axis: (word & _IRUN_FIELD) >> _IRUN_SHIFT for axis, word in at_connect.items()} == (
        normal
    )
    assert reduced.value & ~_IRUN_FIELD == at_connect['X'] & ~_IRUN_FIELD


def test_a_board_whose_parts_state_no_run_current_fails_the_connect():
    """A motor build older than the driver states no ``irun``: the connect
    fails on the missing figure, never connects to an axis it could not put
    back to its normal, and closes the port."""
    # a stand-in by design: only the build vendored beside this driver runs
    # in the simulator, and it states irun (a simulator gap: no fault removes
    # a key from a reply).
    port = _AnsweringPort(
        {
            'INFO': ['OK board=motor fw=5.0.0 proto=2 drivers=ok'],
            'CONFIG': [
                '+ X present=1 offset=0 usteps_per_mm=20157 travel=120 after_home=1221838 '
                'amax=30000 dmax=30000 vmax=800000 vstop=10',
                'OK',
            ],
        }
    )

    with pytest.raises(BoardReplyUnreadableError, match='CONFIG') as raised:
        El0940MotorBoard(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=_OnePortBackend(port))

    assert raised.value.__cause__.args == ('irun',)
    assert port.closed


@pytest.mark.firmware_tier
def test_a_board_that_goes_away_is_a_failed_port_and_no_longer_connected():
    board, backend = motor_5_0_on_the_wire()
    backend.motor_board.unplug()

    with pytest.raises(BoardPortFailedError):
        board.current_pos('Z')

    assert board.is_connected() is False
    with pytest.raises(BoardPortFailedError, match='not connected'):
        board.motor_stop()


# The unit file's ``Fan`` of each unit the 5.0 board can drive.
_BOTH_FANS = (('HiLo', 'fitted'), ('PWM', 100))
_ON_OFF_FAN = (('HiLo', 'fitted'), ('PWM', 'none'))
_NO_FAN = (('HiLo', 'none'), ('PWM', 'none'))


def test_the_fans_are_the_boards_answer_at_connect_and_after_each_write():
    """Each unit's fans as the board states them: the on/off fan started
    high, the PWM fan at its file's percent, a fan not fitted None, and no
    count with no fan; a write is read back from the board's pins."""
    stated = {}
    for name, fan in (('both', _BOTH_FANS), ('on/off', _ON_OFF_FAN), ('none', _NO_FAN)):
        board, _backend = motor_5_0_on_the_wire(axes='XYZ', fan=fan)
        at_connect, now = board.fans_at_connect, board.read_fans()
        assert (at_connect.on_off, at_connect.pwm_pct) == (now.on_off, now.pwm_pct), name
        stated[name] = (now.on_off, now.pwm_pct, now.tachometer_rpm is None)

    assert stated == {
        'both': (FanSpeed.HIGH, 100, False),
        'on/off': (FanSpeed.HIGH, None, False),
        'none': (None, None, True),
    }
    board, _backend = motor_5_0_on_the_wire(axes='XYZ', fan=_BOTH_FANS)
    board.set_fan(FanSpeed.LOW)
    board.set_fan(40)
    assert (board.read_fans().on_off, board.read_fans().pwm_pct) == (FanSpeed.LOW, 40)


def test_a_fan_the_unit_lacks_is_refused_by_the_board():
    board, _backend = motor_5_0_on_the_wire(axes='XYZ', fan=_ON_OFF_FAN)

    with pytest.raises(BoardReportedError) as refused:
        board.set_fan(40)

    assert refused.value.code == 'NOT_PRESENT'


def test_a_board_that_refuses_to_state_its_fans_is_connected_with_its_axes_up():
    """A unit file whose ``Fan`` the board cannot use: the board refuses
    ``FAN`` (``SAFETY``), and the connect keeps the refusal, its axes up."""
    board, _backend = motor_5_0_on_the_wire(axes='XYZ', fan=(('HiLo', 'maybe'), ('PWM', 'none')))

    assert board.detect_present_axes() == ['X', 'Y', 'Z']
    assert isinstance(board.fans_at_connect, BoardReportedError)
    assert board.fans_at_connect.code == 'SAFETY'


def test_a_fan_answer_the_driver_cannot_read_is_kept_as_unreadable_with_the_axes_up():
    # a stand-in by design: the motor build writes every FAN answer in its
    # shape, so no simulated board can write another (a simulator gap: no
    # fault removes a key from a reply).
    unit = {
        'INFO': ['OK board=motor fw=5.0.0 proto=2 drivers=ok'],
        'CONFIG': [
            '+ X present=1 offset=0 usteps_per_mm=20157 travel=120 after_home=1221838 '
            'amax=30000 dmax=30000 vmax=800000 vstop=10 irun=17',
            'OK',
        ],
        'PARAM': ['OK'],
    }
    unreadable = {
        'a word not high, low, off or none': 'OK hilo=medium pwm=none rpm=0',
        'a percent that is no whole number': 'OK hilo=none pwm=4.5 rpm=0',
        'a fan fitted and no count': 'OK hilo=high pwm=none',
        'a count with no fan': 'OK hilo=none pwm=none rpm=0',
        'one fan unstated': 'OK hilo=high rpm=0',
    }
    kept = {}
    for shape, answer in unreadable.items():
        board = El0940MotorBoard(
            motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS,
            backend=_OnePortBackend(_AnsweringPort({**unit, 'FAN': [answer]})),
        )
        kept[shape] = (type(board.fans_at_connect), board.detect_present_axes())

    assert kept == dict.fromkeys(unreadable, (BoardReplyUnreadableError, ['X']))
