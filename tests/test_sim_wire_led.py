# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The simulated LED board at the wire: the shipped LED firmware behind its
own port, beside the motor board's.

What is pinned here is that a simulated scope has each of its boards as a
board of its own: discovered under the vendor and product IDs the real
board enumerates with, opened by its own device name, and holding its own
hardware, faults included; and that the production LEDBoard connects to
it, the firmware reaching its DAC through the chip select the board wires
to it.
"""

import os
import pathlib
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import serial

from _lumascope.drivers import ledboard as ledboard_module
from _lumascope.drivers.board_link import BoardLink
from _lumascope.drivers.exceptions import BoardNoReplyError, BoardReportedError, HardwareError
from _lumascope.drivers.ledboard import LEDBoard
from _lumascope.drivers.motorboard import MotorBoard
from _lumascope.drivers.firmware_packages import FACTORY_LED_BUILD, FIELD_LED_BUILD, LED_BUILDS
from _lumascope.drivers.sim_wire import backend as sim_backend
from _lumascope.drivers.sim_wire.backend import (
    LED_DEVICE,
    LED_ENABLE_PINS,
    LED_PID,
    LED_VID,
    MOTOR_DEVICE,
    MOTOR_PID,
    MOTOR_VID,
    LedBoardSpec,
    MotorBoardSpec,
    SimWireBackend,
)
from _lumascope.drivers.sim_wire.port import RegisterWrite
from _lumascope.drivers.sim_wire.mp import tmc5072
from tests.sim_wire_bench import FRESH, led_on_args

sys.path.insert(0, str(pathlib.Path('src/_lumascope/drivers/sim_wire/mp').resolve()))
import ad7173
import dac80508
import led_board
from tests.motorconfig_fixtures import SHIPPED_MOTOR_DEFAULTS


MOTOR = MotorBoardSpec('LS850T', frozenset('XYZT'))
LED = LedBoardSpec('LS850T')


def _open(backend, device):
    return backend.open(port=device, baudrate=115200, timeout=0.5, write_timeout=1)


class TestDiscovery:
    def test_a_scope_with_both_boards_lists_each_under_its_own_ids(self):
        ports = {p.device: (p.vid, p.pid) for p in SimWireBackend(MOTOR, led=LED).comports()}
        assert ports == {
            MOTOR_DEVICE: (MOTOR_VID, MOTOR_PID),
            LED_DEVICE: (LED_VID, LED_PID),
        }

    def test_the_led_board_is_found_under_the_real_boards_ids(self):
        # The IDs the production LEDBoard discovers U50 by.
        assert (LED_VID, LED_PID) == (0x0424, 0x704C)

    def test_a_scope_with_no_motor_board_lists_the_led_board_alone(self):
        backend = SimWireBackend(None, led=LED)
        assert backend.motor_board is None
        assert [p.device for p in backend.comports()] == [LED_DEVICE]

    def test_a_scope_with_no_led_board_lists_the_motor_board_alone(self):
        backend = SimWireBackend(MOTOR)
        assert backend.led_board is None
        assert [p.device for p in backend.comports()] == [MOTOR_DEVICE]

    def test_an_unplugged_led_board_is_not_listed_and_the_motor_board_still_is(self):
        backend = SimWireBackend(MOTOR, led=LED)
        backend.led_board.unplug()
        assert [p.device for p in backend.comports()] == [MOTOR_DEVICE]


class TestOpen:
    def test_a_device_the_scope_does_not_have_is_refused(self):
        backend = SimWireBackend(MOTOR)
        with pytest.raises(serial.SerialException, match='no simulated board'):
            _open(backend, LED_DEVICE)

    @pytest.mark.firmware_tier
    def test_each_device_opens_its_own_board(self):
        backend = SimWireBackend(MOTOR, led=LED)
        led_port = _open(backend, LED_DEVICE)
        motor_port = _open(backend, MOTOR_DEVICE)
        try:
            # A second open finds the board it names already held, and says
            # which board that is.
            with pytest.raises(serial.SerialException, match=r'\[sim led .*already open'):
                _open(backend, LED_DEVICE)
            with pytest.raises(serial.SerialException, match=r'\[sim motor .*already open'):
                _open(backend, MOTOR_DEVICE)
        finally:
            led_port.close()
            motor_port.close()


class TestFaults:
    def test_the_led_boards_faults_are_its_adcs_alone(self):
        # No firmware detects a fault in the DAC, so it offers none.
        backend = SimWireBackend(None, led=LED)
        with pytest.raises(ValueError, match='unknown fault target'):
            backend.led_board.inject('DAC', ad7173.ERROR_FLAG)
        with pytest.raises(ValueError, match="unknown fault 'stall'"):
            backend.led_board.inject(sim_backend.LED_ADC, tmc5072.STALL)

    @pytest.mark.firmware_tier
    def test_an_adc_fault_injected_through_the_port_is_one_a_5_0_build_refuses(self):
        """Each of the ADC's faults, switched on through the port, refuses a
        5.0 build's current read HW_ERROR adc; cleared, the next read is
        answered."""
        backend = SimWireBackend(
            None, led=LedBoardSpec('LS850T', firmware='5.0', build=FIELD_LED_BUILD)
        )
        link = BoardLink(backend, LED_DEVICE, '[led 5.0]')
        try:
            for fault in ad7173.FAULTS:
                backend.led_board.inject(sim_backend.LED_ADC, fault)
                with pytest.raises(BoardReportedError, match='adc') as refused:
                    link.ask('READ', '3', timeout_s=10.0)
                assert refused.value.code == 'HW_ERROR'
                backend.led_board.clear(sim_backend.LED_ADC, fault)
                assert link.ask('READ', '3', timeout_s=10.0).values.startswith('ma=')
        finally:
            link.close()

    def test_the_motor_board_beside_it_keeps_its_own_faults(self):
        backend = SimWireBackend(MOTOR, led=LED)
        backend.motor_board.inject('X', tmc5072.STALL)
        backend.motor_board.clear('X', tmc5072.STALL)


class TestSpec:
    def test_an_unknown_timing_is_refused(self):
        with pytest.raises(ValueError, match='timing mode'):
            LedBoardSpec('LS850T', timing='warp')

    def test_the_image_runs_the_shipped_led_firmware_on_its_runtime(self):
        image = LED.image()
        assert (
            image.files['main.mpy']
            == (sim_backend._PACKAGE / 'firmware' / 'led-field.mpy').read_bytes()
        )
        assert image.runtime == MOTOR.image().runtime

    @pytest.mark.firmware_tier
    def test_a_5_0_board_runs_the_build_named_on_that_builds_own_micropython(self):
        """Each LED build of the 5.0 tree is for one MicroPython, the field
        boards' or the latest, and its board runs on that runtime with the
        tree's `led` module beside the loop."""
        images = {
            build: LedBoardSpec('LS850T', firmware='5.0', build=build).image()
            for build in LED_BUILDS
        }
        assert {build: image.runtime for build, image in images.items()} == {
            FIELD_LED_BUILD: str(sim_backend.runtime_path('field')),
            FACTORY_LED_BUILD: str(sim_backend.runtime_path('5.0')),
        }
        assert all('led.mpy' in image.files for image in images.values())
        assert all('main.mpy' not in image.files for image in images.values())

    def test_a_firmware_and_build_that_name_no_led_image_are_refused(self):
        """The 5.0 firmware is stated with one of its LED builds, the field
        firmware with none, and no other firmware is an LED board's."""
        refused = {
            (('firmware', '3.0'),): 'is not one of',
            (('firmware', '5.0'),): 'runs one of the builds',
            (('firmware', '5.0'), ('build', 'motor')): 'runs one of the builds',
            (('build', FIELD_LED_BUILD),): 'has no builds',
        }
        said = {}
        for stated in refused:
            with pytest.raises(ValueError) as raised:
                LedBoardSpec('LS850T', **dict(stated))
            said[stated] = str(raised.value)
        assert all(words in said[stated] for stated, words in refused.items()), said

    def test_a_board_running_no_firmware_keeps_its_runtime_and_own_files_and_no_firmware(self):
        """A board with its firmware off is the field board less its
        firmware, as a new board, a cut install or a lost main.py is: the
        same runtime, the board's own files kept, no firmware file, and a
        label that says none runs. Either board, one rule."""
        boards = {
            'led': (LED, LedBoardSpec('LS850T', runs_firmware=False)),
            'motor': (MOTOR, MotorBoardSpec('LS850T', frozenset('XYZT'), runs_firmware=False)),
        }
        wrong = []
        for name, (running, off) in boards.items():
            whole, bare = running.image(), off.image()
            kept = set(whole.files) - {'main.mpy'}
            if bare.runtime != whole.runtime:
                wrong.append(f'{name}: runtime {bare.runtime}, not {whole.runtime}')
            if set(bare.files) != kept:
                wrong.append(f'{name}: files {sorted(bare.files)}, not {sorted(kept)}')
            if ' fw none ' not in bare.label:
                wrong.append(f'{name}: label {bare.label!r}')
        assert not wrong, wrong

    def test_a_board_running_no_firmware_is_on_the_field_runtime_alone(self):
        """No bare board on record ran another runtime, so a spec naming one
        with its firmware off is refused rather than guessed."""
        with pytest.raises(ValueError, match='runs no firmware on the field runtime alone'):
            LedBoardSpec('LS850T', firmware='5.0', build=FIELD_LED_BUILD, runs_firmware=False)
        with pytest.raises(ValueError, match='runs no firmware on the field runtime alone'):
            MotorBoardSpec('LS850T', frozenset('XYZT'), dialect='5.0', runs_firmware=False)


# The field firmware's DAC frames (K78): soft reset, CONFIG with DAC6 and
# DAC7 powered down, gain 1x, and channel n's code at address n + 8.
SOFT_RESET = bytes((0x05, 0x00, 0x0A))
CONFIG_6_7_DOWN = bytes((0x03, 0x04, 0xC0))
GAIN_1X = bytes((0x04, 0x00, 0x00))


def _code(channel, code):
    return bytes((channel + 8, code >> 8, code & 0xFF))


# Each frame of the field firmware's takes 480 us on the wire at its 50 kHz.
_FIELD_FRAME_US = 480


def _dac():
    """A DAC at its power-on, on a bus clock the test moves, and the clock."""
    clock = _Clock()
    return dac80508.Dac(LED_ENABLE_PINS, clock.ticks_us), clock


def _send(dac, clock, *frames, us=_FIELD_FRAME_US):
    """Each frame ending `us` after the one before it."""
    for frame in frames:
        clock.now += us
        dac.datagram('DAC', frame)


def _dac_booted():
    """The field firmware's boot frames, at its pace: each past the reset's
    delay."""
    dac, clock = _dac()
    _send(dac, clock, SOFT_RESET, CONFIG_6_7_DOWN, GAIN_1X)
    return dac


def _pins(high=()):
    return lambda pin: int(pin in high)


class TestTheDac:
    def test_at_power_on_every_channel_is_powered_at_midscale_and_gain_2(self):
        """The MC part's reset (SLASEL1D Table 13): CONFIG 0, GAIN 0x00FF,
        every code 0x8000."""
        dac, _clock = _dac()
        assert dac.state(_pins())['DAC'] == [[False, True, 0x8000, 2]] * 8

    def test_after_the_boot_frames_channels_0_to_5_are_powered_and_6_and_7_are_not(self):
        channels = _dac_booted().state(_pins())['DAC']
        assert [powered for _enabled, powered, *_ in channels] == [True] * 6 + [False] * 2

    def test_the_gain_frame_sets_every_buffer_to_gain_1(self):
        assert [gain for *_, gain in _dac_booted().state(_pins())['DAC']] == [1] * 8

    def test_a_channel_frame_sets_that_channels_code(self):
        dac = _dac_booted()
        dac.datagram('DAC', _code(3, 6983))
        codes = [code for _e, _p, code, _g in dac.state(_pins())['DAC']]
        # The boot frames write no code, so the others keep the reset's.
        assert codes == [0x8000, 0x8000, 0x8000, 6983, 0x8000, 0x8000, 0x8000, 0x8000]

    def test_a_soft_reset_returns_every_channel_to_midscale_and_gain_2(self):
        dac = _dac_booted()
        dac.datagram('DAC', _code(3, 6983))
        dac.datagram('DAC', SOFT_RESET)
        assert [(code, gain) for _e, _p, code, gain in dac.state(_pins())['DAC']] == [
            (0x8000, 2)
        ] * 8

    def test_a_frame_ending_within_250_us_of_a_soft_reset_is_lost_and_one_ending_at_250_is_taken(
        self,
    ):
        """The reset's power-on-reset delay (tRSTDLYPOR, 250 us at most),
        counted on the bus's clock from the reset frame's end: a GAIN frame
        2.4 us after it, one frame at 10 MHz, leaves gain 2; at 249 us it is
        still lost; at 250 us it is taken."""
        lost = {}
        for after_us in (2.4, 249):
            dac, clock = _dac()
            _send(dac, clock, SOFT_RESET)
            _send(dac, clock, GAIN_1X, us=after_us)
            lost[after_us] = [gain for *_, gain in dac.state(_pins())['DAC']]
        dac, clock = _dac()
        _send(dac, clock, SOFT_RESET)
        _send(dac, clock, GAIN_1X, us=250)
        assert lost == {2.4: [2] * 8, 249: [2] * 8}
        assert [gain for *_, gain in dac.state(_pins())['DAC']] == [1] * 8

    def test_a_channel_is_enabled_by_its_own_enable_pin(self):
        state = _dac_booted().state(_pins(high={LED_ENABLE_PINS[2]}))['DAC']
        assert [enabled for enabled, *_ in state] == [False, False, True] + [False] * 5

    def test_the_state_changes_with_the_enable_pins_it_watches(self):
        assert _dac_booted().state_pins == LED_ENABLE_PINS

    def test_a_frame_is_reported_as_the_register_write_it_makes(self):
        assert _dac_booted().written('DAC', _code(3, 6983)) == (None, 0x0B, 6983)

    def test_a_read_frame_is_refused(self):
        # The MC part has CLR where other parts have SDO, so nothing answers a read.
        with pytest.raises(ValueError, match='read'):
            _dac_booted().datagram('DAC', bytes((0x88, 0x00, 0x00)))

    def test_a_frame_is_three_bytes_and_miso_answers_zeros(self):
        # The part has no SDO; nothing drives MISO back.
        assert _dac()[0].datagram('DAC', bytes((0x05, 0x00, 0x0A))) == bytes(3)

    def test_a_transfer_that_is_not_a_dac_frame_is_refused(self):
        with pytest.raises(ValueError, match='3-byte'):
            _dac()[0].datagram('DAC', bytes(5))


class _Clock:
    """A microsecond clock a test moves."""

    def __init__(self):
        self.now = 0

    def ticks_us(self):
        return self.now

    @staticmethod
    def ticks_diff(a, b):
        return a - b


def _adc(input_volts, timing='instant', clock=None):
    clock = clock or _Clock()
    return ad7173.Chip(
        ad7173.DEVICE_ID, input_volts, 5.0, timing == 'instant', clock.ticks_us, clock.ticks_diff
    )


def _write(adc, register, value):
    size = ad7173.SIZES[register]
    adc.datagram(bytes((register,)) + value.to_bytes(size, 'big'))


def _read(adc, register):
    size = ad7173.SIZES[register] + (
        1 if register == ad7173.DATA and adc.regs[ad7173.IFMODE] & ad7173.DATA_STAT else 0
    )
    out = adc.datagram(bytes((ad7173.READ | register,)) + bytes(size))
    return int.from_bytes(out[1:], 'big')


# 3.0.7's setup: AVDD1 reference, bipolar, every buffer on.
_SETUP_AVDD1_BIPOLAR = 0x1000 | 0x0C00 | 0x0300 | 0x30
_SETUP_INTERNAL_UNIPOLAR = 0x0300 | 0x20


def _one_channel(adc, ain, setup=_SETUP_AVDD1_BIPOLAR, negative=16):
    """Every channel register off but channel 0, set to one input against
    another through setup 0, then a single conversion started."""
    _write(adc, ad7173.SETUPCON0, setup)
    for n in range(16):
        _write(adc, ad7173.CH0 + n, 0)
    _write(adc, ad7173.CH0, ad7173.CH_EN | ain << 5 | negative)
    _write(adc, ad7173.ADCMODE, ad7173.MODE_SINGLE << 4)


class TestTheAdc:
    def test_the_id_register_reads_the_device_id(self):
        assert _read(_adc(lambda ain: 0.0), ad7173.ID) == ad7173.DEVICE_ID

    def test_a_single_conversion_codes_its_input_against_the_negative_one_and_states_its_channel(
        self,
    ):
        """Bipolar against AVDD1: 0x800000 at no difference, a full 2**23 a
        reference. Unipolar against the internal 2.5 V: 2**24 a reference.
        The status byte names channel 0 with RDY low; reading DATA raises
        RDY again."""
        volts = {3: 2.5, 16: 1.25}
        codes = []
        for setup in (_SETUP_AVDD1_BIPOLAR, _SETUP_INTERNAL_UNIPOLAR):
            adc = _adc(volts.get)
            _one_channel(adc, 3, setup)
            assert _read(adc, ad7173.STATUS) == 0
            codes.append(_read(adc, ad7173.DATA))
            assert _read(adc, ad7173.STATUS) & ad7173.RDY
        assert codes == [0x800000 + 0x800000 // 4, 0x800000]

    def test_in_realistic_timing_rdy_falls_only_once_the_conversion_time_has_passed(self):
        clock = _Clock()
        adc = _adc({0: 1.0, 16: 1.0}.get, 'realistic', clock)
        _one_channel(adc, 0)
        clock.now = ad7173.CONVERSION_US - 1
        assert _read(adc, ad7173.STATUS) & ad7173.RDY
        clock.now = ad7173.CONVERSION_US
        assert not _read(adc, ad7173.STATUS) & ad7173.RDY

    def test_an_input_past_the_code_range_is_clamped_with_the_error_flag(self):
        adc = _adc({0: 5.0, 16: -1.0}.get)
        _one_channel(adc, 0)
        assert _read(adc, ad7173.STATUS) == ad7173.ADC_ERROR
        assert _read(adc, ad7173.DATA) == ad7173.CODE_MAX

    def test_data_stat_appends_the_status_byte_to_data(self):
        adc = _adc({0: 1.0, 16: 1.0}.get)
        _write(adc, ad7173.IFMODE, ad7173.DATA_STAT)
        _one_channel(adc, 0)
        assert _read(adc, ad7173.DATA) == 0x800000 << 8

    def test_each_fault_shows_in_the_status_byte(self):
        """never_ready: RDY stays high; error_flag: a conversion in range
        completes with the error flag."""
        status = {}
        for fault in ad7173.FAULTS:
            adc = _adc({0: 1.0, 16: 1.0}.get)
            adc.set_fault(fault, True)
            _one_channel(adc, 0)
            status[fault] = _read(adc, ad7173.STATUS)
        assert status == {ad7173.NEVER_READY: ad7173.RDY, ad7173.ERROR_FLAG: ad7173.ADC_ERROR}

    def test_a_reset_returns_the_registers_and_drops_the_conversion(self):
        adc = _adc(lambda ain: 0.0)
        adc.set_fault(ad7173.NEVER_READY, True)
        _one_channel(adc, 0)
        adc.datagram(bytes([0xFF] * ad7173.RESET_BYTES))
        assert (_read(adc, ad7173.STATUS), _read(adc, ad7173.CH0), adc.converting) == (
            ad7173.RDY,
            ad7173.CH_EN,
            None,
        )

    def test_a_write_is_reported_as_the_register_write_it_makes_and_a_read_or_reset_as_none(self):
        adc = _adc(lambda ain: 0.0)
        assert [
            adc.written(bytes((ad7173.CH0 + 2, 0x81, 0xD0))),
            adc.written(bytes((ad7173.READ | ad7173.ID, 0, 0))),
            adc.written(bytes([0xFF] * ad7173.RESET_BYTES)),
        ] == [(None, ad7173.CH0 + 2, 0x81D0), None, None]

    def test_a_transfer_that_is_not_one_whole_access_is_refused(self):
        refused = {}
        frames = {
            'WEN high': bytes((0x80 | ad7173.ID | ad7173.READ, 0, 0)),
            'too short': bytes((ad7173.READ | ad7173.DATA, 0)),
            'no such register': bytes((0x05, 0, 0)),
            'read-only': bytes((ad7173.ID, 0x12, 0x34)),
        }
        for name, frame in frames.items():
            with pytest.raises(ValueError) as caught:
                _adc(lambda ain: 0.0).datagram(frame)
            refused[name] = str(caught.value)
        assert 'WEN' in refused['WEN high']
        assert '2-byte transfer' in refused['too short']
        assert 'is not one of' in refused['no such register']
        assert 'read-only' in refused['read-only']

    def test_a_single_conversion_of_two_enabled_channels_is_refused(self):
        adc = _adc(lambda ain: 0.0)
        _write(adc, ad7173.CH0 + 1, ad7173.CH_EN)
        with pytest.raises(ValueError, match=r'channels \[0, 1\] enabled'):
            _write(adc, ad7173.ADCMODE, ad7173.MODE_SINGLE << 4)


_DARK = tuple(_code(channel, 0) for channel in range(8))


def _board(
    high=LED_ENABLE_PINS,
    boot=(SOFT_RESET, bytes((0x03, 0x00, 0x00)), GAIN_1X, *_DARK),
    **settings,
):
    """A board whose DAC took `boot`'s frames, each at the field firmware's
    pace: by default the 5.0 boot's, every channel powered, at gain 1 and
    dark. Its clock is the ADC's and the bus's both: nothing here moves it
    between conversions."""
    clock = _Clock()
    board = led_board.Board(
        {'enable_pins': LED_ENABLE_PINS, 'timing': 'instant', **settings},
        clock.ticks_us,
        clock.ticks_diff,
        _pins(high=set(high)),
        clock.ticks_us,
    )
    for frame in boot:
        clock.now += _FIELD_FRAME_US
        board.datagram('DAC', frame)
    return board


def _lit(board, channel, asked_ma):
    """Ask a channel for a current, by the code the drive's nominal gives."""
    board.datagram('DAC', _code(channel, int(890 + 60.936 * asked_ma)))


def _volts(board, ain):
    """One input's conversion as volts to ground."""
    _one_channel(board.adc, ain)
    return (_read(board.adc, ad7173.DATA) / 0x800000 - 1) * 5.0 + led_board.AIN16_V


def _sense_ma(board, channel):
    """A sense input in the milliamps the bench's readings are stated in."""
    return (_volts(board, led_board.SENSE_INPUTS[channel]) + 0.085) / 0.00684


def _cathode_v(board, channel):
    return _volts(board, led_board.CATHODE_INPUTS[channel])


class TestTheSenseInputs:
    def test_a_channel_reads_what_the_bench_read_at_each_current_asked_for(self):
        """7162-19's channel 0 with an ammeter in series, 2026-12-23: the
        lowest and highest sense reading at each current, and its cathode to
        0.05 V. Past the amplifier's rail the reading stays where it was,
        with 744 mA flowing."""
        measured = {
            0: (0.1, 0.7, 1.22),
            1: (0.8, 1.1, 1.08),
            5: (4.8, 5.2, 1.02),
            10: (9.6, 10.2, 0.96),
            50: (49.7, 49.9, 0.82),
            100: (99.7, 100.1, 0.67),
            250: (249.4, 249.7, 0.63),
            500: (499.3, 499.4, 0.40),
            750: (631.4, 631.7, 0.25),
        }
        board = _board()
        outside = {}
        for asked, (low, high, cathode) in measured.items():
            if asked:
                _lit(board, 3, asked)
            read = (_sense_ma(board, 3), _cathode_v(board, 3))
            if not (low <= read[0] <= high and abs(read[1] - cathode) < 0.05):
                outside[asked] = read
        assert outside == {}
        assert _sense_ma(board, 2) == pytest.approx(0.47, abs=0.01)
        _lit(board, 3, 1000)
        assert _sense_ma(board, 3) == pytest.approx(631.6, abs=0.1)

    def test_a_channel_with_no_led_reads_dark_whatever_it_is_asked_for(self):
        board = _board(empty_channels=[3])
        _lit(board, 3, 100)
        _lit(board, 2, 100)
        assert _sense_ma(board, 3) == pytest.approx(0.47, abs=0.01)
        assert _cathode_v(board, 3) == pytest.approx(-0.086, abs=0.001)
        assert _sense_ma(board, 2) == pytest.approx(99.8, abs=0.1)

    def test_a_channel_whose_sense_reads_over_its_light_does_so_dark_and_lit_up_to_the_rail(self):
        """Its settings name it as JSON does, by text."""
        board = _board(sense_offsets_ma={'3': 200})
        read = [_sense_ma(board, 3)]
        for asked in (50, 500):
            _lit(board, 3, asked)
            read.append(_sense_ma(board, 3))
        assert read == pytest.approx([200.47, 249.8, 631.6], abs=0.1)
        assert _sense_ma(board, 2) == pytest.approx(0.47, abs=0.01)

    def test_a_channel_at_gain_2_drives_as_a_code_twice_its_own(self):
        """A board whose GAIN frame never landed: channel 3 at 1 mA's code by
        the nominal drives as (2 * 951 - 890) / 60.936, about 16.6 mA, the
        16.5 mA 7162-19's boot gave (bench record 2026-12-14)."""
        board = _board(boot=(SOFT_RESET, bytes((0x03, 0x00, 0x00)), *_DARK))
        board.datagram('DAC', _code(3, 951))
        assert _sense_ma(board, 3) == pytest.approx(16.6, abs=0.1)

    def test_a_channel_whose_drive_gain_is_off_nominal_drives_that_much_of_what_it_is_asked(self):
        """Its settings name it as JSON does, by text. Its light changes, so
        its cathode does too; dark is dark at any gain."""
        board = _board(drive_gains={'3': 0.5})
        assert _sense_ma(board, 3) == pytest.approx(0.47, abs=0.01)
        _lit(board, 3, 100)
        _lit(board, 2, 100)
        assert _sense_ma(board, 3) == pytest.approx(49.8, abs=0.1)
        assert _cathode_v(board, 3) == pytest.approx(0.82, abs=0.01)
        assert _sense_ma(board, 2) == pytest.approx(99.8, abs=0.1)

    def test_a_channel_with_its_enable_pin_low_drives_nothing_whatever_its_code(self):
        board = _board(high=())
        _lit(board, 3, 100)
        assert _sense_ma(board, 3) == pytest.approx(0.47, abs=0.01)

    def test_a_fault_is_the_adcs_and_no_other_chips(self):
        board = _board()
        board.set_fault(led_board.ADC, ad7173.NEVER_READY, True)
        with pytest.raises(ValueError, match='unknown fault target'):
            board.set_fault(led_board.DAC, ad7173.NEVER_READY, True)
        _one_channel(board.adc, 0)
        assert _read(board.adc, ad7173.STATUS) == ad7173.RDY


@pytest.mark.firmware_tier
class TestTheFirmwareBoots:
    @pytest.mark.slow
    def test_the_production_led_board_connects_to_the_shipped_firmware(self):
        board = LEDBoard(backend=SimWireBackend(None, led=LED))
        try:
            # The banner's date, and no version: the field firmware carries none.
            assert board.firmware_date == '2024-06-05'
            assert board.firmware_version is None
            assert board.unanswered is None
        finally:
            board.disconnect()

    @pytest.mark.slow
    def test_the_motor_and_led_boards_each_reach_their_own_chip_at_gp1(self):
        # GP1 is the XY TMC5072's chip select on the motor board and the
        # DAC's on the LED board; each board's firmware must meet its own.
        backend = SimWireBackend(MOTOR, led=LED)
        motor = MotorBoard(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=backend)
        led = LEDBoard(backend=backend)
        try:
            assert led.firmware_date == '2024-06-05'
            assert motor.home() is None
            motor.move_abs_pos('X', 20000.0)
            assert motor._wait_for_position('X', timeout=2.0)
            assert motor.current_pos('X') == pytest.approx(20000.0, abs=0.1)
        finally:
            led.disconnect()
            motor.disconnect()


def test_the_i2c_bus_holds_the_devices_its_settings_place_and_answers_nowhere_else():
    """A register run past 255 goes on from 0, a scan leaves out the
    reserved addresses, and an address with no device raises EIO, as the
    board's port does for a byte no device acknowledged."""
    bus = led_board.I2cBus({'60': [7], '104': [], '120': []})
    assert bus.scan() == [60, 104]
    bus.write(60, 255, b'\x01\x02')
    assert bus.read(60, 254, 3) == b'\x00\x01\x02'
    for exchange in (lambda: bus.read(61, 0, 1), lambda: bus.write(61, 0, b'\x01')):
        with pytest.raises(OSError) as refused:
            exchange()
        assert refused.value.args == (led_board.EIO,)
    assert led_board.I2cBus({}).scan() == []


@pytest.fixture
def lit():
    """(LEDBoard, the simulated LED board behind it), the oracle on."""
    backend = SimWireBackend(None, led=LedBoardSpec('LS850T', oracle=True))
    board = LEDBoard(backend=backend)
    try:
        yield board, backend.led_board
    finally:
        board.disconnect()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_the_command_after_an_all_off_gets_its_own_reply():
    # The all-off's reply is several lines. One left unread is taken by the
    # next command as its own: INFO would read 'LED 0 has been turned off'.
    board = LEDBoard(backend=SimWireBackend(None, led=LED))
    try:
        board.leds_off()
        assert 'Version' in board.exchange_command('INFO', timeout=2)
    finally:
        board.disconnect()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_multiline_exchange_ends_when_the_reply_ends():
    # The support report reads INFO up to its CALIBRATION line, and FACTORY
    # up to its Y/N prompt. Once the reply is over, waiting the call's
    # per-line window for each trailing line took 25 s and 10 s.
    board = LEDBoard(backend=SimWireBackend(None, led=LED))
    try:
        t0 = time.monotonic()
        info = board.exchange_multiline(
            'INFO',
            timeout=5,
            end_markers=['RESET CAUSE', 'POWER-ON', 'HARD', 'WDT', 'CALIBRATION'],
        )
        assert 'Calibration' in info
        assert time.monotonic() - t0 < 1.0
        t0 = time.monotonic()
        assert board.enter_engineering_mode(timeout=5)
        assert time.monotonic() - t0 < 1.5
        board.exit_engineering_mode()
    finally:
        board.disconnect()


@pytest.mark.firmware_tier
class TestEngineeringModeEntry:
    """``enter_engineering_mode`` raises a reply it cannot confirm, never False.

    The wire is a stand-in by design: the emulated firmware answers FACTORY
    with several lines, so one dropped line never leaves it unanswered, and
    it never answers without the Y/N prompt an old board omits.
    """

    @staticmethod
    def _make_ledboard(multiline_reply):
        """LEDBoard stub with exchange_multiline answering a fixed reply
        (an exception is raised, as the wire raises a dropped reply)."""
        # a stand-in by design: replies the emulated firmware never gives
        board = LEDBoard.__new__(LEDBoard)
        board._lock = threading.RLock()
        board._label = '[LED Class ]'
        board.driver = None
        board.exchange_multiline = MagicMock(
            side_effect=[multiline_reply] if isinstance(multiline_reply, Exception) else None,
            return_value=multiline_reply,
        )
        return board

    def test_no_reply_raises_the_wire_s_fault(self):
        board = self._make_ledboard(BoardNoReplyError('FACTORY: no reply from the board'))
        with pytest.raises(BoardNoReplyError, match=r'^FACTORY: no reply from the board'):
            board.enter_engineering_mode(timeout=0.1)

    def test_a_reply_without_the_y_n_prompt_raises(self):
        """A reply with no Y/N confirmation prompt (firmware too old for
        engineering mode) must raise, not silently return False."""
        board = self._make_ledboard('Version: EL-0925 Gen3 LED Controller')
        with pytest.raises(HardwareError, match='Y/N'):
            board.enter_engineering_mode(timeout=0.1)

    def test_a_prompt_is_confirmed_and_returns_true(self, monkeypatch):
        """With a Y/N prompt presented, the method confirms with Y ended by
        a carriage return (the firmware's input() ends a line on CR only),
        sees the engineering-mode banner, and returns True."""
        board = self._make_ledboard(None)
        board.exchange_multiline.side_effect = [
            'FACTORY mode? Y/N',
            'Engineering Mode: Press q or Q to exit',
        ]
        monkeypatch.setattr(
            ledboard_module, 'time', SimpleNamespace(sleep=lambda s: None, monotonic=time.monotonic)
        )
        assert board.enter_engineering_mode(timeout=0.1) is True
        calls = board.exchange_multiline.call_args_list
        sent = [c.args[0] for c in calls]
        assert sent == ['FACTORY', 'Y'], f'must send FACTORY then confirm with Y; sent {sent}'
        assert calls[1].kwargs['line_end'] == b'\r'


class TestWhatTheDacDrives:
    OFF = (True, True, 0, 1)

    @pytest.mark.slow
    def test_after_connect_every_channel_is_enabled_powered_and_dark(self, lit):
        _, sim = lit
        # The field firmware powers 6 and 7 down and never writes them, so
        # they keep the reset's midscale; powered down, they drive nothing.
        assert sim.state('DAC') == (self.OFF,) * 6 + ((False, False, 0x8000, 1),) * 2

    @pytest.mark.slow
    def test_led_on_drives_the_channels_code_for_its_current(self, lit):
        board, sim = lit
        board.led_on(3, 100)
        # The firmware's mA_to_dac: int(60.936 * 100 + 890).
        assert sim.state('DAC')[3] == (True, True, 6983, 1)
        board.led_off(3)
        assert sim.state('DAC')[3] == self.OFF

    @pytest.mark.slow
    def test_the_write_behind_led_on_is_in_the_register_writes(self, lit):
        board, sim = lit
        sim.take_writes()
        board.led_on(3, 100)
        assert sim.take_writes() == [RegisterWrite('DAC', None, 0x0B, 6983)]

    @pytest.mark.slow
    def test_disabling_the_leds_opens_every_enable_switch_and_leaves_the_codes(self, lit):
        board, sim = lit
        board.led_on(1, 50)
        board.exchange_command('LEDS_ENF')
        state = sim.state('DAC')
        assert [enabled for enabled, *_ in state[:6]] == [False] * 6
        assert state[1][2] == 3936  # int(60.936 * 50 + 890)
        board.exchange_command('LEDS_ENT')
        assert [enabled for enabled, *_ in sim.state('DAC')[:6]] == [True] * 6

    @pytest.mark.slow
    def test_one_channels_enable_command_opens_that_channels_switch_alone(self, lit):
        board, sim = lit
        board.exchange_command('LED1_ENF')
        assert [enabled for enabled, *_ in sim.state('DAC')[:6]] == [
            True,
            False,
            True,
            True,
            True,
            True,
        ]

    @pytest.mark.slow
    def test_every_led_call_the_bench_made_drives_what_it_asked(self, lit):
        board, sim = lit
        for record in FRESH:
            kind = record['kind']
            if kind == 'led_on':
                channel, ma = led_on_args(record)
                board.led_on(channel, ma)
                expected = [self.OFF] * 6
                # The firmware's mA_to_dac.
                expected[channel] = (True, True, int(60.936 * ma + 890), 1)
            elif kind == 'led_off':
                board.led_off(record['channel'])
                expected = [self.OFF] * 6
            elif kind == 'leds_off':
                board.leds_off()
                expected = [self.OFF] * 6
            else:
                continue
            assert list(sim.state('DAC')[:6]) == expected, record['command']

    def test_the_state_needs_the_oracle(self):
        backend = SimWireBackend(None, led=LED)
        with pytest.raises(serial.SerialException, match='oracle is off'):
            backend.led_board.state('DAC')


def _read_for(port, seconds):
    """Every byte the board sends within `seconds`."""
    deadline = time.monotonic() + seconds
    out = b''
    while time.monotonic() < deadline:
        out += port.read(4096)
    return out


def _booted_led_port():
    # The open returns once the board's power-on boot is over, so the
    # firmware is at its command loop.
    backend = SimWireBackend(None, led=LED)
    port = backend.open(port=LED_DEVICE, baudrate=115200, timeout=0.1, write_timeout=1)
    return backend, port


@pytest.mark.firmware_tier
class TestTheConsole:
    """The field LED firmware's factory() asks with input(), which on the
    board's MicroPython 1.19 is readline.c: a line ends on a carriage return
    only; a newline is not a line end and is dropped; a printable byte is
    echoed as it is typed."""

    @pytest.mark.slow
    def test_a_newline_does_not_answer_the_factory_prompt_and_a_return_does(self):
        _backend, port = _booted_led_port()
        try:
            port.write(b'FACTORY\n')
            assert b'Y/N' in _read_for(port, 1.0)
            port.write(b'Y\n')
            # The Y is echoed; the newline ends nothing, so factory() still waits.
            assert _read_for(port, 1.0) == b'Y'
            port.write(b'\r')
            answer = _read_for(port, 1.0)
            assert answer.startswith(b'\r\n')
            assert b'Engineering Mode' in answer
        finally:
            port.close()

    @pytest.mark.slow
    def test_the_driver_enters_and_leaves_factory_without_a_recovery(self, monkeypatch):
        # SN 12075's tech support run sent Y ended by a newline: factory()
        # never saw a line end, every command after it went unanswered, and
        # exit_engineering_mode had to soft-reset the board.
        board = LEDBoard(backend=SimWireBackend(None, led=LED))
        recovery = []
        safe_write = board._safe_write

        def _recorded(data, context):
            recovery.append(data)
            return safe_write(data, context=context)

        monkeypatch.setattr(board, '_safe_write', _recorded)
        try:
            assert board.enter_engineering_mode(timeout=1.0)
            assert 'Version' in board.exchange_command('INFO', timeout=1)
            board.exit_engineering_mode()
            assert recovery == []
        finally:
            board.disconnect()

    @pytest.mark.slow
    def test_the_factory_exchange_answers_as_sn_12075_did(self, monkeypatch):
        # The support report's entry and exit on SN 12075 once Y was sent
        # with a return (its serial.log, 2026-09-28 16:09): each reply the
        # driver took, in order.
        bench = [
            (
                'FACTORY',
                '------------------------\n'
                'ETALUMA FACTORY MODE\n'
                '------------------------\n'
                'Changing these values is not recommended and may void product warranty.\n'
                'Do you accept these terms?  Y/N',
            ),
            (
                'Y',
                '-' * 90 + '\n'
                'Engineering Mode: Press q or Q to exit\n' + '-' * 90 + '\n'
                "board info: 'INFO' case insensitive\n"
                "LED enable:   'LED' channel '_ENT' where channel is 0 through 5, "
                'or S (plural/all)\n'
                "LED disable:  'LED' channel '_ENF' where channel is 0 through 5, "
                'or S (plural/all)\n'
                "LED on:       'LED' channel '_MA' where channel is 0 through 5, "
                'or S (plural/all)',
            ),
            ('Q', '------------------------'),
            ('INFO', 'Version:      EL-0925 Gen3 LED Controller'),
        ]
        board = LEDBoard(backend=SimWireBackend(None, led=LED))
        replies = []
        for name in ('exchange_command', 'exchange_multiline'):
            exchange = getattr(board, name)

            def _recorded(command, *args, _exchange=exchange, **kwargs):
                reply = _exchange(command, *args, **kwargs)
                replies.append((command, reply))
                return reply

            monkeypatch.setattr(board, name, _recorded)
        try:
            assert board.enter_engineering_mode(timeout=5)
            board.exit_engineering_mode()
        finally:
            board.disconnect()
        assert replies == bench

    @pytest.mark.slow
    def test_a_y_the_board_does_not_take_is_refused_at_entry(self, monkeypatch):
        # Answered with the main loop's newline, the prompt never returns and
        # no banner comes: entry fails there, not later at exit, and leaves
        # the board answering, because its caller will not call exit.
        board = LEDBoard(backend=SimWireBackend(None, led=LED))
        exchange = board.exchange_multiline

        def _newline_framed(command, **kwargs):
            kwargs['line_end'] = b'\n'
            return exchange(command, **kwargs)

        monkeypatch.setattr(board, 'exchange_multiline', _newline_framed)
        try:
            with pytest.raises(BoardNoReplyError, match=r'^Y: no reply from the board'):
                board.enter_engineering_mode(timeout=1.0)
            assert 'Version' in board.exchange_command('INFO', timeout=2)
        finally:
            board.disconnect()


def _console(dialect, typed):
    """What `input('P> ')` prints and answers on a dialect's runtime with the
    board's console in place, given the bytes typed at it."""
    mp = pathlib.Path('src/_lumascope/drivers/sim_wire/mp').resolve()
    result = subprocess.run(
        [
            str(sim_backend.runtime_path(dialect)),
            '-c',
            "import console\ntry:\n    print(repr(input('P> ')))\n"
            'except BaseException as e:\n    print(type(e).__name__)',
        ],
        input=typed,
        capture_output=True,
        timeout=10,
        env=dict(os.environ, MICROPYPATH=str(mp)),
    )
    return result.stdout


@pytest.mark.firmware_tier
class TestTheConsoleByteByByte:
    """readline.c 1.19's answer to each byte the model takes, run on the
    board's runtime with nothing between the bytes and input()."""

    def test_a_return_ends_the_line_and_a_newline_does_not(self):
        assert _console('field', b'Y\nES\r') == b"P> YES\r\n'YES'\n"

    def test_ctrl_c_is_a_keyboard_interrupt(self):
        assert _console('field', b'Y\x03') == b'P> YKeyboardInterrupt\n'

    def test_ctrl_d_on_an_empty_line_is_end_of_file(self):
        assert _console('field', b'\x04') == b'P> EOFError\n'

    def test_ctrl_b_on_an_empty_line_is_an_empty_answer(self):
        assert _console('field', b'\x02') == b"P> ''\n"

    def test_ctrl_d_and_ctrl_e_in_a_line_leave_it_as_typed(self):
        assert _console('field', b'Y\x04\x05\r') == b"P> Y\r\n'Y'\n"

    def test_a_byte_that_would_reach_line_editing_is_refused(self):
        assert _console('field', b'Y\x1b') == b'P> YValueError\n'

    def test_the_host_closing_the_input_is_end_of_file(self):
        assert _console('field', b'Y') == b'P> YEOFError\n'

    def test_a_later_runtime_keeps_its_own_input(self):
        # 1.28's readline ends a line on a newline too; the model is 1.19's.
        assert b"'Y'" in _console('3.0', b'Y\n')
