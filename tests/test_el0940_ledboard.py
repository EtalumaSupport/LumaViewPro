# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The driver of an LED board on the 5.0 firmware (`drivers/el0940_ledboard.py`).

Pinned against the 5.0 tree's own LED builds running in the simulator's
MicroPython, behind an emulated port and in front of the model of the
board's DAC: what the driver reads is what the firmware wrote, and a light
is the code the firmware gave the DAC. Nothing here has run on a board, and
what an LED does at a current is unread.
"""

import json
import logging
import time

import pytest
from serial.tools.list_ports_common import ListPortInfo

from _lumascope.drivers import firmware_packages
from _lumascope.drivers.board_link import build_request
from _lumascope.drivers.el0940_ledboard import El0940LedBoard, commanded_tenths, current_text
from _lumascope.drivers.exceptions import BoardReplyUnreadableError, BoardReportedError
from _lumascope.drivers.firmware_packages import FIELD_LED_BUILD, LED_BUILDS
from _lumascope.drivers.protocols import (
    LedSelftestChannelNow,
    LedStateNow,
    SerialIdentity,
)
from _lumascope.drivers.ledboard import LEDBoard
from _lumascope.drivers.registry import DriverNotLiveError, led_registry
from _lumascope.drivers.serial_backend import EL0940_LED_USB_ID
from _lumascope.drivers.sim_wire.backend import (
    LED_DEVICE,
    LedBoardSpec,
    SimWireBackend,
)
from _lumascope.drivers.sim_wire.mp import ad7173
from _lumascope.drivers.sim_wire.port import REPL_PROMPT
from _lumascope.lib.led_selftest import LedSelftestFinding
from tests.language_lines import checked
from tests.test_el0940_motorboard import _AnsweringPort
from tests.wire_boards import WatchedBackend, led_5_0_on_the_wire, led_by_auto_on_the_wire

# The chip id every simulated board states.
_SIMULATED_UID = 'e661410353494d01'

# How long a board may take to show its prompt before a test fails: a bound
# on a failure, never a wait a pass depends on.
_PATIENCE_S = 10.0


def _codes(backend) -> list[int]:
    """The code the DAC holds for each channel."""
    return [code for _enabled, _powered, code, _gain in backend.led_board.state('DAC')]


@pytest.mark.firmware_tier
def test_a_5_0_led_board_is_found_with_the_limits_its_info_states():
    board, backend = led_5_0_on_the_wire()

    assert (board.found, board.is_connected(), board.firmware_responding) == (True, True, True)
    assert (board.firmware_version, board.firmware_date) == ('5.0.0', None)
    assert board.available_channels() == (0, 1, 2, 3, 4, 5, 6, 7)
    assert (board.max_ma(), board.max_total_ma()) == (1000, 3000)
    assert board.supports_firmware_stim() is False
    assert len(backend.opened) == 1


@pytest.mark.firmware_tier
def test_a_board_that_lists_the_pulse_trains_verb_is_not_offered_for_stimulation():
    """The driver starts no train, so the capability the stimulation controls
    show on is no, whatever the board could do."""
    board, _backend = led_5_0_on_the_wire()
    # A stand-in by design: no carried build lists the verb yet.
    board.verbs = board.verbs | {'STIM'}

    assert board.supports_firmware_stim() is False


@pytest.mark.firmware_tier
def test_a_5_0_led_board_is_identified_by_its_port_build_and_chip_until_it_is_disconnected():
    """What INFO stated at connect, read with no exchange; once the board is
    disconnected nothing identifies it, though the driver keeps the port's
    name for its log."""
    board, backend = led_5_0_on_the_wire()
    build = json.loads((firmware_packages.BUILDS / FIELD_LED_BUILD / 'MANIFEST.json').read_text())

    # The simulator's chip id, as its machine.unique_id() answers.
    assert board.serial_identity() == SerialIdentity(LED_DEVICE, build['build'], _SIMULATED_UID)
    sent = len(backend.opened[0].written)
    board.serial_identity()
    assert len(backend.opened[0].written) == sent

    board.disconnect()
    assert board.serial_identity() is None


def test_a_request_is_commanded_on_the_boards_step_of_a_tenth():
    """To the nearest 0.1 mA, a half going up; a request above zero and
    under a tenth is one tenth, and 0 stays 0. The current is sent whole
    when it has no tenths."""
    cases = {0: 0, -1: 0, 0.04: 1, 0.1: 1, 0.25: 3, 100: 1000, 100.26: 1003, 999.95: 10000}
    assert {mA: commanded_tenths(mA) for mA in cases} == cases
    assert [current_text(tenths) for tenths in (1, 1000, 1003, 10000)] == [
        '0.1',
        '100',
        '100.3',
        '1000',
    ]


def test_the_longest_light_is_a_line_of_24_bytes():
    """The longest ``ON`` the driver can send, a channel of one digit at
    999.9 mA, is 24 bytes with its check: inside the 29 that came through
    the LED board's bridge whole on two units."""
    longest = build_request('ON', ('7', current_text(commanded_tenths(999.9))), 'zz')
    assert longest == checked('>ON 7 999.9#zz').encode() + b'\n'
    assert len(longest) == 24


@pytest.mark.firmware_tier
def test_a_light_writes_the_dac_and_an_off_writes_code_0():
    """``led_on`` is ``ON`` at the current on the board's step, a current
    of 0 is the channel's ``OFF``, and ``leds_off`` darkens every channel.
    The codes are the conversion's with no calibration: 60.936 a milliamp
    over 890."""
    board, backend = led_5_0_on_the_wire(oracle=True)

    board.led_on(3, 100.5)
    board.led_on(7, 1)
    assert _codes(backend) == [0, 0, 0, 7014, 0, 0, 0, 950]

    board.led_on(3, 0)
    assert _codes(backend) == [0, 0, 0, 0, 0, 0, 0, 950]

    board.led_on(0, 50)
    board.led_off(7)
    assert _codes(backend) == [3936, 0, 0, 0, 0, 0, 0, 0]

    board.leds_off()
    assert _codes(backend) == [0] * 8


@pytest.mark.firmware_tier
def test_a_channels_current_is_read_as_a_number_or_as_past_what_the_board_measures():
    """The simulated board reads what a real one did with an ammeter in
    series: 99.8 at 100 mA, and past its measure at 750."""
    board, _backend = led_5_0_on_the_wire()
    board.led_on(3, 100)
    lit, dark = board.read_led_current(3), board.read_led_current(0)
    assert lit.ma == pytest.approx(99.8, abs=0.1)
    assert dark.ma == pytest.approx(0.5, abs=0.1)
    assert lit.cathode_v == pytest.approx(0.67, abs=0.001)
    board.led_on(3, 750)
    assert board.read_led_current(3).ma is None


# The levels the board drives a fitted channel at, and what the bench's ammeter
# record gives each; at 0.1 mA, on the line from dark to 1 mA.
_SELFTEST_LEVELS_MA = (0.1, 1, 5, 10, 50, 100, 250, 500)
_SELFTEST_READS_MA = (0.51, 0.90, 4.97, 10.0, 49.8, 99.8, 249.55, 499.35)


@pytest.mark.firmware_tier
def test_a_self_test_answers_what_the_board_found_on_each_channel_and_ends_dark():
    """A fitted channel with each level and its reading, an empty one, and
    one the ADC misread at the start, which the board never lights."""
    board, backend = led_5_0_on_the_wire(
        oracle=True, empty_channels=(1, 4, 5, 6, 7), sense_offsets_ma={2: 187}
    )
    board.led_on(7, 50)

    result = board.run_selftest()

    assert result.ended_short is None
    empty = LedSelftestChannelNow(LedSelftestFinding.ABSENT, ())
    assert [result.channels[channel] for channel in (1, 4, 5, 6, 7)] == [empty] * 5
    assert result.channels[2] == LedSelftestChannelNow(LedSelftestFinding.MISREAD, ())
    for channel in (0, 3):
        fitted = result.channels[channel]
        assert fitted.found is LedSelftestFinding.FITTED
        assert tuple(asked for asked, _read in fitted.levels) == _SELFTEST_LEVELS_MA
        assert [read for _asked, read in fitted.levels] == pytest.approx(
            _SELFTEST_READS_MA, abs=0.1
        )
    assert _codes(backend) == [0] * 8


@pytest.mark.firmware_tier
def test_a_board_whose_adc_cannot_be_trusted_refuses_the_self_test_and_lights_nothing():
    bad = dict.fromkeys(range(8), 187)
    said = {}
    for name, spec in {'wrong chip': {'adc_id': 0xFFFF}, 'bad': {'sense_offsets_ma': bad}}.items():
        board, backend = led_5_0_on_the_wire(oracle=True, **spec)
        with pytest.raises(BoardReportedError) as refused:
            board.run_selftest()
        said[name] = refused.value.code
        assert _codes(backend) == [0] * 8
    assert said == {'wrong chip': 'NOT_PRESENT', 'bad': 'HW_ERROR'}


@pytest.mark.firmware_tier
def test_an_adc_that_fails_during_a_self_test_ends_it_short_in_the_boards_words():
    board, backend = led_5_0_on_the_wire(oracle=True)
    backend.led_board.inject('ADC', ad7173.NEVER_READY)

    result = board.run_selftest()

    assert result.ended_short == 'HW_ERROR adc'
    assert result.channels[7] == LedSelftestChannelNow(LedSelftestFinding.UNTESTED, ())
    assert _codes(backend) == [0] * 8


# a stand-in by design: the simulated board never runs past its own bound and
# no fault restarts it part-way, so a port answers for one that does.
_TWO_CHANNELS = 'OK board=led fw=5.0.0 proto=2 channels=2 max=1000 total=3000 cal=0 adc=ok'


def _led_answering(**answers) -> tuple[El0940LedBoard, _AnsweringPort]:
    port = _AnsweringPort({'INFO': [_TWO_CHANNELS], **answers})
    return El0940LedBoard(backend=_OneLedPortBackend(port)), port


def test_a_self_test_past_the_bound_the_board_stated_is_stopped_and_said_so():
    board, port = _led_answering(
        TEST=['OK bound_ms=100'],
        STATE=['OK ma=0.0,10.0 job=test elapsed_ms=90 adc=ok'],
        OFF=['OK'],
        RESULT=['+ channel=0 led=absent', '+ channel=1 led=untested', 'OK ended=stopped'],
    )

    result = board.run_selftest()

    assert port.asked[-2:] == ['OFF', 'RESULT']
    assert result.ended_short == 'still running 0.1 s after it started, the bound the board stated'
    assert result.channels[0].found is LedSelftestFinding.ABSENT


def test_a_self_test_ended_by_an_off_and_one_the_board_restarted_in_are_told_apart():
    """The board's word for no self test since its start is ``none``: after
    one was started, that is a board that restarted."""
    said = {}
    for ended in ('stopped', 'none'):
        board, _port = _led_answering(
            TEST=['OK bound_ms=100'],
            STATE=['OK ma=0.0,0.0 job=none adc=ok'],
            RESULT=['+ channel=0 led=untested', '+ channel=1 led=untested', f'OK ended={ended}'],
        )
        said[ended] = board.run_selftest().ended_short
    assert said == {'stopped': 'stopped', 'none': 'the board restarted'}


def test_a_self_test_reading_past_what_the_board_measures_is_no_number():
    board, _port = _led_answering(
        TEST=['OK bound_ms=100'],
        STATE=['OK ma=0.0,0.0 job=none adc=ok'],
        RESULT=[
            '+ channel=0 led=fitted set=0.1,500.0 ma=-0.2,over',
            '+ channel=1 led=absent',
            'OK ended=done',
        ],
    )
    assert board.run_selftest().channels[0].levels == ((0.1, -0.2), (500.0, None))


def test_a_self_test_answer_the_driver_cannot_read_is_raised_as_the_boards():
    """No bound, a finding it does not know, levels and readings that do not
    pair, a channel left out."""
    good = {
        'TEST': ['OK bound_ms=100'],
        'STATE': ['OK ma=0.0,0.0 job=none adc=ok'],
        'RESULT': ['+ channel=0 led=absent', '+ channel=1 led=absent', 'OK ended=done'],
    }
    cases = {
        'no bound': {'TEST': ['OK']},
        'no such finding': {
            'RESULT': ['+ channel=0 led=broken', '+ channel=1 led=absent', 'OK ended=done']
        },
        'a level unread': {
            'RESULT': [
                '+ channel=0 led=fitted set=0.1,1.0 ma=0.5',
                '+ channel=1 led=absent',
                'OK ended=done',
            ]
        },
        'a channel short': {'RESULT': ['+ channel=0 led=absent', 'OK ended=done']},
        'no ending': {'RESULT': ['+ channel=0 led=absent', '+ channel=1 led=absent', 'OK']},
    }
    read = []
    for name, answers in cases.items():
        board, _port = _led_answering(**{**good, **answers})
        try:
            board.run_selftest()
        except BoardReplyUnreadableError as ex:
            if ex.in_the_language:
                continue
        read.append(name)
    assert read == []


@pytest.mark.firmware_tier
def test_the_board_states_the_current_it_counts_on_each_channel_and_whether_its_adc_is_there():
    """A board whose chip gave another ID states that ID, and still counts
    its lights: the count is what it was told, no reading."""
    board, _backend = led_5_0_on_the_wire()
    board.led_on(3, 100.5)
    assert board.led_state_now() == LedStateNow(
        commanded_ma=(0, 0, 0, 100.5, 0, 0, 0, 0),
        wrong_adc_id=None,
        misread_channels=(),
        off_nominal_channels=(),
        job=None,
    )

    without, _backend = led_5_0_on_the_wire(adc_id=0xFFFF)
    without.led_on(7, 1)
    assert without.led_state_now() == LedStateNow(
        commanded_ma=(0, 0, 0, 0, 0, 0, 0, 1),
        wrong_adc_id=0xFFFF,
        misread_channels=(),
        off_nominal_channels=(),
        job=None,
    )


@pytest.mark.firmware_tier
def test_a_board_names_the_channels_its_adc_misreads_and_refuses_to_read_them_alone():
    """An ADC that misreads every channel is still the fitted chip: the board
    states no wrong ID, and names all eight."""
    some, _backend = led_5_0_on_the_wire(sense_offsets_ma={2: 187, 5: -218})
    assert some.led_state_now() == LedStateNow((0,) * 8, None, (2, 5), (), None)
    with pytest.raises(BoardReportedError) as refused:
        some.read_led_current(2)
    assert refused.value.code == 'HW_ERROR'
    assert some.read_led_current(3).ma == pytest.approx(0.5, abs=0.1)

    every, _backend = led_5_0_on_the_wire(sense_offsets_ma=dict.fromkeys(range(8), 200))
    assert every.led_state_now() == LedStateNow((0,) * 8, None, tuple(range(8)), (), None)


@pytest.mark.firmware_tier
def test_a_board_names_the_channels_whose_calibration_is_off_nominal():
    """Apart from the ones its ADC misreads: a channel can be either."""
    ratios = [60.936] * 8
    ratios[3] = 90.0
    board, _backend = led_5_0_on_the_wire(
        sense_offsets_ma={2: 187}, calibration={'offsets': [890] * 8, 'ratios': ratios}
    )
    assert board.led_state_now() == LedStateNow((0,) * 8, None, (2,), (3,), None)


@pytest.mark.firmware_tier
def test_a_scan_answers_the_address_of_each_device_on_the_boards_i2c_bus():
    found = {}
    for devices in ((), (60,), (60, 104)):
        board, _backend = led_5_0_on_the_wire(i2c_addresses=devices)
        found[devices] = board.scan_i2c()
    assert found == {(): (), (60,): (60,), (60, 104): (60, 104)}


@pytest.mark.firmware_tier
def test_a_light_the_board_refuses_raises_with_the_boards_code_and_writes_nothing():
    """The API judges both limits before it writes, so these are a host and
    a board that disagree: the driver hands on what the board said."""
    board, backend = led_5_0_on_the_wire(oracle=True)
    for channel in (0, 1, 2):
        board.led_on(channel, 1000)
    lit = _codes(backend)

    refused = {}
    for name, light in {
        'over the channel': (3, 1000.1),
        'past the total': (3, 0.1),
        'no such channel': (8, 1),
    }.items():
        with pytest.raises(BoardReportedError) as raised:
            board.led_on(*light)
        refused[name] = raised.value.code

    assert refused == {
        'over the channel': 'RANGE',
        'past the total': 'SAFETY',
        'no such channel': 'RANGE',
    }
    assert _codes(backend) == lit
    assert board.is_connected() is True


@pytest.mark.firmware_tier
def test_a_field_led_board_is_closed_and_not_found():
    """The field firmware answers ``INFO`` in another language: the port is
    closed and the driver says it found no board of its own."""
    backend = SimWireBackend(None, led=LedBoardSpec('LS850T'))

    board = El0940LedBoard(backend=backend)

    assert (board.found, board.is_connected(), board.another_drivers_board) == (False, False, None)
    # The board takes one port at a time: this open is refused if the
    # driver left its own open.
    backend.open(port=LED_DEVICE).close()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_auto_hands_each_5_0_led_build_from_the_field_driver_to_this_one(caplog):
    """The field driver meets every LED board first. A 5.0 board answers
    its ``INFO`` and none of its other commands, so it sends no more, and
    the board comes up on this driver with nothing logged as a failure."""
    taken = {}
    with caplog.at_level(logging.WARNING):
        for build in LED_BUILDS:
            board, fallback, backend = led_by_auto_on_the_wire(
                LedBoardSpec('LS850T', firmware='5.0', build=build)
            )
            taken[build] = (type(board), fallback, backend.opened[0].written, board.max_total_ma())

    assert taken == {
        build: (El0940LedBoard, None, [b'\n', b'INFO\n'], 3000) for build in LED_BUILDS
    }
    assert [record.getMessage() for record in caplog.records] == []


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_5_0_led_board_asked_for_by_the_field_drivers_name_is_refused_as_another_drivers():
    backend = SimWireBackend(
        None, led=LedBoardSpec('LS850T', firmware='5.0', build=FIELD_LED_BUILD)
    )

    with pytest.raises(DriverNotLiveError, match=r"5\.0 firmware, which is another driver's"):
        led_registry.create('rp2040', backend=backend)

    # The refused driver left the port closed.
    backend.open(port=LED_DEVICE).close()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_5_0_led_board_at_its_prompt_is_reset_and_comes_up_on_this_driver():
    """A board at its prompt runs no firmware. The field detect, which
    meets it first, sends the soft reset, reads the restarted firmware's
    ``INFO`` as the 5.0 language's and sends no more; this driver takes
    the board."""
    backend = SimWireBackend(
        None, led=LedBoardSpec('LS850T', firmware='5.0', build=FIELD_LED_BUILD)
    )
    port = backend.open(port=LED_DEVICE, timeout=0.1)
    try:
        # Ctrl-C ends the loop, as on a field board.
        port.write(b'\x03')
        shown = bytearray()
        ends = time.monotonic() + _PATIENCE_S
        while not shown.endswith(REPL_PROMPT):
            assert time.monotonic() < ends, f'no prompt, the board wrote {bytes(shown)!r}'
            shown.extend(port.read(4096))
    finally:
        port.close()

    driver, fallback, watched = led_by_auto_on_the_wire(backend.led_board)

    assert isinstance(driver, El0940LedBoard)
    assert fallback is None
    assert driver.max_total_ma() == 3000
    assert watched.opened[0].written == [
        b'\n',
        b'INFO\n',
        b'\x03',
        b'\x03',
        b'\x02',
        b'\x04',
        b'INFO\n',
    ]


def test_auto_tries_it_after_the_field_driver():
    """On a host with no board the two EL-0940 drivers are tried in this
    order; a serial backend is handed only to the drivers that take one, as
    the scope's simulated board is (the Classic's takes none)."""
    _null, fallback = led_registry.create_with_fallback(
        'auto', among=('rp2040', 'el0940'), backend=SimWireBackend(None)
    )

    assert fallback.tried == (LEDBoard.__name__, El0940LedBoard.__name__)


class _OneLedPortBackend:
    def __init__(self, port):
        self._port = port

    def comports(self):
        info = ListPortInfo('scripted:led')
        info.vid, info.pid = EL0940_LED_USB_ID
        return [info]

    def open(self, **kwargs):
        return self._port


def test_a_whole_info_the_driver_cannot_read_is_that_5_0_board_failing_and_its_port_closed():
    """A line whose check held is the 5.0 language's, so an ``INFO`` answer
    the driver cannot read is that board failing, never no 5.0 board found,
    and the port it opened is closed: a port left open refuses every later
    open of it in the process."""
    # a stand-in by design: every LED build answers INFO whole and in its
    # shape, so no simulated board can write these (a simulator gap: the
    # change faults change letters and digits, which breaks the check).
    answers = {
        'no limits': ['+ HEAP INFO OFF ON', 'OK board=led fw=5.0.0 proto=2'],
        'a word that is no key=value': [
            '+ HEAP INFO OFF ON',
            'OK board=led fw5.0.0 proto=2 channels=8',
        ],
        'a line of none of the four kinds': ['WHAT board=led', 'OK board=led fw=5.0.0 proto=2'],
        'an ERR with no code': ['ERR'],
    }
    told = {}
    for name, lines in answers.items():
        port = _AnsweringPort({'INFO': lines})
        with pytest.raises(BoardReplyUnreadableError) as raised:
            El0940LedBoard(backend=_OneLedPortBackend(port))
        told[name] = (raised.value.in_the_language, port.closed)

    assert told == dict.fromkeys(answers, (True, True))


@pytest.mark.firmware_tier
def test_a_5_0_boards_damaged_answer_at_connect_is_that_board_failing_and_its_port_closed():
    """A changed byte in ``INFO``'s data line, or in its ``OK`` after a whole
    data line: the 5.0 driver raises it as a 5.0 board failing, never as no
    5.0 board found, with the port closed, so the next try opens it."""
    told = {}
    for line in (0, 1):
        backend = WatchedBackend(
            None, led=LedBoardSpec('LS850T', firmware='5.0', build=FIELD_LED_BUILD)
        )
        backend.led_board.change_next_reply(2, line=line)
        with pytest.raises(BoardReplyUnreadableError, match='check does not hold') as raised:
            El0940LedBoard(backend=backend)
        board = El0940LedBoard(backend=backend)
        board.disconnect()
        told[line] = (raised.value.in_the_language, backend.opened[0].is_open, board.found)
    assert told == {0: (True, False, True), 1: (True, False, True)}


@pytest.mark.firmware_tier
def test_a_light_whose_request_is_changed_on_its_way_is_refused_and_lights_nothing():
    board, backend = led_5_0_on_the_wire(oracle=True)
    backend.led_board.change_next_request(1)

    with pytest.raises(BoardReportedError) as refused:
        board.led_on(3, 100.5)

    assert (refused.value.code, _codes(backend)) == ('BAD_CHECK', [0] * 8)
