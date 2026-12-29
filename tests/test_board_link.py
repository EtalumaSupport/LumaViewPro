# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The host's half of the 5.0 boards' language (`drivers/board_link.py`).

The grammar is pinned on its two functions. The exchange is pinned against
the firmware tree's own image, running in the simulator's MicroPython 1.19.1
and 1.29.0 behind an emulated port: what the link reads is what the firmware
wrote.
"""

import logging
import re
import time

import pytest

from _lumascope.drivers import board_link
from _lumascope.drivers.board_link import (
    BoardLink,
    Reply,
    ReplyLine,
    build_request,
    read_line,
    take_check,
)
from _lumascope.drivers.firmware_packages import FACTORY_LED_BUILD, FIELD_LED_BUILD
from _lumascope.drivers.exceptions import (
    BoardNoReplyError,
    BoardPortFailedError,
    BoardReplyUnreadableError,
    BoardReportedError,
)
from _lumascope.drivers.sim_wire.backend import LED_DEVICE, LedBoardSpec
from _lumascope.lib.log_helpers import VERBOSE
from tests.language_lines import checked
from tests.wire_boards import WatchedBackend, led_5_0_on_the_wire, motor_5_0_on_the_wire

# How long a reply may take before a test fails: a bound on a failure, never a
# wait a pass depends on.
_PATIENCE_S = 10.0

# The verbs the tree's LED builds answer, as INFO lists them.
_LED_VERBS = 'ADC CAL DAC HEAP I2C INFO OFF ON READ RESULT STATE STIM TEST'

_HEAP_VALUES = re.compile(r'free=\d+ alloc=\d+')


def test_a_request_is_its_start_character_verb_arguments_id_and_check_on_one_line():
    """The check covers the bytes after the start character."""
    assert build_request('ON', ('5', '999.5'), 'k3') == b'>ON 5 999.5#k3*f8b66e7d\n'
    assert build_request('POS', (), '7') == checked('>POS#7').encode() + b'\n'


def test_a_request_the_grammar_does_not_allow_is_refused_where_it_is_built():
    longest = 'A' * (board_link.LINE_LIMIT - len('>#k3*00000000\n'))
    assert len(build_request(longest, (), 'k3')) == board_link.LINE_LIMIT
    refused = {
        'a verb in lower case': ('on', ('5',), 'k3'),
        'no verb': ('', (), 'k3'),
        'a verb with a space': ('ON 5', (), 'k3'),
        'an empty argument': ('ON', ('5', ''), 'k3'),
        'an argument with a space': ('ON', ('5 9',), 'k3'),
        "an argument with the id's mark": ('ON', ('5#',), 'k3'),
        'an argument with the start character': ('ON', ('>5',), 'k3'),
        "an argument with the check's mark": ('ON', ('5*',), 'k3'),
        'an argument that is not ASCII': ('ON', ('5\xb5',), 'k3'),
        'an argument with a line feed': ('ON', ('5\n',), 'k3'),
        'no id': ('ON', ('5',), ''),
        'an id of three': ('ON', ('5',), 'k3a'),
        'an id in upper case': ('ON', ('5',), 'K3'),
        'a line one byte over the limit': (longest + 'A', (), 'k3'),
    }
    built = {}
    for name, (verb, arguments, request_id) in refused.items():
        try:
            built[name] = build_request(verb, arguments, request_id)
        except ValueError:
            pass
    assert built == {}


def test_a_line_is_read_as_one_of_the_four_kinds_or_as_none():
    read = {
        b'OK free=182304 alloc=9120 #k3': ReplyLine('OK', 'free=182304 alloc=9120', 'k3'),
        b'OK #k3': ReplyLine('OK', '', 'k3'),
        b'OK free=182304 alloc=9120': ReplyLine('OK', 'free=182304 alloc=9120', None),
        b'OK': ReplyLine('OK', '', None),
        b'ERR HW_ERROR ZeroDivisionError #a': ReplyLine('ERR', 'HW_ERROR ZeroDivisionError', 'a'),
        b'ERR BAD_PARAM': ReplyLine('ERR', 'BAD_PARAM', None),
        b'+ HEAP INFO': ReplyLine('+', 'HEAP INFO', None),
        b'! BOOT board=led fw=5.0.0': ReplyLine('!', 'BOOT board=led fw=5.0.0', None),
        # The first piece of a reply the bridge split, read as a line.
        b'R': None,
        b'OKAY #k3': None,
        b'>>> ': None,
        b'': None,
        b'OK \xff #k3': None,
    }
    assert {line: read_line(line) for line in read} == read


# parametrize-justified: each runtime is its own binary, running its own build
@pytest.fixture(
    params=[(FIELD_LED_BUILD, '1.19.1'), (FACTORY_LED_BUILD, '1.29.0')],
    ids=['mp1.19.1', 'mp1.29.0'],
)
def wired(request):
    """An LED board running one build of the tree, and the link on a port
    open to it: (link, board, port, the runtime's version)."""
    build, micropython = request.param
    backend = WatchedBackend(None, led=LedBoardSpec('LS850T', firmware='5.0', build=build))
    link = BoardLink(backend, LED_DEVICE, f'[{build}]')
    yield link, backend.led_board, backend.opened[-1], micropython
    link.close()


@pytest.mark.firmware_tier
def test_a_reply_is_read_to_its_status_line(wired):
    link, _board, _port, micropython = wired
    reply = link.ask('INFO', timeout_s=_PATIENCE_S)
    assert reply.data == (_LED_VERBS,)
    assert re.fullmatch(
        r'board=led fw=5\.0\.0 build=[0-9a-f]{8} proto=2 '
        rf'mp={re.escape(micropython)} uid=e661410353494d01 reset=power '
        r'channels=8 max=1000 total=3000 cal=0 adc=ok',
        reply.values,
    ), reply.values


@pytest.mark.firmware_tier
def test_a_refused_request_raises_with_the_boards_code_and_the_next_is_answered(wired):
    link, _board, _port, _ = wired
    with pytest.raises(BoardReportedError) as refused:
        # The motor board's verb, which an LED board's table does not hold.
        link.ask('MOVE', 'X', '5', timeout_s=_PATIENCE_S)
    assert refused.value.code == 'UNKNOWN_CMD'
    assert _HEAP_VALUES.fullmatch(link.ask('HEAP', timeout_s=_PATIENCE_S).values)


@pytest.mark.firmware_tier
def test_a_reply_that_comes_after_its_request_was_given_up_on_is_dropped(wired):
    """The whole late reply, its data line and its status line, is in the
    port when the next request is read: the next request's reply is its own."""
    link, board, _port, _ = wired
    board.delay_next_reply(0.5)
    with pytest.raises(BoardNoReplyError):
        link.ask('INFO', timeout_s=0.1)
    assert link.ask('HEAP', timeout_s=_PATIENCE_S) == Reply(_HeapValues(), ())


class _HeapValues:
    """Equal to the values of a HEAP reply, whatever its two numbers."""

    def __eq__(self, other):
        return isinstance(other, str) and _HEAP_VALUES.fullmatch(other) is not None

    def __repr__(self):
        return f'<{_HEAP_VALUES.pattern}>'


@pytest.mark.firmware_tier
def test_a_reply_delivered_in_two_pieces_is_read_as_one_line(wired):
    link, board, _port, _ = wired
    board.split_next_reply(0.2)
    assert link.ask('HEAP', timeout_s=_PATIENCE_S) == Reply(_HeapValues(), ())


@pytest.mark.firmware_tier
def test_a_line_nobody_asked_for_is_skipped(wired):
    link, _board, port, _ = wired
    # a stand-in by design: the tree writes no '!' line until its events are
    # ruled, so the port is handed one as the board delivers its output.
    port._deliver(checked('! BOOT board=led fw=5.0.0').encode() + b'\n')
    assert link.ask('HEAP', timeout_s=_PATIENCE_S) == Reply(_HeapValues(), ())


@pytest.mark.firmware_tier
def test_a_request_over_the_limit_is_refused_before_any_write(wired):
    link, _board, port, _ = wired
    with pytest.raises(ValueError, match='at most 64 bytes'):
        link.ask('INFO', 'A' * 60, timeout_s=_PATIENCE_S)
    assert not port.wrote.is_set()


@pytest.mark.firmware_tier
def test_a_request_cut_short_does_nothing_and_the_next_gets_its_own_reply(wired):
    """What the bridge leaves of a line it cut: a piece with no ending, which
    the board still holds when the next request's start character arrives."""
    link, _board, port, _ = wired
    port.write(b'>HEAP 99')
    reply = link.ask('INFO', timeout_s=_PATIENCE_S)
    assert reply.data == (_LED_VERBS,)
    assert reply.values.startswith('board=')


@pytest.mark.firmware_tier
def test_a_request_cut_short_is_dropped_once_no_byte_has_come_for_its_silence(wired):
    """The board's clock runs while the board waits for input, in the
    simulator's instant timing as on a board: a piece of a request that no
    byte follows for longer than the board's 200 ms is gone when a line ending
    comes, so the first line the board writes is the next request's."""
    _link, _board, port, _ = wired
    port.timeout = _PATIENCE_S
    port.write(b'>HEAP 99')
    # The silence's lower bound, never a wait a pass depends on: a slower
    # host only lengthens it.
    time.sleep(0.4)
    port.write(b'\n' + checked('>INFO#aa').encode() + b'\n')
    assert port.readline() == checked(f'+ {_LED_VERBS}').encode() + b'\n'


@pytest.mark.firmware_tier
def test_a_whole_line_of_none_of_the_four_kinds_is_unreadable(wired):
    link, board, _port, _ = wired
    board.garble_next_reply()
    with pytest.raises(BoardReplyUnreadableError):
        link.ask('HEAP', timeout_s=_PATIENCE_S)
    assert link.ask('HEAP', timeout_s=_PATIENCE_S) == Reply(_HeapValues(), ())


@pytest.mark.firmware_tier
def test_a_board_that_goes_away_is_a_failed_port(wired):
    link, board, _port, _ = wired
    board.unplug()
    with pytest.raises(BoardPortFailedError):
        link.ask('HEAP', timeout_s=_PATIENCE_S)


@pytest.mark.firmware_tier
def test_every_exchange_is_in_the_serial_trace_with_what_it_ended_in(wired, caplog):
    """The trace is the record of what crossed the wire: a request the board
    answered with its reply, at the trace's verbose level, and one that
    raised with what it raised, at INFO, since a caller may catch it unlogged."""
    link, _board, _port, _ = wired
    with caplog.at_level(VERBOSE, logger='LVP.serial'):
        link.ask('INFO', timeout_s=_PATIENCE_S)
        with pytest.raises(BoardReportedError):
            link.ask('ON', '5', timeout_s=_PATIENCE_S)

    traced = [
        (record.levelno, record.getMessage())
        for record in caplog.records
        if record.name == 'LVP.serial'
    ]
    assert [level for level, _ in traced] == [VERBOSE, logging.INFO]
    answered, refused = (message for _, message in traced)
    assert re.search(
        rf"b'>INFO#\w\w\*[0-9a-f]{{8}}\\n' -> 'board=led .*' \('{_LED_VERBS}',\) \(\d",
        answered,
    )
    assert re.search(r"b'>ON 5#\w\w\*[0-9a-f]{8}\\n' -> BoardReportedError \(\d", refused), refused


def test_key_values_reads_each_word_by_key_and_a_word_with_no_mark_is_unreadable():
    assert board_link.key_values('board=led fw=5.0.0 a=b=c') == {
        'board': 'led',
        'fw': '5.0.0',
        'a': 'b=c',
    }
    with pytest.raises(BoardReplyUnreadableError, match=r"'fw5\.0\.0'"):
        board_link.key_values('board=led fw5.0.0')


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_the_link_writes_no_timeout_to_its_port_after_the_open():
    """On Windows a timeout written to the port reconfigures it, and bytes
    arriving then are changed: the link sets both timeouts at the open and
    none after, across an LED board's and a motor board's bring-up, a light
    on and off, and a home and a move."""
    led, led_backend = led_5_0_on_the_wire()
    led.led_on(0, 100)
    led.led_off(0)
    motor, motor_backend = motor_5_0_on_the_wire()
    motor.home_axes(('X', 'Y', 'Z', 'T'))
    motor.move_abs_pos('X', 1000.0)

    opened = (*led_backend.opened, *motor_backend.opened)
    assert [port.timeout_writes for port in opened] == [
        [
            ('timeout', board_link.READ_TICK_S, 0),
            ('write_timeout', board_link.REPLY_TIMEOUT_S, 0),
        ]
    ] * len(opened)


def test_only_a_line_a_5_0_board_writes_reads_as_this_languages():
    """The field driver asks ``INFO`` its own way and tells whose board
    answered by this: one of the language's four kinds ending in a check's
    shape, whether or not the check holds, and no line a field firmware or
    a prompt writes, nor a field firmware's upper-cased echo of a request,
    whose check can be all digits."""
    whole = checked('OK free=182304 alloc=9120')
    expected = {
        checked('OK board=motor fw=5.0.0 build=b7c223bb proto=2 mp=1.29.0'): True,
        checked('OK board=led fw=5.0.0 proto=2 #k3') + '\r': True,
        checked('ERR UNKNOWN_CMD'): True,
        checked('+ CONFIG DRV HEAP HOME INFO MOVE PARAM POS STOP'): True,
        checked('! BOOT'): True,
        checked('OK'): True,
        whole.replace('182304', '182305'): True,
        'OK board=motor fw=5.0.0 proto=2': False,
        whole[:-8] + whole[-8:].upper(): False,
        '>INFO#0A*12345678': False,
        'INFO#0A*12345678': False,
        'ERROR: unknown command': False,
        'EL-0940-03 Firmware: 2024-02-01': False,
        'Etaluma Motor Controller Board EL-0940 Firmware: v3.0.9 2026-01-10': False,
        'Traceback (most recent call last):': False,
        '>>> ': False,
        '': False,
    }

    read = {line: board_link.is_a_line_of_this_language(line) for line in expected}

    assert read == expected


def test_a_line_is_read_only_through_its_check_and_a_failed_one_says_whose_it_is():
    """A wrong check, none, or the check in upper case (a field firmware's
    echo) is unreadable, naming the line; the error says the board wrote
    the language when the line has the language's shape, or when a whole
    line of the same reply came before it."""
    whole = checked('OK free=1 alloc=2 #k3').encode()
    assert take_check(whole, '[led]') == b'OK free=1 alloc=2 #k3'
    lines = {
        'a wrong check': (whole.replace(b'free=1', b'free=7'), False),
        'no check': (b'OK free=1 alloc=2 #k3', False),
        'the check in upper case': (whole[:-8] + whole[-8:].upper(), False),
        'no check, after a whole line': (b'OK free=1 alloc=2 #k3', True),
    }
    told = {}
    for name, (line, after) in lines.items():
        with pytest.raises(BoardReplyUnreadableError, match=re.escape(repr(line))) as raised:
            take_check(line, '[led]', after_a_whole_line=after)
        told[name] = raised.value.in_the_language
    assert told == {
        'a wrong check': True,
        'no check': False,
        'the check in upper case': False,
        'no check, after a whole line': True,
    }


@pytest.mark.firmware_tier
def test_a_reply_changed_on_its_way_is_raised_naming_its_check_and_the_next_is_answered(wired):
    link, board, _port, _ = wired
    board.change_next_reply(2)
    with pytest.raises(BoardReplyUnreadableError, match=r'\[led-.*check does not hold') as told:
        link.ask('HEAP', timeout_s=_PATIENCE_S)
    assert told.value.in_the_language
    assert link.ask('HEAP', timeout_s=_PATIENCE_S) == Reply(_HeapValues(), ())


@pytest.mark.firmware_tier
def test_a_request_changed_on_its_way_is_refused_bad_check(wired):
    link, board, _port, _ = wired
    board.change_next_request(1)
    with pytest.raises(BoardReportedError) as refused:
        link.ask('HEAP', 'now', timeout_s=_PATIENCE_S)
    assert refused.value.code == 'BAD_CHECK'
    assert link.ask('HEAP', timeout_s=_PATIENCE_S) == Reply(_HeapValues(), ())
