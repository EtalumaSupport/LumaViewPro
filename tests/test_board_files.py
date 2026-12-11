# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A file LVP writes to or reads from a board arrives whole, or the caller
is told it did not (`_lumascope.drivers.board_files`).

mpremote's own code runs in every test here: the production backend's file
transport is handed a port by name, and the name is one of
``tests/board_file_ports``. What a write, a read, a hash and a swap do is
asked of a real MicroPython (``mpy://``); what a firmware answers on either
side of the session, and what a failing port does, is scripted
(``scripted://``), since no runtime on a desk can be made to do either.
"""

import logging

import pytest
import serial

from _lumascope.drivers import board_files
from _lumascope.drivers.board_files import BoardFiles, firmware_stated, stated_by_a_5_0_board
from _lumascope.drivers.exceptions import (
    BoardNoReplyError,
    BoardPortFailedError,
    BoardReplyUnreadableError,
    BoardReportedError,
)
from _lumascope.drivers.serial_backend import PYSERIAL
from _lumascope.drivers.sim_wire.backend import LED_DEVICE, SimWireBackend
from tests.board_file_ports.protocol_mpy import RuntimeBoard
from tests.board_file_ports.protocol_scripted import ScriptedBoard
from tests.language_lines import checked

# The field LED firmware's answer to INFO, and a 5.0 board's.
FIELD_INFO = ['Etaluma LED Controller', 'Firmware: 2024-02-01', 'EL-0940-01']
FIVE_INFO = [checked('OK fw=5.0.1 board=led proto=1')]
# The file session's one request in the 5.0 language, as the board receives
# it, and the board's OK to it.
REPL = checked('>REPL#bf')
REPL_OK = [checked('OK #bf')]

# Every byte value, the control bytes the raw REPL acts on among them.
EVERY_BYTE = bytes(range(256)) * 12


@pytest.fixture
def runtime(file_ports, tmp_path):
    """A real MicroPython at its prompt with ``tmp_path`` as its files."""
    board = RuntimeBoard(tmp_path)
    file_ports['mpy'] = board
    return board


def _on_the_runtime() -> BoardFiles:
    return BoardFiles(PYSERIAL, 'mpy://mpy', '[Test]')


def _scripted(file_ports, **facts) -> ScriptedBoard:
    board = ScriptedBoard(**facts)
    file_ports['one'] = board
    return board


def _on_the_script() -> BoardFiles:
    return BoardFiles(PYSERIAL, 'scripted://one', '[Test]')


# ---------------------------------------------------------------------------
# A write, a read and a listing, on a real MicroPython
# ---------------------------------------------------------------------------


@pytest.mark.firmware_tier
def test_a_write_that_passes_its_hash_is_under_its_name_and_the_old_file_is_the_bak(runtime):
    (runtime.folder / 'main.py').write_bytes(b'the old firmware')
    files = _on_the_runtime()

    files.write('main.py', EVERY_BYTE)

    assert sorted(files.names()) == ['main.py', 'main.py.bak']
    assert files.read('main.py') == EVERY_BYTE
    files.leave_running('pass')
    assert (runtime.folder / 'main.py').read_bytes() == EVERY_BYTE
    assert (runtime.folder / 'main.py.bak').read_bytes() == b'the old firmware'


@pytest.mark.firmware_tier
def test_a_write_the_board_hashes_differently_raises_and_leaves_the_old_file(runtime):
    (runtime.folder / 'cal.json').write_bytes(b'the old calibration')
    runtime.to_board = (b'ARRIVES', b'ARRIVED')
    files = _on_the_runtime()

    with pytest.raises(BoardReplyUnreadableError, match=r'cal\.json is unchanged'):
        files.write('cal.json', b'what the host sends ARRIVES changed')

    files.leave_running('pass')
    assert (runtime.folder / 'cal.json').read_bytes() == b'the old calibration'
    assert not (runtime.folder / 'cal.json.bak').exists()


@pytest.mark.firmware_tier
def test_a_swap_the_board_refuses_raises_as_the_boards_error_and_leaves_the_old_file(runtime):
    (runtime.folder / 'cal.json').write_bytes(b'the old calibration')
    # A folder where the backup goes: the board cannot remove it as a file.
    (runtime.folder / 'cal.json.bak').mkdir()
    (runtime.folder / 'cal.json.bak' / 'kept').write_bytes(b'')
    files = _on_the_runtime()

    with pytest.raises(BoardReportedError, match=r'putting cal\.json in place: the board raised'):
        files.write('cal.json', b'the new calibration')

    files.leave_running('pass')
    assert (runtime.folder / 'cal.json').read_bytes() == b'the old calibration'


@pytest.mark.firmware_tier
def test_a_read_that_differs_from_the_boards_hash_raises(runtime):
    (runtime.folder / 'cal.json').write_bytes(b'what the board HOLDS on its flash')
    runtime.to_host = (b'HOLDS', b'HELLO')
    files = _on_the_runtime()

    with pytest.raises(BoardReplyUnreadableError, match='not the file the board hashed'):
        files.read('cal.json')

    files.leave_running('pass')


@pytest.mark.firmware_tier
def test_a_board_that_cannot_hash_is_refused_and_no_file_is_returned(runtime):
    (runtime.folder / 'cal.json').write_bytes(b'a calibration')
    # Neither spelling of the module imports on this board.
    runtime.to_board = (b'hashlib', b'hashlik')
    files = _on_the_runtime()

    with pytest.raises(BoardReportedError, match='ImportError'):
        files.read('cal.json')

    files.leave_running('pass')


@pytest.mark.firmware_tier
def test_a_missing_file_is_the_boards_error_naming_the_file(runtime):
    files = _on_the_runtime()

    with pytest.raises(BoardReportedError, match=r'reading absent\.ini: the board raised'):
        files.read('absent.ini')

    files.leave_running('pass')


@pytest.mark.firmware_tier
def test_a_session_that_wrote_and_left_the_board_at_its_prompt_fails_the_close_at_once(runtime):
    """No firmware starts on the bare runtime, as on a board whose main.py
    raised. A session that wrote to the board owes a running firmware, even
    to a board it found at its prompt: the restart ends at the prompt, and
    the close says so without waiting out its bound, with what the board
    printed at its restart."""
    files = _on_the_runtime()
    files.write('cal.json', b'a calibration')

    with pytest.raises(BoardReportedError, match='no firmware is running') as told:
        files.close()

    assert 'MPY: soft reboot' in str(told.value)


@pytest.mark.firmware_tier
def test_a_session_that_only_read_a_board_found_at_its_prompt_closes_as_it_found_it(runtime):
    """A backup of a board whose firmware does not run: the board answered
    INFO from its prompt at the open, the session read its files and
    changed nothing, and the board is back at its prompt. That is the board
    as the session found it, not a failure: the close answers no firmware
    and raises nothing."""
    (runtime.folder / 'motorconfig.json').write_bytes(b'{"a": 1}')
    files = _on_the_runtime()
    assert files.read('motorconfig.json') == b'{"a": 1}'

    assert files.close() == ()
    assert files.answered == ()


# ---------------------------------------------------------------------------
# The firmware before the session
# ---------------------------------------------------------------------------


def test_a_5_0_board_is_sent_repl_and_no_entry_byte_before_its_prompt(file_ports):
    board = _scripted(
        file_ports,
        answers={'INFO': FIVE_INFO, REPL: REPL_OK},
        catches_ctrl_c=True,
        leaves_on=REPL,
    )

    files = _on_the_script()

    sent = board.sent()
    assert REPL.encode() + b'\n' in sent
    assert b'\x03' not in sent[: sent.index(REPL.encode() + b'\n')]
    assert b'\x01' not in sent[: sent.index(REPL.encode() + b'\n')]
    assert board.state == 'raw'
    files.leave_running('pass')


def test_a_5_0_boards_damaged_answer_at_the_opening_is_raised_before_any_write(file_ports):
    """A line of the language whose check does not hold is the board
    failing: the opening raises it with the port closed, and nothing but
    its INFO was sent."""
    damaged = FIVE_INFO[0].replace('fw=5.0.1', 'fw=5.0.7')
    board = _scripted(
        file_ports,
        answers={'INFO': [damaged], REPL: REPL_OK},
        catches_ctrl_c=True,
        leaves_on=REPL,
    )

    with pytest.raises(BoardReplyUnreadableError, match='check does not hold') as told:
        _on_the_script()

    assert (told.value.in_the_language, board.sent(), board.closed) == (True, b'INFO\n', True)


def test_a_5_0_board_that_refuses_repl_raises_its_refusal_and_the_port_is_closed(file_ports):
    board = _scripted(
        file_ports,
        answers={'INFO': FIVE_INFO, REPL: [checked('ERR HW_ERROR the lights did not go dark #bf')]},
        catches_ctrl_c=True,
    )

    with pytest.raises(BoardReportedError, match='has not left its loop') as told:
        _on_the_script()

    assert told.value.code == 'HW_ERROR'
    assert b'\x01' not in board.sent()
    assert board.closed


@pytest.mark.parametrize(
    'facts',
    [
        pytest.param({'answers': {'INFO': FIELD_INFO}}, id='a field firmware'),
        pytest.param({'state': 'prompt'}, id='the prompt'),
        pytest.param({}, id='silence'),
    ],
)
def test_a_board_not_on_5_0_goes_to_the_entry_with_no_repl_sent(file_ports, facts):
    board = _scripted(file_ports, **facts)

    files = _on_the_script()

    assert b'REPL' not in board.sent()
    assert board.state == 'raw'
    files.leave_running('pass')


def test_the_opening_keeps_what_the_running_firmware_answered_and_nothing_from_a_prompt(
    file_ports,
):
    """A 5.0 board's answer states its board, build and chip; a field
    board's states none of them; a board at its prompt or silent answered
    nothing."""
    five = [checked('OK board=led fw=5.0.0 build=cd061785 proto=1 mp=1.19.1 uid=e661410353494d01')]
    cases = {
        'a 5.0 board': (
            {
                'answers': {'INFO': five, REPL: REPL_OK},
                'catches_ctrl_c': True,
                'leaves_on': REPL,
            },
            tuple(five),
        ),
        'a field board': ({'answers': {'INFO': FIELD_INFO}}, tuple(FIELD_INFO)),
        'the prompt': ({'state': 'prompt'}, ()),
        'silence': ({}, ()),
    }
    opened = {}
    for case, (facts, _kept) in cases.items():
        _scripted(file_ports, **facts)
        files = _on_the_script()
        opened[case] = files.opened
        files.leave_running('pass')

    assert opened == {case: kept for case, (_facts, kept) in cases.items()}
    assert stated_by_a_5_0_board(opened['a 5.0 board']) == {
        'board': 'led',
        'fw': '5.0.0',
        'build': 'cd061785',
        'proto': '1',
        'mp': '1.19.1',
        'uid': 'e661410353494d01',
    }
    assert stated_by_a_5_0_board(opened['a field board']) is None
    assert stated_by_a_5_0_board(()) is None


# ---------------------------------------------------------------------------
# The firmware after the session
# ---------------------------------------------------------------------------


def test_a_start_up_print_is_not_the_answer_and_the_loops_answer_after_it_is(file_ports):
    """Two firmwares print their Firmware: line once as they start, before
    their loop reads. The close returns on the answer to an INFO sent after
    that line was read, so the lines it states are the loop's."""
    board = _scripted(
        file_ports,
        answers={'INFO': FIELD_INFO},
        start_up=['Firmware: 2024-02-01 (printed at the start)'],
        deaf_after_restart=1,
    )
    files = _on_the_script()
    sent_before = len(board.sent())

    answered = files.close()

    assert answered == tuple(FIELD_INFO)
    assert board.sent()[sent_before:].count(b'INFO\n') == 2
    assert board.closed


def test_a_field_firmware_with_no_start_up_print_is_answered_on_its_second_info(file_ports):
    board = _scripted(file_ports, answers={'INFO': FIELD_INFO})
    files = _on_the_script()

    assert files.close() == tuple(FIELD_INFO)
    assert board.sent().count(b'INFO\n') == 3  # one at the open, two at the close


def test_a_5_0_boards_ok_stating_its_board_is_the_answer_at_once(file_ports):
    board = _scripted(
        file_ports,
        answers={'INFO': FIVE_INFO, REPL: REPL_OK},
        catches_ctrl_c=True,
        leaves_on=REPL,
    )
    files = _on_the_script()

    assert files.close() == tuple(FIVE_INFO)
    assert firmware_stated(files.answered) == '5.0.1'
    assert board.sent().count(b'INFO\n') == 2  # one at the open, one at the close


def test_a_firmware_that_never_answers_fails_the_close_with_what_the_board_sent(
    file_ports, monkeypatch
):
    monkeypatch.setattr(board_files, 'FIRMWARE_ANSWER_S', 0.2)
    board = _scripted(file_ports, answers={'INFO': FIELD_INFO}, answers_after_restart={})
    files = _on_the_script()

    with pytest.raises(BoardNoReplyError, match='no firmware answered INFO') as told:
        files.close()

    assert 'MPY: soft reboot' in str(told.value)
    assert board.closed


def test_a_prompt_that_runs_no_line_feed_line_fails_the_close_as_no_firmware_running(
    file_ports, monkeypatch
):
    """The prompt of MicroPython 1.19.1, the field LED boards' runtime,
    echoes INFO and runs nothing on a line feed. A main.py that raised
    leaves the board there: the close raises that no firmware is running,
    with the traceback, and never as a firmware that did not answer."""
    monkeypatch.setattr(board_files, 'FIRMWARE_ANSWER_S', 0.5)
    board = _scripted(
        file_ports,
        answers={'INFO': FIELD_INFO},
        start_up=['Traceback (most recent call last):', 'RuntimeError: this main.py raises'],
        starts=False,
        prompt_runs_a_line_feed=False,
    )
    files = _on_the_script()

    with pytest.raises(BoardReportedError, match='no firmware is running') as told:
        files.close()

    assert 'RuntimeError: this main.py raises' in str(told.value)
    assert board.closed


def _a_1_19_1_board_found_at_its_prompt(file_ports) -> ScriptedBoard:
    """A field LED board's runtime with a main.py that raises, at its prompt
    when the session opens: it answers the opening's INFO with nothing."""
    return _scripted(
        file_ports,
        state='prompt',
        start_up=['Traceback (most recent call last):', 'RuntimeError: this main.py raises'],
        starts=False,
        prompt_runs_a_line_feed=False,
    )


def test_a_session_that_changed_nothing_on_a_1_19_1_board_found_at_its_prompt_closes_quietly(
    file_ports, monkeypatch
):
    """No firmware answered at the open, the session changed nothing, and
    the board is back at its prompt: as found, so the close answers no
    firmware and raises nothing."""
    monkeypatch.setattr(board_files, 'FIRMWARE_ANSWER_S', 0.5)
    board = _a_1_19_1_board_found_at_its_prompt(file_ports)
    files = _on_the_script()

    assert files.close() == ()
    assert board.closed


def test_a_session_that_ran_code_on_a_board_found_at_its_prompt_fails_the_close(
    file_ports, monkeypatch
):
    """Code run on the board may have changed what starts, so a session
    that ran any owes a running firmware, as one that wrote does."""
    monkeypatch.setattr(board_files, 'FIRMWARE_ANSWER_S', 0.5)
    board = _a_1_19_1_board_found_at_its_prompt(file_ports)
    files = _on_the_script()
    files.run('import os')

    with pytest.raises(BoardReportedError, match='no firmware is running'):
        files.close()

    assert board.closed


def test_a_body_that_raised_is_what_is_raised_when_the_close_fails_too(file_ports, monkeypatch):
    monkeypatch.setattr(board_files, 'FIRMWARE_ANSWER_S', 0.2)
    board = _scripted(file_ports, answers={'INFO': FIELD_INFO}, answers_after_restart={})

    with pytest.raises(LookupError, match='the body'), _on_the_script():
        raise LookupError('the body')

    assert board.closed


def test_the_version_a_field_answer_states_is_read_as_the_driver_reads_it():
    assert firmware_stated(('EL-0940 Motor Controller Firmware: 2025-07-22 v3.0.6',)) == '3.0.6'
    assert firmware_stated(tuple(FIELD_INFO)) == '2024-02-01'
    assert firmware_stated(('no firmware words',)) is None


# ---------------------------------------------------------------------------
# The ending for a board that leaves its port
# ---------------------------------------------------------------------------


def test_the_bootloader_ending_sends_its_code_asks_nothing_after_and_a_failed_close_is_not_raised(
    file_ports,
):
    board = _scripted(
        file_ports,
        answers={'INFO': FIELD_INFO},
        close_fault=serial.SerialException('device not configured'),
    )
    files = _on_the_script()
    sent_before = len(board.sent())

    files.leave_running('import machine\nmachine.bootloader()')

    after = board.sent()[sent_before:]
    assert b'machine.bootloader()' in after
    assert b'INFO' not in after
    assert board.closed


# ---------------------------------------------------------------------------
# A port or a reply that fails
# ---------------------------------------------------------------------------


def test_a_port_that_cannot_be_opened_is_a_port_failure_naming_the_port(file_ports):
    _scripted(file_ports, open_fault=serial.SerialException('held by another program'))

    with pytest.raises(BoardPortFailedError, match='scripted://one could not be opened'):
        _on_the_script()


def test_a_port_that_fails_mid_read_is_a_port_failure_and_the_port_is_closed(file_ports):
    board = _scripted(file_ports, answers={'INFO': FIELD_INFO})
    files = _on_the_script()
    board.read_fault = OSError(6, 'Device not configured')

    with pytest.raises(BoardPortFailedError, match='the port failed on a read'):
        files.names()

    with pytest.raises(BoardPortFailedError):
        files.close()
    assert board.closed


def test_a_port_failure_leaves_the_bytes_the_board_sent_to_the_serial_log(file_ports, caplog):
    """A failure's words are what happened at the port; the bytes the board
    last sent are the record's, in the serial log, never in the words a
    person reads: they made a failed update's popup 1,601 characters."""
    board = _scripted(file_ports, answers={'INFO': FIELD_INFO})
    files = _on_the_script()
    board.read_fault = OSError(6, 'Device not configured')

    with (
        caplog.at_level(logging.WARNING, logger='LVP.serial'),
        pytest.raises(BoardPortFailedError) as told,
    ):
        files.names()

    assert 'Firmware: 2024-02-01' not in str(told.value)
    logged = [r.getMessage() for r in caplog.records if r.name == 'LVP.serial']
    assert any('Firmware: 2024-02-01' in line for line in logged), logged


def test_a_board_silent_at_the_raw_paste_window_is_an_unreadable_reply(file_ports):
    _scripted(file_ports, answers={'INFO': FIELD_INFO}, silent_at_the_window=True)
    files = _on_the_script()

    with pytest.raises(BoardReplyUnreadableError, match='listing the files'):
        files.names()


def test_a_garbled_listing_is_an_unreadable_reply_and_never_an_empty_board(file_ports):
    _scripted(file_ports, answers={'INFO': FIELD_INFO}, runs={'os.ilistdir': b"('main.py', 32"})
    files = _on_the_script()

    with pytest.raises(BoardReplyUnreadableError, match='listing the files'):
        files.names()


def test_a_simulated_board_refuses_a_file_session_by_name():
    with pytest.raises(BoardPortFailedError, match=f'{LED_DEVICE}: a simulated board has no files'):
        BoardFiles(SimWireBackend(None), LED_DEVICE, '[Test]')
