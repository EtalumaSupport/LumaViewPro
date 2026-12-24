# Copyright Etaluma, Inc.
"""Regression tests: serial-command dark paths reach a log (Rule 13).

Two send paths bypass the logged serial wrapper and once went dark:
  - a board's file session (firmware deploy / bootloader / config backup)
    logged under a bare `getLogger(__name__)`, outside the LVP tree, so it
    had no handler -- a board-bricking-capable transport logging into the
    void.
  - the LED STIM capability probe scans multiple reply lines and so cannot
    use exchange_command; it wrote/read the port raw with no serial.log entry.

These assert both paths now log.
"""

import pytest


def test_the_file_sessions_logger_is_under_the_lvp_tree():
    """board_files' module logger must parent under 'LVP.' so its records
    propagate to the main + error handlers (bare __name__ has none)."""
    import _lumascope.drivers.board_files as board_files

    assert board_files.logger.name.startswith('LVP.'), (
        f'board_files logger is {board_files.logger.name!r}; it must be under the '
        f"'LVP.' tree or firmware-deploy / bootloader I/O logs into the void"
    )


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_stim_probe_logs_to_serial_log(caplog):
    """The bespoke STIM capability probe must record its send + reply in
    serial.log -- it scans multiple reply lines and so bypasses
    exchange_command's own logging. Driven by the production driver over
    the field LED firmware on the firmware-backed simulator; the
    LVP.serial record is the observable."""
    import logging

    from tests.wire_boards import led_on_the_wire

    board, _sim = led_on_the_wire()
    with caplog.at_level(logging.INFO, logger='LVP.serial'):
        assert board.supports_firmware_stim() is False

    probe_records = [
        r for r in caplog.records if r.name == 'LVP.serial' and 'STIM 0 0 1 2 1' in r.getMessage()
    ]
    assert probe_records, (
        'supports_firmware_stim must log its raw STIM probe send/reply to '
        'the LVP.serial logger -- it does not go through exchange_command'
    )
    assert 'Command not recognized' in probe_records[0].getMessage(), (
        'the probe reply must be recoverable from the serial.log line'
    )


def test_a_firmware_traceback_reaches_the_serial_log_whole(caplog):
    """A field motor firmware whose handler raises ends, and its traceback
    is what answers the command: the exchange fails as the firmware's stop,
    and every line of the traceback is in serial.log, or the board's
    exception is never read. The LVP.serial record is the observable."""
    import logging

    from _lumascope.drivers.exceptions import BoardFirmwareStoppedError
    from _lumascope.drivers.serialboard import SerialBoard
    from tests.scripted_port import LED_PID, LED_VID, ScriptedBackend, ScriptedLink

    # a stand-in by design: no simulated firmware raises in a handler (the
    # sim port's faults garble, delay or disarm), so its traceback is scripted.
    link = ScriptedLink(
        {
            'INFO': ['EL-0940-01 Integrated Mainboard Firmware:     2024-09-10'],
            'HOME': [
                'Traceback (most recent call last):',
                '  File "main.py", line 512, in home',
                'OSError: [Errno 5] EIO',
            ],
        }
    )
    board = SerialBoard(LED_VID, LED_PID, '[XYZ Class ]', backend=ScriptedBackend(link))
    board.connect()

    with (
        caplog.at_level(logging.INFO, logger='LVP.serial'),
        pytest.raises(BoardFirmwareStoppedError),
    ):
        board.exchange_command('HOME')

    logged = '\n'.join(r.getMessage() for r in caplog.records if r.name == 'LVP.serial')
    assert 'OSError: [Errno 5] EIO' in logged
