# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A board sitting at MicroPython's prompt when LVP connects.

A board at its prompt runs no firmware: it answers ``INFO`` with the
prompt's ``NameError`` traceback, or, on the 1.19.1 runtime, with nothing.
The field detect (`SerialBoard`'s, which meets every board first) reads
either as no firmware answering, so its reset sequence goes on to the soft
reset. When a firmware starts again, the board comes up with its axes on
the driver that is its own (a board on either firmware reaches its prompt
when a ``0x03`` ends its loop). When none does, the connect closes the port
and the registry falls back ``no_firmware`` with the board's port, never
selecting a board no firmware runs on. Pinned against each firmware's own
image in the simulator, and the 1.19.1 prompt scripted from the bench's
record; nothing here but that record has run on a board.
"""

import logging
import time
from types import SimpleNamespace

import pytest

import _lumascope.drivers.serialboard as serialboard
from _lumascope.drivers.el0940_motorboard import El0940MotorBoard
from _lumascope.drivers.motorboard import MotorBoard
from _lumascope.drivers.registry import led_registry
from _lumascope.drivers.serial_backend import EL0940_MOTOR_USB_ID
from _lumascope.drivers.serialboard import SerialBoard, Unanswered
from _lumascope.drivers.sim_wire.backend import (
    MOTOR_DEVICE,
    LedBoardSpec,
    MotorBoardSpec,
    SimWireBackend,
)
from _lumascope.drivers.sim_wire.port import REPL_PROMPT, EmulatedBoard
from tests.motorconfig_fixtures import SHIPPED_MOTOR_DEFAULTS
from tests.scripted_port import LED_PID, LED_VID, ScriptedBackend, ScriptedLink
from tests.wire_boards import motor_by_auto_on_the_wire

# How long a board may take to show its prompt before a test fails: a bound
# on a failure, never a wait a pass depends on.
_PATIENCE_S = 10.0

# The connect's writes to a board at its prompt, in order: the wake, the
# detect the prompt answers, the recovery (two Ctrl-C, Ctrl-B, the Ctrl-D
# that is the soft reset), and the detect the restarted firmware answers.
_RESET_WRITES = [b'\n', b'INFO\n', b'\x03', b'\x03', b'\x02', b'\x04', b'INFO\n']


def _a_board_at_its_prompt(dialect: str) -> EmulatedBoard:
    """A simulated LS850T motor board on *dialect*'s firmware, sent to its
    prompt and left there with its port closed."""
    backend = SimWireBackend(MotorBoardSpec('LS850T', frozenset('XYZT'), dialect=dialect))
    port = backend.open(port=MOTOR_DEVICE, timeout=0.1)
    try:
        # Written to the port, never asked through a link: a link takes every
        # byte waiting with the status line, the prompt after it too, and
        # the read below would wait on bytes it never sees.
        port.write(b'\x03')
        shown = bytearray()
        ends = time.monotonic() + _PATIENCE_S
        while not shown.endswith(REPL_PROMPT):
            assert time.monotonic() < ends, f'no prompt, the board wrote {bytes(shown)!r}'
            shown.extend(port.read(4096))
    finally:
        port.close()
    return backend.motor_board


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_5_0_board_at_its_prompt_is_reset_and_comes_up_on_the_5_0_driver():
    """The field driver sends the soft reset, reads the restarted firmware's
    ``INFO`` as the 5.0 language's and sends no more; the 5.0 driver takes
    the board with every axis of its unit."""
    board = _a_board_at_its_prompt('5.0')

    driver, fallback, backend = motor_by_auto_on_the_wire(board)

    assert isinstance(driver, El0940MotorBoard)
    assert fallback is None
    assert driver.detect_present_axes() == ['X', 'Y', 'Z', 'T']
    assert backend.opened[0].written == _RESET_WRITES


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_field_board_at_its_prompt_is_reset_and_comes_up_with_its_axes():
    """The same reset starts the field firmware again, and the field driver
    goes on to read the board record and the unit's config."""
    board = _a_board_at_its_prompt('field')

    driver, fallback, backend = motor_by_auto_on_the_wire(board)

    assert type(driver) is MotorBoard
    assert fallback is None
    assert driver.firmware_responding is True
    assert driver.detect_present_axes() == ['X', 'Y', 'Z', 'T']
    assert [port.written for port in backend.opened] == [
        [*_RESET_WRITES, b'FULLINFO\n', b'CONFIG\n']
    ]


@pytest.fixture
def no_reset_waits(monkeypatch):
    """The reset's waits (5 s after the soft reset) give a real board time to
    boot; a scripted board answers at once or never."""
    monkeypatch.setattr(
        serialboard, 'time', SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: None)
    )


@pytest.mark.slow
def test_a_board_answering_from_its_raw_repl_is_no_firmware_and_is_reset():
    """A file session cut short leaves a board in its raw REPL's paste mode,
    which answers ``INFO`` with ``\\x04``, as a board on the bench did
    2026-12-09. No firmware answered: the connect goes on to its soft reset,
    and when no firmware answers after it either, closes the board as one
    its MicroPython answered and no firmware did."""
    # a stand-in by design: the simulator's boards have no raw REPL (dropped
    # 2026-11-18), so the raw paste's answer is scripted.
    link = ScriptedLink({'INFO': ['\x04']})
    board = SerialBoard(LED_VID, LED_PID, '[Test]', backend=ScriptedBackend(link))

    board.connect()

    assert board.firmware_responding is False
    assert board.firmware_version is None
    assert b'\x04' in link.written, 'the connect sent no soft reset'
    assert board.unanswered is Unanswered.NO_FIRMWARE
    assert not board.is_responsive()
    assert not board.is_connected()


# What a 1.19.1 board with no firmware sent across the bench's connect
# (2026-12-15, U3's bare LED board, serial.log): nothing for the wake or for
# INFO, its banner and prompt for the soft reset's Ctrl-D.
_RESTART_STARTING_NO_FIRMWARE = {
    '\x04': [
        'MicroPython v1.19.1-628-gecd4d5439-dirty on 2022-11-08; Raspberry Pi Pico with RP2040',
        'Type "help()" for more information.',
        '>>> ',
    ]
}


# The LED drivers a serial port is handed to, as bring-up hands it
# (`_lumascope._firmware_tier_board`): the FX2 driver takes no port.
_TAKES_A_PORT = ('rp2040', 'el0940')


@pytest.mark.slow
def test_an_led_board_no_firmware_runs_on_is_not_taken_and_falls_back_no_firmware_with_its_port(
    no_reset_waits, caplog
):
    """The bench's case: the prompt sends nothing for INFO and the restart
    starts no firmware. The registry takes no driver on that board and says
    why, with the port an update of its firmware is installed on; the board
    is sent nothing after its connect, and no log line calls it connected."""
    # a stand-in by design: the simulator's prompt answers INFO with its
    # NameError, where the 1.19.1 runtime's sends nothing (bench record
    # 2026-12-08), so the 1.19.1 prompt is scripted from that record.
    link = ScriptedLink(_RESTART_STARTING_NO_FIRMWARE)

    with caplog.at_level(logging.INFO):
        driver, fallback = led_registry.create_with_fallback(
            'auto', among=_TAKES_A_PORT, backend=ScriptedBackend(link)
        )

    assert fallback is not None and fallback.cause == 'no_firmware'
    assert fallback.port == 'scripted'
    assert not driver.is_connected()
    assert 'LEDS_OFF' not in link.commands()
    assert not [r for r in caplog.records if 'Connected' in r.getMessage()]


@pytest.mark.slow
def test_an_led_board_whose_bytes_carry_no_mark_of_micropython_falls_back_not_responding(
    no_reset_waits,
):
    """Bytes heard are not MicroPython heard: a firmware that prints at boot
    and hangs before its loop sends text with none of MicroPython's marks.
    No firmware answered and no MicroPython did, so the board is not
    responding (a power cycle may bring it back, #619), never told to have
    its firmware reinstalled."""
    # a stand-in by design: the simulator's firmwares answer INFO once they
    # print, so a firmware that boots and hangs is a simulator gap, scripted
    # here as its boot text after the soft reset.
    link = ScriptedLink({'\x04': ['LED board init', 'DAC ready']})

    driver, fallback = led_registry.create_with_fallback(
        'auto', among=_TAKES_A_PORT, backend=ScriptedBackend(link)
    )

    assert fallback is not None and fallback.cause == 'not_responding'
    assert not driver.is_connected()


def test_a_motor_board_no_firmware_runs_on_is_closed_before_fullinfo(no_reset_waits):
    """The same board on the motor port: the connect asks the reset's verdict
    first and sends no board command, where it once waited out FULLINFO and
    named the board not responding."""
    # a stand-in by design: the 1.19.1 prompt, scripted as above.
    link = ScriptedLink(_RESTART_STARTING_NO_FIRMWARE)

    board = MotorBoard(
        motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS,
        backend=ScriptedBackend(link, *EL0940_MOTOR_USB_ID),
    )

    assert board.unanswered is Unanswered.NO_FIRMWARE
    assert not board.is_connected()
    assert 'FULLINFO' not in link.commands()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_an_led_board_whose_prompt_answers_and_no_firmware_runs_falls_back_no_firmware():
    """A runtime whose prompt answers INFO with its traceback (1.28, 1.29,
    the simulator's): the same verdict, never a board taken whose every
    command is answered by a traceback."""
    backend = SimWireBackend(None, led=LedBoardSpec('LS850T', runs_firmware=False))

    driver, fallback = led_registry.create_with_fallback(
        'auto', among=_TAKES_A_PORT, backend=backend
    )

    assert fallback is not None and fallback.cause == 'no_firmware'
    assert not driver.is_connected()
