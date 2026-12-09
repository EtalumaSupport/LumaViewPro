# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A motor board sitting at MicroPython's prompt when LVP connects.

A board at its prompt runs no firmware: it answers ``INFO`` with the
prompt's ``NameError`` traceback. The field detect (`SerialBoard`'s, which
meets every board first) reads that as no firmware answering, so its reset
sequence goes on to the soft reset, the firmware starts again, and the
board comes up with its axes on the driver that is its own. A 5.0 board
reaches its prompt when a ``0x03`` ends its loop; here its ``REPL`` verb
sends it there. Pinned against each firmware's own image in the simulator;
nothing here has run on a board.
"""

import time

import pytest

from _lumascope.drivers.board_link import build_request
from _lumascope.drivers.el0940_motorboard import El0940MotorBoard
from _lumascope.drivers.motorboard import MotorBoard
from _lumascope.drivers.serialboard import SerialBoard
from _lumascope.drivers.sim_wire.backend import MOTOR_DEVICE, MotorBoardSpec, SimWireBackend
from _lumascope.drivers.sim_wire.port import REPL_PROMPT, EmulatedBoard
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
        port.write(build_request('REPL', (), '00') if dialect == '5.0' else b'\x03')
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


@pytest.mark.slow
def test_a_board_answering_from_its_raw_repl_is_no_firmware_and_is_reset():
    """A file session cut short leaves a board in its raw REPL's paste mode,
    which answers ``INFO`` with ``\\x04``, as a board on the bench did
    2026-12-09. No firmware answered: the connect goes on to its soft reset,
    and the board, which did answer, stays one the scope may take."""
    # a stand-in by design: the simulator's boards have no raw REPL (dropped
    # 2026-11-18), so the raw paste's answer is scripted.
    link = ScriptedLink({'INFO': ['\x04']})
    board = SerialBoard(LED_VID, LED_PID, '[Test]', backend=ScriptedBackend(link))

    board.connect()

    assert board.firmware_responding is False
    assert board.firmware_version is None
    assert b'\x04' in link.written, 'the connect sent no soft reset'
    assert board.is_responsive()
