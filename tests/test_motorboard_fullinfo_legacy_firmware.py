# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Regression: the motor board's connect handles legacy firmware quietly.

Field firmware that predates the FULLINFO command replies with an
UNKNOWN_CMD error (e.g. ``{"err": "UNKNOWN_CMD", ..., "cmd": "FULLINFO"}``)
instead of a ``Model:`` / ``Serial:`` line. The connect then failed to find
'Model:' and logged an ERROR on every connect:

  [ERROR] motorboard.py - [XYZ Class ] Failed to parse FULLINFO response:
  '{"err": "UNKNOWN_CMD", ...}' ('Model:' is not in list)

On a legacy unit that fired per connect and buried genuine failures -- the
same noise class the VOLTAGE / DRVSTAT diagnostic probes already
suppress. The connect now recognises the UNKNOWN_CMD reply as an expected
capability gap, logs it at INFO, and falls back to model/serial None, unknown.
A genuinely unparseable response (not an unsupported-command reply) still
logs ERROR so real faults stay visible.

The levels are read from caplog: the lines motorboard's own code logged.

A parsed reply and an unparseable one are the field firmware's, on the
firmware-backed simulator. The UNKNOWN_CMD envelope is a reply the
emulation carries no firmware for (the open question K67 in
SIM_AT_THE_WIRE_KNOWLEDGE), so that one case is still a scripted
exchange.

The driver's homed read (``detect_homed_axes``) is a FULLINFO asked when it
is called, never the record kept at connect: an axis homed since is named,
and a reply that cannot be read is refused, not read as nothing homed.
"""

from __future__ import annotations

import logging
import threading
from unittest.mock import MagicMock

import pytest

import _lumascope.drivers.motorboard as motorboard_mod
from _lumascope.drivers.exceptions import BoardReplyUnreadableError
from tests.log_capture import records_of
from tests.wire_boards import motor_on_the_wire

_UNKNOWN_CMD = '{"err": "UNKNOWN_CMD", "ok": false, "msg": "unknown command", "cmd": "FULLINFO"}'


def _recording(caplog):
    """From here on, the lines motorboard logs at ``level``, read as ``rec(level)``."""
    caplog.clear()
    caplog.set_level(logging.INFO)

    def rec(level):
        return [r.getMessage() for r in records_of(caplog, motorboard_mod) if r.levelno == level]

    return rec


def _make_board(response, caplog):
    """Build a MotorBoard stub with exchange_command patched, its lines read from caplog."""
    from _lumascope.drivers.motorboard import MotorBoard

    board = MotorBoard.__new__(MotorBoard)
    board.exchange_command = MagicMock(return_value=response)
    board._state_lock = threading.Lock()
    return board, _recording(caplog)


def test_unknown_cmd_returns_fallback_without_error(caplog):
    board, rec = _make_board(_UNKNOWN_CMD, caplog)
    board._record_board()
    assert (board.get_microscope_model(), board.get_serial_number()) == (None, None)
    # Expected legacy-firmware capability gap -- must NOT log at ERROR.
    assert rec(logging.ERROR) == [], f'unexpected ERROR logs: {rec(logging.ERROR)}'
    # The condition is still recorded, once, at INFO.
    assert any('not supported on this firmware' in m for m in rec(logging.INFO))


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_unparseable_response_still_logs_error(caplog):
    # A non-UNKNOWN_CMD garbage response is a genuine fault: keep the ERROR
    # so real parse failures are not silently swallowed by the legacy path.
    board, sim = motor_on_the_wire()
    rec = _recording(caplog)
    sim.garble_next_reply()
    board._record_board()
    assert (board.get_microscope_model(), board.get_serial_number()) == (None, None)
    assert any('Failed to parse FULLINFO' in m for m in rec(logging.ERROR))


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_valid_response_parses_model_and_serial(caplog):
    board, _sim = motor_on_the_wire('LS850T', 'XYZT')
    rec = _recording(caplog)
    board._record_board()
    assert board.get_microscope_model() == 'LS850T'
    assert board.get_serial_number() == 'SIM-0000'
    assert rec(logging.ERROR) == []


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_the_field_driver_asks_the_board_for_a_home_after_bring_up():
    """The answer is the board's now, not what it said at connect: an axis
    homed since is named."""
    board, _sim = motor_on_the_wire(dialect='field')
    try:
        assert board.detect_homed_axes() == []
        board.zhome()
        assert 'Z' in board.detect_homed_axes()
    finally:
        board.disconnect()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_the_field_driver_refuses_to_read_an_unreadable_reply_as_nothing_homed():
    board, sim = motor_on_the_wire(dialect='field')
    try:
        sim.garble_next_reply()
        with pytest.raises(BoardReplyUnreadableError, match='which axes are homed is unknown'):
            board.detect_homed_axes()
    finally:
        board.disconnect()
