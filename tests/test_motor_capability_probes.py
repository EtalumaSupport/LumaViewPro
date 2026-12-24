# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An acceleration limit the field firmware cannot report.

The field firmware (2024-09-10) answers ``AMAXX`` with its not-found
error; the driver's acceleration write reads the limit first, so that
answer must be taken as the default, quietly. Driven against the real
firmware on the firmware-backed simulator; the exchange is read off the
serial log, the log a support case is read from. STOP's probe is
`test_motor_stop_capability_probe.py`'s.
"""

from __future__ import annotations

import logging

import pytest

from _lumascope.drivers.sim_wire.mp.tmc5072 import AMAX
from _lumascope.lib.log_helpers import VERBOSE
from tests.wire_boards import motor_on_the_wire

pytestmark = pytest.mark.firmware_tier


def _exchanges(caplog, command):
    return [
        r for r in caplog.records if r.name == 'LVP.serial' and f' {command} -> ' in r.getMessage()
    ]


def _firmware_errors(caplog):
    return [
        r
        for r in caplog.records
        if r.name == 'LVP.serial'
        and r.levelno == logging.WARNING
        and 'FIRMWARE ERROR' in r.getMessage()
    ]


@pytest.mark.slow
def test_an_acceleration_limit_the_firmware_lacks_is_its_default_and_no_fault(caplog):
    """The field firmware answers AMAXX with its not-found error: the board
    has no limit to report, so the default (30000) is its answer, half of it
    is written, and no firmware fault is logged for an answer the driver
    asked for."""
    board, sim = motor_on_the_wire(oracle=True)
    sim.take_writes()
    with caplog.at_level(VERBOSE, logger='LVP.serial'):
        board.set_acceleration_limit_pct('X', 'acceleration', 50)
    assert [w.value for w in sim.take_writes() if (w.axis, w.reg) == ('X', AMAX)] == [15000]
    assert len(_exchanges(caplog, 'AMAXX')) == 1
    assert _firmware_errors(caplog) == []
