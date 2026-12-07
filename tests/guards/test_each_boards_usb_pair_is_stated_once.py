# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Each EL-0940 board's USB identity is stated once, in ``serial_backend``.

The LED board's pair was written four times and the motor board's six, in
the drivers, the updater, the simulator, the USB census and a tool, as
numbers in some and as text in others. A board whose identity changes, or
a driver added beside the ones here, would have had every copy to find.
The figures appear in ``src`` and ``tools`` in the one statement alone:
anywhere else, in code, a string or a comment, fails here.

A test that writes the figures is that test's own check and is not read.
"""

from __future__ import annotations

import re

from tests.ast_seams import REPO_ROOT, tracked_files

_HOME = 'src/_lumascope/drivers/serial_backend.py'
# The motor board's vendor, and the LED board's vendor and product, as hex
# digits however they are written (``0x2E8A``, ``'2E8A'``, ``VID_2e8a``).
# The motor board's product, 0005, is too plain a figure to search for; it
# is one tuple with its vendor.
_FIGURES = re.compile(r'(?<![0-9A-Fa-f])(2E8A|0424|704C)(?![0-9A-Fa-f])', re.IGNORECASE)


def test_each_boards_usb_figures_are_written_in_the_one_statement_alone() -> None:
    written = {
        path: [found.upper() for found in _FIGURES.findall((REPO_ROOT / path).read_text())]
        for path in tracked_files(['src', 'tools'])
    }
    assert sorted(written[_HOME]) == ['0424', '2E8A', '704C'], (
        f'{_HOME} states each figure once; it holds {written[_HOME]}'
    )
    elsewhere = {path: found for path, found in written.items() if found and path != _HOME}
    assert not elsewhere, (
        f"a board's USB figures are written outside {_HOME}; read "
        f'EL0940_MOTOR_USB_ID or EL0940_LED_USB_ID there: {elsewhere}'
    )
