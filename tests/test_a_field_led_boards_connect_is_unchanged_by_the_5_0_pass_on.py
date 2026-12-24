# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What the registry's auto path writes to an LED board on the field firmware.

The field driver's detect also keeps whether ``INFO`` was answered in the
5.0 language, and its connect closes the port on a board that did. That
changes nothing for a board on the field firmware: it is chosen by the
field driver, as before, and is sent the bytes it was sent before. Pinned
against the field firmware's own image in the simulator; nothing here has
run on a board.
"""

import pytest

from _lumascope.drivers.ledboard import LEDBoard
from _lumascope.drivers.sim_wire.backend import LedBoardSpec
from tests.wire_boards import led_by_auto_on_the_wire

# The connect's writes, in order: the wake, the detect.
_CONNECT_WRITES = [b'\n', b'INFO\n']


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_field_led_board_is_the_field_drivers_and_is_sent_what_it_always_was():
    board, fallback, backend = led_by_auto_on_the_wire(LedBoardSpec('LS850T'))

    assert type(board) is LEDBoard
    assert fallback is None
    assert board.is_connected()
    assert [port.written for port in backend.opened] == [_CONNECT_WRITES]
