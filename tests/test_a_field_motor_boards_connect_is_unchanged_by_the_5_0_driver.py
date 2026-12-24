# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What the registry's auto path writes to a motor board on a shipped firmware.

The field driver's detect also keeps whether ``INFO`` was answered in the
5.0 language. That fact changes nothing for a board on the field or the 3.0
firmware: it is chosen by the field driver, as before, and is sent the
bytes it was sent before the 5.0 driver existed. Pinned against each
firmware's own image in the simulator; nothing here has run on a board.
"""

import pytest

from _lumascope.drivers.motorboard import MotorBoard
from _lumascope.drivers.sim_wire.backend import MotorBoardSpec
from tests.wire_boards import motor_by_auto_on_the_wire

# The connect's writes, in order: the wake, the detect, the board record,
# the unit's config.
_CONNECT_WRITES = [b'\n', b'INFO\n', b'FULLINFO\n', b'CONFIG\n']


@pytest.mark.slow
@pytest.mark.firmware_tier
@pytest.mark.parametrize('dialect', ['field', '3.0'])
def test_a_shipped_firmwares_board_is_the_field_drivers_and_is_sent_what_it_always_was(dialect):
    spec = MotorBoardSpec('LS850T', frozenset('XYZT'), dialect=dialect)

    board, fallback, backend = motor_by_auto_on_the_wire(spec)

    assert type(board) is MotorBoard
    assert fallback is None
    assert [port.written for port in backend.opened] == [_CONNECT_WRITES]
