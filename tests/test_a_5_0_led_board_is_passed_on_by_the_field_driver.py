# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The field LED driver meets every LED board first. One on the 5.0 firmware
answers its ``INFO`` and none of its other commands: sent the field safety
off or a light, it answers ``ERR BAD_PARAM``, which the field driver reads
as text and returns None for. So the driver sends it no more, closes the
port and names the board as another driver's, which the registry passes on.

Run against a 5.0 build's image in the simulator; no board runs one yet.
"""

import logging

import pytest

from _lumascope.drivers.firmware_packages import FACTORY_LED_BUILD
from _lumascope.drivers.sim_wire.backend import LED_DEVICE, LedBoardSpec
from _lumascope.drivers.sim_wire.port import EmulatedBoard
from tests.wire_boards import field_led_driver_over


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_5_0_led_board_is_sent_the_detect_alone_closed_and_named_as_another_drivers(caplog):
    board = EmulatedBoard(LedBoardSpec('LS850T', firmware='5.0', build=FACTORY_LED_BUILD).image())

    with caplog.at_level(logging.WARNING):
        driver, backend = field_led_driver_over(board)

    assert driver.is_connected() is False
    assert driver.another_drivers_board == 'an LED board on the 5.0 firmware'
    assert [port.written for port in backend.opened] == [[b'\n', b'INFO\n']]
    # The board takes one port at a time: this open is refused if the
    # driver left its own open.
    backend.open(port=LED_DEVICE).close()
    assert [record.getMessage() for record in caplog.records] == []


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_5_0_board_is_never_logged_as_legacy_firmware(caplog):
    """The log is what a support report carries of the connect: a board
    answering in the 5.0 language is logged as that and passed on, never
    first as a legacy firmware with no version. The detect is the field
    drivers' one, motor and LED alike."""
    board = EmulatedBoard(LedBoardSpec('LS850T', firmware='5.0', build=FACTORY_LED_BUILD).image())

    with caplog.at_level(logging.INFO):
        driver, _ = field_led_driver_over(board)

    messages = [record.getMessage() for record in caplog.records]
    assert any('answered INFO in the 5.0 language' in message for message in messages)
    assert [message for message in messages if 'legacy' in message.lower()] == []
    assert (driver.firmware_version, driver.firmware_date) == (None, None)
