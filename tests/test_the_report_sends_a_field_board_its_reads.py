# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What the support report sends a motor board on the field firmware.

Every shipped EL-0940 unit runs the field firmware. The report's position
and register sections moved onto the API's typed reads, which a 5.0 board
answers too; on a field board the positions are still asked as they were,
``ACTUAL_R``, ``TARGET_R`` and ``STATUS_R`` of each axis, and the register
dump is sent in the one spelling the driver's register read has,
``SPI<axis>0x<address>00``, where the report wrote its own,
``SPI<axis>0x<ADDRESS>00000000``. Pinned against the field firmware's own
image in the simulator; nothing here has run on a board.
"""

import pytest

from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.tech_support_report import TMC5072_DIAG_REGISTERS, TechSupportReport
from tests.settings_fixtures import complete_settings


@pytest.fixture
def field_report(tmp_path):
    """The report's collectors on an LS850T on the field firmware, and the
    commands its driver is sent, recorded at the driver's one exchange."""
    session = ScopeSession.create(
        complete_settings(
            live_folder=str(tmp_path / 'live'),
            microscope='LS850T',
            simulator_tier='firmware',
            simulator_firmware='field',
        ),
        simulate=True,
    )
    driver = session.scope._motion_driver
    sent = []
    exchange = driver.exchange_command

    def record(command, *args, **kwargs):
        sent.append(command)
        return exchange(command, *args, **kwargs)

    driver.exchange_command = record
    yield TechSupportReport(session=session).diag, sent
    session.shutdown()
    session.scope.disconnect()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_the_positions_are_asked_as_they_always_were(field_report):
    diag, sent = field_report

    positions = diag.get_motor_positions_all()

    assert sent == [
        f'{read}{axis}' for axis in 'XYZT' for read in ('ACTUAL_R', 'TARGET_R', 'STATUS_R')
    ]
    assert set(positions) == set('XYZT')


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_the_register_dump_is_sent_in_the_drivers_one_spelling(field_report):
    diag, sent = field_report

    diag.read_motor_driver_registers()

    assert sent == [
        f'SPI{axis}0x{address:02x}00'
        for axis in 'XZ'
        for address in TMC5072_DIAG_REGISTERS.values()
    ]
