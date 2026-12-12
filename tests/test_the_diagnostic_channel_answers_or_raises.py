# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The diagnostic channel answers with the board's reply, or raises.

``send_diagnostic_command`` and ``send_diagnostic_command_multiline``
answered a failure in the reply's own channel -- ``'None'``, ``'No
response'``, ``'Board not connected'``, ``'Error: <msg>'`` -- and a caller
that did not tell them from a reply wrote them as a register value, a
position or a version. Now a board that is not there is refused as every
command for it is, a board that does not answer raises the driver's error,
and a firmware ``ERROR:`` line is the board's reply. A typed read answers
on every board whose firmware reads it, the 5.0 board among them, and is
refused by the part on a controller that has none.
"""

import pytest

from _lumascope.drivers.exceptions import BoardNoReplyError
from _lumascope.drivers.sim_wire.mp.tmc5072 import DRV_OLA, DRV_OLB, DRV_STST
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    HardwareCommandRefusedError,
    MissingPart,
)
from _lumascope.modules.scope_parts import Part
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings


@pytest.fixture
def scope_of(tmp_path):
    sessions = []

    def make(model):
        session = ScopeSession.create(
            complete_settings(live_folder=str(tmp_path / 'live'), microscope=model),
            simulate=True,
        )
        sessions.append(session)
        return session.scope

    yield make
    for session in sessions:
        session.shutdown()


def test_a_firmware_error_line_is_the_boards_reply(scope_of):
    diagnostics = scope_of('LS850').diagnostics
    assert diagnostics.send_diagnostic_command('motor', 'NOSUCH') == (
        'ERROR: unknown command NOSUCH'
    )


def test_a_board_that_does_not_answer_raises(scope_of):
    scope = scope_of('LS850')
    scope.simulation.drop_replies('motor', command='FULLINFO')
    with pytest.raises(BoardNoReplyError):
        scope.diagnostics.send_diagnostic_command('motor', 'FULLINFO')


@pytest.mark.parametrize(
    'send',
    [
        lambda d: d.send_diagnostic_command('motor', 'INFO'),
        lambda d: d.send_diagnostic_command_multiline('motor', 'INFO'),
        lambda d: d.read_motor_drv_status('X'),
        lambda d: d.read_motor_fan_rpm(),
        lambda d: d.read_motor_positions(),
    ],
    ids=['single', 'multiline', 'drv_status', 'fan_rpm', 'positions'],
)
def test_a_manual_scope_is_refused_a_motor_read_for_its_missing_motors(scope_of, send):
    with pytest.raises(HardwareCommandRefusedError) as refused:
        send(scope_of('LS620').diagnostics)
    assert (refused.value.reason, refused.value.missing) == (
        'axis_absent',
        MissingPart(Part.MOTORS),
    )


def test_a_board_without_text_commands_is_refused_text(scope_of):
    with pytest.raises(HardwareCommandRefusedError) as refused:
        scope_of('LS720').diagnostics.send_diagnostic_command('motor', 'INFO')
    assert (refused.value.reason, refused.value.missing) == (
        'not_on_this_scope',
        MissingPart(Part.TEXT_COMMANDS),
    )


def test_a_controller_without_driver_status_registers_positions_or_a_fan_tachometer_is_refused(
    scope_of,
):
    # The TMCM-6110 reports none of them; a None here read as firmware that
    # does not offer DRVSTAT or FANSPEED, which is a different fact.
    diagnostics = scope_of('LS720').diagnostics
    refusals = {}
    for read, part in (
        (lambda: diagnostics.read_motor_drv_status('X'), Part.MOTOR_DRIVER_STATUS),
        (lambda: diagnostics.read_motor_register('XY', 0), Part.MOTOR_REGISTERS),
        (diagnostics.read_motor_fan_rpm, Part.FAN_CONTROL),
        (diagnostics.read_motor_positions, Part.MOTOR_POSITIONS),
    ):
        with pytest.raises(HardwareCommandRefusedError) as refused:
            read()
        refusals[part] = (refused.value.reason, refused.value.missing)
    assert refusals == {
        part: ('not_on_this_scope', MissingPart(part))
        for part in (
            Part.MOTOR_DRIVER_STATUS,
            Part.MOTOR_REGISTERS,
            Part.FAN_CONTROL,
            Part.MOTOR_POSITIONS,
        )
    }


@pytest.mark.firmware_tier
def test_a_5_0_board_answers_the_driver_status_its_firmware_reads(tmp_path):
    # Z at rest, its motor present: the standstill bit, no open load.
    session = ScopeSession.create(
        complete_settings(
            live_folder=str(tmp_path / 'live'),
            microscope='LS850',
            simulator_tier='firmware',
            simulator_firmware='5.0',
        ),
        simulate=True,
    )
    try:
        status = session.scope.diagnostics.read_motor_drv_status('Z')
    finally:
        session.shutdown()
    assert status & (DRV_STST | DRV_OLA | DRV_OLB) == DRV_STST


@pytest.mark.firmware_tier
def test_a_5_0_board_answers_its_fan_speed_and_refuses_a_duty_with_no_pwm_fan(tmp_path):
    # The simulated unit's fans are the shipped ones, the on/off fan alone;
    # the simulated tachometer never counts.
    session = ScopeSession.create(
        complete_settings(
            live_folder=str(tmp_path / 'live'),
            microscope='LS850',
            simulator_tier='firmware',
            simulator_firmware='5.0',
        ),
        simulate=True,
    )
    try:
        diagnostics = session.scope.diagnostics
        rpm = diagnostics.read_motor_fan_rpm()
        with pytest.raises(HardwareCommandRefusedError) as refused:
            diagnostics.set_motor_fan_duty(50)
    finally:
        session.shutdown()
    assert rpm == 0
    assert (refused.value.reason, refused.value.missing) == (
        'not_on_this_scope',
        MissingPart(Part.FAN_CONTROL),
    )


def test_a_register_read_is_refused_a_chip_or_an_address_the_chip_lacks(scope_of):
    diagnostics = scope_of('LS850').diagnostics
    refusals = {}
    for chip, address in (('AB', 0), ('XY', 128), ('XY', -1)):
        with pytest.raises(ArgumentRefusedError) as refused:
            diagnostics.read_motor_register(chip, address)
        refusals[chip, address] = (refused.value.reason, refused.value.argument)
    assert refusals == {
        ('AB', 0): ('not_offered', 'chip'),
        ('XY', 128): ('out_of_range', 'address'),
        ('XY', -1): ('out_of_range', 'address'),
    }


def test_an_unknown_target_is_refused_before_anything_is_sent(scope_of):
    with pytest.raises(ValueError, match="unknown target 'camera'"):
        scope_of('LS850').diagnostics.send_diagnostic_command('camera', 'INFO')
