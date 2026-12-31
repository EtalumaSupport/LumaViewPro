# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The support report on a motor board with no text command channel.

Every motor section of the report sent the board the EL-0940 field
firmware's text commands, so a board without them -- the LS720's TMCM-6110,
which speaks binary datagrams, and the 5.0 board, which speaks its own
language -- had every section written "not applicable", the 5.0 board's
among them though its firmware answers them. Now each section asks the API
by capability: what the board answers is written, a read the board does
not offer is stated in its refusal's own sentence, and only the field
firmware's own text (FULLINFO, the latency loop's INFO) is not applicable.
No text is sent to either board.
"""

import json
import re

import pytest

from _lumascope.drivers.simulated_motorboard import SimulatedMotorBoard
from _lumascope.lib.fans import FanSpeed
from _lumascope.modules.exceptions import MissingPart
from _lumascope.modules.lumascope_api.diagnostics import MotorCommandSet
from _lumascope.modules.lumascope_api.simulation import SimulatedScope
from _lumascope.modules.scope_parts import Part
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.tech_support_report import (
    NO_MOTOR_TEXT,
    TMC5072_DIAG_REGISTERS,
    TechSupportReport,
)
from tests.settings_fixtures import complete_settings


def _session(tmp_path, **settings):
    return ScopeSession.create(
        complete_settings(live_folder=str(tmp_path / 'live'), **settings), simulate=True
    )


@pytest.fixture
def session(tmp_path):
    session = _session(tmp_path, microscope='LS850')
    yield session
    session.shutdown()
    session.scope.disconnect()


def _text_sent(monkeypatch, session):
    """The motor text the report sends through the diagnostic channel, recorded."""
    diagnostics = session.scope.diagnostics
    sent = []
    for name in ('send_diagnostic_command', 'send_diagnostic_command_multiline'):
        send = getattr(diagnostics, name)

        def record(target, command, _send=send, **kwargs):
            if target == 'motor':
                sent.append(command)
            return _send(target, command, **kwargs)

        monkeypatch.setattr(diagnostics, name, record)
    return sent


def _report(session, tmp_path):
    out = tmp_path / 'report'
    out.mkdir()
    TechSupportReport(session=session)._run_scope_steps(
        out, lambda pct, msg: None, include_bw=False
    )
    return out


def _lacks(part):
    """The sentence the API refuses a read for ``part`` in, which the report states."""
    return MissingPart(part).sentence


class TestTheMotorInfoNamesTheCommandSet:
    def test_a_text_board_names_its_set(self, session):
        assert session.scope.diagnostics.motor_info.command_set == MotorCommandSet.TEXT

    def test_a_board_without_text_names_none(self, session, monkeypatch):
        monkeypatch.setattr(SimulatedMotorBoard, 'takes_text_commands', False)

        assert session.scope.diagnostics.motor_info.command_set is None

    def test_no_board_names_none(self, session, monkeypatch):
        monkeypatch.setattr(type(session.scope), 'motor_connected', property(lambda self: False))

        assert session.scope.diagnostics.motor_info.command_set is None


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_5_0_boards_report_carries_every_section_its_firmware_answers(tmp_path, monkeypatch):
    session = _session(
        tmp_path, microscope='LS850', simulator_tier='firmware', simulator_firmware='5.0'
    )
    try:
        session.startup_motion()
        session.scope.motion.set_on_off_fan(FanSpeed.LOW)
        sent = _text_sent(monkeypatch, session)
        # T's driver, which this unit has no motor on, so every section still
        # answers. It shut down after the connect and has recovered, so the
        # first check from here states it and every later one does not.
        session.scope.simulation.fail_motor_driver('T', 'drv_err')
        session.scope.simulation.clear()
        out = _report(session, tmp_path)
        after = session.scope.motion.read_fans()
    finally:
        session.shutdown()
        session.scope.disconnect()

    assert sent == [], f'the report sent a 5.0 board text: {sent}'
    info = (out / 'firmware_info' / 'motor_info.txt').read_text()
    for fact in ('build', 'uid', 'reset_cause'):
        assert re.search(rf'^  {fact}: (?!not stated)\S', info, re.M), (fact, info)
    assert '  drivers: X ok, Y ok, Z ok, T ok\n' in info
    assert 'Motor Controller INFO:' not in info
    assert f'FULLINFO:\n{NO_MOTOR_TEXT}' in info

    status = (out / 'firmware_info' / 'motor_status.txt').read_text()
    assert '\nFans:\n  On/off fan: low\n  PWM fan: 100 %\n' in status, status
    assert (after.on_off_fan, after.pwm_fan_pct) == (FanSpeed.LOW, 100), 'the report set no fan'
    assert '(the fans share one tachometer line)' in status
    assert '\nMotor Driver Check: X ok, Y ok, Z ok, T drv_err\n' in status, status
    positions, drvstat = status.split('\nMotor Driver Status:\n')
    rows = {
        axis: json.loads(row) for axis, row in re.findall(r'^  ([XYZT]): (.*)$', positions, re.M)
    }
    assert set(rows) == {'X', 'Y', 'Z'}, positions
    assert all(row['count_usteps'] == row['target_usteps'] for row in rows.values()), positions
    words = dict(re.findall(r'^  ([XYZT]): (.*)$', drvstat, re.M))
    assert all(re.fullmatch(r'0x[0-9A-F]{8}', words[axis]) for axis in 'XYZ'), drvstat
    assert 'NOT_PRESENT' in words['T'], drvstat

    registers = (out / 'hardware_checks' / 'motor_driver_registers.txt').read_text()
    # Every register the report reads, on both chips, as its word.
    words_read = re.findall(r'^  \w+\s*: 0x[0-9A-F]{8}$', registers, re.M)
    assert len(words_read) == 2 * len(TMC5072_DIAG_REGISTERS), registers

    homing = json.loads((out / 'motion_tests' / 'homing_test.json').read_text())
    assert homing['passed'] is True
    for axis, row in homing['axes'].items():
        assert isinstance(row['actual_after'], int), (axis, row)
        assert row['actual_after'] == row['target_after'], (axis, row)
    latency = (out / 'hardware_checks' / 'serial_latency.txt').read_text()
    assert NO_MOTOR_TEXT in latency.split('--- Motor Controller')[1]


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_5_0_report_with_one_fan_does_not_say_the_tachometer_line_is_shared(tmp_path):
    """With one fan fitted the count is the line's alone, so the report's
    tachometer line carries no shared-line words."""
    session = ScopeSession.create(
        complete_settings(
            live_folder=str(tmp_path / 'live'),
            microscope='LS850',
            simulator_tier='firmware',
            simulator_firmware='5.0',
        ),
        simulate=True,
        simulated_scope=SimulatedScope(motor_fan={'HiLo': 'fitted', 'PWM': 'none'}),
    )
    try:
        out = _report(session, tmp_path)
    finally:
        session.shutdown()
        session.scope.disconnect()

    status = (out / 'firmware_info' / 'motor_status.txt').read_text()
    assert re.search(r'\n  PWM fan: not fitted\n  Tachometer: \d+ rpm\n', status), status


@pytest.mark.slow
def test_an_ls720s_report_states_each_read_its_controller_lacks(tmp_path, monkeypatch):
    # The production TMCM-6110 driver, behind the simulated controller's wire.
    session = _session(tmp_path, microscope='LS720')
    try:
        sent = _text_sent(monkeypatch, session)
        out = _report(session, tmp_path)
    finally:
        session.shutdown()
        session.scope.disconnect()

    assert sent == [], f'the report sent the TMCM-6110 text: {sent}'
    info = (out / 'firmware_info' / 'motor_info.txt').read_text()
    assert f'FULLINFO:\n{NO_MOTOR_TEXT}' in info
    status = (out / 'firmware_info' / 'motor_status.txt').read_text()
    assert status == (
        f'Motor Positions:\n  {_lacks(Part.MOTOR_POSITIONS)}\n'
        f'\nMotor Driver Status:\n  {_lacks(Part.MOTOR_DRIVER_STATUS)}\n'
        f'\nFans:\n  {_lacks(Part.ON_OFF_FAN)}\n'
    )
    registers = (out / 'hardware_checks' / 'motor_driver_registers.txt').read_text()
    assert f'{_lacks(Part.MOTOR_REGISTERS)}\n' in registers
    homing = json.loads((out / 'motion_tests' / 'homing_test.json').read_text())
    assert homing['axes'], homing
    for axis, row in homing['axes'].items():
        assert row['home_response'] == 'OK', axis
        assert row['actual_after'] == row['target_after'] == _lacks(Part.MOTOR_POSITIONS), axis
    latency = (out / 'hardware_checks' / 'serial_latency.txt').read_text()
    assert NO_MOTOR_TEXT in latency.split('--- Motor Controller')[1]


def test_a_text_board_is_still_asked(session, tmp_path):
    out = _report(session, tmp_path)

    assert NO_MOTOR_TEXT not in '\n'.join(p.read_text() for p in out.rglob('*.txt'))
