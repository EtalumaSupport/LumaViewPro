# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Each board's identity is a record, as it reported it at connect, None where unknown.

``motor_info`` and ``led_info`` answered bare dicts whose unknowns
were an empty string, ``'unknown'`` or ``'FX2-Classic'``: a model that could
be read as a model, a serial number stamped into every saved image. They
answer ``MotorBoardInfo`` and ``LedBoardInfo``, every unknown None, and the
LED answer leaves whether a board is connected to ``led_connected``. Each
board's command set is a member of its own set, ``MotorCommandSet`` and
``LedCommandSet``. A 5.0 motor board's record also carries what its
``INFO`` stated of itself (its build, its chip, why it last started, its
motor drivers' health), each None on the field firmware.
"""

from __future__ import annotations

import re

import pytest

from _lumascope.drivers.firmware_packages import MOTOR_BUILD, read_package
from _lumascope.modules.lumascope_api.diagnostics import (
    LedBoardInfo,
    LedCommandSet,
    MotorBoardInfo,
    MotorCommandSet,
)
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings


@pytest.fixture
def session(tmp_path):
    s = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path / 'live'), microscope='LS850T'), simulate=True
    )
    yield s
    s.shutdown()


def test_a_connected_board_reports_its_identity(session):
    motor = session.scope.diagnostics.motor_info
    assert motor == MotorBoardInfo(
        model='LS850T',
        serial_number='SIM-001',
        firmware_version='2.0.1',
        firmware_date=None,
        command_set=MotorCommandSet.TEXT,
        build=None,
        uid=None,
        reset_cause=None,
        drivers=None,
    )
    led = session.scope.diagnostics.led_info
    assert led == LedBoardInfo(
        firmware_version='2.0.1',
        firmware_date=None,
        command_set=LedCommandSet.LEGACY,
        build=None,
        uid=None,
        reset_cause=None,
        calibrated=None,
    )
    assert (type(motor.command_set), type(led.command_set)) == (MotorCommandSet, LedCommandSet)


def test_the_identity_is_served_from_what_the_board_reported_at_connect(session):
    # It is read for every saved frame's metadata; a FULLINFO here would put
    # a serial round trip on every capture.
    driver = session.scope._motion_driver
    asked = []
    real_exchange = driver.exchange_command

    def exchange(command, *args, **kwargs):
        if command == 'FULLINFO':
            asked.append(command)
        return real_exchange(command, *args, **kwargs)

    driver.exchange_command = exchange
    assert session.scope.diagnostics.motor_info.serial_number == 'SIM-001'
    assert asked == []


@pytest.mark.slow
def test_with_no_motor_board_every_field_is_unknown(tmp_path):
    # An LS620 runs the null motor board.
    s = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path / 'live'), microscope='LS620'), simulate=True
    )
    try:
        assert s.scope.diagnostics.motor_info == MotorBoardInfo(*[None] * 9)
    finally:
        s.shutdown()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_5_0_board_reports_what_its_info_stated_of_itself(tmp_path):
    s = ScopeSession.create(
        complete_settings(
            live_folder=str(tmp_path / 'live'),
            microscope='LS850',
            simulator_tier='firmware',
            simulator_firmware='5.0',
        ),
        simulate=True,
    )
    try:
        motor = s.scope.diagnostics.motor_info
    finally:
        s.shutdown()
    assert (motor.firmware_version, motor.build, motor.reset_cause) == (
        '5.0.0',
        read_package(MOTOR_BUILD).build,
        'power',
    )
    # Every axis the board drives, T, which this unit lacks, among them.
    assert {axis: str(driver) for axis, driver in motor.drivers.items()} == dict.fromkeys(
        'XYZT', 'ok'
    )
    assert re.fullmatch('[0-9a-f]{16}', motor.uid)


def test_with_no_led_board_every_field_is_unknown(session, monkeypatch):
    monkeypatch.setattr(session.scope._led_driver, 'is_connected', lambda: False)
    assert session.scope.diagnostics.led_info == LedBoardInfo(*[None] * 7)
