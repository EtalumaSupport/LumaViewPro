# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A motor board bring-up recorded as missing is not homed at startup.

Bring-up reports the missing motor once, in its own report (the motor
controller's own notice, or the one notice when nothing came up). Startup motion that
then homed it anyway had the home refused as "not connected" and showed
that as a second popup for the same missing board, and logged the
skipped turret move at ERROR. The startup sequence reads the record and
issues no motion instead.
"""

from __future__ import annotations

import pytest

from _lumascope.drivers.registry import DriverFallback, _NoLiveDriverError
from _lumascope.drivers.simulated_motorboard import SimulatedMotorBoard
from _lumascope.modules.exceptions import (
    HardwareCommandRefusedError,
    MotorBoardUnavailableError,
    NoHardwareDetectedNotice,
)
from _lumascope.modules.axes import HomeTarget
from _lumascope.modules.notification_center import OutcomeKind
from tests.motorconfig_fixtures import SHIPPED_MOTOR_DEFAULTS
from tests.scope_fakes import stand_in_startup_motion
from tests.test_bring_up_is_a_record import _bring_up


_NOT_DETECTED = DriverFallback('not_detected', ('MotorBoard',))


@pytest.mark.parametrize(
    ('others', 'report'),
    [
        pytest.param(
            {},
            (OutcomeKind.FAULT, MotorBoardUnavailableError.titles['not_detected']),
            id='only-the-motor',
        ),
        pytest.param(
            {
                'led': DriverFallback('not_detected', ('LEDBoard',)),
                'camera': _NoLiveDriverError(
                    'camera', DriverFallback('not_detected', ('PylonCamera',))
                ),
            },
            (OutcomeKind.NOTICE, NoHardwareDetectedNotice.title),
            id='no-hardware',
        ),
    ],
)
def test_a_missing_motor_is_reported_once_and_never_homed(
    monkeypatch, tmp_path, centre_posts, others, report
):
    session = _bring_up(monkeypatch, tmp_path, motor=_NOT_DETECTED, microscope='LS850T', **others)
    homed, turret = [], []

    def _home(axis):
        # What the motion API answers for a board that is not there.
        homed.append(axis)
        raise HardwareCommandRefusedError('not_connected', 'home')

    stand_in_startup_motion(monkeypatch, session, home=_home, turret=turret.append)
    try:
        session.startup_motion()
        # Read at the startup's end: the close then answers the session's own
        # background reads still queued (the camera adapter's, under load) as
        # not done, which is the close's outcome, not the missing motor's.
        told = [(n.kind, n.title) for n in centre_posts]
    finally:
        session.shutdown()
        session.scope.disconnect()

    assert (homed, turret) == ([], [])
    assert told == [report]


def test_a_motor_that_came_up_is_homed(monkeypatch, tmp_path, centre_posts):
    motor = SimulatedMotorBoard(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS)
    session = _bring_up(monkeypatch, tmp_path, motor=motor, microscope='LS850T')
    homed = []
    stand_in_startup_motion(monkeypatch, session, home=homed.append, turret=lambda slot: None)
    try:
        session.startup_motion()
    finally:
        session.shutdown()
        session.scope.disconnect()

    assert homed == [HomeTarget.ALL]
    assert type(homed[0]) is HomeTarget
