# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A startup home that fails is reported once, and the turret is left alone.

Bring-up waits on the home. When it raises -- the homing fault, or no
motor controller -- bring-up is where that outcome's flight ends, so it
reports it once and skips the turret move, which would be an absolute move
against the reference the home failed to establish. Any other refusal is
not bring-up's to answer and reaches its caller.
"""

from __future__ import annotations

import pytest

from _lumascope.modules.exceptions import HardwareCommandRefusedError, HomingFaultError, MissingPart
from _lumascope.modules.scope_parts import Part
from _lumascope.modules.notification_center import Severity
from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import stand_in_startup_motion
from tests.settings_fixtures import complete_settings


@pytest.fixture
def session(tmp_path):
    s = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    try:
        yield s
    finally:
        s.shutdown()


def _raises(exc):
    def _home(axis):
        raise exc

    return _home


def test_a_homing_fault_is_shown_once_and_the_turret_is_not_moved(
    session, centre_posts, monkeypatch
):
    turret = []
    fault = HomingFaultError('ALL', 'driver_failed', ('X', 'Y', 'Z', 'T'))
    stand_in_startup_motion(monkeypatch, session, home=_raises(fault), turret=turret.append)
    session.startup_motion()

    assert [(n.severity, n.title, n.detail) for n in centre_posts] == [
        (
            Severity.ERROR,
            'Motor Command Failed',
            'Homing encountered an error: X, Y, Z, T have no known position. '
            'Please home the microscope again.',
        )
    ]
    assert turret == []


def test_no_motor_controller_is_shown_once_as_not_connected(session, centre_posts, monkeypatch):
    turret = []
    refusal = HardwareCommandRefusedError('not_connected', 'home', missing=MissingPart(Part.MOTOR))
    stand_in_startup_motion(monkeypatch, session, home=_raises(refusal), turret=turret.append)
    session.startup_motion()

    assert [(n.severity, n.title) for n in centre_posts] == [(Severity.WARNING, 'Not Connected')]
    assert turret == []


def test_a_busy_refusal_reaches_the_caller(session, centre_posts, monkeypatch):
    refusal = HardwareCommandRefusedError('scope_held', 'home', 'protocol')
    stand_in_startup_motion(monkeypatch, session, home=_raises(refusal), turret=lambda slot: None)

    with pytest.raises(HardwareCommandRefusedError) as raised:
        session.startup_motion()

    assert raised.value is refusal
