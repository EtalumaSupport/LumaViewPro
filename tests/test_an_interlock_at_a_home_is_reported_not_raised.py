# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A home the stage's interlock refuses is reported where it was asked for, as no board is.

The startup home and the support report's homing test answered a refused
home only when the refusal was ``'not_connected'``, and re-raised every
other as a caller's defect. A stage whose lid is open or whose power is off
refuses the home for the hardware's state, which is the person's to fix at
the scope: bring-up shows it once and skips the turret move, and the report
records it against the axis, as both do for a missing motor controller.
"""

from __future__ import annotations

import pytest

from _lumascope.drivers.exceptions import MotionInterlockError
from _lumascope.lib.stage_interlock import REFUSED_BEFORE_MOTION
from _lumascope.modules.exceptions import HardwareCommandRefusedError
from _lumascope.modules.notification_center import Severity
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.tech_support_report import TechSupportReport
from tests.scope_fakes import home_sim_scope, stand_in_startup_motion
from tests.settings_fixtures import complete_settings

REASONS = {
    'lid_open': (
        'Lid Open',
        "The microscope's lid is open. Please close it to move or home the stage.",
    ),
    'stage_unpowered': (
        'No Stage Power',
        "The stage has no power. Please check the stage's power supply, then home.",
    ),
}


@pytest.fixture
def session(tmp_path):
    s = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path), microscope='LS850T'), simulate=True
    )
    try:
        yield s
    finally:
        s.shutdown()


# parametrize-justified: each reason runs its own session's bring-up
@pytest.mark.parametrize('reason', sorted(REASONS))
def test_bring_up_shows_it_once_and_leaves_the_turret_alone(
    session, centre_posts, reason, monkeypatch
):
    turret = []

    def refused(axis):
        raise HardwareCommandRefusedError(REFUSED_BEFORE_MOTION[reason], 'home')

    stand_in_startup_motion(monkeypatch, session, home=refused, turret=turret.append)
    session.startup_motion()

    title, words = REASONS[reason]
    shown = [n for n in centre_posts if n.severity.level >= Severity.INFO.level]
    assert [(n.severity, n.title, n.detail) for n in shown] == [(Severity.WARNING, title, words)]
    assert turret == []


# parametrize-justified: each reason runs its own homing test on its own session
@pytest.mark.parametrize('reason', sorted(REASONS))
def test_the_report_records_it_against_the_axis(session, monkeypatch, reason):
    home_sim_scope(session.scope)

    def refused():
        raise MotionInterlockError(reason, moved=False, stopped=False)

    monkeypatch.setattr(session.scope._motion_driver, 'zhome', refused)

    result = TechSupportReport(session).diag.run_homing_test()

    assert result['passed'] is False
    assert result['axes']['Z']['status'] == 'FAIL'
    assert result['axes']['Z']['home_response'] == f'Error: {REASONS[reason][1]}'
