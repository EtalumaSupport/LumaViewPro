# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The support report's homing test records why a home failed.

A home that fails raises, naming why. The report's homing test is where
that outcome ends, so it records the raised words against the axis and
marks the test failed, instead of the bare "home failed" a bool left it.
"""

from __future__ import annotations

import pytest

from _lumascope.drivers.exceptions import BoardNoReplyError
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.tech_support_report import TechSupportReport
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings


@pytest.fixture
def session(tmp_path):
    s = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path), microscope='LS850T'), simulate=True
    )
    try:
        home_sim_scope(s.scope)
        yield s
    finally:
        s.shutdown()


def test_a_failed_z_home_is_recorded_in_its_own_words(session, monkeypatch):
    def fails():
        raise BoardNoReplyError('no response from motor board')

    monkeypatch.setattr(session.scope._motion_driver, 'zhome', fails)

    result = TechSupportReport(session).diag.run_homing_test()

    assert result['passed'] is False
    assert result['axes']['Z']['status'] == 'FAIL'
    assert result['axes']['Z']['home_response'] == (
        'Error: Z axis homing encountered an error: Z has no known position. '
        'Please home the microscope again.'
    )
    # The full home after it gave every axis a position, so the turret's own
    # home, refused while Z had none, runs and is judged on its own.
    assert result['axes']['T']['status'] == 'OK'


def test_a_turret_home_whose_z_park_failed_is_recorded_as_the_turrets_result(session, monkeypatch):
    move_abs_pos = session.scope._motion_driver.move_abs_pos

    def the_park_fails(axis, pos):
        if (axis, pos) == ('Z', 0):
            raise BoardNoReplyError('no response from motor board')
        move_abs_pos(axis, pos)

    # The turret home's park is the one move to Z's zero: the Z home drives by
    # its own command, and the full home sends Z to its position after home.
    monkeypatch.setattr(session.scope._motion_driver, 'move_abs_pos', the_park_fails)

    result = TechSupportReport(session).diag.run_homing_test()

    assert result['passed'] is False
    assert result['axes']['T']['status'] == 'FAIL'
    assert result['axes']['T']['home_response'].startswith('Error: The Z move did not complete')


def test_the_homing_test_reads_the_axes_where_the_home_left_them(session):
    """The report homes plainly whatever the person's restore setting says:
    it records the axes where the home left them, the turret on slot 1."""
    session.scope.motion.move_turret(3)
    session.set_setting('motion.restore_after_home', True)

    result = TechSupportReport(session).diag.run_homing_test()

    assert result['passed'] is True
    assert session.scope.motion.turret_status.slot == 1
