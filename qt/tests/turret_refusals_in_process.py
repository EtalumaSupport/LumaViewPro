# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A turret gesture the API refuses is one warning in the Motion panel's window, and the panel shows what the API says.

Each check brings up its own simulated LS850T, since the first needs a
turret in no known slot, which a home would end. The module enters an
installation at import, so it runs in a pytest process of its own, started
by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(microscope='LS850T', prefix='lvp_qt_turret_refusals_')
testing.enter(_INSTALLATION)

import contextlib  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from qt.tests.in_process import (  # noqa: E402
    box_window,
    drain_redraws,
    panel_context,
    pump_until,
)


@pytest.fixture(scope='module', autouse=True)
def installation_removed():
    yield
    _INSTALLATION.remove()


@contextlib.contextmanager
def _motion_panel(*, homed: bool):
    """The Motion panel over a session of its own, and every notice shown since it was built."""
    from _lumascope.modules.notification_center import Severity, notifications
    from _lumascope.modules.scope_session import ScopeSession
    from qt.dispatch import install_ui_dispatcher
    from qt.panels.motion import MotionPanel

    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    shown = []
    with testing.isolated_session(_INSTALLATION, run_startup=homed) as session:
        install_ui_dispatcher()
        panel = MotionPanel(panel_context(session))
        panel.redraw()
        notifications.add_listener(shown.append, min_severity=Severity.WARNING)
        try:
            yield app, session, panel, shown
        finally:
            notifications.remove_listener(shown.append)
            panel.close_panel()
            drain_redraws(app)
            ScopeSession.set_ui_dispatcher(None)


def _warned_once(shown, reason: str) -> None:
    from _lumascope.modules.notification_center import Severity

    assert [(n.severity, n.reason) for n in shown] == [(Severity.WARNING, reason)]


def test_resetting_the_objective_of_an_unknown_slot_is_one_warning_and_clears_none():
    with _motion_panel(homed=False) as (app, session, panel, shown):
        before = dict(session.turret_objectives)
        panel._reset_turret_objective()
        pump_until(app, lambda: bool(shown))
        drain_redraws(app)
        _warned_once(shown, 'slot_unknown')
        assert shown[0].title == 'Objective Unknown'
        assert session.turret_objectives == before


def test_a_slot_pressed_under_remote_control_is_one_warning_and_the_turret_stays():
    with _motion_panel(homed=True) as (app, session, panel, shown):
        here = session.scope.motion.turret_status.slot
        session.take_control('a test client')
        try:
            panel._turret_pressed(here % 4 + 1)
            pump_until(app, lambda: bool(shown))
            drain_redraws(app)
        finally:
            session.take_back_control()
        _warned_once(shown, 'control_session_held')
        assert session.scope.motion.turret_status.slot == here


def test_an_answer_refused_while_the_scope_is_held_is_one_warning_and_the_question_still_settles():
    from qt.objective_question import ObjectiveAsker

    with _motion_panel(homed=True) as (app, session, _panel, shown):
        slot = session.scope.motion.turret_status.slot
        before = dict(session.turret_objectives)
        asker = ObjectiveAsker(session, box_window())
        settled = []
        try:
            with session.diagnostic_claim():
                asker._apply('4x Oly', slot, lambda: settled.append(True))
                drain_redraws(app)
            _warned_once(shown, 'scope_held')
            assert settled == [True]
            assert session.turret_objectives == before
        finally:
            asker.release()
