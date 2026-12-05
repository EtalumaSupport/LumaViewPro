# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window's objective question is Kivy's: one modal box, Cancel, folding, and Kivy's triggers.

Each check runs over a simulated LS850T, whose four turret slots carry no
assignment in the shipped template, so the question is owed wherever the
turret stops. A box is answered by its own buttons. The module enters an
installation at import, so it runs in a pytest process of its own, started
by ``test_objective_question``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(microscope='LS850T', prefix='lvp_qt_objective_')
testing.enter(_INSTALLATION)

import threading  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from qt.dispatch import install_ui_dispatcher  # noqa: E402
from qt.tests.in_process import pump_until  # noqa: E402


@pytest.fixture(scope='module')
def started():
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    from _lumascope.modules.scope_session import ScopeSession

    try:
        with testing.isolated_session(_INSTALLATION) as session:
            install_ui_dispatcher()
            try:
                yield app, session
            finally:
                ScopeSession.set_ui_dispatcher(None)
    finally:
        _INSTALLATION.remove()


@pytest.fixture
def asker(started):
    """The window's question over the session, a slot owed: the turret's slot unassigned again.

    Built with nothing owed, since it asks once as it starts listening, as
    Kivy's run-state listener does.
    """
    app, session = started
    from qt.objective_question import ObjectiveAsker

    owed = session.objective_question
    if owed is not None:
        session.confirm_objective(owed.proposed, slot=owed.turret_slot)
    made = ObjectiveAsker(session, None)
    app.processEvents()
    assert made._box is None
    session.clear_current_turret_objective()
    yield made
    made.release()
    app.processEvents()


def _box(asker):
    return asker._box


def test_an_owed_question_is_one_modal_box_with_no_close_and_cancel_runs_the_continuation_once(
    started, asker
):
    app, session = started
    resolved = []

    asker.ask(on_resolved=lambda: resolved.append('first'))
    box = _box(asker)
    assert box is not None and resolved == []
    assert box.windowModality() == Qt.WindowModality.ApplicationModal
    assert not box.windowFlags() & Qt.WindowType.WindowCloseButtonHint
    from PySide6.QtWidgets import QPushButton

    assert [b.text() for b in box.findChildren(QPushButton)] == ['Cancel', 'Confirm']

    # A second request while it is open folds into it: no second box.
    asker.ask(on_resolved=lambda: resolved.append('second'))
    asker.ask_to_assign()
    assert _box(asker) is box

    box.findChildren(QPushButton)[0].click()
    app.processEvents()
    assert _box(asker) is None
    assert sorted(resolved) == ['first', 'second']
    assert session.objective_question is not None  # still owed: Cancel answers nothing


def test_a_confirm_assigns_the_slot_the_box_named_and_runs_the_continuation(started, asker):
    app, session = started
    from PySide6.QtWidgets import QComboBox, QPushButton

    slot = session.scope.motion.turret_status.slot
    resolved = []
    asker.ask(on_resolved=lambda: resolved.append(True))
    box = _box(asker)
    choices = box.findChild(QComboBox)
    # The makers head their objectives and are no choice.
    model = choices.model()
    headers = [
        model.item(row).text()
        for row in range(model.rowCount())
        if not model.item(row).flags() & Qt.ItemFlag.ItemIsEnabled
    ]
    makers = {session.scope.objective(o).manufacturer for o in session.objective_question.choices}
    assert set(headers) == makers
    proposed = choices.currentData(Qt.ItemDataRole.UserRole)

    box.findChildren(QPushButton)[1].click()
    app.processEvents()
    assert resolved == [True]
    assert session.scope.runtime_state.turret_config()[slot] == proposed
    assert session.objective_question is None and _box(asker) is None


def test_a_raising_read_is_reported_once_unasked_and_the_continuation_runs_once(
    started, asker, monkeypatch
):
    app, _session = started
    from _lumascope.modules.notification_center import Severity, notifications
    from _lumascope.modules.scope_session import ObjectiveUnknownError, ScopeSession

    heard = []
    notifications.add_listener(heard.append, min_severity=Severity.DEBUG)

    # A stand-in by design: the simulator's fast motor board cannot leave the
    # turret unhomed after the start, so the slot-unknown read is raised here.
    def unknown(self):
        raise ObjectiveUnknownError('slot_unknown')

    monkeypatch.setattr(ScopeSession, 'objective_question', property(unknown))
    resolved = []
    try:
        asker.ask(on_resolved=lambda: resolved.append(True))
        app.processEvents()
    finally:
        notifications.remove_listener(heard.append)
    assert resolved == [True] and _box(asker) is None
    (post,) = [n for n in heard if n.category == 'UI:OBJECTIVE_QUESTION']
    assert post.solicited is False


def _panel(session, asker, panel_class):
    from qt.dispatch import QtScheduler
    from qt.panels import PanelContext
    from qt.panels.motion_stage_map import StageMap
    from qt.tests.in_process import LiveViewStandIn

    return panel_class(
        PanelContext(
            session=session,
            live_view=LiveViewStandIn(),
            scheduler=QtScheduler(),
            objective=asker,
            stage_map=StageMap(session, protocol=lambda: None),
            open_channel_panel=lambda: None,
            protocol_editor=lambda: None,
        )
    )


def test_a_full_home_asks_and_a_scripted_turret_move_asks_nothing(started, asker):
    app, session = started
    from qt.panels.motion import MotionPanel

    panel = _panel(session, asker, MotionPanel)
    try:
        # A turret move nobody pressed in this window (a script, REST): the
        # listener redraws, and asks nothing.
        motion = session.scope.motion
        here = motion.turret_status.slot
        script = threading.Thread(target=motion.move_turret, args=(1 if here != 1 else 2,))
        script.start()
        pump_until(app, lambda: not script.is_alive(), 60)
        session.clear_current_turret_objective()
        # The listener's redraw is posted: pumped until the panel has drawn it.
        pump_until(app, lambda: panel._turret_buttons[motion.turret_status.slot].isChecked(), 10)
        app.processEvents()
        assert _box(asker) is None

        panel._home('ALL', 'HOME_XY')
        pump_until(app, lambda: _box(asker) is not None, 60)
    finally:
        panel.close_panel()


def test_a_run_state_edge_asks(started, asker):
    app, session = started
    session.notify_run_state()
    pump_until(app, lambda: _box(asker) is not None, 10)


def test_a_go_to_step_on_a_turreted_scope_asks(started, asker):
    app, session = started
    from qt.panels.protocol import ProtocolPanel

    from _lumascope.modules.notification_center import Severity, notifications

    heard = []
    notifications.add_listener(heard.append, min_severity=Severity.DEBUG)
    panel = _panel(session, asker, ProtocolPanel)
    try:
        # New needs the objective in the light path and a channel that
        # acquires; built with them, its own first go-to asks nothing owed.
        from _lumascope.modules.acquire_mode import AcquireMode

        session.set_channel_settings('BF', acquire=AcquireMode.IMAGE)
        owed = session.objective_question
        session.confirm_objective(owed.proposed, slot=owed.turret_slot)
        panel._new()
        try:
            pump_until(app, lambda: panel.protocol.num_steps > 0 and panel.curr_step == 0, 60)
        except AssertionError:
            raise AssertionError(
                [panel.protocol.num_steps, panel.curr_step]
                + [(n.category, n.message) for n in heard]
            ) from None
        assert _box(asker) is None

        session.clear_current_turret_objective()
        panel.go_to_step(0)
        try:
            pump_until(app, lambda: _box(asker) is not None, 60)
        except AssertionError:
            raise AssertionError([(n.category, n.message) for n in heard]) from None
    finally:
        notifications.remove_listener(heard.append)
        panel.close_panel()
