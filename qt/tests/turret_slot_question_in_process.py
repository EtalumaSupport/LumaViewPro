# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The protocol panel's Turret Slot box asks the Session's question in the Session's words.

A protocol is opened whose step was made at a slot that now holds another
objective: the box shows ``TurretSlotQuestion.message`` as the Session
reads it, and a slot chosen there points the step at it, leaving nothing
asked. The scope is a simulated LS850T, which has a turret. The module
enters an installation at import, so it runs in a pytest process of its
own, started by ``test_turret_slot_question``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(microscope='LS850T', prefix='lvp_qt_turret_slot_')
testing.enter(_INSTALLATION)

import threading  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from qt.dispatch import install_ui_dispatcher  # noqa: E402
from qt.tests.in_process import box_window, panel_context, pump_until  # noqa: E402

DOUBLED = '10x Oly'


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


def _turret_slot_box():
    shown = [
        widget
        for widget in QApplication.allWidgets()
        if isinstance(widget, QMessageBox) and widget.isVisible() and widget.text() == 'Turret Slot'
    ]
    return shown[0] if shown else None


def test_the_box_asks_in_the_sessions_words_and_a_slot_chosen_there_is_the_steps(started):
    app, session = started
    from _lumascope.modules import config_helpers
    from _lumascope.modules.acquire_mode import AcquireMode
    from qt.panels.protocol import ProtocolPanel

    path = _INSTALLATION.live_folder / 'turret_slots.tsv'

    def made_elsewhere() -> None:
        """A step at slot 1 and one at slot 2, both holding one objective, saved; then slot 2 another's."""
        for layer in config_helpers.get_channel_configs(session.settings):
            session.set_channel_settings(
                layer, acquire=AcquireMode.IMAGE if layer == 'BF' else None
            )
        session.assign_turret_objective(1, DOUBLED)
        session.assign_turret_objective(2, DOUBLED)
        protocol = session.create_empty_protocol()
        for slot in (1, 2):
            session.scope.motion.move_turret(slot)
            session.add_step(protocol, after_step_index=protocol.num_steps - 1)
        protocol.to_file(path)
        session.assign_turret_objective(2, '20x Oly')

    # Off the window's thread, as a script would make it: a turret move waits on the stage.
    thread = threading.Thread(target=made_elsewhere)
    thread.start()
    thread.join(60)
    assert not thread.is_alive() and path.exists()

    panel = ProtocolPanel(panel_context(session))
    # Its question is held inside the panel's window, as the main window holds it.
    box_window(panel)
    try:
        panel.load(str(path), navigate=False)
        pump_until(app, lambda: _turret_slot_box() is not None)
        box = _turret_slot_box()
        (question,) = session.turret_slot_questions(panel.protocol)
        # Headed by its title; the question beneath it (``qt.questions.headed``).
        assert box.informativeText() == question.message
        assert box.informativeText().startswith(f'Step 2 uses {DOUBLED}.')
        assert [button.text() for button in box.buttons()] == ['Slot 1', 'Not Now']

        next(button for button in box.buttons() if button.text() == 'Slot 1').click()
        pump_until(app, lambda: session.turret_slot_questions(panel.protocol) == [])
        assert _turret_slot_box() is None
    finally:
        panel.close_panel()
