# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""During a recording the channel panel and the protocol editor are locked, and Object Analysis is not: Kivy's two locks.

Kivy greys its whole channel panel and its protocol editing surface while
the controls are locked (``controls_locked``: a run holding the scope, or a
recording), and Object Analysis only while a run holds the scope
(``run_lockout``). A press on a channel button and on a protocol field
during a recording changes nothing; Object Analysis stays live; once the
recording ends, the panel and the editor are live again.

The module enters an installation at import, so it runs in a pytest
process of its own, started by ``test_controls_lock``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_lock_')
testing.enter(_INSTALLATION)

import concurrent.futures  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget  # noqa: E402

from qt.dispatch import install_ui_dispatcher  # noqa: E402
from qt.tests.in_process import panel_context, pump_until  # noqa: E402


@pytest.fixture(scope='module')
def session():
    installation = _INSTALLATION
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    from _lumascope.modules.scope_session import ScopeSession

    try:
        with testing.isolated_session(installation) as session:
            install_ui_dispatcher()
            try:
                yield app, session
            finally:
                ScopeSession.set_ui_dispatcher(None)
    finally:
        installation.remove()


def _press(app, root, widget, inside: QPoint | None = None) -> None:
    point = widget.mapTo(root, widget.rect().center() if inside is None else inside)
    QTest.mouseClick(
        root.windowHandle(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point
    )
    app.processEvents()


def test_a_recording_locks_the_channel_panel_and_the_protocol_editor_and_not_object_analysis(
    session,
):
    app, session = session
    from qt.panels.illumination import IlluminationPanel
    from qt.panels.post_processing_cell_count import CellCountPanel
    from qt.panels.protocol import ProtocolPanel

    root = QWidget()
    layout = QVBoxLayout(root)
    channels = IlluminationPanel(panel_context(session))
    protocol = ProtocolPanel(panel_context(session))
    counting = CellCountPanel(panel_context(session))
    for panel in (channels, protocol, counting):
        layout.addWidget(panel)
    root.resize(700, 2400)
    root.show()
    QTest.qWaitForWindowExposed(root)
    recording = session.manual_recording
    try:
        shown = session.shown_channel.channel
        other = next(
            button
            for button in channels._channel_buttons.buttons()
            if channels._channel_keys[channels._channel_buttons.id(button)] != shown
        )
        period_before = protocol.protocol.period_s

        # The start waits on the encoder and the disk, off the UI thread as the Record button sends it.
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            pool.submit(recording.start).result(timeout=30)
        pump_until(app, lambda: session.controls_lock.controls_locked)
        pump_until(app, lambda: not channels.isEnabled())

        _press(app, root, other)
        _press(app, root, protocol.period)
        QTest.keyClick(root.windowHandle(), Qt.Key.Key_9)
        app.processEvents()

        assert session.shown_channel.channel == shown
        assert not protocol.period.hasFocus()
        assert not protocol.save_button.isEnabled()
        assert protocol.protocol.period_s == period_before
        assert counting._controls.isEnabled()

        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            pool.submit(recording.stop).result(timeout=60)
        pump_until(app, lambda: not session.controls_lock.controls_locked, 60)
        pump_until(app, lambda: channels.isEnabled() and protocol.period.isEnabled())
    finally:
        if recording.is_recording:
            recording.stop()
        # Each panel stops hearing the session before its widgets go.
        for panel in (channels, protocol, counting):
            panel.close_panel()
        root.close()


def test_a_control_session_held_is_recorded_on_each_run_button(session, monkeypatch):
    """The run buttons' record carries whether the scope is held, and a change of it alone is recorded.

    A held control session holds the scope for every caller, so each run
    button is drawn held, its words unchanged; Kivy's record names the
    change, and so must Qt's.
    """
    _app, session = session
    from _lumascope.modules import gui_logger
    from qt.panels.protocol import ProtocolPanel

    recorded: list[tuple[str, str]] = []
    real = gui_logger.display

    def display(name, value, *args, **kwargs):
        recorded.append((name, str(value)))
        return real(name, value, *args, **kwargs)

    monkeypatch.setattr(gui_logger, 'display', display)
    protocol = ProtocolPanel(panel_context(session))
    try:
        session.take_control('a test client')
        try:
            protocol.runs.redraw()
            held = [value for name, value in recorded if name == 'RUN_BUTTON_SCAN']
        finally:
            session.take_back_control()
        protocol.runs.redraw()
        freed = [value for name, value in recorded if name == 'RUN_BUTTON_SCAN']
        assert held[-1] == 'Run One Scan held=True'
        assert freed[-1] == 'Run One Scan held=False'
    finally:
        protocol.close_panel()
