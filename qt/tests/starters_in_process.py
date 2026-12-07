# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A start button pressed straight off a refused edit starts nothing: it would run on the value the person just tried to change.

Each starter (Capture, Composite, Record, Autofocus, Run One Scan, Run Full
Protocol, the Z-stack's Acquire, Save) is pressed twice through the window,
as a real mouse presses it: once with no edit left, where its press sends
its request, and once straight after typing a refused interval into the
Protocol panel, where it must not. A press's request is read where the panel
hands it to ``gui_request``, on the UI thread, at the press: the API call it
leads to runs later, on the worker. Input goes through QTest's ``QWindow`` overloads,
which reach the window's input count; the ``QWidget`` overloads do not.

The API members the starters call are spies that raise: a stand-in by
design, since the subject is whether the panel sends the request, not the
work the API would do. The module enters an installation at import,
so it runs in a pytest process of its own, started by ``test_starters``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_starters_')
testing.enter(_INSTALLATION)

import dataclasses  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QHBoxLayout, QWidget  # noqa: E402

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


class _Spied:
    """The API members the starters call, each recording its call and raising."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def member(self, name: str):
        def called(*args, **kwargs):
            self.calls.append(name)
            raise RuntimeError(f'{name}: a spy, not the API')

        return called

    def runner(self):
        names = (
            'start_composite',
            'start_autofocus',
            'start_single_scan',
            'start_protocol',
            'start_zstack',
            'start_autofocus_all_steps',
        )
        return type('SpiedRunner', (), {name: staticmethod(self.member(name)) for name in names})()


def test_every_starter_pressed_off_a_refused_edit_starts_nothing(session, monkeypatch, tmp_path):
    app, session = session
    from qt.panels.capture import CapturePanel
    from qt.panels.motion_autofocus import AUTOFOCUS, FIND_FOCUS, FocusButton
    from qt.panels.motion_zstack import ZStack
    from qt.panels.protocol import ProtocolPanel

    root = QWidget()
    layout = QHBoxLayout(root)
    capture = CapturePanel(panel_context(session))
    protocol = ProtocolPanel(panel_context(session))
    # Objective Control's two focus buttons and its z-stack, the starters outside these two panels.
    autofocus = FocusButton(panel_context(session), AUTOFOCUS)
    find_focus = FocusButton(panel_context(session), FIND_FOCUS)
    # The z-stack reads the protocol section's engineering switch through its editor.
    zstack = ZStack(dataclasses.replace(panel_context(session), protocol_editor=lambda: protocol))
    layout.addWidget(capture)
    layout.addWidget(autofocus)
    layout.addWidget(find_focus)
    layout.addWidget(zstack)
    layout.addWidget(protocol)
    # The protocol section's run footer, placed beside it as the window places it under it.
    layout.addWidget(protocol.sections()[0].footer)
    root.resize(1400, 1600)
    root.show()
    QTest.qWaitForWindowExposed(root)
    window = root.windowHandle()

    # Saved once for real, so Save writes to the protocol's file without asking for one.
    protocol.save(str(tmp_path / 'starters.tsv'))
    pump_until(app, lambda: protocol.protocol.file_path is not None)

    from _lumascope.modules import gui_request

    sent: list[str] = []
    for routine in ('submit_reported', 'run_reported'):
        real = getattr(gui_request, routine)

        def sending(call, redraw, label, *args, real=real, **kwargs):
            sent.append(label)
            return real(call, redraw, label, *args, **kwargs)

        monkeypatch.setattr(gui_request, routine, sending)

    spied = _Spied()
    monkeypatch.setattr(session.manual_capture, 'start_save_still', spied.member('still'))
    monkeypatch.setattr(session.manual_recording, 'start', spied.member('record'))
    monkeypatch.setattr(session, 'protocol_runner', spied.runner())
    monkeypatch.setattr(session, 'save_protocol', spied.member('save'))

    starters = {
        'LIVE_CAPTURE': capture._capture,
        'COMPOSITE_CAPTURE': capture._composite,
        'RECORD': capture._record,
        'AUTOFOCUS': autofocus,
        'FIND_FOCUS': find_focus,
        'PROTOCOL_SCAN': protocol.runs._buttons['scan'],
        'PROTOCOL_RUN': protocol.runs._buttons['protocol'],
        'ZSTACK': zstack.acquire,
        'SAVE_PROTOCOL': protocol.save_button,
    }

    def press(widget) -> None:
        point = widget.mapTo(root, widget.rect().center())
        QTest.mouseClick(window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
        app.processEvents()

    def refuse_an_edit() -> None:
        field = protocol.period
        field.setFocus(Qt.FocusReason.MouseFocusReason)
        app.processEvents()
        field.selectAll()
        QTest.keyClicks(field, '-1')
        app.processEvents()

    try:
        not_reached = []
        started_anyway = []
        for label, button in starters.items():
            if not (button.isVisible() and button.isEnabled()):
                not_reached.append(label)
                continue
            # The instrument on a known positive: with no edit left, the press sends its request.
            press(button)
            if label not in sent:
                not_reached.append(label)
                continue
            sent_before = sent.count(label)
            pump_until(app, lambda button=button: button.isEnabled())

            refuse_an_edit()
            press(button)
            if sent.count(label) != sent_before:
                started_anyway.append(label)
        assert not_reached == []
        assert started_anyway == []
    finally:
        autofocus.release()
        find_focus.release()
        zstack.close_section()
        root.close()
