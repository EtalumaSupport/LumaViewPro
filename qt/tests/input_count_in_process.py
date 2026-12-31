# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""One press is one input, and a press takes the keyboard from the control it leaves, a field committed first: the Qt window's form of Kivy's frame count.

A person types into the Protocol panel's interval and presses something
else. The typed value is the protocol's before the pressed control acts, and
a control pressed in the same input as a refused edit knows of the refusal
(``gui_request.refused_in_this_input``); after Tab, the press is a later
input. Input is sent through QTest's ``QWindow`` overloads, the path a real
mouse takes (the window system, then the window, then the widget): the
``QWidget`` overloads reach no window-level filter, so a check through them
passes while the window is wrong. Typing alone goes to the field itself.

The platform is the process's (``QT_QPA_PLATFORM``, set by
``test_in_process_checks``; unset is the native one). The module enters an
installation at import, so it runs in a pytest process of its own.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_inputs_')
testing.enter(_INSTALLATION)

import pytest  # noqa: E402
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QCheckBox,
    QComboBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from qt.armed_slider import ArmedSlider  # noqa: E402
from qt.tests.in_process import (  # noqa: E402
    box_window,
    panel_context,
    pump_until,
    started_session,
    the_windows_style,
)


class _Window:
    """The Protocol panel in a window, beside a button, a checkbox and a slider that record what they see when pressed.

    The three are stand-ins by design: the subject is the input count and the
    field's commit, which a starter reads (commit 4's starters ask
    ``start_pressed_off_a_refused_edit``); a button, a checkbox and a slider
    are the three kinds of control that take no focus from a click on macOS.
    """

    def __init__(self, app, session) -> None:
        from qt.panels.protocol import ProtocolPanel

        self.app = app
        self.session = session
        self.root = QWidget()
        layout = QVBoxLayout(self.root)
        self.panel = ProtocolPanel(panel_context(session))
        self.button = QPushButton('Pressed')
        self.check = QCheckBox('Checked')
        self.slider = ArmedSlider(Qt.Orientation.Horizontal)
        self.slider.setValue(50)  # its handle at its center, where the press lands
        for widget in (self.button, self.check, self.slider):
            layout.addWidget(widget)
        layout.addWidget(self.panel)
        self.seen: list[dict] = []
        self.button.clicked.connect(lambda: self._record('button'))
        self.check.clicked.connect(lambda: self._record('check'))
        self.slider.sliderPressed.connect(lambda: self._record('slider'))
        self.root.resize(700, 1100)
        self.root.show()
        QTest.qWaitForWindowExposed(self.root)
        self.window = self.root.windowHandle()

    def _record(self, control: str) -> None:
        from _lumascope.modules import gui_request, ui_queue

        self.seen.append(
            {
                'control': control,
                'period_s': self.panel.protocol.period_s,
                'refused': gui_request.refused_in_this_input(),
                'input': ui_queue.ui_input_count(),
            }
        )

    def type_period(self, typed: str) -> None:
        field = self.panel.period[1]
        field.setFocus(Qt.FocusReason.MouseFocusReason)
        self.app.processEvents()
        field.selectAll()
        QTest.keyClicks(field, typed)
        self.app.processEvents()

    def press(self, widget) -> None:
        # A checkbox takes a click on its box and label only, not its whole width.
        inside = QPoint(8, widget.height() // 2) if widget is self.check else widget.rect().center()
        point = widget.mapTo(self.root, inside)
        QTest.mouseClick(
            self.window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point
        )
        self.app.processEvents()

    def key(self, key) -> None:
        QTest.keyClick(self.window, key)
        self.app.processEvents()

    def close(self) -> None:
        # As the window closes its panels before their widgets go, so a redraw still queued draws nothing.
        self.panel.close_panel()
        self.root.close()
        self.root.deleteLater()


@pytest.fixture(scope='module')
def session():
    # In front: these checks are what Qt's focus-out does in the active
    # window, and a background app's window is never active.
    QApplication.instance() or testing.window_application('test', background=False)
    with started_session(_INSTALLATION) as started:
        yield started


@pytest.fixture
def window(session):
    app, session = session
    window = _Window(app, session)
    yield window
    window.close()


def test_one_press_is_one_input(window):
    from _lumascope.modules import ui_queue

    before = ui_queue.ui_input_count()
    window.press(window.button)
    assert window.seen[-1]['input'] == before + 1
    assert ui_queue.ui_input_count() == before + 1


def test_a_typed_value_is_the_protocols_before_a_button_checkbox_or_slider_pressed_after_it(window):
    for minutes, name in (('7', 'button'), ('8', 'check'), ('9', 'slider')):
        window.type_period(minutes)
        window.press(getattr(window, name))
        assert window.seen[-1]['control'] == name
        assert window.seen[-1]['period_s'] == int(minutes) * 60, window.seen[-1]
        assert window.seen[-1]['refused'] is False


def test_a_press_off_a_refused_edit_knows_of_the_refusal_and_a_press_after_tab_does_not(window):
    from _lumascope.modules.notification_center import Severity, notifications

    posts = []
    notifications.add_listener(posts.append, min_severity=Severity.DEBUG)
    try:
        window.type_period('-1')
        window.press(window.button)
        assert any(n.category == 'UI:PROTOCOL_PERIOD' for n in posts)
        assert window.seen[-1]['refused'] is True

        window.type_period('-1')
        window.key(Qt.Key.Key_Tab)
        window.press(window.button)
        assert window.seen[-1]['refused'] is False
    finally:
        notifications.remove_listener(posts.append)


def test_an_arrow_after_a_button_is_pressed_moves_no_slider(session):
    """The slider a person set before pressing STOP no longer has the keyboard: an arrow would move the stage."""
    app, started = session
    with the_windows_style(app):
        window = _Window(app, started)
        try:
            window.press(window.slider)
            assert window.root.focusWidget() is window.slider
            window.key(Qt.Key.Key_Up)
            held = window.slider.value()
            assert held != 50, 'the arrow did not reach the slider while it had the keyboard'
            window.press(window.button)
            assert window.seen[-1]['control'] == 'button'
            window.key(Qt.Key.Key_Up)
            assert window.slider.value() == held
        finally:
            window.close()


def test_a_drop_down_its_box_opened_on_keeps_its_pick_through_an_arrow_and_escape_closes_the_box(
    session,
):
    """The objective question opens with the keyboard on its drop-down, and a wrong objective gives a wrong image scale."""
    app, started = session
    from qt import modality
    from qt.objective_question import ObjectiveAsker

    root = box_window()
    asker = ObjectiveAsker(started, root)
    with the_windows_style(app):
        try:
            asker.ask_to_assign()
            pump_until(app, lambda: modality.held_by() is not None)
            box = modality.held_by()
            choices = box.findChild(QComboBox)
            assert root.focusWidget() is choices
            QTest.mouseClick(
                root.windowHandle(),
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
                choices.mapTo(root, choices.rect().center()),
            )
            assert choices.view().isVisible()
            # A choice with another under it, so an arrow would have somewhere to go.
            QTest.keyClick(choices.view(), Qt.Key.Key_Home)
            QTest.keyClick(choices.view(), Qt.Key.Key_Return)
            pump_until(app, lambda: not choices.view().isVisible())
            picked = choices.currentText()
            QTest.keyClick(root.windowHandle(), Qt.Key.Key_Down)
            app.processEvents()
            assert choices.currentText() == picked
            QTest.keyClick(root.windowHandle(), Qt.Key.Key_Escape)
            pump_until(app, lambda: modality.held_by() is None)
        finally:
            asker.release()
            root.close()


def test_a_press_past_the_screens_edge_commits_the_field_it_leaves(session):
    """The field is committed by a press anywhere in the window the press was handed to, on the screen or past its edge."""
    app, _session = session
    from PySide6.QtWidgets import QLineEdit

    root = QWidget()
    field = QLineEdit('1', root)
    field.setGeometry(10, 10, 200, 30)
    far = QPushButton('Far', root)
    screen_height = app.primaryScreen().geometry().height()
    far.setGeometry(10, screen_height + 100, 200, 30)
    root.resize(400, screen_height + 200)
    committed = []
    field.editingFinished.connect(lambda: committed.append(field.text()))
    root.show()
    QTest.qWaitForWindowExposed(root)
    try:
        field.setFocus(Qt.FocusReason.MouseFocusReason)
        app.processEvents()
        field.selectAll()
        QTest.keyClicks(field, '2')
        app.processEvents()
        QTest.mouseClick(
            root.windowHandle(),
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
            far.geometry().center(),
        )
        app.processEvents()
        assert committed == ['2']
    finally:
        root.close()


@pytest.mark.parametrize('active', [True, False])
def test_leaving_an_edited_field_commits_it_once_whether_its_window_is_active_or_not(
    session, active
):
    # parametrize-justified: the two cases take two paths, Qt's focus-out and the routine's own.
    app, _session = session
    if app.platformName() != 'offscreen':
        pytest.skip("which window is active is the window system's to grant; offscreen grants it")
    from PySide6.QtWidgets import QLineEdit

    from qt.dispatch import leave_field

    root = QWidget()
    field = QLineEdit('1', root)
    other = QWidget()
    committed = []
    field.editingFinished.connect(lambda: committed.append(field.text()))
    root.show()
    QTest.qWaitForWindowExposed(root)
    if active:
        root.activateWindow()
        assert QTest.qWaitForWindowActive(root)
    else:
        other.show()
        other.activateWindow()
        assert QTest.qWaitForWindowActive(other)
    try:
        field.setFocus(Qt.FocusReason.MouseFocusReason)
        app.processEvents()
        field.selectAll()
        QTest.keyClicks(field, '2')
        app.processEvents()
        assert root.focusWidget() is field
        assert field.hasFocus() is active

        leave_field(field)
        app.processEvents()
        assert committed == ['2']
        assert root.focusWidget() is not field
    finally:
        root.close()
        other.close()
