# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``qt.modality``: a box that holds the window is drawn inside it and takes the input, the window behind it none, except a control kept live.

Plain widgets on the offscreen platform, in a window with a box layer as
the main window has (``modality.box_layer``), clicked and typed at through
``QTest`` so each event passes the application's event filter as a
person's does. The order asserted is Qt's sibling order in the layer,
which is the order the window draws on every platform. The capture panel's
own STOP behind a question is pinned in ``test_capture_panel``.
"""

import pytest
from PySide6.QtCore import QEvent, QEventLoop, QObject, QPoint, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from qt import modality


def _app() -> QApplication:
    return QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])


def _window() -> tuple[QWidget, QPushButton, QPushButton, list[str]]:
    pressed: list[str] = []
    window = QWidget()
    window.resize(1000, 700)
    stop = QPushButton('STOP')
    other = QPushButton('Capture')
    stop.clicked.connect(lambda: pressed.append('STOP'))
    other.clicked.connect(lambda: pressed.append('Capture'))
    row = QHBoxLayout(window)
    row.addWidget(stop)
    row.addWidget(other)
    modality.keep_live(stop)
    modality.box_layer(window)
    window.show()
    return window, stop, other, pressed


def _held_box(parent: QWidget, words: str, *, stays_on_top: bool = False) -> QMessageBox:
    box = QMessageBox(parent)
    box.setText(words)
    modality.hold(box, stays_on_top=stays_on_top)
    box.show()
    QApplication.processEvents()
    return box


class _Closes(QObject):
    """Counts the close events that reach ``window`` past the hold, the window's own close being asked."""

    def __init__(self, window: QWidget) -> None:
        super().__init__(window)
        self.asked = 0
        window.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Close:
            self.asked += 1
        return False


def _drawn_at(window: QWidget, point: QPoint) -> QWidget | None:
    """The held box the window draws on top at ``point``, found as a press finds its widget."""
    found = window.childAt(point)
    while found is not None and not modality.holds(found):
        found = found.parentWidget()
    return found


def test_behind_a_held_box_only_the_live_control_is_pressed_and_after_it_all_are():
    _app()
    window, stop, other, pressed = _window()
    box = _held_box(window, 'Held')
    assert modality.held_by() is box
    # Inside the window, not a window of its own.
    assert not box.isWindow() and box.window() is window

    QTest.mouseClick(other, Qt.MouseButton.LeftButton)
    QTest.mouseClick(stop, Qt.MouseButton.LeftButton)
    assert pressed == ['STOP']

    box.hide()
    QApplication.processEvents()
    assert modality.held_by() is None
    QTest.mouseClick(other, Qt.MouseButton.LeftButton)
    assert pressed == ['STOP', 'Capture']
    window.close()


def test_the_layer_leaves_out_stop_while_it_is_shown_so_stop_is_drawn_and_pressed_through_it():
    _app()
    window, stop, other, _pressed = _window()
    box = _held_box(window, 'Held')
    layer = box.parentWidget()

    def in_layer(control: QWidget) -> QPoint:
        return layer.mapFromGlobal(control.mapToGlobal(control.rect().center()))

    assert not layer.mask().contains(in_layer(stop))
    assert layer.mask().contains(in_layer(other))
    # A press there finds STOP itself, not the layer.
    assert window.childAt(window.mapFromGlobal(stop.mapToGlobal(stop.rect().center()))) is stop

    centre = in_layer(stop)
    stop.hide()
    QApplication.processEvents()
    assert layer.mask().contains(centre)
    box.hide()
    window.close()


def test_a_box_shown_over_a_held_box_holds_it_too():
    _app()
    window, stop, _other, pressed = _window()
    under = _held_box(window, 'Under')
    under_button = under.addButton('Under OK', QMessageBox.ButtonRole.AcceptRole)
    under_button.clicked.connect(lambda: pressed.append('Under OK'))
    over = _held_box(window, 'Over')
    assert modality.held_by() is over
    assert _drawn_at(window, window.rect().center()) is over

    QTest.mouseClick(under_button, Qt.MouseButton.LeftButton)
    QTest.mouseClick(stop, Qt.MouseButton.LeftButton)
    assert pressed == ['STOP']
    for box in (over, under):
        box.hide()
    window.close()


def test_a_box_over_a_held_box_covers_it_so_nothing_of_it_shows_through():
    """The box on top is drawn whole over the box beneath it: inside it, the window looks as with it alone."""
    _app()
    window, _stop, _other, _pressed = _window()
    under = _held_box(window, 'Under: words beneath')
    over = _held_box(
        window, 'Over: a box taller and wider than the one beneath it,\n\nso it covers it whole.'
    )
    assert over.geometry().contains(under.geometry())
    stacked = window.grab(over.geometry()).toImage()

    under.hide()
    QApplication.processEvents()
    alone = window.grab(over.geometry()).toImage()
    assert stacked == alone
    over.hide()
    window.close()


def test_a_box_kept_on_top_is_drawn_above_a_box_shown_after_it_and_takes_its_presses():
    """A notice that holds the window stays above a question opened after it, as Kivy's: drawn over it, it is
    what a press at their overlap reaches, and once it closes the question is on top."""
    _app()
    window, _stop, _other, _pressed = _window()
    notice = _held_box(window, 'Notice', stays_on_top=True)
    answered: list[str] = []
    notice_ok = notice.addButton('Notice OK', QMessageBox.ButtonRole.AcceptRole)
    notice_ok.clicked.connect(lambda: answered.append('notice'))
    question = _held_box(window, 'A question opened after the notice')
    assert modality.held_by() is notice
    assert _drawn_at(window, window.rect().center()) is notice
    QTest.mouseClick(notice_ok, Qt.MouseButton.LeftButton)
    assert answered == ['notice']

    notice.hide()
    QApplication.processEvents()
    assert modality.held_by() is question
    assert _drawn_at(window, window.rect().center()) is question
    question.hide()
    window.close()


def test_the_box_on_top_has_the_keyboard_and_the_windows_shortcuts_wait_for_it():
    _app()
    window, _stop, other, _pressed = _window()
    other.setFocus()
    fitted: list[str] = []
    fit = QShortcut(QKeySequence('Ctrl+0'), window)
    fit.activated.connect(lambda: fitted.append('fit'))
    box = QMessageBox(window)
    box.setText('Held')
    box.addButton('First', QMessageBox.ButtonRole.AcceptRole)
    cancel = box.addButton('Cancel', QMessageBox.ButtonRole.RejectRole)
    box.setEscapeButton(cancel)
    modality.hold(box)
    box.show()
    QApplication.processEvents()
    assert box.isAncestorOf(QApplication.focusWidget())

    # Tab walks the box's buttons and never out of it.
    for _ in range(4):
        QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Tab)
        assert box.isAncestorOf(QApplication.focusWidget())
    QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_0, Qt.KeyboardModifier.ControlModifier)
    assert fitted == []

    closed = QEventLoop()
    box.finished.connect(lambda _result: closed.quit())
    QTimer.singleShot(2000, closed.quit)
    QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Escape)
    # Escape animates its button's click, which lands after a short timer.
    closed.exec()
    assert not box.isVisible()
    assert box.clickedButton() is cancel
    # The keyboard goes back where it was, and the window's shortcuts with it.
    assert QApplication.focusWidget() is other
    QTest.keyClick(other, Qt.Key.Key_0, Qt.KeyboardModifier.ControlModifier)
    assert fitted == ['fit']
    window.close()


def test_a_titled_dialog_is_headed_inside_the_window_and_stays_centred_as_it_grows():
    _app()
    window, _stop, _other, _pressed = _window()
    dialog = QDialog(window)
    dialog.setWindowTitle('Closing')
    words = QLabel('Closing LumaViewPro...')
    QVBoxLayout(dialog).addWidget(words)
    modality.hold(dialog)
    dialog.show()
    QApplication.processEvents()
    layer = dialog.parentWidget()
    assert dialog.geometry().center() == layer.rect().center()
    # Room for its title above its words.
    assert words.geometry().top() >= dialog.contentsMargins().top() > 0

    words.setText('Finishing before LumaViewPro closes:\n' + 'a recording ' * 30)
    dialog.adjustSize()
    QApplication.processEvents()
    assert abs(dialog.geometry().center().x() - layer.rect().center().x()) <= 1
    dialog.hide()
    window.close()


def test_a_quit_waits_while_a_box_holds_the_window_and_closes_it_once_the_box_is_gone():
    """Cmd+Q, the menu's Quit and the Dock's reach the application as the Quit ``QApplication.quit()`` sends.

    While a box holds the window the quit is refused: the window is not
    asked to close and the loop runs on. Once the box is gone the same quit
    closes the window and ends the loop, as before.
    """
    app = _app()
    window, _stop, _other, _pressed = _window()
    closes = _Closes(window)
    box = _held_box(window, 'Held')

    def quit_then_end() -> None:
        app.quit()
        # Ends the loop a refused quit left running; after a quit that ended
        # it, it changes only the code exec returns.
        app.exit(7)

    QTimer.singleShot(0, quit_then_end)
    assert app.exec() == 7
    assert closes.asked == 0
    assert box.isVisible()

    box.hide()
    QApplication.processEvents()
    QTimer.singleShot(0, quit_then_end)
    app.exec()
    assert closes.asked == 1


def test_a_box_with_no_window_to_draw_it_in_is_refused():
    _app()
    with pytest.raises(LookupError):
        modality.hold(QMessageBox())
