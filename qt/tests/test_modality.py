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
from PySide6.QtGui import QCloseEvent, QKeySequence, QShortcut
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
from qt.commit_box import CommitBox
from qt.tests.in_process import inside_by, the_windows_style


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

    center = in_layer(stop)
    stop.hide()
    QApplication.processEvents()
    assert layer.mask().contains(center)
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


@pytest.mark.slow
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


def test_a_titled_dialog_is_headed_inside_the_window_and_stays_centered_as_it_grows():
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


def test_what_a_held_box_shows_is_inside_its_edge_by_kivys_popup_padding():
    """A dialog and a message box alike, though drawn inside the window neither is a window of its own."""
    app = _app()
    with the_windows_style(app):
        window, _stop, _other, _pressed = _window()
        dialog = QDialog(window)
        dialog.setWindowTitle('Closing')
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel('Closing LumaViewPro...'))
        layout.addWidget(QPushButton('Discard'))
        modality.hold(dialog)
        dialog.show()
        app.processEvents()
        # Kivy's popup pads what it holds 12 dp on every side.
        assert inside_by(dialog) >= 12
        # The line under its title, drawn at the foot of the title's room, starts in line with them.
        drawn = dialog.grab().toImage()
        foot = dialog.contentsMargins().top() - 1
        ground = drawn.pixelColor(2, foot)
        starts = next(x for x in range(2, drawn.width()) if drawn.pixelColor(x, foot) != ground)
        assert starts == 12
        dialog.hide()

        box = _held_box(window, 'Held')
        assert inside_by(box) >= 12
        box.hide()
        window.close()


def test_a_quit_asks_the_window_to_close_with_a_box_up_and_leaves_the_box():
    """Cmd+Q, the menu's Quit and the Dock's reach the application as the Quit ``QApplication.quit()`` sends.

    The window is asked to close once, box or no box, and refusing, as the
    main window does until its exit question is answered, it stays with the
    box still up.
    """
    app = _app()
    window, _stop, _other, _pressed = _window()
    asked: list[bool] = []

    class Refuses(QObject):
        def eventFilter(self, watched: QObject, event: QEvent) -> bool:
            if event.type() != QEvent.Type.Close:
                return False
            asked.append(True)
            event.ignore()
            return True

    refuses = Refuses(window)
    window.installEventFilter(refuses)
    box = _held_box(window, 'Held')

    def quit_then_end() -> None:
        app.quit()
        # Ends the loop the refused quit left running.
        app.exit(7)

    QTimer.singleShot(0, quit_then_end)
    assert app.exec() == 7
    assert asked == [True]
    assert box.isVisible()
    assert modality.held_by() is box

    window.removeEventFilter(refuses)
    window.close()


class _PersonsClose(QCloseEvent):
    """A close as the window system sends it for a press on the close button.

    A stand-in by design: only a real window's close button makes a
    spontaneous close; the offscreen platform sends the program's own.
    """

    def spontaneous(self) -> bool:
        return True


def test_a_persons_close_passes_a_box_for_the_window_it_is_in_and_no_other():
    """The window's close button is a quit, so the box lets it through; another window's stays shut behind the box."""
    _app()
    window, _stop, _other, _pressed = _window()
    settings = QDialog(window)
    settings.show()
    box = _held_box(window, 'Held')
    hold = modality._the_hold()

    assert hold.eventFilter(window, _PersonsClose()) is False
    refused = _PersonsClose()
    assert hold.eventFilter(settings, refused) is True
    assert not refused.isAccepted()

    box.hide()
    settings.close()
    window.close()


def test_a_box_with_no_window_to_draw_it_in_is_refused():
    _app()
    with pytest.raises(LookupError):
        modality.hold(QMessageBox())


@pytest.fixture
def in_a_number():
    """``in_a_number(first=...)``: a window of three number boxes, the person in the middle one or the first, its 50 highlighted; and what it commits."""
    app = _app()
    windows: list[QWidget] = []

    def make(*, first: bool = False) -> tuple[QWidget, CommitBox, list[str]]:
        window = QWidget()
        windows.append(window)
        window.resize(1000, 700)
        rows = QVBoxLayout(window)
        entries = [CommitBox() for _ in range(3)]
        for entry in entries:
            entry.holds_number('9')
            entry.show_text('50')
            rows.addWidget(entry)
        modality.box_layer(window)
        window.show()
        QTest.qWaitForWindowExposed(window)
        window.activateWindow()
        typed_in = entries[0 if first else 1]
        committed: list[str] = []
        typed_in.committed.connect(committed.append)
        typed_in.setFocus()
        app.processEvents()
        typed_in.selectAll()
        return window, typed_in, committed

    yield make
    for window in windows:
        window.close()


def test_a_number_typed_after_a_held_box_closes_replaces_the_one_highlighted_before_it(in_a_number):
    """Were the highlight lost, 75 typed over a 50 would join it, and the scope be sent 7550."""
    window, entry, committed = in_a_number()
    box = _held_box(window, 'Notice')
    assert box.isAncestorOf(QApplication.focusWidget())
    box.close()
    QApplication.processEvents()
    assert entry.hasFocus() and entry.selectedText() == '50'
    QTest.keyClicks(entry, '75')
    QTest.keyClick(entry, Qt.Key.Key_Return)
    assert committed == ['75']


def test_a_held_box_sends_nothing_half_typed_and_typing_goes_on_after_it(in_a_number):
    """A half-typed stage position is not sent by a notice; the window's first box is no exception, though Tab reaches it first."""
    for first in (False, True):
        window, entry, committed = in_a_number(first=first)
        QTest.keyClicks(entry, '7')
        box = _held_box(window, 'Notice')
        assert committed == [], f'first box: {first}'
        box.close()
        QApplication.processEvents()
        assert entry.hasFocus()
        QTest.keyClicks(entry, '5')
        assert (entry.text(), committed) == ('75', []), f'first box: {first}'


def test_a_window_closed_under_a_held_box_sends_nothing_half_typed(in_a_number):
    window, entry, committed = in_a_number()
    QTest.keyClicks(entry, '1234')
    _held_box(window, 'Notice')
    window.close()
    QApplication.processEvents()
    assert committed == []


def test_a_box_gone_gray_or_hidden_under_a_held_box_commits_its_entry_then_and_once(in_a_number):
    """At that moment, not as the held box closes: by then the entry's step or channel may be another."""
    for leave in (lambda entry: entry.setEnabled(False), lambda entry: entry.hide()):
        window, entry, committed = in_a_number()
        QTest.keyClicks(entry, '7')
        box = _held_box(window, 'Notice')
        assert committed == []
        leave(entry)
        assert committed == ['7']
        box.close()
        QApplication.processEvents()
        assert committed == ['7']


def test_the_keyboard_no_control_had_goes_to_no_control_as_a_held_box_closes(in_a_number):
    """A Space pressed next would press the control Tab reaches first."""
    window, entry, _committed = in_a_number()
    entry.clearFocus()
    assert QApplication.focusWidget() is None
    box = _held_box(window, 'Notice')
    box.close()
    QApplication.processEvents()
    assert QApplication.focusWidget() in (None, window)
