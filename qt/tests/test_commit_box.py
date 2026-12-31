# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every typed box commits as Kivy's ``CommitInput``: ``qt.commit_box.CommitBox``.

Pins the box's contract:
- Enter commits whatever it holds, and leaves the box; in it unedited, that
  is the newest write from code, shown yet or not;
- leaving it edited commits;
- leaving it unedited commits nothing;
- a write from code while the person is in it is shown as they leave it
  unedited, and dropped when they leave it edited;
- a write from code while another window is in front spares what they typed
  or highlighted;
- Esc in it edited puts back what it showed, the newest write from code
  first, commits nothing then or on leaving, and keeps the person in it;
  Esc in it unedited reaches its dialog;
- a double click highlights a whole number, or the word of a name under the
  mouse, and the highlight stays though the mouse moves before the release.
No session: the offscreen platform carries the widgets.
"""

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QLineEdit, QVBoxLayout, QWidget

from qt.commit_box import CommitBox


@pytest.fixture
def form():
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    root = QWidget()
    layout = QVBoxLayout(root)
    box, other = CommitBox(), QLineEdit()
    layout.addWidget(box)
    layout.addWidget(other)
    root.show()
    QTest.qWaitForWindowExposed(root)
    root.activateWindow()
    committed: list[str] = []
    box.committed.connect(committed.append)
    # The window's first box takes the focus as it shows; the person starts elsewhere.
    other.setFocus()
    app.processEvents()
    box.show_text('12.5')
    yield app, box, other, committed
    root.close()


def into(app, box) -> None:
    box.setFocus()
    app.processEvents()


def test_enter_commits_whatever_the_box_holds_and_leaves_it(form):
    app, box, _other, committed = form
    into(app, box)
    QTest.keyClick(box, Qt.Key.Key_Return)
    assert committed == ['12.5']
    assert not box.hasFocus()
    into(app, box)
    box.selectAll()
    QTest.keyClicks(box, '-')
    QTest.keyClick(box, Qt.Key.Key_Return)
    assert committed == ['12.5', '-']


def test_leaving_it_edited_commits_and_unedited_does_not(form):
    app, box, other, committed = form
    into(app, box)
    other.setFocus()
    app.processEvents()
    assert committed == []
    into(app, box)
    box.selectAll()
    QTest.keyClicks(box, '7')
    other.setFocus()
    app.processEvents()
    assert committed == ['7']


def test_a_write_while_typing_is_held_until_the_box_is_left_unedited(form):
    app, box, other, committed = form
    into(app, box)
    box.show_text('13.0')
    assert box.text() == '12.5'
    other.setFocus()
    app.processEvents()
    assert box.text() == '13.0' and committed == []
    # Left edited: the person's entry is the commit, and the held write is dropped.
    into(app, box)
    box.show_text('14.0')
    box.selectAll()
    QTest.keyClicks(box, '8')
    other.setFocus()
    app.processEvents()
    assert committed == ['8'] and box.text() == '8'


def test_enter_unedited_commits_the_newest_write_not_the_older_text_it_shows(form):
    app, box, _other, committed = form
    into(app, box)
    box.show_text('13.0')
    QTest.keyClick(box, Qt.Key.Key_Return)
    assert committed == ['13.0'] and box.text() == '13.0'


def test_a_box_left_while_its_window_is_not_in_front_commits_once(form):
    """Another window in front commits nothing; ``qt.dispatch.leave_field`` then commits the box once, as a close from the Dock leaves it."""
    app, box, _other, committed = form
    if app.platformName() != 'offscreen':
        pytest.skip("which window is active is the window system's to grant; offscreen grants it")
    from qt.dispatch import leave_field

    into(app, box)
    box.selectAll()
    QTest.keyClicks(box, '9')
    elsewhere = QWidget()
    elsewhere.show()
    elsewhere.activateWindow()
    assert QTest.qWaitForWindowActive(elsewhere)
    try:
        app.processEvents()
        # Another window in front is no leaving: nothing is committed yet.
        assert committed == []
        assert box.window().focusWidget() is box and not box.hasFocus()
        leave_field(box)
        app.processEvents()
        assert committed == ['9']
    finally:
        elsewhere.close()


def test_a_write_with_another_window_in_front_spares_an_entry_and_is_shown_in_a_box_with_none(form):
    """The person comes back to what they typed or highlighted; a box they only stand in keeps showing the newest value."""
    app, box, _other, committed = form
    if app.platformName() != 'offscreen':
        pytest.skip("which window is active is the window system's to grant; offscreen grants it")

    def written_behind_another_window(text: str) -> None:
        elsewhere = QWidget()
        elsewhere.show()
        elsewhere.activateWindow()
        assert QTest.qWaitForWindowActive(elsewhere)
        box.show_text(text)
        elsewhere.close()
        box.window().activateWindow()
        assert QTest.qWaitForWindowActive(box.window())

    into(app, box)
    box.deselect()
    written_behind_another_window('60')
    assert box.text() == '60'
    box.selectAll()
    written_behind_another_window('70')
    assert (box.text(), box.selectedText()) == ('60', '60')
    QTest.keyClicks(box, '7')
    written_behind_another_window('80')
    assert (box.text(), committed) == ('7', [])


def test_esc_on_an_edited_box_puts_back_what_it_showed_and_commits_nothing(form):
    app, box, other, committed = form
    into(app, box)
    box.selectAll()
    QTest.keyClicks(box, '7')
    QTest.keyClick(box, Qt.Key.Key_Escape)
    assert box.text() == '12.5' and box.hasFocus()
    other.setFocus()
    app.processEvents()
    assert committed == []


def test_esc_puts_back_the_newest_write_from_code_over_what_it_showed_at_entry(form):
    app, box, _other, committed = form
    into(app, box)
    box.show_text('13.0')
    box.selectAll()
    QTest.keyClicks(box, '7')
    QTest.keyClick(box, Qt.Key.Key_Escape)
    assert box.text() == '13.0' and committed == []


def test_esc_on_an_unedited_box_reaches_its_dialog(form):
    app, _box, _other, _committed = form
    dialog = QDialog()
    box = CommitBox(dialog)
    box.show_text('3')
    dialog.show()
    QTest.qWaitForWindowExposed(dialog)
    box.setFocus()
    app.processEvents()
    QTest.keyClick(box, Qt.Key.Key_Escape)
    assert dialog.result() == QDialog.DialogCode.Rejected and not dialog.isVisible()
    # Edited, Esc is the box's: the dialog stays.
    dialog.show()
    QTest.qWaitForWindowExposed(dialog)
    box.setFocus()
    QTest.keyClicks(box, '4')
    QTest.keyClick(box, Qt.Key.Key_Escape)
    assert dialog.isVisible() and box.text() == '3'
    dialog.close()


LEFT = Qt.MouseButton.LeftButton
NO_KEY = Qt.KeyboardModifier.NoModifier


@pytest.fixture
def mouse_on():
    """``mouse_on(text, name=...)``: a box in a shown window, with the mouse sent through the window as a real one's is."""
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    windows: list[QWidget] = []

    class Mouse:
        def __init__(self, text: str, *, name: bool = False) -> None:
            root = QWidget()
            root.resize(300, 80)
            windows.append(root)
            self.box = CommitBox(root)
            self.box.setAlignment(Qt.AlignmentFlag.AlignRight)
            if name:
                self.box.holds_name()
            else:
                self.box.holds_number('9')
            self.box.setGeometry(50, 20, 72, 30)
            self.box.show_text(text)
            root.show()
            QTest.qWaitForWindowExposed(root)
            root.activateWindow()
            self.box.setFocus()
            app.processEvents()
            self._surface = root.windowHandle()

        def at(self, x: int) -> QPoint:
            return self.box.mapTo(self.box.window(), QPoint(x, self.box.height() // 2))

        def press(self, x: int) -> None:
            QTest.mousePress(self._surface, LEFT, NO_KEY, self.at(x), 1)

        def move(self, x: int) -> None:
            QTest.mouseMove(self._surface, self.at(x))

        def release(self, x: int) -> None:
            QTest.mouseRelease(self._surface, LEFT, NO_KEY, self.at(x), 1)

        def double_click(self, x: int) -> None:
            """A double click whose mouse moves one pixel before the second release."""
            self.press(x)
            self.release(x)
            self.press(x)
            self.move(x + 1)
            self.release(x + 1)

    yield Mouse
    for window in windows:
        window.close()


@pytest.mark.parametrize('x', [20, 58], ids=['left of the number', 'middle of the number'])
def test_a_number_typed_after_a_double_click_replaces_the_old_one(mouse_on, x):
    mouse = mouse_on('50')
    mouse.double_click(x)
    QTest.keyClicks(mouse.box, '75')
    assert mouse.box.text() == '75'


@pytest.mark.parametrize('text', ['12.50', '-5.25'])
def test_a_double_click_highlights_a_number_with_its_sign_and_decimals(mouse_on, text):
    mouse = mouse_on(text)
    mouse.double_click(40)
    assert mouse.box.selectedText() == text


def test_a_double_click_in_a_name_keeps_the_word_under_the_mouse_highlighted(mouse_on):
    mouse = mouse_on('my step', name=True)
    mouse.double_click(58)
    assert mouse.box.selectedText() == 'step'


def test_a_drag_highlights_after_a_double_click_whose_release_never_came(mouse_on):
    mouse = mouse_on('50')
    mouse.press(20)
    mouse.release(20)
    mouse.press(20)
    # A box disabled while the button is down gets no release.
    mouse.box.setEnabled(False)
    mouse.release(20)
    mouse.box.setEnabled(True)
    mouse.press(70)
    mouse.move(5)
    mouse.release(5)
    assert mouse.box.selectedText() == '50'
    # The drag did it, not what the double click left highlighted.
    assert mouse.box.cursorPosition() == 0


def test_a_triple_click_highlights_everything_in_a_name(mouse_on):
    mouse = mouse_on('my step', name=True)
    mouse.double_click(58)
    mouse.press(59)
    mouse.release(59)
    assert mouse.box.selectedText() == 'my step'
