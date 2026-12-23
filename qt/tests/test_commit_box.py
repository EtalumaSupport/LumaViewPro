# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every typed box commits as Kivy's ``CommitInput``: ``qt.commit_box.CommitBox``.

Pins the box's contract:
- Enter commits whatever it holds, and leaves the box; in it unedited, that
  is the newest write from code, shown yet or not;
- leaving it edited commits;
- leaving it unedited commits nothing;
- a write from code while the person is in it is shown as they leave it
  unedited, and dropped when they leave it edited;
- Esc in it edited puts back what it showed, the newest write from code
  first, commits nothing then or on leaving, and keeps the person in it;
  Esc in it unedited reaches its dialog.
No session: the offscreen platform carries the widgets.
"""

import pytest
from PySide6.QtCore import Qt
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
