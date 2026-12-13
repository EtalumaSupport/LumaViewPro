# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``qt.modality``: a box that holds the window takes the input, the window behind it none, except a control kept live.

Plain widgets on the offscreen platform, clicked through ``QTest`` so each
press passes the application's event filter as a person's does. The
capture panel's own STOP behind a question is pinned in
``test_capture_panel``.
"""

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QHBoxLayout, QMessageBox, QPushButton, QWidget

from qt import modality


def _window() -> tuple[QWidget, QPushButton, QPushButton, list[str]]:
    pressed: list[str] = []
    window = QWidget()
    stop = QPushButton('STOP')
    other = QPushButton('Capture')
    stop.clicked.connect(lambda: pressed.append('STOP'))
    other.clicked.connect(lambda: pressed.append('Capture'))
    row = QHBoxLayout(window)
    row.addWidget(stop)
    row.addWidget(other)
    modality.keep_live(stop)
    window.show()
    return window, stop, other, pressed


def _held_box(parent: QWidget, words: str) -> QMessageBox:
    box = QMessageBox(parent)
    box.setText(words)
    modality.hold(box)
    box.show()
    QApplication.processEvents()
    return box


def test_behind_a_held_box_only_the_live_control_is_pressed_and_after_it_all_are():
    QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    window, stop, other, pressed = _window()
    box = _held_box(window, 'Held')
    assert modality.held_by() is box

    QTest.mouseClick(other, Qt.MouseButton.LeftButton)
    QTest.mouseClick(stop, Qt.MouseButton.LeftButton)
    assert pressed == ['STOP']

    box.hide()
    QApplication.processEvents()
    assert modality.held_by() is None
    QTest.mouseClick(other, Qt.MouseButton.LeftButton)
    assert pressed == ['STOP', 'Capture']
    window.close()


def test_a_box_shown_over_a_held_box_holds_it_too():
    QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    window, stop, _other, pressed = _window()
    under = _held_box(window, 'Under')
    under_button = under.addButton('Under OK', QMessageBox.ButtonRole.AcceptRole)
    under_button.clicked.connect(lambda: pressed.append('Under OK'))
    over = _held_box(window, 'Over')
    assert modality.held_by() is over

    QTest.mouseClick(under_button, Qt.MouseButton.LeftButton)
    QTest.mouseClick(stop, Qt.MouseButton.LeftButton)
    assert pressed == ['STOP']
    for box in (over, under):
        box.hide()
    window.close()


def test_a_box_kept_on_top_stays_above_a_box_shown_after_it():
    """A notice that holds the window stays above a question opened after it, as Kivy's: read first, it is
    what takes the input, and once it closes the question does."""
    QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    window, _stop, _other, _pressed = _window()
    notice = QMessageBox(window)
    notice.setText('Notice')
    modality.hold(notice, stays_on_top=True)
    notice.show()
    QApplication.processEvents()
    question = _held_box(window, 'Question')
    assert modality.held_by() is notice

    notice.hide()
    QApplication.processEvents()
    assert modality.held_by() is question
    question.hide()
    window.close()
