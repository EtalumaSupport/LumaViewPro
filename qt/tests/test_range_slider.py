# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Kivy's ``RangeSlider`` in Qt: a press takes the nearer handle, a drag never crosses the other, the release is the change.

Pins ``qt.range_slider.RangeSlider`` on the offscreen platform, driven by
the mouse as a person's hand: ``moved`` follows the drag, ``released`` is
sent once as the handle is let go, and a value the program sets sends
neither.
"""

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from qt.range_slider import RangeSlider


def _x(slider: RangeSlider, position: int) -> int:
    return round(slider._x_of(position))


def test_a_drag_moves_the_nearer_handle_never_past_the_other_and_is_taken_on_release():
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    slider = RangeSlider()
    slider.resize(216, 30)
    slider.setRange(0, 100)
    slider.setValues(20, 60)
    slider.show()
    app.processEvents()
    moved: list[tuple[int, int]] = []
    released: list[tuple[int, int]] = []
    slider.moved.connect(lambda low, high: moved.append((low, high)))
    slider.released.connect(lambda low, high: released.append((low, high)))

    # A value set by the program sends nothing.
    slider.setValues(10, 60)
    assert slider.values() == (10, 60) and moved == [] and released == []

    middle = slider.height() // 2
    # Pressed beside the low handle, dragged to 40: the low handle moves; let go, the change is sent once.
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=QPoint(_x(slider, 12), middle))
    QTest.mouseMove(slider, QPoint(_x(slider, 40), middle))
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=QPoint(_x(slider, 40), middle))
    assert slider.values() == (40, 60)
    assert moved and moved[-1] == (40, 60)
    assert released == [(40, 60)]

    # The high handle dragged below the low one stops at it.
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=QPoint(_x(slider, 60), middle))
    QTest.mouseMove(slider, QPoint(_x(slider, 5), middle))
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=QPoint(_x(slider, 5), middle))
    assert slider.values() == (40, 40)
    assert released[-1] == (40, 40)
    slider.close()
