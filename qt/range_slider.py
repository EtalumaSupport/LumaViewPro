# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Kivy's ``RangeSlider``: one track with two handles, a low and a high, in whole positions.

A press takes the nearer handle and a drag moves it, never past the other;
``moved`` follows the drag and ``released`` is the person's change, sent
once as they let go, as Kivy's ``on_release``. A value set by the program
sends neither. The wheel and the keys are left to the panel, as Kivy's
slider takes neither.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen, QWheelEvent
from PySide6.QtWidgets import QSizePolicy, QWidget

_HANDLE_RADIUS = 7.0
# Kivy's slider colours: the grey track, the cyan span between the handles.
_TRACK = QColor(110, 110, 110)
_SPAN = QColor(51, 181, 229)
_HANDLE = QColor(230, 230, 230)


class RangeSlider(QWidget):
    """Two handles on one track; positions are whole numbers from ``minimum`` to ``maximum``."""

    moved = Signal(int, int)
    released = Signal(int, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._minimum = 0
        self._maximum = 100
        self._low = 0
        self._high = 100
        # The handle a press took, 0 low or 1 high, until it is let go.
        self._held: int | None = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        return QSize(160, 30)

    # ---- the values ----

    def minimum(self) -> int:
        return self._minimum

    def maximum(self) -> int:
        return self._maximum

    def setRange(self, minimum: int, maximum: int) -> None:
        """Bound the track; the handles are put inside it."""
        self._minimum, self._maximum = minimum, max(minimum, maximum)
        self.setValues(self._low, self._high)

    def dragging(self) -> bool:
        """True while a person holds a handle."""
        return self._held is not None

    def values(self) -> tuple[int, int]:
        """The low and the high handle's positions."""
        return self._low, self._high

    def setValues(self, low: int, high: int) -> None:
        """Put the handles at ``low`` and ``high``, inside the track; sends nothing."""
        low = min(max(int(low), self._minimum), self._maximum)
        high = min(max(int(high), low), self._maximum)
        if (low, high) != (self._low, self._high):
            self._low, self._high = low, high
            self.update()

    # ---- the track's geometry ----

    def _span_x(self) -> tuple[float, float]:
        return _HANDLE_RADIUS + 1, self.width() - _HANDLE_RADIUS - 1

    def _x_of(self, position: int) -> float:
        left, right = self._span_x()
        reach = self._maximum - self._minimum
        share = 0.0 if reach == 0 else (position - self._minimum) / reach
        return left + share * (right - left)

    def _position_at(self, x: float) -> int:
        left, right = self._span_x()
        share = 0.0 if right <= left else min(max((x - left) / (right - left), 0.0), 1.0)
        return round(self._minimum + share * (self._maximum - self._minimum))

    # ---- a person's drag ----

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self.isEnabled():
            event.ignore()
            return
        x = event.position().x()
        low_x, high_x = self._x_of(self._low), self._x_of(self._high)
        if abs(x - low_x) < abs(x - high_x):
            self._held = 0
        elif abs(x - high_x) < abs(x - low_x):
            self._held = 1
        else:
            # The handles together: the side of the press says which moves.
            self._held = 0 if x < low_x else 1
        self._drag_to(x)
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._held is None:
            event.ignore()
            return
        self._drag_to(event.position().x())
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._held is None:
            event.ignore()
            return
        self._drag_to(event.position().x())
        self._held = None
        self.released.emit(self._low, self._high)
        event.accept()

    def wheelEvent(self, event: QWheelEvent) -> None:
        event.ignore()

    def _drag_to(self, x: float) -> None:
        position = self._position_at(x)
        if self._held == 0:
            low, high = min(position, self._high), self._high
        else:
            low, high = self._low, max(position, self._low)
        if (low, high) != (self._low, self._high):
            self._low, self._high = low, high
            self.update()
            self.moved.emit(low, high)

    # ---- drawing ----

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        middle = self.height() / 2
        left, right = self._span_x()
        low_x, high_x = self._x_of(self._low), self._x_of(self._high)
        painter.setPen(QPen(_TRACK, 3))
        painter.drawLine(QPointF(left, middle), QPointF(right, middle))
        span = _SPAN if self.isEnabled() else _TRACK
        painter.setPen(QPen(span, 3))
        painter.drawLine(QPointF(low_x, middle), QPointF(high_x, middle))
        painter.setPen(QPen(span, 1))
        painter.setBrush(_HANDLE)
        for x in (low_x, high_x):
            painter.drawEllipse(
                QRectF(
                    x - _HANDLE_RADIUS,
                    middle - _HANDLE_RADIUS,
                    2 * _HANDLE_RADIUS,
                    2 * _HANDLE_RADIUS,
                )
            )
        painter.end()
