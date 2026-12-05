# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A slider the mouse wheel moves only once it is clicked, as Kivy's ``ModSlider`` (``ui/mod_slider.py``).

Every slider in the window is one of these. A click on a slider arms it,
and disarms the one armed before; it draws a cyan border while armed and
disarms when the pointer leaves it. While it is armed, each wheel step
moves it one ``singleStep``, five with Shift; away from the person raises
the value. An unarmed slider lets the wheel through, so the panel under it
scrolls. It takes no keys, as Kivy's takes none.

``set_by_hand`` is the one signal a slider's owner writes on: the person
let go of it (a drag, a press on its track) or stepped it with the wheel,
as Kivy's ``on_release``. ``valueChanged`` alone is no request: it also
fires during a drag and, unblocked, on a display write.
"""

from __future__ import annotations

import weakref

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen, QWheelEvent
from PySide6.QtWidgets import QSlider, QWidget

# Qt's angle for one notch of a wheel; a trackpad sends it in smaller parts.
_NOTCH = 120
# Shift moves the wheel's step five times, as Kivy's.
_SHIFT_STEPS = 5
_ARMED_BORDER = QColor.fromRgbF(0.1, 0.8, 1.0, 1.0)


class ArmedSlider(QSlider):
    """A ``QSlider`` with Kivy's armed wheel; its owner writes on ``set_by_hand``."""

    set_by_hand = Signal()

    # The slider armed now, so arming another disarms it; weak, so a closed
    # panel's slider is not kept.
    _armed_ref: weakref.ReferenceType[ArmedSlider] | None = None

    def __init__(
        self, orientation: Qt.Orientation = Qt.Orientation.Horizontal, parent: QWidget | None = None
    ) -> None:
        super().__init__(orientation, parent)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._armed = False
        self._wheel_angle = 0

    @property
    def armed(self) -> bool:
        return self._armed

    # -- arming ---------------------------------------------------------------

    def _arm(self) -> None:
        before = ArmedSlider._armed_ref() if ArmedSlider._armed_ref is not None else None
        if before is not None and before is not self:
            before._disarm()
        ArmedSlider._armed_ref = weakref.ref(self)
        if not self._armed:
            self._armed = True
            self._wheel_angle = 0
            self.update()

    def _disarm(self) -> None:
        if self._armed:
            self._armed = False
            self.update()
        if ArmedSlider._armed_ref is not None and ArmedSlider._armed_ref() is self:
            ArmedSlider._armed_ref = None

    # -- the person's gestures ------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._arm()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        super().mouseReleaseEvent(event)
        self.set_by_hand.emit()

    def leaveEvent(self, event: QEvent) -> None:
        self._disarm()
        super().leaveEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self._armed:
            # Not this slider's: the panel under it scrolls.
            event.ignore()
            return
        event.accept()
        delta = event.angleDelta()
        # Shift turns a vertical wheel horizontal on some platforms.
        self._wheel_angle += delta.y() or delta.x()
        notches = int(self._wheel_angle / _NOTCH)
        if notches == 0:
            return
        self._wheel_angle -= notches * _NOTCH
        shifted = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        step = self.singleStep() * (_SHIFT_STEPS if shifted else 1)
        before = self.value()
        self.setValue(before + notches * step)
        if self.value() != before:
            self.set_by_hand.emit()

    # -- drawing --------------------------------------------------------------

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        if self._armed:
            painter = QPainter(self)
            pen = QPen(_ARMED_BORDER)
            pen.setWidthF(1.5)
            painter.setPen(pen)
            painter.drawRect(self.rect().adjusted(1, 1, -1, -1))
            painter.end()
