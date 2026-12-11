# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A slider the mouse wheel moves only once it is clicked, as Kivy's ``ModSlider`` (``ui/mod_slider.py``).

Every slider in the window is one of these. A click on a slider arms it,
and disarms the one armed before; it draws a cyan border while armed and
disarms when the pointer leaves it. While it is armed, each wheel step
moves it one ``singleStep``, five with Shift; away from the person raises
the value. An unarmed slider lets the wheel through, so the panel under it
scrolls. It takes no keys, as Kivy's takes none.

It looks as Kivy's: a 5 px track, the part from the minimum to the handle
in its ``track`` color (Kivy's white unless the slider names one), and an
image for a handle (``slider_cursor.png`` at 20 px unless it names another).

A left press on the track, off the handle, puts the handle there and a drag
goes on from it, as Kivy's slider jumps to a touch; Qt's own press would
move it a page toward the press.

``set_by_hand`` is the one signal a slider's owner writes on: the person
let go of it (a drag, a press on its track) or stepped it with the wheel,
as Kivy's ``on_release``. ``valueChanged`` alone is no request: it also
fires during a drag and, unblocked, on a display write.
"""

from __future__ import annotations

import pathlib
import weakref

from PySide6.QtCore import QEvent, QPoint, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen, QWheelEvent
from PySide6.QtWidgets import QSlider, QStyle, QStyleOptionSlider, QWidget

from _lumascope.lib.build_files import build_file
from qt.wheel import rolled_angle

# Qt's angle for one notch of a wheel; a trackpad sends it in smaller parts.
_NOTCH = 120
# Shift moves the wheel's step five times, as Kivy's.
_SHIFT_STEPS = 5
_ARMED_BORDER = QColor.fromRgbF(0.1, 0.8, 1.0, 1.0)
# Kivy's value track: 5 dp wide, white unless a slider names its color.
_TRACK_PX = 5
_KIVY_TRACK = (1.0, 1.0, 1.0)
# The track past the handle, as Kivy's background bar shows behind it.
_REST_OF_TRACK = 'rgba(255, 255, 255, 64)'


class ArmedSlider(QSlider):
    """A ``QSlider`` with Kivy's armed wheel; its owner writes on ``set_by_hand``."""

    set_by_hand = Signal()

    # The slider armed now, so arming another disarms it; weak, so a closed
    # panel's slider is not kept.
    _armed_ref: weakref.ReferenceType[ArmedSlider] | None = None

    def __init__(
        self,
        orientation: Qt.Orientation = Qt.Orientation.Horizontal,
        parent: QWidget | None = None,
        *,
        track: tuple[float, float, float] = _KIVY_TRACK,
        cursor: str = 'slider_cursor',
        cursor_size: tuple[int, int] = (20, 20),
    ) -> None:
        super().__init__(orientation, parent)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._armed = False
        self._wheel_angle = 0
        self._cursor = pathlib.Path(build_file(f'data/icons/{cursor}.png')).as_posix()
        self._cursor_size = cursor_size
        # Room for the cursor across the track, which the track alone would not leave.
        if orientation == Qt.Orientation.Horizontal:
            self.setMinimumHeight(cursor_size[1])
        else:
            self.setMinimumWidth(cursor_size[0])
        self._track: tuple[float, float, float] | None = None
        self.set_track(track)

    def set_track(self, color: tuple[float, float, float]) -> None:
        """Draw the value side of the track in ``color`` (red, green, blue from 0 to 1)."""
        if color == self._track:
            return
        self._track = color
        red, green, blue = (round(weight * 255) for weight in color)
        value = f'rgb({red}, {green}, {blue})'
        width, height = self._cursor_size
        if self.orientation() == Qt.Orientation.Horizontal:
            # The minimum is on the left: the sub-page is the value's side.
            groove = f'height: {_TRACK_PX}px;'
            value_page, rest_page = 'sub-page:horizontal', 'add-page:horizontal'
            margin = f'{-(height - _TRACK_PX) // 2}px 0'
            axis = 'horizontal'
        else:
            # The minimum is at the bottom, which Qt names the add-page.
            groove = f'width: {_TRACK_PX}px;'
            value_page, rest_page = 'add-page:vertical', 'sub-page:vertical'
            margin = f'0 {-(width - _TRACK_PX) // 2}px'
            axis = 'vertical'
        self.setStyleSheet(
            f'QSlider::groove:{axis} {{ {groove} background: {_REST_OF_TRACK}; }}'
            f'QSlider::{value_page} {{ background: {value}; }}'
            f'QSlider::{rest_page} {{ background: {_REST_OF_TRACK}; }}'
            f'QSlider::handle:{axis} {{ border-image: url("{self._cursor}"); '
            f'width: {width}px; height: {height}px; margin: {margin}; }}'
        )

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
        if event.button() == Qt.MouseButton.LeftButton:
            self._jump_to(event.position().toPoint())
        super().mousePressEvent(event)

    def _jump_to(self, point: QPoint) -> None:
        """Put the handle's center at ``point`` when it is on the track, not the handle, as Kivy's slider.

        Qt's own press then lands on the handle, so a drag goes on from there.
        The arithmetic is Qt's own for its absolute-set button
        (``QSliderPrivate::pixelPosToRangeValue``), so the press and the
        handle's drawing agree on where each value sits.
        """
        option = QStyleOptionSlider()
        self.initStyleOption(option)
        style = self.style()
        handle = style.subControlRect(
            QStyle.ComplexControl.CC_Slider, option, QStyle.SubControl.SC_SliderHandle, self
        )
        if handle.contains(point):
            return
        groove = style.subControlRect(
            QStyle.ComplexControl.CC_Slider, option, QStyle.SubControl.SC_SliderGroove, self
        )
        centred = point - (handle.center() - handle.topLeft())
        if self.orientation() == Qt.Orientation.Horizontal:
            position, start = centred.x(), groove.x()
            span = groove.right() - handle.width() + 1 - start
        else:
            position, start = centred.y(), groove.y()
            span = groove.bottom() - handle.height() + 1 - start
        self.setValue(
            QStyle.sliderValueFromPosition(
                self.minimum(), self.maximum(), position - start, span, option.upsideDown
            )
        )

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
        self._wheel_angle += rolled_angle(event)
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
