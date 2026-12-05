# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""One number a channel shows twice, on a slider and in a typed box: ``ValueRow``.

The slider's range is a display hint (the session's ``channel_slider_maxima``
and the camera's known limits): a typed value goes to the API as typed,
whatever the slider can show, and the API stores it, clamps it and tells, or
refuses it and tells. The row only reports what the person did
(``committed``) and shows what it is handed (``show_value``).

A row under the person's hand is not redrawn: a slider being dragged keeps
its position, since the store lags the drag by its lane; a box being typed
in keeps its text until it is left. Every display write blocks the widgets'
signals, so showing a value is never mistaken for a person's gesture.
"""

from __future__ import annotations

import contextlib
import enum
from collections.abc import Iterator

from PySide6.QtCore import QLocale, QObject, Qt, Signal
from PySide6.QtGui import QDoubleValidator, QFocusEvent, QIntValidator, QKeyEvent
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QWidget

from qt.armed_slider import ArmedSlider


class Gesture(enum.StrEnum):
    """How a person set a row's value: the record names them apart."""

    SLIDER = 'slider'
    TEXT = 'text'


class _TypedBox(QLineEdit):
    """A box whose entry is read on Enter or when it is left.

    ``left_unread`` is emitted when Enter is pressed on, or the box is left
    holding, an entry its validator does not accept as a number ('', '-',
    '.'), which commits nothing: the row's owner puts the stored value back
    (``ValueRow.put_back``), at once, as Kivy's box is put back.
    """

    left_unread = Signal(str)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if (
            event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            and self.isModified()
            and not self.hasAcceptableInput()
        ):
            self.setModified(False)
            self.left_unread.emit(self.text())
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:
        super().focusOutEvent(event)
        if self.isModified() and not self.hasAcceptableInput():
            self.setModified(False)
            self.left_unread.emit(self.text())


class ValueRow(QWidget):
    """A label, a slider and a typed box for one number.

    Signals:
        committed(value, gesture): the person set the slider (every change
            when ``live``, as Kivy's ``on_value``; else on letting go of it, a
            press on its track included, and on each step of the wheel while it
            is armed) or typed a number and pressed Enter or left the box.
        typed_unread(text): the person left the box holding no number.
        released(): the person let go of the slider or stepped it with the wheel.
    """

    committed = Signal(float, str)
    typed_unread = Signal(str)
    released = Signal()

    def __init__(
        self,
        label: str,
        *,
        step: float,
        decimals: int,
        integer: bool = False,
        live: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._step = step
        self._decimals = decimals
        self._integer = integer
        self._live = live
        self._low = 0.0
        self._high = 1.0

        self._label = QLabel(label)
        self._label.setMinimumWidth(72)
        self._slider = ArmedSlider(Qt.Orientation.Horizontal)
        self._box = _TypedBox()
        self._box.setFixedWidth(72)
        self._box.setAlignment(Qt.AlignmentFlag.AlignRight)
        # The C locale, so the box reads '0.5' on every host, as the API takes it.
        validator = QIntValidator() if integer else QDoubleValidator()
        validator.setLocale(QLocale.c())
        if isinstance(validator, QDoubleValidator):
            validator.setNotation(QDoubleValidator.Notation.StandardNotation)
        self._box.setValidator(validator)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._label)
        layout.addWidget(self._slider, 1)
        layout.addWidget(self._box)

        self._slider.valueChanged.connect(self._slider_moved)
        self._slider.set_by_hand.connect(self._slider_set)
        self._box.editingFinished.connect(self._box_finished)
        self._box.left_unread.connect(self.typed_unread)

    # -- display -------------------------------------------------------------

    def set_range(self, low: float, high: float) -> None:
        """Show the slider from ``low`` to ``high``; the box takes any number."""
        self._low, self._high = float(low), float(high)
        positions = max(1, round((self._high - self._low) / self._step))
        with signals_blocked(self._slider):
            self._slider.setRange(0, positions)

    def show_value(self, value: float | None) -> None:
        """Show ``value`` on the slider (at the nearest end it can reach) and in the box.

        Each is left alone while the person is on it. None empties the box.
        """
        if not self._slider.isSliderDown() and value is not None:
            with signals_blocked(self._slider):
                self._slider.setValue(self._position_of(value))
        if not self._box.hasFocus():
            with signals_blocked(self._box):
                self._box.setText('' if value is None else self._text_of(value))
                self._box.setModified(False)

    def put_back(self, value: float | None) -> None:
        """Show ``value`` in the box now, the person's entry with it, focused or not."""
        with signals_blocked(self._box):
            self._box.setText('' if value is None else self._text_of(value))
            self._box.setModified(False)

    def set_track(self, colour: tuple[float, float, float]) -> None:
        """Draw the slider's value track in ``colour``, as Kivy's in its channel's."""
        self._slider.set_track(colour)

    def set_tooltip(self, text: str) -> None:
        for widget in (self._label, self._slider, self._box):
            widget.setToolTip(text)

    # -- conversions ---------------------------------------------------------

    def _text_of(self, value: float) -> str:
        if self._integer:
            return str(int(value))
        return (
            f'{value:.{self._decimals}f}'.rstrip('0').rstrip('.')
            if self._decimals
            else f'{value:g}'
        )

    def _position_of(self, value: float) -> int:
        low, high = self._low, self._high
        if high <= low:
            return 0
        shown = min(max(float(value), low), high)
        return round((shown - low) / (high - low) * self._slider.maximum())

    def _value_at(self, position: int) -> float:
        low, high = self._low, self._high
        fraction = position / max(1, self._slider.maximum())
        value = low + (high - low) * fraction
        if self._integer:
            return float(round(value))
        return round(value, self._decimals)

    # -- the person's gestures -----------------------------------------------

    def _slider_moved(self, position: int) -> None:
        value = self._value_at(position)
        if not self._box.hasFocus():
            with signals_blocked(self._box):
                self._box.setText(self._text_of(value))
        # A live row writes every change the person makes, as Kivy's on_value
        # (display writes block the signal); any other writes on set_by_hand.
        if self._live:
            self.committed.emit(value, Gesture.SLIDER)

    def _slider_set(self) -> None:
        if not self._live:
            self.committed.emit(self._value_at(self._slider.value()), Gesture.SLIDER)
        self.released.emit()

    def _box_finished(self) -> None:
        # Enter and leaving the box both finish it; an entry left as it was
        # shown is no request.
        if not self._box.isModified():
            return
        self._box.setModified(False)
        text = self._box.text()
        self.committed.emit(float(int(text) if self._integer else float(text)), Gesture.TEXT)

    @property
    def typed_text(self) -> str:
        """The box's text as the person left it."""
        return self._box.text()


@contextlib.contextmanager
def signals_blocked(widget: QObject) -> Iterator[None]:
    """Block ``widget``'s signals for a display write, restoring what they were."""
    was = widget.blockSignals(True)
    try:
        yield
    finally:
        widget.blockSignals(was)
