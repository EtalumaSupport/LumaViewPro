# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""One number a channel shows twice, on a slider and in a typed box: ``ValueRow``.

The slider's ends, step and per-press nudge are a display hint (the
session's ``channel_sliders``): a typed value goes to the API as typed,
whatever the slider can show, and the API stores it, clamps it and tells, or
refuses it and tells. The row only reports what the person did
(``committed``) and shows what it is handed (``show_value``).

A row under the person's hand is not redrawn: a slider being dragged keeps
its position, since the store lags the drag by its lane; a box being typed
in keeps its text until it is left (``qt.commit_box.CommitBox``). A display
write to the slider blocks its signals, so showing a value is never
mistaken for a person's gesture; the box emits only the person's commit.
"""

from __future__ import annotations

import contextlib
import enum
from collections.abc import Iterator

from PySide6.QtCore import QLocale, QObject, Qt, Signal
from PySide6.QtGui import QDoubleValidator, QIntValidator
from PySide6.QtWidgets import QHBoxLayout, QLabel, QWidget

from _lumascope.modules.channel_record import SliderSpan
from qt.armed_slider import ArmedSlider
from qt.commit_box import CommitBox
from qt.control_names import name_control


# PgUp and PgDn move this many presses, Qt's own ratio of page to step.
_PAGE_PRESSES = 10


class Gesture(enum.StrEnum):
    """How a person set a row's value: the record names them apart."""

    SLIDER = 'slider'
    TEXT = 'text'


class ValueRow(QWidget):
    """A label, a slider and a typed box for one number.

    Signals:
        committed(value, gesture): the person set the slider (every change
            when ``live``, as Kivy's ``on_value``; else on letting go of it, a
            press on its track included, and on each step of the wheel while it
            is armed) or typed a number and pressed Enter or left the box.
        typed_unread(text): the person committed the box holding no number.
        released(): the person let go of the slider or stepped it with the wheel.
    """

    committed = Signal(float, str)
    typed_unread = Signal(str)
    released = Signal()

    def __init__(
        self,
        label: str,
        *,
        decimals: int,
        integer: bool = False,
        live: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._decimals = decimals
        self._integer = integer
        self._live = live
        self._low = 0.0
        self._high = 1.0
        self._step = 1.0

        self._label = QLabel(label)
        self._label.setMinimumWidth(72)
        self._slider = ArmedSlider(Qt.Orientation.Horizontal)
        self._box = CommitBox()
        # A drawer's boxes are one column.
        self._box.holds_number('9999.99', column_px=72)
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
        self._box.committed.connect(self._box_committed)

    # -- display -------------------------------------------------------------

    def set_range(self, span: SliderSpan) -> None:
        """Show the slider over ``span``; the box takes any number.

        A drag lands on the span's step; an arrow or a wheel notch moves its
        nudge, and PgUp or PgDn ten nudges, so a page stays the larger
        step. With an end not known (None) the slider has no span to show,
        so it is disabled and empty; the box still sends what is typed.
        """
        ranged = span.min is not None and span.max is not None
        self._slider.setEnabled(ranged)
        self._low, self._high = (float(span.min), float(span.max)) if ranged else (0.0, 0.0)
        self._step = float(span.step)
        positions = max(1, round((self._high - self._low) / self._step)) if ranged else 0
        press = max(1, round(span.nudge / span.step))
        with signals_blocked(self._slider):
            self._slider.setRange(0, positions)
            self._slider.setSingleStep(press)
            self._slider.setPageStep(_PAGE_PRESSES * press)

    def show_value(self, value: float | None) -> None:
        """Show ``value`` on the slider (at the nearest end it can reach) and in the box.

        Each is left alone while the person is on it. None empties the box.
        """
        if not self._slider.isSliderDown() and value is not None:
            with signals_blocked(self._slider):
                self._slider.setValue(self._position_of(value))
        self._box.show_text('' if value is None else self._text_of(value))

    def put_back(self, value: float | None) -> None:
        """Show ``value`` in the box now, the person's entry with it, focused or not."""
        self._box.put_back('' if value is None else self._text_of(value))

    def set_track(self, color: tuple[float, float, float]) -> None:
        """Draw the slider's value track in ``color``, as Kivy's in its channel's."""
        self._slider.set_track(color)

    def name_parts(self, *, box: str, slider: str) -> None:
        """Name the box and the slider (``qt.control_names``)."""
        name_control(self._box, box)
        name_control(self._slider, slider)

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
        if self._high <= self._low:
            return 0
        position = round((float(value) - self._low) / self._step)
        return min(max(position, 0), self._slider.maximum())

    def _value_at(self, position: int) -> float:
        # The last position is the top, where the span is no whole number of steps.
        if position >= self._slider.maximum():
            return self._high
        value = self._low + position * self._step
        if self._integer:
            return float(round(value))
        return round(value, self._decimals)

    # -- the person's gestures -----------------------------------------------

    def _slider_moved(self, position: int) -> None:
        value = self._value_at(position)
        self._box.show_text(self._text_of(value))
        # A live row writes every change the person makes, as Kivy's on_value
        # (display writes block the signal); any other writes on set_by_hand.
        if self._live:
            self.committed.emit(value, Gesture.SLIDER)

    def _slider_set(self) -> None:
        if not self._live:
            self.committed.emit(self._value_at(self._slider.value()), Gesture.SLIDER)
        self.released.emit()

    def _box_committed(self, text: str) -> None:
        # Enter on the box, or leaving it edited; an entry that is no number
        # is the owner's to put back and record, as Kivy's typed_number.
        try:
            value = float(int(text) if self._integer else float(text))
        except ValueError:
            self.typed_unread.emit(text)
            return
        self.committed.emit(value, Gesture.TEXT)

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
