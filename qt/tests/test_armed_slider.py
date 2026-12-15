# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every slider in the window takes the wheel only once clicked, as Kivy's ``ModSlider``, and keys once focused.

Pins ``qt.armed_slider.ArmedSlider``'s contract, and ``ValueRow``'s writes
through it:
- unclicked, it lets the wheel through to the panel and stays where it is;
- a click arms it, and disarms the slider armed before;
- armed, a wheel notch moves it one step, five with Shift, and is one
  ``set_by_hand``; a roll macOS turns sideways under Shift counts as the
  same roll, and a sideways scroll without Shift moves nothing;
- the pointer leaving disarms it;
- a press on the track, off the handle, puts the handle at the press, as
  Kivy's slider jumps to a touch, and its let-go is one ``set_by_hand``;
- clicked, it has the focus and takes keys, as a desktop app's slider:
  the arrows a step, PgUp and PgDn a page, each one ``set_by_hand``; Home
  and End go through it and move nothing; one made for the arrows alone
  lets the pages through too and stays where it is;
- the cyan border is drawn while it has the focus, and goes with it.
A row writes once per notch, and once per key. No session: the offscreen platform carries the
widgets.
"""

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QScrollArea, QVBoxLayout, QWidget

from _lumascope.modules.channel_record import SliderSpan
from qt.armed_slider import ArmedSlider
from qt.panels.illumination_rows import Gesture, ValueRow


@pytest.fixture
def app():
    return QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])


@pytest.fixture
def panel(app):
    """Two sliders in a panel taller than its scroll area, as a drawer's body."""
    area = QScrollArea()
    body = QWidget()
    layout = QVBoxLayout(body)
    first, second = ArmedSlider(), ArmedSlider()
    for slider in (first, second):
        slider.setRange(0, 100)
        slider.setValue(50)
        layout.addWidget(slider)
    layout.addSpacing(2000)
    area.setWidget(body)
    area.resize(300, 200)
    area.show()
    QTest.qWaitForWindowExposed(area)
    yield area, first, second
    area.close()


def wheel(widget, notches: float, shift: bool = False, sideways: bool = False) -> bool:
    """One wheel event over ``widget``'s center; positive rolls away. True when the widget took it.

    ``sideways`` sends the angle as the horizontal part, as macOS sends a
    wheel's roll while Shift is held, or a trackpad's sideways drift.

    A real wheel's event is spontaneous, and Qt hands one a widget ignores to
    its parent, so the panel scrolls; a test's is not, and Qt hands it on to
    no one. Whether the slider took it is the slider's half of that contract.
    """
    center = QPointF(widget.rect().center())
    event = QWheelEvent(
        center,
        QPointF(widget.mapToGlobal(center.toPoint())),
        QPoint(),
        QPoint(round(notches * 120), 0) if sideways else QPoint(0, round(notches * 120)),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.ShiftModifier if shift else Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(widget, event)
    return event.isAccepted()


def click(slider) -> None:
    """A press and let-go on the handle, which stays where it is."""
    handle = QPoint(
        round(
            slider.width()
            * (slider.value() - slider.minimum())
            / (slider.maximum() - slider.minimum())
        ),
        slider.height() // 2,
    )
    QTest.mouseClick(slider, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, handle)


def test_an_unclicked_slider_lets_the_wheel_through_to_the_panel(panel):
    _area, first, _second = panel
    sets = []
    first.set_by_hand.connect(lambda: sets.append(first.value()))
    assert not wheel(first, -1)
    assert first.value() == 50
    assert sets == []


def test_a_clicked_slider_takes_the_wheel_a_step_a_notch_and_five_with_shift(panel):
    _area, first, _second = panel
    sets = []
    first.set_by_hand.connect(lambda: sets.append(first.value()))
    click(first)
    assert first.armed
    sets.clear()  # the click's own let-go
    assert wheel(first, 1)
    wheel(first, -1)
    wheel(first, -1)
    wheel(first, 1, shift=True)
    assert sets == [51, 50, 49, 54]


def test_a_roll_turned_sideways_under_shift_steps_five_and_a_sideways_drift_alone_none(panel):
    """macOS sends a Shift-held roll as the horizontal part, with the sign the roll has unshifted."""
    _area, first, _second = panel
    click(first)
    sets = []
    first.set_by_hand.connect(lambda: sets.append(first.value()))
    assert wheel(first, 1, sideways=True)
    assert sets == []
    wheel(first, 1, shift=True, sideways=True)
    wheel(first, -1, shift=True, sideways=True)
    wheel(first, -1, shift=True, sideways=True)
    assert sets == [55, 50, 45]


def test_a_trackpads_parts_of_a_notch_make_one_step(panel):
    _area, first, _second = panel
    click(first)
    sets = []
    first.set_by_hand.connect(lambda: sets.append(first.value()))
    wheel(first, 0.5)
    assert sets == []
    wheel(first, 0.5)
    assert sets == [51]


def test_arming_one_slider_disarms_the_other_and_leaving_disarms(panel):
    _area, first, second = panel
    click(first)
    click(second)
    assert second.armed and not first.armed
    assert not wheel(first, -1)
    assert first.value() == 50
    QApplication.sendEvent(second, QEvent(QEvent.Type.Leave))
    assert not second.armed
    assert not wheel(second, -1)
    assert second.value() == 50


def edge_of(slider):
    return slider.grab().toImage().pixelColor(1, slider.height() // 2)


def test_the_focused_slider_draws_the_cyan_border_and_it_goes_with_the_focus(panel):
    """The border marks the slider that takes keys: still there once the pointer leaves, gone with the focus."""
    _area, first, second = panel
    click(first)
    QApplication.sendEvent(first, QEvent(QEvent.Type.Leave))
    edge = edge_of(first)
    assert (edge.red(), edge.blue()) == pytest.approx((26, 255), abs=40)
    assert edge_of(second) != edge
    click(second)
    assert edge_of(first) != edge


def test_a_key_to_the_window_reaches_a_slider_only_once_it_is_clicked(panel):
    """Sent to the window, as a key press is, so the focus decides which widget takes it."""
    area, first, _second = panel
    sets = []
    first.set_by_hand.connect(lambda: sets.append(first.value()))
    QTest.keyClick(area.windowHandle(), Qt.Key.Key_Right)
    assert first.value() == 50
    assert sets == []
    click(first)
    sets.clear()  # the click's own let-go
    QTest.keyClick(area.windowHandle(), Qt.Key.Key_Right)
    assert sets == [51]


def test_a_clicked_slider_takes_the_arrows_and_pages_each_one_set_by_hand(panel):
    _area, first, _second = panel
    first.setPageStep(10)
    click(first)
    assert first.hasFocus()
    sets = []
    first.set_by_hand.connect(lambda: sets.append(first.value()))
    for key in (
        Qt.Key.Key_Right,
        Qt.Key.Key_Up,
        Qt.Key.Key_Left,
        Qt.Key.Key_PageUp,
        Qt.Key.Key_PageDown,
    ):
        QTest.keyClick(first, key)
    # A held arrow's auto-repeats are each a step.
    for _ in range(3):
        QApplication.sendEvent(
            first,
            QKeyEvent(
                QEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier, '', True
            ),
        )
    assert sets == [51, 52, 51, 61, 51, 52, 53, 54]


def test_home_and_end_go_through_a_clicked_slider_and_move_it_nowhere(panel):
    """One key would send an LED's current or an exposure to its end (Eric, gui 68)."""
    _area, first, _second = panel
    click(first)
    assert first.hasFocus()
    before = first.value()
    sets = []
    first.set_by_hand.connect(lambda: sets.append(first.value()))
    passed_on = []
    for key in (Qt.Key.Key_End, Qt.Key.Key_Home):
        event = QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(first, event)
        passed_on.append(not event.isAccepted())
    assert passed_on == [True, True]
    assert (first.value(), sets) == (before, [])


def test_a_slider_for_the_arrows_alone_lets_the_pages_and_ends_through(app):
    """The Z slider's keys: Home or End would send the objective to an end of its travel."""
    slider = ArmedSlider(Qt.Orientation.Vertical, page_keys=False)
    slider.setRange(0, 100)
    slider.setValue(50)
    slider.resize(60, 300)
    slider.show()
    QTest.qWaitForWindowExposed(slider)
    try:
        slider.setFocus()
        sets = []
        slider.set_by_hand.connect(lambda: sets.append(slider.value()))
        passed_on = []
        for key in (Qt.Key.Key_Home, Qt.Key.Key_End, Qt.Key.Key_PageUp, Qt.Key.Key_PageDown):
            event = QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier)
            QApplication.sendEvent(slider, event)
            passed_on.append(not event.isAccepted())
        assert passed_on == [True] * 4
        assert sets == []
        QTest.keyClick(slider, Qt.Key.Key_Up)
        QTest.keyClick(slider, Qt.Key.Key_Down)
        QTest.keyClick(slider, Qt.Key.Key_Down)
        assert sets == [51, 50, 49]
    finally:
        slider.close()


@pytest.mark.parametrize('live', [False, True])
def test_a_row_writes_once_for_each_wheel_notch_and_each_key(app, live):
    """Live or not, a notch or a key is one write: a live row's change, any other's set_by_hand."""
    row = ValueRow('Gain', decimals=1, live=live)
    row.set_range(SliderSpan(0.0, 10.0, 0.5, 0.5))
    row.show_value(2.0)
    row.show()
    QTest.qWaitForWindowExposed(row)
    try:
        written = []
        row.committed.connect(lambda value, gesture: written.append((value, gesture)))
        click(row._slider)
        written.clear()
        wheel(row._slider, 1)
        wheel(row._slider, 1, shift=True)
        # To the window, as a key press is: the click's focus sends it to the slider.
        QTest.keyClick(row.windowHandle(), Qt.Key.Key_Right)
        QTest.keyClick(row.windowHandle(), Qt.Key.Key_Left)
        assert written == [
            (2.5, Gesture.SLIDER),
            (5.0, Gesture.SLIDER),
            (5.5, Gesture.SLIDER),
            (5.0, Gesture.SLIDER),
        ]
    finally:
        row.close()


def test_a_press_moves_a_row_its_spans_nudge_a_page_ten_and_a_drag_lands_on_its_step(app):
    """SliderSpan.nudge: an arrow or a wheel notch moves the nudge, coarser than the grid a drag
    lands on (a transmitted channel's exposure: 0.01 ms grid, 1 ms press); a page stays the larger step."""
    row = ValueRow('Exp', decimals=2, live=True)
    row.set_range(SliderSpan(0.1, 100.0, 0.01, 1.0))
    row.show_value(5.0)
    row.show()
    QTest.qWaitForWindowExposed(row)
    try:
        written = []
        row.committed.connect(lambda value, gesture: written.append(value))
        click(row._slider)
        written.clear()
        window = row.windowHandle()
        QTest.keyClick(window, Qt.Key.Key_Right)
        wheel(row._slider, 1)
        wheel(row._slider, -1, shift=True)
        QTest.keyClick(window, Qt.Key.Key_PageUp)
        row._slider.setValue(row._slider.value() + 1)
        assert written == [6.0, 7.0, 2.0, 12.0, 12.01]
    finally:
        row.close()


def test_a_row_with_no_known_span_has_no_slider_to_move_and_its_box_still_writes(app):
    """An end the session does not know is None: the slider is disabled, never drawn over a made-up span."""
    row = ValueRow('Exp', decimals=2, live=True)
    row.set_range(SliderSpan(None, None, 0.01, 1.0))
    row.show_value(5.0)
    row.show()
    QTest.qWaitForWindowExposed(row)
    try:
        written = []
        row.committed.connect(lambda value, gesture: written.append((value, gesture)))
        # A press on its middle: an empty slider has no handle to find.
        QTest.mouseClick(row._slider, Qt.MouseButton.LeftButton)
        wheel(row._slider, 1)
        box = row._box
        box.setFocus()
        box.selectAll()
        QTest.keyClicks(box, '7.5')
        QTest.keyClick(box, Qt.Key.Key_Return)
        assert not row._slider.isEnabled()
        assert written == [(7.5, Gesture.TEXT)]
    finally:
        row.close()


@pytest.mark.parametrize('orientation', [Qt.Orientation.Horizontal, Qt.Orientation.Vertical])
def test_the_track_from_the_minimum_to_the_handle_is_drawn_in_its_color(app, orientation):
    """Kivy's value track: the minimum's side in the slider's color, the rest not; vertical's minimum is its foot."""
    slider = ArmedSlider(orientation, track=(1.0, 0.0, 0.0))
    slider.setRange(0, 100)
    slider.setValue(50)
    slider.resize(300, 60) if orientation == Qt.Orientation.Horizontal else slider.resize(60, 300)
    slider.show()
    QTest.qWaitForWindowExposed(slider)
    try:
        image = slider.grab().toImage()
        middle = 30
        if orientation == Qt.Orientation.Horizontal:
            value_side, other_side = image.pixelColor(40, middle), image.pixelColor(260, middle)
        else:
            value_side, other_side = image.pixelColor(middle, 260), image.pixelColor(middle, 40)
        assert (value_side.red(), value_side.green(), value_side.blue()) == (255, 0, 0)
        assert (other_side.red(), other_side.green(), other_side.blue()) != (255, 0, 0)
        slider.set_track((0.0, 0.0, 1.0))
        image = slider.grab().toImage()
        repainted = (
            image.pixelColor(40, middle)
            if orientation == Qt.Orientation.Horizontal
            else image.pixelColor(middle, 260)
        )
        assert (repainted.red(), repainted.green(), repainted.blue()) == (0, 0, 255)
    finally:
        slider.close()


@pytest.mark.parametrize('orientation', [Qt.Orientation.Horizontal, Qt.Orientation.Vertical])
def test_a_press_on_the_track_puts_the_handle_there(app, orientation):
    """Kivy's slider jumps to a touch on its track; a page toward it would leave Z 700 um short.

    Parametrized because vertical's minimum is its foot: a press near the top is near the maximum.
    """
    slider = ArmedSlider(orientation)
    slider.setRange(0, 100)
    slider.setValue(50)
    horizontal = orientation == Qt.Orientation.Horizontal
    slider.resize(300, 60) if horizontal else slider.resize(60, 300)
    slider.show()
    QTest.qWaitForWindowExposed(slider)
    sets = []
    slider.set_by_hand.connect(lambda: sets.append(slider.value()))
    try:
        # A tenth of the way from the maximum's end: 90 of 100, give or take the handle's width.
        press = QPoint(270, 30) if horizontal else QPoint(30, 30)
        QTest.mouseClick(slider, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, press)
        assert abs(slider.value() - 90) <= 5
        assert sets == [slider.value()]
    finally:
        slider.close()
