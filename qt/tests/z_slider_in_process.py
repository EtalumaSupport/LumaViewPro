# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Z slider shows where Z is and offers Z's own travel, and a person's touch sends Z where the handle was left.

A handle drawn anywhere but at Z would send the objective there at the first
touch, and one that offered another model's travel would offer heights this
scope cannot reach. While a move asked for on the slider has not answered,
the handle stays under the hand; the answer draws the target that stands:
the move's, or the one before it when the move was refused.

The scope is a simulated LS720, whose Z travel is shorter than the LS850's.
The handle is worked by the mouse and its wheel, and what Z was sent to is
read from the motion API. The module enters an installation at import, so
it runs in a pytest process of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(microscope='LS720', prefix='lvp_qt_z_slider_')
testing.enter(_INSTALLATION)

import contextlib  # noqa: E402
import threading  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionSlider  # noqa: E402

from qt.tests.in_process import (  # noqa: E402
    drain_redraws,
    panel_context,
    pump_until,
    started_session,
)

_STOOD_UM = 300.0
# The slider's units: a tenth of a um.
_STEPS_PER_UM = 10


@pytest.fixture(scope='module')
def started():
    with started_session(_INSTALLATION) as started:
        yield started


@pytest.fixture
def z(started):
    """The Motion panel opened over a scope whose Z stands at 300 um, as ``(app, session, panel, slider)``."""
    app, session = started
    from qt.armed_slider import ArmedSlider
    from qt.panels.motion import MotionPanel

    moved = session.scope.motion.start_move_z(_STOOD_UM)
    pump_until(app, moved.done)
    drain_redraws(app)
    # Opened with Z already there, as the window opens it: nothing here asks it to draw.
    panel = MotionPanel(panel_context(session))
    page = panel.sections()[0].widget
    page.show()
    app.processEvents()
    [slider] = [
        s for s in page.findChildren(ArmedSlider) if s.accessibleIdentifier() == 'Z_POSITION_SLIDER'
    ]
    yield app, session, panel, slider
    _answered(app, session)
    panel.close_panel()
    drain_redraws(app)
    page.close()


def _z_target(session) -> float:
    return session.scope.motion.target_positions['Z']


def _handle(slider):
    option = QStyleOptionSlider()
    slider.initStyleOption(option)
    return slider.style().subControlRect(
        QStyle.ComplexControl.CC_Slider, option, QStyle.SubControl.SC_SliderHandle, slider
    )


def _click(slider, y: int) -> None:
    at = QPoint(slider.width() // 2, y)
    QTest.mouseClick(slider, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at)


def _let_go_at(slider, fraction: float) -> float:
    """Click the track ``fraction`` of the way up it; the um the handle was left at."""
    before = slider.value()
    _click(slider, round((slider.height() - 1) * (1 - fraction)))
    assert slider.value() != before, 'the click landed on the handle, not the track'
    return slider.value() / _STEPS_PER_UM


def _roll(slider, notches: int) -> None:
    """Roll the wheel over the slider, a notch an event, away from the person."""
    center = slider.rect().center()
    for _ in range(notches):
        QApplication.sendEvent(
            slider,
            QWheelEvent(
                QPointF(center),
                QPointF(slider.mapToGlobal(center)),
                QPoint(),
                QPoint(0, 120),
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
                Qt.ScrollPhase.NoScrollPhase,
                False,
            ),
        )


@contextlib.contextmanager
def _motion_lane_held(session):
    """Moves asked meanwhile wait, unanswered, until the block ends."""
    from _lumascope.modules.sequential_io_executor import IOTask

    gate, holding = threading.Event(), threading.Event()

    def hold() -> None:
        holding.set()
        gate.wait(30)

    session.motion_executor.put(IOTask(action=hold))
    assert holding.wait(10)
    try:
        yield
    finally:
        gate.set()


def _behind_the_moves_asked(session) -> threading.Event:
    """Set once every move asked so far has been answered: run on the motion lane, or refused by it."""
    from _lumascope.modules.sequential_io_executor import IOTask

    done = threading.Event()
    session.motion_executor.put(
        IOTask(action=lambda: None, callback=lambda *_args, **_kwargs: done.set())
    )
    return done


def _answered(app, session) -> None:
    """Every move asked so far is answered, and what it posted to the window is drawn."""
    pump_until(app, _behind_the_moves_asked(session).is_set)
    drain_redraws(app)


def _settle(app, panel) -> None:
    """The handle has rested, and the move it asks for is on the motion lane."""
    pump_until(app, lambda: not panel._z_slider_settle.isActive())


def test_the_slider_opens_at_z_so_its_first_touch_moves_z_by_that_touch_alone(z):
    app, session, _panel, slider = z
    assert slider.value() == _STOOD_UM * _STEPS_PER_UM, (
        f'opened at {slider.value() / _STEPS_PER_UM} um with Z at {_STOOD_UM} um'
    )
    _click(slider, _handle(slider).center().y())
    _roll(slider, 1)
    pump_until(app, lambda: _z_target(session) != _STOOD_UM)
    _answered(app, session)
    assert _z_target(session) == pytest.approx(_STOOD_UM + 0.1, abs=0.01)


def test_the_slider_offers_the_travel_this_scope_reports_and_its_top_is_reached(z):
    app, session, _panel, slider = z
    travel = session.scope.motion.axis_limits('Z')
    offered = (slider.minimum() / _STEPS_PER_UM, slider.maximum() / _STEPS_PER_UM)
    assert offered == pytest.approx((travel.min_um, travel.max_um), abs=0.05)
    assert _let_go_at(slider, 1.0) == offered[1]
    pump_until(app, lambda: _z_target(session) != _STOOD_UM)
    assert _z_target(session) == pytest.approx(travel.max_um, abs=0.05)


def test_the_first_of_two_releases_answering_leaves_the_second_under_the_hand(z):
    from _lumascope.modules.sequential_io_executor import IOTask

    app, session, panel, slider = z
    with _motion_lane_held(session):
        first = _let_go_at(slider, 0.5)
        _settle(app, panel)
        first_ran = threading.Event()
        session.motion_executor.put(IOTask(action=first_ran.set))
        second = _let_go_at(slider, 0.9)
    # Waited for with the window's loop stopped, so the first move's answer is drawn
    # while the second release still rests, unsent.
    assert first_ran.wait(10)
    drain_redraws(app)
    assert _z_target(session) == pytest.approx(first, abs=0.05)
    assert slider.value() / _STEPS_PER_UM == second, "the first move's answer drew its own target"
    _settle(app, panel)
    _answered(app, session)
    assert _z_target(session) == pytest.approx(second, abs=0.05)
    assert slider.value() / _STEPS_PER_UM == second


def test_a_refused_move_leaves_the_handle_at_the_target_that_stood(z):
    """A client takes control between the release and its move, so the move is refused where it enters."""
    app, session, panel, slider = z
    try:
        with _motion_lane_held(session):
            asked = _let_go_at(slider, 0.6)
            _settle(app, panel)
            answered = _behind_the_moves_asked(session)
            session.take_control('a test client')
            panel.redraw()
            shown = slider.value() / _STEPS_PER_UM
            assert shown == asked, 'drawn back before the move was answered'
        pump_until(app, answered.is_set)
        drain_redraws(app)
        assert _z_target(session) == _STOOD_UM
        assert slider.value() / _STEPS_PER_UM == _STOOD_UM
    finally:
        session.take_back_control()


def test_a_wheel_roll_over_the_slider_keeps_every_notch(z):
    """Three notches, their move sent and not answered, then three more; the panel is redrawn
    after each, as a position event of the earlier move redraws it."""
    app, session, panel, slider = z
    _click(slider, _handle(slider).center().y())
    _settle(app, panel)
    _answered(app, session)
    with _motion_lane_held(session):
        for _ in range(2):
            for _ in range(3):
                _roll(slider, 1)
                panel.redraw()
            _settle(app, panel)
            panel.redraw()
    _answered(app, session)
    assert _z_target(session) == pytest.approx(_STOOD_UM + 0.6, abs=0.01)
    assert slider.value() == _STOOD_UM * _STEPS_PER_UM + 6
