# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The LS720's Calibrate XY steps, worked by their own buttons in the real window over a simulated LS720.

A person's centering of a well is a small move, asked the way a right click
on the image asks its own (``gestures.submit_move``); the two shifts are the
ones found on SN7083. The window is fitted and shown with its image not
drawn, so it needs no OpenGL. What the calibration itself accepts is the
API's (``tests/test_the_ls720s_xy_calibration.py``).

The module enters an installation at import, so it runs in a pytest process
of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(microscope='LS720', prefix='lvp_qt_calibration_')
testing.enter(_INSTALLATION)

import contextlib  # noqa: E402
import threading  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from qt.tests.in_process import drain_redraws, pump_until, started_session  # noqa: E402

# How far SN7083's A1 was from where the shipped values put it, then its AF48 from where A1's shift did.
A1_OFF_UM = (-185.0, 1303.7)
AF48_OFF_UM = (-256.0, 351.5)


class Bench:
    """The window over the session, and a person's acts on it."""

    def __init__(self, app, session, window) -> None:
        self.app, self.session, self.window = app, session, window
        self.motion = session.scope.motion
        self.steps = window.calibration_steps
        self.outcomes: list = []
        panels = {panel.title: panel for panel in window.panels}
        self.xy = panels['Objective Control']
        self.crosshairs_box = panels['Microscope Settings']._crosshairs

    def named(self, name):
        from PySide6.QtWidgets import QAbstractButton

        (found,) = [
            b for b in self.window.findChildren(QAbstractButton) if b.accessibleIdentifier() == name
        ]
        return found

    def press(self, button) -> None:
        """A click the window sends on: one on a disabled or hidden button does nothing."""
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)

    def press_ready(self, button) -> None:
        pump_until(self.app, lambda: button.isVisible() and button.isEnabled())
        self.press(button)

    def at_step(self, button) -> None:
        """Until the step ``button`` belongs to is shown and the stage has come to rest there."""
        pump_until(self.app, lambda: button.isVisible() and button.isEnabled())

    def center(self, off_um) -> None:
        from qt import gestures

        dx_um, dy_um = off_um
        gestures.submit_move(
            self.session, 'CENTER', lambda: self.motion.start_move_xy_by(dx_um, dy_um)
        )

    def centered(self, off_um) -> None:
        self.center(off_um)
        wait_for_the_lane(self)
        pump_until(self.app, self.at_rest)

    def at_rest(self) -> bool:
        return all(self.motion.axis_positions[axis].state == 'idle' for axis in ('X', 'Y'))

    def target(self):
        target = self.motion.target_positions
        return target['X'], target['Y']

    def index(self):
        return self.motion.xy_calibration_wells().index_position

    def to_af48(self) -> None:
        """Both wells reached, A1 centered, AF48 where the scope drove to it."""
        self.press_ready(self.steps.go_to_a1_button)
        self.at_step(self.steps.next_button)
        self.centered(A1_OFF_UM)
        self.press_ready(self.steps.next_button)
        self.at_step(self.steps.accept_button)


def wait_for_the_lane(bench) -> None:
    """Until the motion lane has run what was asked of it before this, and the window has drawn it."""
    from _lumascope.modules.sequential_io_executor import IOTask

    ran = threading.Event()
    bench.session.motion_executor.put(IOTask(action=ran.set))
    pump_until(bench.app, ran.is_set)
    drain_redraws(bench.app)


@contextlib.contextmanager
def the_lane_held(session):
    """The motion lane busy: what is asked meanwhile waits behind it, in order."""
    from _lumascope.modules.sequential_io_executor import IOTask

    begun, go = threading.Event(), threading.Event()

    def hold() -> None:
        begun.set()
        go.wait(20)

    session.motion_executor.put(IOTask(action=hold))
    assert begun.wait(10)
    try:
        yield
    finally:
        go.set()


@pytest.fixture(scope='module')
def fitted():
    with started_session(_INSTALLATION) as (app, session):
        from _lumascope.modules.plugins import PluginsToLoad
        from _lumascope.rest.served import ServedBeside
        from qt.main_window import MainWindow

        session._load_plugins(PluginsToLoad.ALL_BUT_ENGINEERING)
        home = session.scope.motion.start_home('ALL')
        pump_until(app, home.done, 60)
        window = MainWindow('calibration', lambda: None)
        window.resize(1366, 720)
        window.show()
        for _piece in window.fit(session, ServedBeside(lambda session: None)):
            pass
        for panel in window._canvas.side_panels:
            panel.show()
        bench = Bench(app, session, window)
        session.add_outcome_listener(bench.outcomes.append)
        try:
            yield bench
        finally:
            window.release()
            window.allow_close()
            window.close()
            drain_redraws(app)


@pytest.fixture
def bench(fitted):
    """The strip open at its first step on an uncalibrated stage at rest, the crosshairs off and nothing told yet."""
    pump_until(fitted.app, fitted.at_rest)
    fitted.motion.clear_xy_calibration()
    fitted.window.live_view.set_crosshairs(False)
    fitted.window.select_panel('XY Stage Control')
    wait_for_the_lane(fitted)
    fitted.outcomes.clear()
    fitted.press_ready(fitted.named('CALIBRATE_XY'))
    assert fitted.steps.go_to_a1_button.isVisible()
    yield fitted
    wait_for_the_lane(fitted)
    pump_until(fitted.app, fitted.at_rest)
    if fitted.steps.isVisible():
        fitted.press_ready(fitted.steps.cancel_button)
    assert not fitted.steps.isVisible()


def test_two_centered_wells_calibrate_and_the_window_shows_the_new_place_with_no_move(bench):
    from _lumascope.modules.coord_transformations import StagePosition

    steps = bench.steps
    shipped = bench.index()
    bench.to_af48()
    bench.centered(AF48_OFF_UM)
    board = bench.session.scope._motion_driver._backend.board
    stood = board.position('X'), board.position('Y')
    boxes = bench.xy._x_box.text(), bench.xy._y_box.text()
    stage_map = bench.xy.context.stage_map
    drawn = stage_map.grab().toImage()

    bench.press_ready(steps.accept_button)
    pump_until(bench.app, lambda: not steps.isVisible())
    drain_redraws(bench.app)

    # The index moves by the average of the two shifts, in whole um.
    assert bench.index() == StagePosition(
        x_um=float(round(shipped.x_um - (A1_OFF_UM[0] + AF48_OFF_UM[0] / 2))),
        y_um=float(round(shipped.y_um - (A1_OFF_UM[1] + AF48_OFF_UM[1] / 2))),
    )
    assert (board.position('X'), board.position('Y')) == stood
    assert bench.xy._x_box.text() != boxes[0]
    assert bench.xy._y_box.text() != boxes[1]
    assert stage_map.grab().toImage() != drawn
    assert not bench.window.live_view.crosshairs_shown
    assert bench.outcomes == []


def test_next_takes_a1_where_a_centering_move_asked_just_before_it_puts_it(bench):
    steps = bench.steps
    bench.press_ready(steps.go_to_a1_button)
    bench.at_step(steps.next_button)
    at = bench.target()
    af48 = bench.motion.xy_calibration_wells().af48

    with the_lane_held(bench.session):
        bench.center(A1_OFF_UM)
        bench.press(steps.next_button)
    bench.at_step(steps.accept_button)

    # AF48 is approached by A1's shift, so the shift was seen; a microstep is 0.16 um.
    assert bench.target() == pytest.approx(
        (af48.x_um + A1_OFF_UM[0], af48.y_um + A1_OFF_UM[1]), abs=0.5
    )
    taken = steps._a1.place
    assert (taken.x_um, taken.y_um) == pytest.approx(
        (at[0] + A1_OFF_UM[0], at[1] + A1_OFF_UM[1]), abs=0.5
    )


def test_a_second_press_of_any_step_does_nothing_and_says_nothing(bench):
    steps = bench.steps
    a1 = bench.motion.xy_calibration_wells().a1

    QTest.mouseClick(steps.go_to_a1_button, Qt.MouseButton.LeftButton)
    QTest.mouseDClick(steps.go_to_a1_button, Qt.MouseButton.LeftButton)
    pump_until(bench.app, steps.next_button.isVisible)
    # The second click of a slow double click lands where Next now is, the stage under way.
    bench.press(steps.next_button)
    bench.at_step(steps.next_button)
    assert bench.target() == pytest.approx((a1.x_um, a1.y_um), abs=0.5)

    bench.centered(A1_OFF_UM)
    centered_at = bench.target()
    with the_lane_held(bench.session):
        bench.press(steps.next_button)
        bench.press(steps.next_button)
        assert not steps.cancel_button.isEnabled()
        assert not steps.start_over_button.isEnabled()
    bench.at_step(steps.accept_button)
    taken = steps._a1.place
    assert (taken.x_um, taken.y_um) == pytest.approx(centered_at, abs=0.5)

    bench.centered(AF48_OFF_UM)
    with the_lane_held(bench.session):
        bench.press(steps.accept_button)
        bench.press(steps.accept_button)
    pump_until(bench.app, lambda: not steps.isVisible())
    wait_for_the_lane(bench)
    assert bench.outcomes == []


def test_start_over_and_cancel_can_be_pressed_while_the_stage_drives(bench):
    steps = bench.steps
    bench.press_ready(steps.go_to_a1_button)
    pump_until(bench.app, steps.next_button.isVisible)
    assert not bench.at_rest()
    assert not steps.next_button.isEnabled()
    assert steps.cancel_button.isEnabled()

    bench.press(steps.start_over_button)
    assert steps.go_to_a1_button.isVisible()
    assert not steps.start_over_button.isVisible()


def test_a_calibration_cleared_between_the_wells_is_refused_and_the_strip_stays(bench):
    from PySide6.QtWidgets import QPushButton

    from qt import modality

    steps = bench.steps
    # Calibrated first, so the clear between the wells changes where they are read.
    bench.to_af48()
    bench.centered(AF48_OFF_UM)
    bench.press_ready(steps.accept_button)
    pump_until(bench.app, lambda: not steps.isVisible())
    calibrated = bench.index()

    bench.press_ready(bench.named('CALIBRATE_XY'))
    bench.press_ready(steps.go_to_a1_button)
    bench.at_step(steps.next_button)
    bench.centered((40.0, 40.0))
    bench.press_ready(steps.next_button)
    bench.at_step(steps.accept_button)
    bench.centered((40.0, 40.0))

    # Pressed with the strip open, Calibrate XY changes nothing.
    bench.press(bench.named('CALIBRATE_XY'))
    assert steps.accept_button.isVisible()

    bench.press(bench.named('CLEAR_XY_CALIBRATION'))
    pump_until(bench.app, lambda: modality.held_by() is not None)
    assert bench.index() == calibrated
    (clear,) = [
        b for b in modality.held_by().findChildren(QPushButton) if b.text() == 'Clear Calibration'
    ]
    clear.click()
    pump_until(bench.app, lambda: bench.index() != calibrated)
    shipped = bench.index()

    bench.press_ready(steps.accept_button)
    pump_until(bench.app, lambda: bench.outcomes)
    wait_for_the_lane(bench)
    assert [n.title for n in bench.outcomes] == ['XY Calibration Not Changed']
    assert 'changed after these wells were centered' in bench.outcomes[0].detail
    assert steps.accept_button.isVisible()
    assert bench.index() == shipped


def test_a1_nobody_centered_is_refused_and_the_person_centers_it_and_goes_on(bench):
    steps = bench.steps
    bench.press_ready(steps.go_to_a1_button)
    bench.at_step(steps.next_button)
    at_a1 = bench.target()

    bench.press(steps.next_button)
    pump_until(bench.app, lambda: bench.outcomes)
    wait_for_the_lane(bench)
    assert [n.reason for n in bench.outcomes] == ['a1_not_centered']
    assert steps.next_button.isVisible()
    assert bench.target() == at_a1

    bench.centered(A1_OFF_UM)
    bench.press_ready(steps.next_button)
    bench.at_step(steps.accept_button)


def test_af48_nobody_centered_is_refused_and_the_person_centers_it_and_accepts_again(bench):
    steps = bench.steps
    shipped = bench.index()
    bench.to_af48()

    bench.press(steps.accept_button)
    pump_until(bench.app, lambda: bench.outcomes)
    wait_for_the_lane(bench)
    assert 'Well AF48 was not centered' in bench.outcomes[0].detail
    assert steps.accept_button.isVisible()
    assert bench.index() == shipped

    bench.centered(AF48_OFF_UM)
    bench.press_ready(steps.accept_button)
    pump_until(bench.app, lambda: not steps.isVisible())
    assert bench.index() != shipped


def test_cancel_after_both_wells_leaves_the_calibration_as_it_was(bench):
    shipped = bench.index()
    bench.to_af48()
    bench.centered(AF48_OFF_UM)

    bench.press_ready(bench.steps.cancel_button)

    assert not bench.steps.isVisible()
    wait_for_the_lane(bench)
    assert bench.index() == shipped


def test_the_steps_turn_the_crosshairs_on_and_leave_a_persons_own_choice_alone(bench):
    steps, live_view = bench.steps, bench.window.live_view
    bench.press_ready(steps.go_to_a1_button)
    pump_until(bench.app, steps.next_button.isVisible)
    assert live_view.crosshairs_shown
    assert bench.crosshairs_box.isChecked()

    # Turned off and on by hand since, they are the person's: they stay on.
    bench.crosshairs_box.click()
    bench.crosshairs_box.click()
    bench.press_ready(steps.cancel_button)
    assert live_view.crosshairs_shown

    # On before the steps, they stay on after them.
    bench.press_ready(bench.named('CALIBRATE_XY'))
    bench.press_ready(steps.go_to_a1_button)
    pump_until(bench.app, steps.next_button.isVisible)
    bench.press_ready(steps.cancel_button)
    assert live_view.crosshairs_shown


def test_a_held_scope_grays_the_steps_that_act_and_not_cancel(bench):
    steps = bench.steps
    bench.session.take_control('a plate reader')
    try:
        pump_until(bench.app, lambda: not steps.go_to_a1_button.isEnabled())
        assert steps.cancel_button.isEnabled()
    finally:
        bench.session.take_back_control()
    pump_until(bench.app, steps.go_to_a1_button.isEnabled)


def test_every_step_fits_between_the_side_panels_with_the_notices_under_it(bench):
    steps, canvas = bench.steps, bench.window._canvas
    size = bench.window.size()
    line = canvas.notice_strip.add('Heading', 'Words')
    left, right = canvas.side_panels

    def fits() -> None:
        bench.app.processEvents()
        assert left.geometry().right() < steps.x()
        assert steps.geometry().right() < right.x()
        shown = [
            b
            for b in (
                steps.go_to_a1_button,
                steps.next_button,
                steps.accept_button,
                steps.start_over_button,
                steps.cancel_button,
            )
            if b.isVisible()
        ]
        for inside in (steps.words, *shown):
            assert steps.rect().contains(inside.geometry()), steps.words.text()
        # Every wrapped line of the words has its height.
        assert steps.words.height() >= steps.words.heightForWidth(steps.words.width())
        for button in shown:
            assert button.width() >= button.sizeHint().width()
            assert canvas.childAt(button.mapTo(canvas, button.rect().center())) is button
        assert canvas.notice_strip.y() > steps.geometry().bottom()

    try:
        bench.window.resize(1024, 600)
        fits()
        bench.press_ready(steps.go_to_a1_button)
        bench.at_step(steps.next_button)
        fits()
        bench.centered(A1_OFF_UM)
        bench.press_ready(steps.next_button)
        bench.at_step(steps.accept_button)
        fits()
        # A folded panel gives its room to the steps.
        narrow = steps.width()
        left.tab.click()
        fits()
        assert steps.width() > narrow
        left.tab.click()

        bench.press_ready(steps.cancel_button)
        assert canvas.notice_strip.y() < 10
    finally:
        line.close()
        bench.window.resize(size)
        bench.app.processEvents()
