# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Z slider stays where the person let go until the move they asked for has answered, as Kivy's.

Until a person's Z move is written, the API's Z target is the earlier
move's, and a redraw in that time (each of the earlier move's position
events) drew the handle back to it. The Motion panel holds the slider while
the move gathers in its settle and until its request has answered; the
request's own redraw draws the target it answered. With the controls locked
nothing is submitted, so the slider is redrawn at once.

The real panel, ``gui_request``, motion lane and simulated scope run; the
UI thread is Qt's loop, so a request's redraw runs only when the test runs
the loop. The module enters an installation at import, so it runs in a
pytest process of its own, started by ``test_z_slider_hold``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_z_hold_')
testing.enter(_INSTALLATION)

import threading  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from qt.dispatch import install_ui_dispatcher  # noqa: E402
from qt.tests.in_process import panel_context, pump_until  # noqa: E402

_STOOD_UM = 300.0
# The slider's units: Kivy's tenth of a um.
_STEPS_PER_UM = 10


@pytest.fixture(scope='module')
def session():
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    from _lumascope.modules.scope_session import ScopeSession

    try:
        with testing.isolated_session(_INSTALLATION) as session:
            install_ui_dispatcher()
            try:
                yield app, session
            finally:
                ScopeSession.set_ui_dispatcher(None)
    finally:
        _INSTALLATION.remove()


@pytest.fixture
def panel(session):
    """The Motion panel over a homed simulated scope whose Z target is 300 um, drawn there."""
    app, session = session
    from qt.panels.motion import MotionPanel

    # The start forms: this thread is the UI thread, where a wait is refused.
    motion = session.scope.motion
    if any(p.position_um is None for p in motion.axis_positions.values()):
        homed = motion.start_home()
        pump_until(app, homed.done)
    moved = motion.start_move_z(_STOOD_UM)
    pump_until(app, moved.done)
    panel = MotionPanel(panel_context(session))
    panel.redraw()
    app.processEvents()
    assert panel._z_slider.value() == _STOOD_UM * _STEPS_PER_UM
    yield app, session, panel
    panel.deleteLater()
    app.processEvents()


def _release_at(app, panel, um: float) -> None:
    """What the person does: the handle left at ``um`` and let go; then the settle sends the move."""
    slider = panel._z_slider
    slider.setValue(round(um * _STEPS_PER_UM))
    slider.set_by_hand.emit()
    pump_until(app, lambda: not panel._z_slider_settle.isActive())


def _hold_the_lane(lane) -> threading.Event:
    """Keep the motion lane busy until the returned event is set."""
    from _lumascope.modules.sequential_io_executor import IOTask

    gate = threading.Event()
    started = threading.Event()

    def _hold():
        started.set()
        gate.wait(10)

    lane.put(IOTask(action=_hold))
    assert started.wait(5)
    return gate


def _drain(lane) -> None:
    from _lumascope.modules.sequential_io_executor import IOTask

    done = threading.Event()
    lane.put(IOTask(action=done.set))
    assert done.wait(10)


def test_a_release_is_held_until_its_move_answers_then_drawn_at_its_target(panel):
    app, session, panel = panel
    slider = panel._z_slider
    gate = _hold_the_lane(session.motion_executor)
    try:
        _release_at(app, panel, 500.0)
        # A redraw while the move waits on the lane: the earlier move's position event.
        panel.redraw()
        assert slider.value() == 5000, 'drawn back while the move waited on the lane'
    finally:
        gate.set()
    _drain(session.motion_executor)
    pump_until(app, lambda: session.scope.motion.target_positions['Z'] == 500.0)
    app.processEvents()
    assert slider.value() == 5000


def test_a_release_the_lock_refuses_is_redrawn_at_once(panel):
    """A control session locks the controls: nothing is submitted, so no answer will come."""
    app, session, panel = panel
    session.take_control('a test client')
    try:
        pump_until(app, lambda: session.controls_lock.controls_locked)
        _release_at(app, panel, 500.0)
        assert session.scope.motion.target_positions['Z'] == _STOOD_UM
        assert panel._z_slider.value() == _STOOD_UM * _STEPS_PER_UM
    finally:
        session.take_back_control()
