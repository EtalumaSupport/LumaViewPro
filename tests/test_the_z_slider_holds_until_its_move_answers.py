# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Z slider stays where the person let go until the move they asked for has answered.

A release, a typed Z or a wheel tick reaches the API only after the panel's
0.1 s trigger, the MOTION lane and the board's first write; until then the
API's Z target is the earlier move's, and each of that move's position
events drew the handle back to it, then forward once the new move was
written: the flicker. The panel now holds the slider while the person's
move gathers in the trigger and while its request is unanswered, and the
request's own redraw draws the target it answered: the person's, or the one
that stood when the move was refused. With the controls locked nothing is
submitted, so the slider is redrawn at once.

The real ``VerticalControl`` methods, ``gui_request``, MOTION lane and
simulated scope run; the UI thread is a held dispatcher, so a request's
redraw runs only when the test lets the UI thread run.
"""

from __future__ import annotations

import sys
import threading
from types import SimpleNamespace
from unittest import mock

import pytest

from _lumascope.modules.scope_session import ControlsLock, ScopeSession
from _lumascope.modules.sequential_io_executor import IOTask
from _lumascope.modules.ui_queue import UiDispatcher
from tests.scope_fakes import home_sim_scope
from ui.vertical_control import VerticalControl

_STOOD_UM = 300.0
_UNLOCKED = ControlsLock(run_named=None, control_named=None, recording=False)
_RECORDING = ControlsLock(run_named=None, control_named=None, recording=True)


class _HeldUi:
    """The UI thread, run only when the test says: what LVP posts to it waits."""

    def __init__(self):
        self.queue = []

    def schedule(self, func, delay):
        self.queue.append(func)

    def run(self):
        while self.queue:
            queue, self.queue = self.queue, []
            for func in queue:
                func(0)


class _Box:
    def __init__(self):
        self.focus = False
        self.text = ''


class _Slider:
    def __init__(self):
        self.value = 0.0
        self.user_interacting = False


@pytest.fixture
def ui():
    held = _HeldUi()
    ScopeSession.set_ui_dispatcher(UiDispatcher(schedule=held.schedule, thread=None))
    yield held
    ScopeSession.set_ui_dispatcher(None)


def _lock_the_controls(monkeypatch, lock: ControlsLock) -> None:
    # a stand-in by design: the App exists only when lumaviewpro.py runs as
    # the program; the gesture funnel reads one attribute of it, the record.
    app = SimpleNamespace(lock=lock)
    monkeypatch.setattr(sys.modules['kivy.app'].App, 'get_running_app', mock.Mock(return_value=app))


@pytest.fixture
def panel(gui_ctx, monkeypatch):
    """The Z panel over a homed simulated scope whose Z target is 300 um.

    The trigger is fired by the test (``queue_slider_position``), and the
    panel's own Clock redraw runs inline.
    """
    home_sim_scope(gui_ctx.scope)
    gui_ctx.scope.motion.move_z(_STOOD_UM)
    ctrl = VerticalControl.__new__(VerticalControl)
    ctrl.ids = {'z_position_id': _Box(), 'obj_position': _Slider()}
    ctrl._next_pos = None
    ctrl._z_request = None
    ctrl.queue_slider_position_trigger = lambda: None
    gui_ctx.motion_settings = SimpleNamespace(ids={'verticalcontrol_id': ctrl})
    monkeypatch.setattr(
        'ui.vertical_control.Clock.schedule_once', lambda fn, dt: fn(dt), raising=False
    )
    _lock_the_controls(monkeypatch, _UNLOCKED)
    ctrl.ids['obj_position'].value = _STOOD_UM
    return ctrl


def _release_at(panel, um: float) -> None:
    """What the person does: the handle left at ``um`` and released there."""
    panel.ids['obj_position'].value = um
    panel.set_position(um)


def _hold_the_lane(lane) -> threading.Event:
    """Keep the MOTION lane busy until the returned event is set."""
    gate = threading.Event()
    started = threading.Event()

    def _hold():
        started.set()
        gate.wait(10)

    lane.put(IOTask(action=_hold))
    assert started.wait(5)
    return gate


def _drain(lane) -> None:
    done = threading.Event()
    lane.put(IOTask(action=done.set))
    assert done.wait(10)


def test_a_release_is_held_until_its_move_answers_then_drawn_at_its_target(panel, gui_ctx, ui):
    slider = panel.ids['obj_position']
    _release_at(panel, 500.0)

    panel.show_z(_STOOD_UM)
    assert slider.value == 500.0, 'drawn back while the move gathered in the trigger'

    gate = _hold_the_lane(gui_ctx.motion_executor)
    panel.queue_slider_position()
    panel.show_z(_STOOD_UM)
    assert slider.value == 500.0, 'drawn back while the move waited on the lane'

    gate.set()
    _drain(gui_ctx.motion_executor)
    ui.run()

    assert gui_ctx.scope.motion.target_positions['Z'] == 500.0
    assert slider.value == 500.0


def test_a_refused_move_draws_the_target_that_stood(panel, gui_ctx, ui):
    """Past Z's travel, the API refuses the move and its target stays at 300."""
    slider = panel.ids['obj_position']
    _release_at(panel, 99_999.0)
    panel.queue_slider_position()
    panel.show_z(_STOOD_UM)
    assert slider.value == 99_999.0, 'drawn before the refusal answered'

    _drain(gui_ctx.motion_executor)
    ui.run()

    assert gui_ctx.scope.motion.target_positions['Z'] == _STOOD_UM
    assert slider.value == _STOOD_UM


def test_the_first_of_two_releases_answering_leaves_the_second_under_the_hand(panel, gui_ctx, ui):
    slider = panel.ids['obj_position']
    _release_at(panel, 500.0)
    panel.queue_slider_position()
    _drain(gui_ctx.motion_executor)
    _release_at(panel, 700.0)

    ui.run()
    assert slider.value == 700.0, "the first move's answer drew its own target"

    panel.queue_slider_position()
    _drain(gui_ctx.motion_executor)
    ui.run()
    assert slider.value == 700.0


def test_a_release_the_lock_refuses_is_redrawn_at_once(panel, gui_ctx, ui, monkeypatch):
    """A recording locks the controls inside the trigger: nothing is submitted, so no answer will come."""
    slider = panel.ids['obj_position']
    _release_at(panel, 500.0)
    _lock_the_controls(monkeypatch, _RECORDING)

    panel.queue_slider_position()

    assert gui_ctx.scope.motion.target_positions['Z'] == _STOOD_UM
    assert slider.value == _STOOD_UM


def test_a_wheel_roll_keeps_every_tick(panel, gui_ctx, ui):
    """Three ticks of 5 um up, a position event of the earlier move between each."""
    slider = panel.ids['obj_position']
    for _ in range(3):
        _release_at(panel, slider.value + 5.0)
        panel.show_z(_STOOD_UM)

    assert slider.value == _STOOD_UM + 15.0

    panel.queue_slider_position()
    _drain(gui_ctx.motion_executor)
    ui.run()
    assert gui_ctx.scope.motion.target_positions['Z'] == _STOOD_UM + 15.0
    assert slider.value == _STOOD_UM + 15.0
