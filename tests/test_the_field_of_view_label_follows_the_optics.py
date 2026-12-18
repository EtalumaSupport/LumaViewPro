# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's field-of-view labels follow the API's optics event.

The labels show ``optics_status.field_of_view``. They are drawn from the
optics event's greeting when the listener bridge subscribes, so a window
started on a scope shows its extent before anything changes (#658: blank
until a frame or objective edit), and redrawn on each ``OpticsChanged``,
whatever caused it: a turret
move, a frame edit, the startup home. Neither the turret's drawing nor the
framing redraw draws them; a window that followed those alone went stale
after a turn.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from _lumascope.modules import ui_queue
from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import TEST_TURRET_OBJECTIVES, drain_camera_lane, home_sim_scope
from tests.settings_fixtures import complete_settings
from ui.listener_bridge import UIListenerBridge


class _Ui:
    """The UI thread: what the bridge schedules waits until the test runs it."""

    def __init__(self):
        self.queue = []

    def schedule(self, func, timeout):
        self.queue.append(func)

    def run(self):
        queue, self.queue = self.queue, []
        for func in queue:
            func(0)


@pytest.fixture
def ui():
    held = _Ui()
    ScopeSession.set_ui_dispatcher(ui_queue.UiDispatcher(schedule=held.schedule, thread=None))
    yield held
    ScopeSession.set_ui_dispatcher(None)


def _window(session):
    """The bridge over ``session``, registered; returns the extents the labels were drawn with.

    A stand-in by design: Kivy is stubbed in the test process; the panel's
    label redraw is the bridge's collaborator, recording the extent it
    reads (the redraw's own display of it is pinned in
    test_microscope_settings.py). The stage, XY and framing redraws the
    bridge's other events reach draw nothing.
    """
    drawn = []
    panel = SimpleNamespace(
        refresh_fov_labels=lambda: drawn.append(
            session.scope.runtime_state.optics_status.field_of_view
        ),
        _redraw_framing=lambda: None,
    )
    ctx = SimpleNamespace(
        ready=True,
        session=session,
        motion_settings=SimpleNamespace(
            ids={'microscope_settings_id': panel}, update_xy_stage_control_gui=lambda: None
        ),
        lumaview=SimpleNamespace(draw_stop_button=lambda: None),
    )
    stage = SimpleNamespace(draw_labware=lambda: None)
    bridge = UIListenerBridge(scope=session.scope, ctx=ctx, stage=stage)
    bridge.register_all()
    return bridge, drawn


def _drained(session) -> None:
    drain_camera_lane(session.scope)


@pytest.fixture
def turreted(tmp_path):
    session = ScopeSession.create(
        complete_settings(
            microscope='LS850T',
            turret_objectives=dict(TEST_TURRET_OBJECTIVES),
            live_folder=str(tmp_path),
        ),
        simulate=True,
    )
    yield session
    session.shutdown()


def test_the_labels_show_the_extent_at_startup_on_a_scope_with_no_turret(sim_session, ui):
    bridge, drawn = _window(sim_session)
    try:
        _drained(sim_session)
        ui.run()
        assert drawn == [sim_session.scope.runtime_state.optics_status.field_of_view]
        assert drawn[0].width_um > 0
    finally:
        bridge.unregister_all()


def test_the_labels_show_the_startup_homes_objective(turreted, ui):
    bridge, drawn = _window(turreted)
    try:
        _drained(turreted)
        ui.run()
        home_sim_scope(turreted.scope)
        _drained(turreted)
        ui.run()
    finally:
        bridge.unregister_all()

    at_10x = turreted.scope.runtime_state.optics_status.field_of_view
    assert drawn[0].reason == 'slot_unknown'
    assert drawn[-1] == at_10x
    assert at_10x.width_um > 0


def test_the_labels_follow_a_turret_move_and_a_frame_edit(turreted, ui):
    home_sim_scope(turreted.scope)
    camera = turreted.scope.camera
    bridge, drawn = _window(turreted)
    try:
        turreted.scope.motion.start_move_turret(2).result(60)
        _drained(turreted)
        ui.run()
        at_20x = turreted.scope.runtime_state.optics_status.field_of_view
        assert drawn[-1] == at_20x

        frame = camera.frame_size
        camera.set_frame_size(frame.width // 2, frame.height // 2)
        _drained(turreted)
        ui.run()
    finally:
        bridge.unregister_all()

    framed = turreted.scope.runtime_state.optics_status.field_of_view
    assert framed != at_20x
    assert drawn[-1] == framed
