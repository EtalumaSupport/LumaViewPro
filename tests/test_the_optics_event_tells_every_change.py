# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The scope tells each change of ``optics_status``, whatever changed it.

``RuntimeState.add_optics_listener``: a window drawing the objective or
the field of view hears one event for a turret move, an assignment of the
slot in the light path, a selection on a scope with no turret, a binning
or a frame-size change, and needs to know none of the causes. Told once
per change of the answer, never for a cause that left it as it was, and
read between camera commands, so a binning pick's middle is never told.
A listener added is told the answer now, once, before any later change.
"""

from __future__ import annotations

import contextlib
import itertools
import threading

import pytest

from _lumascope.modules.lumascope_api.runtime_state import OpticsChanged
from _lumascope.modules.scope_capabilities import FieldOfView
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.sequential_io_executor import IOTask
from tests.scope_fakes import drain_camera_lane
from tests.settings_fixtures import complete_settings


def _shown(status) -> tuple:
    """Each field as a window shows it: its value, or the refusal's type, reason and words."""
    return tuple(
        (type(field).__name__, field.reason, str(field)) if isinstance(field, Exception) else field
        for field in (status.objective, status.field_of_view)
    )


def _drained(session) -> None:
    drain_camera_lane(session.scope)


@contextlib.contextmanager
def _hearing(session):
    """The changes told from here on; the greeting, pinned by its own tests, is left out."""
    heard: list[OpticsChanged] = []
    runtime_state = session.scope.runtime_state
    runtime_state.add_optics_listener(heard.append)
    _drained(session)
    heard.clear()
    try:
        yield heard
    finally:
        runtime_state.remove_optics_listener(heard.append)


def _assert_each_told_once(heard) -> None:
    shown = [_shown(changed.status) for changed in heard]
    assert all(a != b for a, b in itertools.pairwise(shown)), shown


@contextlib.contextmanager
def _lane_held(session):
    """The camera lane running a task that ends as the block ends, so what is queued meanwhile waits."""
    started, release = threading.Event(), threading.Event()

    def hold() -> None:
        started.set()
        release.wait(30)

    session.scope.camera_lane().submit(IOTask(action=hold), 'held by the test')
    assert started.wait(30), 'the held task never ran'
    try:
        yield
    finally:
        release.set()
    _drained(session)


def _turn_to(session, slot: int) -> None:
    session.scope.motion.start_move_turret(slot).result(60)
    _drained(session)


def test_a_turret_move_tells_the_objective_and_extent_it_reached(turreted):
    session = turreted
    _turn_to(session, 1)
    with _hearing(session) as heard:
        _turn_to(session, 2)

    assert heard, 'a turret move to another objective told nothing'
    assert heard[-1].status == session.scope.runtime_state.optics_status
    assert heard[-1].status.objective == '20x Oly'
    _assert_each_told_once(heard)


def test_assigning_the_slot_in_the_light_path_tells_its_objective(turreted):
    session = turreted
    _turn_to(session, 1)
    try:
        with _hearing(session) as heard:
            session.assign_turret_objective(1, '4x Oly')
            _drained(session)
    finally:
        session.assign_turret_objective(1, '10x Oly')

    assert [changed.status.objective for changed in heard] == ['4x Oly']
    assert isinstance(heard[-1].status.field_of_view, FieldOfView)


def test_a_frame_size_change_tells_the_extent_it_frames(turreted):
    session = turreted
    camera = session.scope.camera
    _turn_to(session, 1)
    before = camera.frame_size
    framed = session.scope.runtime_state.optics_status
    try:
        with _hearing(session) as heard:
            camera.set_frame_size(before.width // 2, before.height // 2)
            _drained(session)
        after = session.scope.runtime_state.optics_status
    finally:
        camera.set_frame_size(before.width, before.height)

    assert after.field_of_view != framed.field_of_view
    assert [changed.status for changed in heard] == [after]


def test_a_binning_pick_tells_no_extent_from_inside_its_command(turreted):
    """A binning pick keeps the framed region, so the extent before it is the
    extent after it and nothing is told; its own settings store, made while
    the command runs, asks only after it, never of its binned middle. At an
    objective that is known, so the middle would show as an extent."""
    session = turreted
    camera = session.scope.camera
    _turn_to(session, 1)
    at_10x = session.scope.runtime_state.optics_status
    try:
        with _hearing(session) as heard:
            camera.set_binning(2)
            _drained(session)
        binned = session.scope.runtime_state.optics_status
    finally:
        camera.set_binning(1)
        _drained(session)

    assert binned == at_10x
    assert [_shown(changed.status) for changed in heard] == []


def test_a_write_that_leaves_the_optics_as_they_were_tells_nothing(turreted):
    """An exposure write runs on the camera lane and a setting is a stored
    batch, so each asks the optics again; neither changes them. The
    assignment after them is told, so the asks are live in this run."""
    session = turreted
    _turn_to(session, 1)
    camera = session.scope.camera
    exposure = camera.exposure_ms
    range_um = session.setting('zstack.range_um')
    try:
        with _hearing(session) as heard:
            camera.set_exposure_ms(exposure + 1)
            session.set_setting('zstack.range_um', range_um + 10)
            _drained(session)
            unchanged = list(heard)
            session.assign_turret_objective(1, '4x Oly')
            _drained(session)
    finally:
        camera.set_exposure_ms(exposure)
        session.set_setting('zstack.range_um', range_um)
        session.assign_turret_objective(1, '10x Oly')

    assert unchanged == []
    assert [changed.status.objective for changed in heard] == ['4x Oly']


def test_selecting_another_objective_with_no_turret_tells_it(sim_session):
    session = sim_session
    assert not session.scope.capabilities.has_turret
    other = (
        '20x Oly' if session.scope.runtime_state.optics_status.objective != '20x Oly' else '4x Oly'
    )
    with _hearing(session) as heard:
        assert session.select_objective(other) == other
        _drained(session)

    assert [changed.status.objective for changed in heard] == [other]
    assert heard[-1].status == session.scope.runtime_state.optics_status


def test_a_scope_with_no_turret_and_an_uncatalogued_stored_objective_comes_up(tmp_path):
    """Bring-up replaces a stored objective the catalogue does not hold, so
    the answer recorded as bring-up ends is read after the replacement."""
    session = ScopeSession.create(
        complete_settings(
            live_folder=str(tmp_path), objective_id='no such objective', objective_confirmed=None
        ),
        simulate=True,
    )
    try:
        objective = session.scope.runtime_state.optics_status.objective
    finally:
        session.shutdown()

    assert objective.reason == 'objective_not_confirmed'


def test_a_listener_added_is_told_the_optics_now_once(sim_session):
    session = sim_session
    _drained(session)
    heard: list[OpticsChanged] = []
    runtime_state = session.scope.runtime_state
    runtime_state.add_optics_listener(heard.append)
    try:
        _drained(session)
    finally:
        runtime_state.remove_optics_listener(heard.append)

    assert [changed.status for changed in heard] == [runtime_state.optics_status]


def test_a_change_queued_before_the_greeting_is_told_to_the_new_listener_once(turreted):
    """The assignment's ask is queued on the lane before the listener is
    added, so it runs first: the listener, not yet greeted, is left to its
    greeting, which tells the answer after the change, once."""
    session = turreted
    _turn_to(session, 1)
    heard: list[OpticsChanged] = []
    runtime_state = session.scope.runtime_state
    try:
        with _lane_held(session):
            session.assign_turret_objective(1, '4x Oly')
            runtime_state.add_optics_listener(heard.append)
    finally:
        runtime_state.remove_optics_listener(heard.append)
        session.assign_turret_objective(1, '10x Oly')

    assert [changed.status.objective for changed in heard] == ['4x Oly']


def test_a_listener_removed_before_its_greeting_runs_is_told_nothing(sim_session):
    session = sim_session
    heard: list[OpticsChanged] = []
    runtime_state = session.scope.runtime_state
    with _lane_held(session):
        runtime_state.add_optics_listener(heard.append)
        runtime_state.remove_optics_listener(heard.append)

    assert heard == []


@pytest.fixture
def turreted(sim_turreted_session):
    """The module's turreted session, its turret back in slot 1 after each test."""
    yield sim_turreted_session
    _turn_to(sim_turreted_session, 1)
