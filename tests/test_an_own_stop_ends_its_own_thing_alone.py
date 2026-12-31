# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A started thing's own ``stop()`` ends that thing, all of it, and nothing else.

Every part of the move, turret change or home that has not driven yet is
withheld, and nothing the same caller asked for beside it is. One stopped
while it still waits for the motion lane drives nothing and sends the board
nothing. A press of STOP ends everything asked before it, a home that is
still waiting included: a STOP pressed while a home waited behind a turret
change used to leave the whole home to run.
"""

from __future__ import annotations

import concurrent.futures
import threading

import pytest

from _lumascope.modules.exceptions import HomingStoppedError, MoveNotCompletedError
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.sequential_io_executor import ask_now, asked_at
from tests.settings_fixtures import complete_settings
from tests.test_a_stop_ends_the_move import (  # noqa: F401 -- fixture
    _HOLD_WAIT_S,
    _Busy,
    _wire,
    turret_session,
)

_HOME_WAIT_S = 60.0


def _ending(operation) -> str:
    """How a move, a turret change or a home ended: its reason, or 'arrived'."""
    try:
        operation.result(timeout=_HOME_WAIT_S)
    except (MoveNotCompletedError, HomingStoppedError) as e:
        return e.reason
    return 'arrived'


def _homes(sent) -> list[str]:
    return [command for command in sent if 'HOME' in command]


def _positions(driver) -> dict[str, float]:
    return {axis: driver.current_pos(axis) for axis in 'XYZT'}


def _on_its_first_turret_event(motion, act):
    """Run ``act`` once, inside the next turret event: the first thing a turret
    change or a whole home tells, before it has driven anything."""
    acted = []

    def heard(*_event):
        if not acted:
            acted.append(True)
            act()

    motion.add_turret_listener(heard)
    return acted


def test_work_that_stops_its_own_move_can_move_and_home_again(turret_session):
    """A run asks everything it does at its start, so a stop that withheld
    what was asked before it ended every later move of the run that sent it."""
    motion = turret_session.scope.motion
    y0 = motion.get_current_position('Y')
    with asked_at(ask_now()):
        held = turret_session.scope.simulation.start_hold_axis('X')
        stopped = motion.start_move_xy(x_um=20000.0)
        held.result(_HOLD_WAIT_S)
        stopped.stop()
        assert _ending(stopped) == 'stopped'
        motion._driver.set_timing_mode('fast')

        assert _ending(motion.start_move_xy(y_um=y0 - 200.0)) == 'arrived'
        assert _ending(motion.start_home('Z')) == 'arrived'


@pytest.mark.parametrize('stopped_by', ['its own stop', 'a press'])
@pytest.mark.parametrize('target', ['ALL', 'Z', 'T'])
def test_a_home_stopped_while_it_waits_homes_nothing(turret_session, target, stopped_by):
    motion = turret_session.scope.motion
    before, slot = _positions(motion._driver), motion.turret_status.slot
    busy = _Busy(turret_session.scope.motion_lane())
    sent = _wire(motion._driver)

    home = motion.start_home(target)
    if stopped_by == 'a press':
        motion.stop_motion()
    else:
        home.stop()
        assert 'STOP' not in sent
    busy.release.set()

    with pytest.raises(HomingStoppedError) as ended:
        home.result(timeout=_HOME_WAIT_S)
    assert (ended.value.home, ended.value.axes) == (target, ())
    assert _homes(sent) == []
    assert _positions(motion._driver) == before
    assert motion.axes_without_position == {}
    assert motion.turret_status.slot == slot


@pytest.mark.parametrize('stopped_by', ['its own stop', 'a press'])
def test_a_stop_as_a_home_begins_ends_it_with_nothing_homed(turret_session, stopped_by):
    """The home had begun and not yet read what a stop would change, so the
    stop was lost and every axis homed."""
    motion = turret_session.scope.motion
    before = _positions(motion._driver)
    sent = _wire(motion._driver)
    started = concurrent.futures.Future()

    def stop():
        if stopped_by == 'a press':
            motion.stop_motion()
        else:
            started.result(_HOLD_WAIT_S).stop()

    acted = _on_its_first_turret_event(motion, stop)
    started.set_result(motion.start_home())

    assert _ending(started.result()) == 'stopped'
    assert acted
    assert _homes(sent) == []
    assert _positions(motion._driver) == before
    assert motion.axes_without_position == {}


def test_a_home_stopped_between_its_moves_after_home_drives_no_further_one(turret_session):
    motion = turret_session.scope.motion
    motion._driver.set_timing_mode('fast')
    sent = _wire(motion._driver)
    started = concurrent.futures.Future()
    stopped = []

    # A timing seam, not a stand-in: the home starts its moves back to back,
    # and the stop lands once the first has started.
    real_move = motion._move_absolute_impl

    def stop_after_the_first(*args, **kwargs):
        move = real_move(*args, **kwargs)
        if not stopped:
            stopped.append(len(sent))
            started.result(_HOLD_WAIT_S).stop()
        return move

    motion._move_absolute_impl = stop_after_the_first
    started.set_result(motion.start_home(restore=False))

    assert _ending(started.result()) == 'stopped'
    assert stopped
    assert [c for c in sent[stopped[0] :] if c.startswith('TARGET_W')] == []


@pytest.mark.slow
def test_a_turret_change_stopped_while_it_waits_leaves_a_moving_axis_moving(turret_session):
    """Nothing of the change drives, so its stop sends the board no STOP."""
    motion = turret_session.scope.motion
    t0 = motion._driver.current_pos('T')
    held = turret_session.scope.simulation.start_hold_axis('X')
    moving = motion.start_move_xy(x_um=20000.0)
    held.result(_HOLD_WAIT_S)
    busy = _Busy(turret_session.scope.motion_lane())
    sent = _wire(motion._driver)

    change = motion.start_move_turret(2)
    change.stop()
    assert 'STOP' not in sent
    busy.release.set()

    assert _ending(change) == 'stopped'
    assert motion._driver.current_pos('T') == t0
    turret_session.scope.simulation.clear()
    assert _ending(moving) == 'arrived'


def test_a_turret_changes_own_stop_leaves_the_home_waiting_behind_it_to_run(turret_session):
    motion = turret_session.scope.motion
    held = turret_session.scope.simulation.start_hold_axis('Z')
    change = motion.start_move_turret(2)
    held.result(_HOLD_WAIT_S)
    home = motion.start_home('Z')

    change.stop()
    motion._driver.set_timing_mode('fast')

    assert _ending(change) == 'stopped'
    assert _ending(home) == 'arrived'


def test_a_turret_change_stopped_as_it_begins_never_turns(turret_session):
    motion = turret_session.scope.motion
    before = _positions(motion._driver)
    started = concurrent.futures.Future()
    acted = _on_its_first_turret_event(motion, lambda: started.result(_HOLD_WAIT_S).stop())
    started.set_result(motion.start_move_turret(2))

    assert _ending(started.result()) == 'stopped'
    assert acted
    assert _positions(motion._driver) == before


def test_a_turret_change_stopped_between_its_park_and_its_turn_never_turns(
    turret_session, monkeypatch
):
    motion = turret_session.scope.motion
    motion._driver.set_timing_mode('fast')
    t0 = motion._driver.current_pos('T')
    started = concurrent.futures.Future()
    real_move = motion._move_absolute_impl

    # A timing seam, not a stand-in: the stop lands with Z parked and the
    # turn not yet asked of the board.
    def stop_before_the_turn(axis, *args, **kwargs):
        if axis == 'T':
            started.result(_HOLD_WAIT_S).stop()
        return real_move(axis, *args, **kwargs)

    monkeypatch.setattr(motion, '_move_absolute_impl', stop_before_the_turn)
    started.set_result(motion.start_move_turret(2))

    assert _ending(started.result()) == 'stopped'
    assert motion._driver.current_pos('T') == t0
    assert motion._driver.current_pos('Z') == pytest.approx(0.0, abs=0.1)


def test_a_waited_turret_change_still_waiting_at_a_press_keeps_its_slot(
    turret_session, monkeypatch
):
    """Nothing turned, so the slot in the light path is still known."""
    motion = turret_session.scope.motion
    lane = turret_session.scope.motion_lane()
    slot = motion.turret_status.slot
    busy = _Busy(lane)
    # a stand-in by design: the lane says nothing when a task joins its
    # queue, and the STOP must be pressed after the change has queued.
    queued = threading.Event()
    real_submit = lane.submit

    def submit_and_tell(*args, **kwargs):
        waiter = real_submit(*args, **kwargs)
        queued.set()
        return waiter

    monkeypatch.setattr(lane, 'submit', submit_and_tell)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        change = pool.submit(motion.move_turret, 2)
        assert queued.wait(_HOLD_WAIT_S), 'the change never queued'
        motion.stop_motion()
        busy.release.set()
        assert _ending(change) == 'stopped'

    assert motion.turret_status.slot == slot


@pytest.mark.parametrize('stopped_by', ['its own stop', 'a press'])
def test_the_startup_motion_stopped_while_it_waits_moves_nothing_and_still_reads_the_host(
    tmp_path, stopped_by
):
    session = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    try:
        busy = _Busy(session.executor_bundle.diagnostics_executor)
        sent = _wire(session.scope.motion._driver)
        startup = session.start_startup_motion()
        if stopped_by == 'a press':
            session.scope.motion.stop_motion()
        else:
            startup.stop()
        busy.release.set()

        assert startup.result(timeout=_HOME_WAIT_S) is None
        assert _homes(sent) == []
        assert [c for c in sent if c.startswith('TARGET_W')] == []
        assert session.host_reading is not None
    finally:
        session.shutdown()
        session.scope.disconnect()
