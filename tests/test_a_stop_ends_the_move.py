# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A STOP ends the move.

Once ``stop_motion`` has taken the board's STOP, the stage stops where it
is and no move that was under way reaches its target. Each test here
stops a move on the realistic-timing simulator, whose stage travels for
as long as the real one would, so a stop that did not stop it is seen.
"""

import threading
import time

import pytest

from _lumascope.modules.exceptions import (
    MotorStopFailedError,
    MoveNotCompletedError,
    MoveStoppedError,
)
from _lumascope.modules.axes import AxisState
from _lumascope.modules.notification_center import OutcomeKind, outcome_of
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.sequential_io_executor import IOTask
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings


@pytest.fixture
def session(tmp_path):
    s = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    try:
        home_sim_scope(s.scope)
        s.scope.motion._driver.set_timing_mode('realistic')
        yield s
    finally:
        s.shutdown()
        s.scope.disconnect()


# How long a move may take to reach its hold: far past a slowed host, short
# enough that a hold that never engages fails promptly.
_HOLD_WAIT_S = 10.0


def _ended(e: MoveNotCompletedError) -> str:
    """The reason a move ended with, checked against its kind: a stop is a
    notice, told to the person as information; a move a later command ended
    is quiet, told to nobody, since whoever gave that command asked for it;
    every other ending is a fault."""
    stop = e.reason == 'stopped'
    assert isinstance(e, MoveStoppedError) is stop, (type(e).__name__, e.reason)
    kind = {'stopped': OutcomeKind.NOTICE, 'superseded': OutcomeKind.QUIET}
    assert outcome_of(e).kind == kind.get(e.reason, OutcomeKind.FAULT), e.reason
    return e.reason


def _reason(move):
    try:
        move.result(timeout=_HOLD_WAIT_S)
    except MoveNotCompletedError as e:
        return _ended(e)
    return 'arrived'


def test_a_stop_mid_move_leaves_the_stage_short_and_at_rest(session):
    """The simulated stage stops where the STOP found it. Before, the
    simulator sent no STOP at all, and its STOP command left the move
    running on its old timeline."""
    motion = session.scope.motion
    driver = motion._driver
    start = driver.current_pos('X')
    held = session.scope.simulation.start_hold_axis('X')
    handle = motion.start_move_xy(x_um=20000.0)
    held.result(_HOLD_WAIT_S)
    motion.stop_motion()

    assert _reason(handle) == 'stopped'
    assert motion.get_axis_state('X') == AxisState.IDLE
    stopped_at = driver.current_pos('X')
    assert 20000.0 < stopped_at < start
    time.sleep(0.3)
    assert driver.current_pos('X') == stopped_at
    assert motion.get_current_position('X') == pytest.approx(stopped_at, abs=0.1)


def test_a_stop_the_board_does_not_answer_fails_and_ends_the_move(session):
    """A STOP with no reply was taken for firmware without STOP: no raise,
    no generation moved, and a move it may have stopped read arrived."""
    motion = session.scope.motion
    handle = motion.start_move_xy(x_um=60000.0)
    session.scope.simulation.drop_replies('motor', count=None, command='STOP')

    with pytest.raises(MotorStopFailedError):
        motion.stop_motion()
    session.scope.simulation.clear()

    assert _reason(handle) == 'stopped'


def _wire(driver):
    """Record every command sent to the simulated board, in order."""
    sent = []
    real = driver.exchange_command

    def recorded(command, *args, **kwargs):
        sent.append(command)
        return real(command, *args, **kwargs)

    driver.exchange_command = recorded
    return sent


def test_a_stop_during_the_backlash_leg_ends_the_move_there(session):
    """Row 6: the leg read reached at the STOP's target = actual, and the
    final target went out after the stop."""
    motion = session.scope.motion
    driver = motion._driver
    driver.set_timing_mode('fast')
    motion.move_z(3000.0)
    driver.set_timing_mode('realistic')
    sent = _wire(driver)
    final = f'TARGET_WZ{driver.position_to_steps("Z", 1000.0)}'
    # The move's first Z target is its backlash leg's; the leg runs after
    # start_move_z returns, and the stop comes once it stands part of the
    # way down.
    held = session.scope.simulation.start_hold_axis('Z')
    handle = motion.start_move_z(1000.0, approach_from_below=True)
    held.result(_HOLD_WAIT_S)
    motion.stop_motion()

    assert _reason(handle) == 'stopped'
    after_stop = sent[sent.index('STOP') :]
    assert not [c for c in after_stop if c.startswith('TARGET_WZ')], after_stop
    assert final not in sent
    assert motion.get_axis_state('Z') == AxisState.IDLE
    stopped_at = driver.current_pos('Z')
    assert 1000.0 < stopped_at < 3000.0
    assert motion.get_current_position('Z') == pytest.approx(stopped_at, abs=0.1)


def test_a_relative_move_after_a_stop_during_the_leg_starts_where_the_stop_left_z(session):
    """A STOP during a Z move's backlash leg leaves the stage where it
    stopped, and the move's final target is no longer anyone's: a relative
    move asked next adds its offset to where Z stopped, not to the stopped
    move's target. Red at the parent only through the start, which waited
    out the leg the hold keeps from arriving; its own red, Z driven to the
    stopped move's target plus the offset, shows with the start returning
    at once and a STOP that leaves the final target pending."""
    motion = session.scope.motion
    driver = motion._driver
    driver.set_timing_mode('fast')
    motion.move_z(3000.0)
    driver.set_timing_mode('realistic')
    held = session.scope.simulation.start_hold_axis('Z')
    stopped = motion.start_move_z(1000.0, approach_from_below=True)
    held.result(_HOLD_WAIT_S)
    motion.stop_motion()
    assert _reason(stopped) == 'stopped'
    stopped_at = driver.current_pos('Z')

    motion.move_z_by(10.0)

    assert driver.current_pos('Z') == pytest.approx(stopped_at + 10.0, abs=0.1)


def test_a_stop_before_the_write_withholds_it(session, monkeypatch):
    """The move read the generation, then the STOP landed before its target
    went out: the write went out anyway and the stage travelled."""
    motion = session.scope.motion
    driver = motion._driver
    start = driver.current_pos('X')
    sent = _wire(driver)
    real_send = motion._send_drive

    def a_stop_lands_first(axis, stop_generation, send, member):
        motion.stop_motion()
        return real_send(axis, stop_generation, send, member)

    monkeypatch.setattr(motion, '_send_drive', a_stop_lands_first)
    handle = motion.start_move_xy(x_um=20000.0)

    assert _reason(handle) == 'stopped'
    assert not [c for c in sent if c.startswith('TARGET_WX')], sent
    assert driver.current_pos('X') == pytest.approx(start, abs=0.1)
    assert motion.get_axis_state('X') == AxisState.IDLE


def test_a_move_a_stop_ended_reads_stopped_not_superseded(session, monkeypatch):
    """A move in flight when the STOP lands, and a retarget the stop
    withheld: both read 'stopped'. Before, the withheld move's drive count
    made the first read 'superseded' -- 'going where that move sent it' --
    when nothing was sent."""
    motion = session.scope.motion
    driver = motion._driver
    held = session.scope.simulation.start_hold_axis('X')
    first = motion.start_move_xy(x_um=60000.0)
    held.result(_HOLD_WAIT_S)
    real_send = motion._send_drive

    def a_stop_lands_first(axis, stop_generation, send, member):
        motion.stop_motion()
        return real_send(axis, stop_generation, send, member)

    monkeypatch.setattr(motion, '_send_drive', a_stop_lands_first)
    second = motion.start_move_xy(x_um=10000.0)

    assert _reason(second) == 'stopped'
    assert _reason(first) == 'stopped'
    assert motion.get_axis_state('X') == AxisState.IDLE
    assert motion.get_current_position('X') == pytest.approx(driver.current_pos('X'), abs=0.1)


@pytest.mark.slow
def test_a_moves_stop_once_another_move_has_its_axis_leaves_that_move_driving(session):
    """A move's ``stop()`` stops the board only while its move still has
    the axis. The window: the superseded move is over, but its operation
    is not yet done while the new move's MOVING is told to the listeners --
    a stop sent there withheld the new move's drive.

    The monitor tells MOVING at each poll of the first move too, and a stop
    there is a Stop of a move that still has its axis, which rightly
    withholds the second; the second's tell is the one in which X's target
    is no longer the first move's."""
    motion = session.scope.motion
    first_target_um = 60000.0
    first = motion.start_move_xy(x_um=first_target_um)
    retargeting = threading.Event()

    def stop_the_first_as_the_second_is_told(changed):
        axis, at = changed.axis, changed.axis_position
        if (
            axis == 'X'
            and at.state == AxisState.MOVING
            and retargeting.is_set()
            and motion.target_positions[axis] != first_target_um
        ):
            retargeting.clear()
            first.stop()

    motion.add_position_listener(stop_the_first_as_the_second_is_told)
    retargeting.set()
    second = motion.start_move_xy(x_um=10000.0)

    assert not retargeting.is_set(), 'the listener never saw the second move start'
    assert _reason(first) == 'superseded'
    assert _reason(second) == 'arrived'
    assert motion.get_current_position('X') == pytest.approx(10000.0, abs=1.0)


@pytest.fixture
def turret_session(tmp_path):
    s = ScopeSession.create(
        complete_settings(
            live_folder=str(tmp_path),
            microscope='LS850T',
            objective_id='10x Oly',
            turret_objectives={1: '10x Oly', 2: '4x Oly', 3: None, 4: None},
        ),
        simulate=True,
    )
    try:
        home_sim_scope(s.scope)
        s.scope.motion.move_z(3000.0)
        s.scope.motion._driver.set_timing_mode('realistic')
        yield s
    finally:
        s.shutdown()
        s.scope.disconnect()


def _turret_change_reason(motion):
    try:
        motion._move_turret_impl(2, member='move_turret')
    except MoveNotCompletedError as e:
        return _ended(e)
    return 'arrived'


@pytest.mark.slow
def test_a_stop_during_the_turret_leg_leaves_z_parked_and_no_slot(turret_session):
    """A STOP while T turned: the move read 'stopped', and then the Z
    restore drove the objective back up, a move nobody asked for after the
    person stopped the scope."""
    motion = turret_session.scope.motion
    driver = motion._driver
    sent = _wire(driver)
    held = turret_session.scope.simulation.start_hold_axis('T')

    def stop_during_the_turn():
        held.result(_HOLD_WAIT_S)
        motion.stop_motion()

    stopper = threading.Thread(target=stop_during_the_turn)
    stopper.start()
    reason = _turret_change_reason(motion)
    stopper.join()

    assert reason == 'stopped'
    after_stop = sent[sent.index('STOP') :]
    assert not [c for c in after_stop if c.startswith('TARGET_WZ')], after_stop
    assert driver.current_pos('Z') == pytest.approx(0.0, abs=0.1)
    assert motion.turret_status.slot is None


@pytest.mark.slow
def test_a_started_turret_changes_stop_ends_it_with_z_parked_and_no_slot(turret_session):
    """``start_move_turret``'s ``stop()`` is the change's: asked while T
    turns, the change ends 'stopped', Z is not restored, and no slot is
    recorded."""
    motion = turret_session.scope.motion
    driver = motion._driver
    held = turret_session.scope.simulation.start_hold_axis('T')

    change = motion.start_move_turret(2)
    held.result(_HOLD_WAIT_S)
    change.stop()

    assert _reason(change) == 'stopped'
    assert driver.current_pos('Z') == pytest.approx(0.0, abs=0.1)
    assert motion.turret_status.slot is None


def test_a_started_turret_change_stopped_before_the_lane_reached_it_drives_nothing(
    turret_session,
):
    """A stop asked while the change waits behind a busy lane withholds
    every move of it: Z is not parked, T does not turn, and the change ends
    'stopped' with its slot still known."""
    motion = turret_session.scope.motion
    driver = motion._driver
    z0, t0 = driver.current_pos('Z'), driver.current_pos('T')
    slot = motion.turret_status.slot
    busy = _Busy(turret_session.scope.motion_lane())

    change = motion.start_move_turret(2)
    change.stop()
    busy.release.set()

    assert _reason(change) == 'stopped'
    assert (driver.current_pos('Z'), driver.current_pos('T')) == (z0, t0)
    assert slot is not None
    assert motion.turret_status.slot == slot


@pytest.mark.slow
def test_a_stop_after_the_turret_arrived_leaves_z_parked_and_no_slot(turret_session, monkeypatch):
    """A STOP after T arrived and before the restore: the turn ended
    unremarked, the restore read a generation already past the STOP, and
    the change reported success with Z driven back up."""
    motion = turret_session.scope.motion
    driver = motion._driver
    sent = _wire(driver)
    real_move = motion._move_absolute_impl

    def the_turn_arrives_then_a_stop(axis, *args, **kwargs):
        move = real_move(axis, *args, **kwargs)
        if axis == 'T':
            real_result = move.result

            def result_then_stop(*result_args, **result_kwargs):
                answer = real_result(*result_args, **result_kwargs)
                motion.stop_motion()
                return answer

            move.result = result_then_stop
        return move

    monkeypatch.setattr(motion, '_move_absolute_impl', the_turn_arrives_then_a_stop)
    reason = _turret_change_reason(motion)

    assert reason == 'stopped'
    after_stop = sent[sent.index('STOP') :]
    assert not [c for c in after_stop if c.startswith('TARGET_WZ')], after_stop
    assert driver.current_pos('Z') == pytest.approx(0.0, abs=0.1)
    assert motion.turret_status.slot is None


@pytest.fixture
def field_session(tmp_path):
    """A scope on the field firmware, which has no STOP command, its stage
    moving at the bench's speed: the board most shipped units carry."""
    s = ScopeSession.create(
        complete_settings(
            live_folder=str(tmp_path), simulator_tier='realistic', microscope='LS850T'
        ),
        simulate=True,
    )
    try:
        s.scope.motion.home()
        yield s
    finally:
        s.shutdown()
        s.scope.disconnect()


@pytest.mark.slow
def test_a_stop_on_firmware_without_stop_leaves_the_stage_short_and_at_rest(field_session):
    """The field firmware answers STOP with an error. Before, the Stop
    returned as if it had worked and the move drove on to its target; the
    driver now halts each axis where it is, as the newer firmware's own
    STOP does."""
    motion = field_session.scope.motion
    driver = motion._driver
    start = motion.get_current_position('X')
    part_way = threading.Event()

    def seen(changed):
        axis, position = changed.axis, changed.axis_position
        if (
            axis == 'X'
            and position.position_um is not None
            and position.position_um < start - 10000.0
        ):
            part_way.set()

    motion.add_position_listener(seen)
    try:
        handle = motion.start_move_xy(x_um=0.0)
        assert part_way.wait(_HOLD_WAIT_S), 'the move never got part of the way'
        motion.stop_motion()
    finally:
        motion.remove_position_listener(seen)

    assert _reason(handle) == 'stopped'
    assert motion.get_axis_state('X') == AxisState.IDLE
    stopped_at = driver.current_pos('X')
    assert 1000.0 < stopped_at < start - 10000.0
    time.sleep(0.3)
    assert driver.current_pos('X') == stopped_at
    assert motion.get_current_position('X') == pytest.approx(stopped_at, abs=0.1)


# ----------------------------------------------------------------------
# Work asked before a STOP drives nothing after it.
# ----------------------------------------------------------------------


@pytest.fixture
def fast_session(tmp_path):
    """A homed scope on the fast tier: a move that drives arrives at once,
    so a move that was withheld is told by the stage not having moved."""
    s = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    try:
        home_sim_scope(s.scope)
        yield s
    finally:
        s.shutdown()
        s.scope.disconnect()


class _Busy:
    """An executor kept busy by one task until released: the work a later
    ask waits behind, as a turret change or a run's start holds it on the
    bench."""

    def __init__(self, executor):
        self.entered = threading.Event()
        self.release = threading.Event()

        def busy():
            self.entered.set()
            assert self.release.wait(_HOLD_WAIT_S), 'the busy task was never released'

        executor.put(IOTask(action=busy))
        assert self.entered.wait(_HOLD_WAIT_S), 'the busy task never started'


def _drained(executor):
    """Wait until ``executor`` has run everything queued before this call."""
    executor.put(IOTask(action=lambda: None), return_future=True).result(timeout=_HOLD_WAIT_S)


def test_a_door_call_queued_behind_the_lane_when_stop_is_pressed_drives_nothing(
    fast_session, monkeypatch
):
    """A door call that waits behind a busy motion lane when STOP is pressed.
    Before, the move's body read the stop only as it started, after the
    STOP, and drove the whole way (30 mm on the realistic simulator),
    reporting that it arrived."""
    motion = fast_session.scope.motion
    lane = fast_session.scope.motion_lane()
    busy = _Busy(lane)
    # a stand-in by design: the lane says nothing when a task joins its
    # queue, and the STOP must be pressed after the door call has queued.
    queued = threading.Event()
    real_submit = lane.submit

    def submit_and_tell(*args, **kwargs):
        waiter = real_submit(*args, **kwargs)
        queued.set()
        return waiter

    monkeypatch.setattr(lane, 'submit', submit_and_tell)
    x0 = motion.get_current_position('X')
    handles = []
    asked = threading.Thread(target=lambda: handles.append(motion.start_move_xy(x_um=x0 + 5000.0)))
    asked.start()
    assert queued.wait(_HOLD_WAIT_S), 'the door call never queued'
    motion.stop_motion()
    busy.release.set()
    asked.join(_HOLD_WAIT_S)

    assert handles, 'the door call never returned'
    assert _reason(handles[0]) == 'stopped'
    assert motion.get_current_position('X') == pytest.approx(x0, abs=0.1)


def test_a_gesture_queued_on_the_lane_when_stop_is_pressed_drives_nothing(fast_session):
    """The GUI's shape: a click puts a task on the motion lane, and the task
    calls the motion door only when the lane reaches it, after the STOP.
    The ask is the click, so the move is withheld."""
    motion = fast_session.scope.motion
    lane = fast_session.scope.motion_lane()
    busy = _Busy(lane)
    x0 = motion.get_current_position('X')
    handles = []
    lane.put(IOTask(action=lambda: handles.append(motion.start_move_xy(x_um=x0 + 5000.0))))
    motion.stop_motion()
    busy.release.set()
    _drained(lane)

    assert handles, 'the gesture never ran'
    assert _reason(handles[0]) == 'stopped'
    assert motion.get_current_position('X') == pytest.approx(x0, abs=0.1)


def test_a_request_queued_on_the_worker_pool_when_stop_is_pressed_drives_nothing(fast_session):
    """Step navigation and a run's start go to the GUI's worker pool, whose
    task then asks the motion lane. The lane's task carries the pool task's ask,
    so a request made before the STOP drives nothing after it."""
    motion = fast_session.scope.motion
    pool = fast_session.executor_bundle.worker_pool
    busy = _Busy(pool)
    x0 = motion.get_current_position('X')
    handles = []
    pool.put(IOTask(action=lambda: handles.append(motion.start_move_xy(x_um=x0 + 5000.0))))
    motion.stop_motion()
    busy.release.set()
    _drained(pool)

    assert handles, 'the pool request never ran'
    assert _reason(handles[0]) == 'stopped'
    assert motion.get_current_position('X') == pytest.approx(x0, abs=0.1)


def test_a_move_asked_after_stop_drives(fast_session):
    """A STOP withholds only what was asked before it: the next move asked
    drives as usual."""
    motion = fast_session.scope.motion
    x0 = motion.get_current_position('X')
    motion.stop_motion()
    assert _reason(motion.start_move_xy(x_um=x0 + 5000.0)) == 'arrived'
    assert motion.get_current_position('X') == pytest.approx(x0 + 5000.0, abs=0.1)
