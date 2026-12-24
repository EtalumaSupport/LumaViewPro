# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An arrival belongs to the move that was seen arriving.

The motion monitor's verdicts -- IDLE on the board's reached bit, UNKNOWN
on a stall -- were written to the axis whatever move owned it by then. A
move that landed between the monitor's status read and its IDLE write
was stamped arrived by the previous move's bit; a Z move retargeted
downward was stamped arrived at its overshoot point; the stall clock ran
per axis, so a retarget inherited the earlier move's time; and the kept
position was read before the exchange that saw the arrival, so
``get_current_position`` after a waited move was short of where the axis
stopped by what it moved between the two reads.

Each test here is one of those races, forced deterministically on the
realistic-timing simulator with a hook on the exchange or an injected
delay, never load. The monitor now notes the move it is judging before
it asks the board, and writes its verdict only if that move still owns
the axis.
"""

import threading
import time

import pytest

from _lumascope.drivers.exceptions import BoardNoReplyError
from _lumascope.modules.exceptions import MoveNotCompletedError
from _lumascope.modules.axes import AxisState
from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings

# A Z microstep on the simulated LS850 is 0.025 um; X and Y 0.078 um.
_MICROSTEP_UM = 0.1
_MONITOR = 'motion-monitor'
# How long a move may take to reach its hold: far past a slowed host.
_HOLD_WAIT_S = 10.0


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


def _outcome(handle):
    try:
        handle.result()
        return 'arrived'
    except MoveNotCompletedError as e:
        return e.reason


def _on_monitor():
    return threading.current_thread().name == _MONITOR


def _start_in_thread(fn):
    t = threading.Thread(target=fn)
    t.start()
    return t


def test_the_position_after_a_waited_move_is_where_the_axis_stopped(session, monkeypatch):
    """The monitor's status read is held until the simulated move ends, so
    the position it read before the status is as stale as it can be. The
    position reported after the wait must still be the board's."""
    motion = session.scope.motion
    driver = motion._driver
    real_status = driver.target_status

    def held_until_the_move_ends(axis):
        if _on_monitor():
            end = driver._move_end_time.get(axis, 0.0)
            while time.monotonic() < end + 0.005:
                time.sleep(0.001)
        return real_status(axis)

    monkeypatch.setattr(driver, 'target_status', held_until_the_move_ends)

    motion.move_z(3000.0)
    assert abs(motion.get_current_position('Z') - driver.current_pos('Z')) <= _MICROSTEP_UM
    motion.move_z_by(-500.0)
    assert abs(driver.current_pos('Z') - 2500.0) <= _MICROSTEP_UM
    assert abs(motion.get_current_position('Z') - driver.current_pos('Z')) <= _MICROSTEP_UM


@pytest.mark.slow
def test_a_move_landing_inside_the_arrival_read_is_not_stamped_by_it(session, monkeypatch):
    """Move B starts inside the monitor's status read that saw move A
    arrive -- after the read, before the write. A is superseded; B's wait
    returns only with the board at B's target."""
    motion = session.scope.motion
    driver = motion._driver
    motion.move_xy(x_um=10000.0)
    real_status = motion._read_target_status
    b = {}
    fired = threading.Event()
    b_started = threading.Event()

    def start_b():
        b.update(h=motion.start_move_xy(x_um=13000.0))
        b_started.set()

    def start_b_inside_the_read(axis):
        reached = real_status(axis)
        if reached and axis == 'X' and _on_monitor() and not fired.is_set():
            fired.set()
            _start_in_thread(start_b).join()
        return reached

    monkeypatch.setattr(motion, '_read_target_status', start_b_inside_the_read)
    a = motion.start_move_xy(x_um=10200.0)
    # A is answered at B's MOVING write, before B's start has returned.
    a_out = _outcome(a)
    assert b_started.wait(5.0)
    b_out = _outcome(b['h'])

    assert b_out == 'arrived'
    assert driver.target_status('X')
    assert abs(driver.current_pos('X') - 13000.0) <= _MICROSTEP_UM
    assert a_out == 'superseded'


@pytest.mark.slow
def test_the_previous_targets_bit_is_never_read_during_the_send(session, monkeypatch):
    """Move B is held inside its driver call, MOVING and not yet armed,
    while the monitor polls a held Y move. No round listed after B went
    MOVING reads X until B is armed, so the bit of A's target, which the
    board still holds, is never read as B's; A is superseded and B
    arrives.

    A round reads its axes in order, X before Y, so an X read after a Y
    read since B entered its driver call is a round listed after B's
    MOVING write."""
    motion = session.scope.motion
    driver = motion._driver
    motion.move_xy(x_um=10000.0, y_um=10000.0)
    real_drive = driver.move_abs_pos
    real_status = motion._read_target_status
    b_in_driver = threading.Event()
    release_b = threading.Event()
    rounds_seen = threading.Event()
    lock = threading.Lock()
    read_while_b_sends = []
    b = {}

    def drive_held_until_two_rounds_pass(axis, pos, **kw):
        if axis == 'X' and pos == 13000.0:
            b_in_driver.set()
            release_b.wait(5.0)
        return real_drive(axis, pos, **kw)

    def recorded_status(axis):
        if _on_monitor() and b_in_driver.is_set() and not release_b.is_set():
            with lock:
                read_while_b_sends.append(axis)
                if read_while_b_sends.count('Y') >= 2:
                    rounds_seen.set()
        return real_status(axis)

    monkeypatch.setattr(driver, 'move_abs_pos', drive_held_until_two_rounds_pass)
    monkeypatch.setattr(motion, '_read_target_status', recorded_status)

    # A and a Y move stand part of the way, so the monitor polls round
    # after round, and A is still under way when B takes X.
    held = [session.scope.simulation.start_hold_axis(ax) for ax in ('X', 'Y')]
    a = motion.start_move_xy(x_um=10200.0)
    y = motion.start_move_xy(y_um=10200.0)
    for h in held:
        h.result(_HOLD_WAIT_S)

    def start_b():
        b['h'] = motion.start_move_xy(x_um=13000.0)

    t = _start_in_thread(start_b)
    assert b_in_driver.wait(5.0), 'B never reached its driver call'
    assert rounds_seen.wait(5.0), 'the monitor ran no round while B was sending'
    release_b.set()
    t.join()
    session.scope.simulation.clear()
    a_out = _outcome(a)
    b_out = _outcome(b['h'])
    _outcome(y)

    after_first_y = read_while_b_sends[read_while_b_sends.index('Y') :]
    assert 'X' not in after_first_y
    assert b_out == 'arrived'
    assert abs(driver.current_pos('X') - 13000.0) <= _MICROSTEP_UM
    assert a_out == 'superseded'


@pytest.mark.slow
def test_the_overshoot_legs_arrival_is_nobodys(session, monkeypatch):
    """Move 1 (Z up) is in flight when move 2 (Z down, with overshoot)
    starts. The monitor reads reached at the overshoot point, the leg's
    bit: it writes move 2's final target and judges nothing there. Move 1
    is superseded, never arrived at the overshoot point; move 2 arrives at
    its own target."""
    motion = session.scope.motion
    driver = motion._driver
    real_status = driver.target_status
    real_write = driver.move_abs_pos
    leg_um = 3000.0 - driver.backlash_um()
    last_z_target = {}
    monitor_read_the_leg = threading.Event()

    def recorded_write(axis, pos, *args, **kwargs):
        if axis == 'Z':
            last_z_target['um'] = pos
        return real_write(axis, pos, *args, **kwargs)

    def noted_when_the_monitor_reads_the_leg(axis):
        reached = real_status(axis)
        if axis == 'Z' and reached and last_z_target.get('um') == leg_um and _on_monitor():
            monitor_read_the_leg.set()
        return reached

    monkeypatch.setattr(driver, 'move_abs_pos', recorded_write)
    monkeypatch.setattr(driver, 'target_status', noted_when_the_monitor_reads_the_leg)
    motion.move_z(4000.0)
    # Move 1 stands part of the way until move 2's first target ends it.
    held = session.scope.simulation.start_hold_axis('Z')
    m1 = motion.start_move_z(6000.0)
    held.result(_HOLD_WAIT_S)
    m2 = {}
    t = _start_in_thread(lambda: m2.update(h=motion.start_move_z(3000.0, approach_from_below=True)))
    m1_out = _outcome(m1)
    t.join()
    m2_out = _outcome(m2['h'])

    assert monitor_read_the_leg.is_set(), 'the monitor never read the leg reached'
    assert m2_out == 'arrived'
    assert abs(driver.current_pos('Z') - 3000.0) <= _MICROSTEP_UM
    assert m1_out == 'superseded'


@pytest.mark.slow
def test_a_retargeted_move_is_timed_by_its_own_clock(session, monkeypatch):
    """The board never reports X reached. Move 1 runs 0.5 s of the 2 s
    stall bound before move 2 takes the axis; the monitor faults move 2
    'stalled' only after its own two seconds, not after what is left of
    the earlier move's. The bound is four times move 1's run, so a test
    thread late out of its sleep still starts move 2 before move 1 is
    given up."""
    motion = session.scope.motion
    real_status = motion._read_target_status
    monkeypatch.setattr(
        motion, '_read_target_status', lambda ax: False if ax == 'X' else real_status(ax)
    )
    monkeypatch.setattr(motion, '_MOVE_STALL_WINDOW_S', 2.0)

    m1 = motion.start_move_xy(x_um=10000.0)
    time.sleep(0.5)
    t0 = time.monotonic()
    m2 = motion.start_move_xy(x_um=10100.0)
    m2_out = _outcome(m2)
    faulted_after = time.monotonic() - t0

    assert m2_out == 'stalled'
    assert faulted_after >= 1.9, faulted_after
    assert _outcome(m1) == 'superseded'


class _SlowClearEvent(threading.Event):
    """An arrival event whose clear is delayed: the preemption stand-in."""

    delay_s = 0.0

    def clear(self):
        if self.delay_s:
            time.sleep(self.delay_s)
        return super().clear()


@pytest.mark.slow
def test_a_verdict_cannot_land_between_the_moving_write_and_its_event(session, monkeypatch):
    """Y moves so the monitor is awake. X is sent to where it stands, so
    the board reports reached on the first read; X's event clear is
    delayed 80 ms past the MOVING write. The verdict for this move must
    not be undone by its own event clear: the axis's arrival event, which
    the axis-level waits read, is set once the move arrives."""
    motion = session.scope.motion
    motion.move_xy(x_um=10000.0)
    ev = _SlowClearEvent()
    ev.set()
    motion._arrival_events['X'] = ev
    monkeypatch.setattr(motion, '_MOVE_STALL_WINDOW_S', 3.0)
    motion.start_move_xy(y_um=motion.get_current_position('Y') + 3000.0)

    ev.delay_s = 0.08
    h = motion.start_move_xy(x_um=10000.0)
    ev.delay_s = 0.0

    assert _outcome(h) == 'arrived'
    assert ev.wait(1.0), 'the arrival event was left clear after the move arrived'
    assert motion.get_axis_state('X') == AxisState.IDLE


def test_a_driver_raise_leaves_the_axis_unknown_never_moving(session, monkeypatch):
    """The helper's contract: a raise from the driver call fails the drive,
    so the axis is UNKNOWN and the caller holds 'driver_failed'; the axis
    is never left MOVING with no move owning it."""
    motion = session.scope.motion
    driver = motion._driver

    def no_reply(axis, pos, **kw):
        raise BoardNoReplyError('move(Z): no response to the target write')

    monkeypatch.setattr(driver, 'move_abs_pos', no_reply)
    with pytest.raises(MoveNotCompletedError) as exc:
        motion.move_z(3000.0)
    assert exc.value.reason == 'driver_failed'
    assert motion.get_axis_state('Z') == AxisState.UNKNOWN


@pytest.mark.slow
def test_a_leg_whose_board_is_lost_ends_the_move_at_the_lost_board_bound(session, monkeypatch):
    """The simulated board dies the instant the overshoot leg's target is
    written, so the leg never arrives. The start has already returned; the
    monitor gives the move up 'board_lost' at its disconnect bound, through
    the move's ``Operation``, and the axis is UNKNOWN. With the board back,
    a home and a move run."""
    motion = session.scope.motion
    driver = motion._driver
    monkeypatch.setattr(motion, '_DISCONNECT_FAULT_S', 0.5)
    motion.move_z(6000.0)
    real_write = driver.move_abs_pos
    leg_um = 3000.0 - driver.backlash_um()

    def the_board_dies_after_the_legs_write(axis, pos, *args, **kwargs):
        real_write(axis, pos, *args, **kwargs)
        if axis == 'Z' and pos == leg_um:
            session.scope.simulation.unplug('motor')

    monkeypatch.setattr(driver, 'move_abs_pos', the_board_dies_after_the_legs_write)
    t0 = time.monotonic()
    handle = motion.start_move_z(3000.0, approach_from_below=True)
    started_after = time.monotonic() - t0
    out = _outcome(handle)
    failed_after = time.monotonic() - t0

    assert started_after < 0.25, started_after
    assert out == 'board_lost'
    assert failed_after < 2.0, failed_after
    assert motion.get_axis_state('Z') == AxisState.UNKNOWN

    monkeypatch.setattr(driver, 'move_abs_pos', real_write)
    session.scope.simulation.replug('motor')
    driver.connect()
    home_sim_scope(session.scope)
    motion.move_z(3000.0, approach_from_below=True)
    assert abs(driver.current_pos('Z') - 3000.0) <= _MICROSTEP_UM


@pytest.mark.slow
def test_a_leg_that_stops_progressing_is_given_up_stalled(session, monkeypatch):
    """The board stays connected but reports the leg never reached while
    Z's reading holds still: the monitor's stall clock, which watches the
    leg as it watches every move, gives the move up 'stalled' at the stall
    window, through the move's ``Operation``, and the final target is
    never written."""
    motion = session.scope.motion
    driver = motion._driver
    monkeypatch.setattr(motion, '_MOVE_STALL_WINDOW_S', 0.5)
    motion.move_z(6000.0)
    leg_um = 3000.0 - driver.backlash_um()
    real_status = motion._read_target_status
    real_write = driver.move_abs_pos
    z_targets = []

    def recorded_write(axis, pos, *args, **kwargs):
        if axis == 'Z':
            z_targets.append(pos)
        return real_write(axis, pos, *args, **kwargs)

    monkeypatch.setattr(driver, 'move_abs_pos', recorded_write)
    monkeypatch.setattr(
        motion, '_read_target_status', lambda ax: False if ax == 'Z' else real_status(ax)
    )
    handle = motion.start_move_z(3000.0, approach_from_below=True)
    out = _outcome(handle)

    assert out == 'stalled'
    assert z_targets == [leg_um], 'the final target was written after a leg that never arrived'
    assert motion.get_axis_state('Z') == AxisState.UNKNOWN
