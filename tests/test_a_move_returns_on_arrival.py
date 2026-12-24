# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A move returns once it has arrived, and says why when it did not.

``move_absolute`` / ``move_relative`` returned as soon as the board took
the command, so a stall, a lost board or a stop never reached a script,
REST or a headless run; only the motion monitor's unsolicited popup told
anyone. They now wait for the axis and raise ``MoveNotCompletedError``.
A caller that works while the axis travels starts the move instead
(``start_move_xy`` / ``start_move_z`` and their by-a-distance forms) and gets the same
verdict from the started move's ``wait()``.

The wait runs in the caller's thread, not on the IO lane, so the lane
takes other work while the stage travels. With the lane no longer
ordering the wait, another move on the same axis can start first; the
earlier move is then superseded, never reported as arrived where the
later move sent the stage.

``wait_until_finished_moving`` waits for the axes moving when it is
called and raises when one ended UNKNOWN or the wait ran out, instead of
returning True for an axis a failed home left unknown, or False on a
timeout its callers discarded.
"""

import contextlib
import inspect
import threading

import pytest

from _lumascope.modules.exceptions import (
    HardwareCommandRefusedError,
    MoveFaultError,
    MoveNotCompletedError,
    MoveStoppedError,
)
from _lumascope.modules.notification_center import OutcomeKind, outcome_of
from _lumascope.modules.lumascope_api.motion import MotionAPI
from _lumascope.modules.axes import AxisState
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.sequential_io_executor import IOTask
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings

_TRAVEL_WAIT_S = 30.0


@pytest.fixture
def session(tmp_path):
    s = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    try:
        home_sim_scope(s.scope)
        yield s
    finally:
        s.shutdown()
        s.scope.disconnect()


def _z_target(motion):
    return motion.get_current_position('Z') + 50.0


def _pull_the_cable_mid_move(session, axes, monkeypatch) -> threading.Thread:
    """The cable is pulled while ``axes`` travel: each move is held part of
    the way and the board unplugged once all have halted, so no move's own
    command meets the dead port and the monitor finds the board gone and
    gives each axis up as 'board_lost'. The monitor's bound on a lost board
    is 3 s; the patch stays until it has a seam."""
    monkeypatch.setattr(session.scope.motion, '_DISCONNECT_FAULT_S', 0.1)
    halted = [session.scope.simulation.start_hold_axis(axis) for axis in axes]

    def pull():
        if all(halt.exception(_TRAVEL_WAIT_S) is None for halt in halted):
            session.scope.simulation.unplug('motor')

    puller = threading.Thread(target=pull, name='cable-pull', daemon=True)
    puller.start()
    return puller


def _once_the_wait_has_its_axes(motion, monkeypatch) -> threading.Event:
    """Set once ``wait_until_finished_moving`` has taken the axes it waits for,
    as it starts on the first. It waits for the axes moving when it is
    called, so an event staged against the wait comes after this one, or a
    loaded host lands the event first and leaves the wait nothing to wait
    for. The wrapper calls through; it is the wait's one per-axis call."""
    taken = threading.Event()
    wait_for_axis = motion._wait_for_axis_to_stop

    def waiting(axis, timeout_s):
        taken.set()
        return wait_for_axis(axis, timeout_s)

    monkeypatch.setattr(motion, '_wait_for_axis_to_stop', waiting)
    return taken


def _far_x(motion) -> float:
    """An X target across most of the travel: seconds of motion in realistic timing."""
    limits = motion.axis_limits('X')
    here = motion.get_current_position('X')
    far = limits.max_um * 0.9 if here < (limits.min_um + limits.max_um) / 2 else limits.min_um
    return far


@contextlib.contextmanager
def _x_moving(motion):
    """An event set the moment X reads MOVING, told by motion's own position listener."""
    moving = threading.Event()

    def heard(changed):
        axis, at = changed.axis, changed.axis_position
        if axis == 'X' and at.state == AxisState.MOVING:
            moving.set()

    motion.add_position_listener(heard)
    try:
        yield moving
    finally:
        motion.remove_position_listener(heard)


class TestAMoveWaits:
    def test_a_plain_move_raises_the_fault_the_monitor_gave_its_axis_up_with(
        self, session, monkeypatch
    ):
        motion = session.scope.motion
        puller = _pull_the_cable_mid_move(session, ('Z',), monkeypatch)

        with pytest.raises(MoveNotCompletedError) as exc:
            motion.move_z(_z_target(motion))
        puller.join()

        assert exc.value.reason == 'board_lost'
        assert motion.get_axis_state('Z') == AxisState.UNKNOWN

    def test_a_started_moves_wait_gives_the_same_verdict(self, session, monkeypatch):
        motion = session.scope.motion
        puller = _pull_the_cable_mid_move(session, ('Z',), monkeypatch)
        move = motion.start_move_z(_z_target(motion))

        with pytest.raises(MoveNotCompletedError) as exc:
            move.result()
        puller.join()

        assert exc.value.axis == 'Z'
        assert exc.value.reason == 'board_lost'

    def test_a_started_move_that_arrives_waits_until_idle(self, session):
        motion = session.scope.motion
        target = _z_target(motion)

        motion.start_move_z(target).result()

        assert motion.get_axis_state('Z') == AxisState.IDLE
        assert motion.get_current_position('Z') == pytest.approx(target, abs=1.0)

    def test_no_public_motion_member_takes_a_wait_flag(self):
        flagged = [
            name
            for name, member in inspect.getmembers(MotionAPI, inspect.isfunction)
            if not name.startswith('_')
            and 'wait_until_complete' in inspect.signature(member).parameters
        ]
        assert flagged == []


class TestTheWaitIsOffTheLane:
    @pytest.mark.slow
    def test_the_lane_takes_other_work_while_a_waited_move_travels(self, session):
        motion = session.scope.motion
        motion._driver.set_timing_mode('realistic')
        target = _far_x(motion)
        errors = []

        def _waited_move():
            try:
                motion.move_xy(x_um=target)
            except Exception as e:  # reported by the assertion below
                errors.append(e)

        mover = threading.Thread(target=_waited_move)
        with _x_moving(motion) as moving:
            mover.start()
            assert moving.wait(_TRAVEL_WAIT_S), 'X never read MOVING'

        session.motion_executor.call(IOTask(action=lambda: None), 'lane_probe', timeout_s=5.0)
        still_travelling = motion.get_axis_state('X') == AxisState.MOVING

        mover.join(timeout=_TRAVEL_WAIT_S)
        assert errors == []
        assert still_travelling, 'the lane task waited for the move to arrive'

    def test_a_move_another_caller_supersedes_is_not_reported_arrived(self, session):
        """The first move is held part of the way, so the second starts while
        it travels however loaded the host; the new target ends the hold."""
        motion = session.scope.motion
        first_target = _z_target(motion)
        halted = session.scope.simulation.start_hold_axis('Z')
        first = motion.start_move_z(first_target)
        halted.result(_TRAVEL_WAIT_S)
        second = motion.start_move_z(first_target + 100.0)

        with pytest.raises(MoveNotCompletedError) as exc:
            first.result()
        second.result()

        assert exc.value.reason == 'superseded'
        assert motion.get_current_position('Z') == pytest.approx(first_target + 100.0, abs=1.0)
        assert motion.get_axis_state('Z') == AxisState.IDLE


class TestWaitingForMotionTheCallerDidNotStart:
    def test_an_axis_a_failed_home_leaves_unknown_raises(self, session, monkeypatch):
        motion = session.scope.motion
        motion._set_axis_state('Z', AxisState.HOMING)
        taken = _once_the_wait_has_its_axes(motion, monkeypatch)
        failed_home = threading.Thread(
            target=lambda: (
                taken.wait(_TRAVEL_WAIT_S) and motion._set_axis_state('Z', AxisState.UNKNOWN)
            ),
            name='failed-home',
            daemon=True,
        )
        failed_home.start()

        with pytest.raises(MoveNotCompletedError) as exc:
            motion.wait_until_finished_moving(timeout_s=_TRAVEL_WAIT_S)
        failed_home.join(_TRAVEL_WAIT_S)

        assert exc.value.axis == 'Z'
        assert exc.value.reason == 'faulted'

    def test_an_axis_a_stop_halted_then_the_close_left_unknown_raises_stopped(
        self, session, monkeypatch
    ):
        """It raised 'faulted', a fault inferred from the state, for a move
        the close's STOP ended. X's arrival reads go unanswered, so the move
        is still in flight when the close writes UNKNOWN; the stall window is
        lengthened so the unanswered reads do not give it up first. The close
        waits for the wait to take X."""
        motion = session.scope.motion
        motion._driver.set_timing_mode('realistic')
        monkeypatch.setattr(motion, '_MOVE_STALL_WINDOW_S', _TRAVEL_WAIT_S)
        session.scope.simulation.drop_replies('motor', count=None, command='STATUS_RX')
        held = session.scope.simulation.start_hold_axis('X')
        motion.start_move_xy(x_um=_far_x(motion))
        taken = _once_the_wait_has_its_axes(motion, monkeypatch)
        closer = threading.Thread(
            target=lambda: (
                held.exception(_TRAVEL_WAIT_S) is None
                and taken.wait(_TRAVEL_WAIT_S)
                and session.scope.disconnect()
            ),
            name='close',
            daemon=True,
        )
        closer.start()

        with pytest.raises(MoveNotCompletedError) as exc:
            motion.wait_until_finished_moving(timeout_s=_TRAVEL_WAIT_S)
        closer.join(_TRAVEL_WAIT_S)

        assert type(exc.value) is MoveStoppedError
        assert (exc.value.axis, exc.value.reason) == ('X', 'stopped')

    def test_an_axis_that_arrived_then_was_left_unknown_still_raises(self, session, monkeypatch):
        """The wait returns only when each axis stopped with a known
        position: X arrived, then the close left it UNKNOWN while the wait
        was still on Y, so the wait raises for X, 'faulted', though X's
        move reads arrived. Y's arrival reads go unanswered so it is in
        flight until the close. X is held until the wait has taken both
        axes, then a new target ends the hold and X arrives before the
        close."""
        motion = session.scope.motion
        motion._driver.set_timing_mode('realistic')
        monkeypatch.setattr(motion, '_MOVE_STALL_WINDOW_S', _TRAVEL_WAIT_S)
        session.scope.simulation.drop_replies('motor', count=None, command='STATUS_RY')
        session.scope.simulation.start_hold_axis('Y')
        limits = motion.axis_limits('Y')
        motion.start_move_xy(y_um=limits.max_um * 0.9)
        x_start = motion.get_current_position('X')
        held_x = session.scope.simulation.start_hold_axis('X')
        motion.start_move_xy(x_um=x_start + 2000.0)
        taken = _once_the_wait_has_its_axes(motion, monkeypatch)

        def close_once_x_arrived():
            if held_x.exception(_TRAVEL_WAIT_S) is None and taken.wait(_TRAVEL_WAIT_S):
                motion.start_move_xy(x_um=x_start + 3000.0).result(timeout=_TRAVEL_WAIT_S)
                session.scope.disconnect()

        closer = threading.Thread(target=close_once_x_arrived, name='close', daemon=True)
        closer.start()

        with pytest.raises(MoveNotCompletedError) as exc:
            motion.wait_until_finished_moving(timeout_s=_TRAVEL_WAIT_S)
        closer.join(_TRAVEL_WAIT_S)

        assert type(exc.value) is MoveFaultError
        assert (exc.value.axis, exc.value.reason) == ('X', 'faulted')

    def test_a_wait_that_runs_out_raises_and_leaves_the_axis_to_its_move(self, session):
        """The caller's own wait ran out: a TimeoutError, quiet, its words and
        reason intact; it was a fault, though nothing failed."""
        motion = session.scope.motion
        motion._set_axis_state('Z', AxisState.HOMING)
        try:
            with pytest.raises(TimeoutError) as exc:
                motion.wait_until_finished_moving(timeout_s=0.2)
            assert isinstance(exc.value, MoveNotCompletedError)
            assert exc.value.reason == 'still_moving'
            assert str(exc.value) == (
                'The Z move did not complete: the Z axis was still moving when the '
                'wait ran out of time.'
            )
            assert outcome_of(exc.value).kind == OutcomeKind.QUIET
            assert motion.get_axis_state('Z') == AxisState.HOMING
        finally:
            motion._set_axis_state('Z', AxisState.IDLE)

    def test_axes_never_homed_do_not_fail_a_wait_on_the_one_moving(self, session):
        """Axes lost while Z moves leave the wait on Z to Z: nothing starts
        while an axis is lost, so they are lost after the move began."""
        motion = session.scope.motion
        motion.start_move_z(_z_target(motion))
        motion._set_axis_state('X', AxisState.UNKNOWN)
        motion._set_axis_state('Y', AxisState.UNKNOWN)

        motion.wait_until_finished_moving(timeout_s=_TRAVEL_WAIT_S)

        assert motion.get_axis_state('Z') == AxisState.IDLE

    def test_a_stop_is_not_a_failure_here(self, session):
        motion = session.scope.motion
        motion._driver.set_timing_mode('realistic')
        move = motion.start_move_xy(x_um=_far_x(motion))
        motion.stop_motion()

        motion.wait_until_finished_moving(timeout_s=_TRAVEL_WAIT_S)

        with pytest.raises(MoveNotCompletedError) as exc:
            move.result()
        assert exc.value.reason == 'stopped'


class TestGoingToAStepWaitsOffTheLane:
    def _protocol_far_from_home(self, session):
        from tests.test_going_to_a_step_is_the_sessions_move import _PLATE, _protocol, _step

        objective = session.scope.runtime_state.get_current_objective_id()
        return _protocol(_PLATE, _step(20.0, 20.0, 5000.0, objective))

    def test_a_move_that_faults_on_the_way_raises_to_the_caller(self, session, monkeypatch):
        protocol = self._protocol_far_from_home(session)
        puller = _pull_the_cable_mid_move(session, ('X', 'Y', 'Z'), monkeypatch)

        with pytest.raises(MoveNotCompletedError) as exc:
            session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)
        puller.join()

        assert exc.value.reason == 'board_lost'

    @pytest.mark.slow
    def test_an_led_toggled_while_the_stage_travels_is_not_held_by_it(self, session):
        motion = session.scope.motion
        motion._driver.set_timing_mode('realistic')
        protocol = self._protocol_far_from_home(session)
        errors = []

        def _go():
            try:
                session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)
            except Exception as e:  # reported by the assertion below
                errors.append(e)

        going = threading.Thread(target=_go)
        with _x_moving(motion) as moving:
            going.start()
            assert moving.wait(_TRAVEL_WAIT_S), 'X never read MOVING'

        session.scope.illumination.led_on('BF', 10.0)
        still_travelling = motion.get_axis_state('X') == AxisState.MOVING

        going.join(timeout=_TRAVEL_WAIT_S)
        assert errors == []
        assert still_travelling, 'the LED waited for the step to arrive'


class TestAnAxisTheScopeLacks:
    @pytest.fixture
    def z_only(self, tmp_path):
        s = ScopeSession.create(
            complete_settings(microscope='LS820', live_folder=str(tmp_path)), simulate=True
        )
        try:
            home_sim_scope(s.scope)
            assert 'X' not in s.scope.capabilities.axes
            yield s
        finally:
            s.shutdown()
            s.scope.disconnect()

    def test_a_move_on_it_is_refused_and_drives_nothing(self, z_only):
        motion = z_only.scope.motion

        for move in (
            lambda: motion.move_xy(x_um=1000.0),
            lambda: motion.move_xy_by(dx_um=10.0),
            lambda: motion.start_move_xy(x_um=1000.0),
            lambda: motion.start_move_xy_by(dx_um=10.0),
        ):
            with pytest.raises(HardwareCommandRefusedError) as caught:
                move()
            assert caught.value.reason == 'axis_absent'

        assert not motion.is_any_axis_moving()


class TestAStartedGoToStep:
    """``start_go_to_step`` is the click's form: it returns once the lane
    task has run, before the stage arrives, so a second click re-targets the
    stage at once. That the GUI uses it is the guard in
    ``tests/guards/test_the_gui_starts_its_moves.py``."""

    def _two_step_protocol(self, session):
        from tests.test_going_to_a_step_is_the_sessions_move import _PLATE, _protocol, _step

        objective = session.scope.runtime_state.get_current_objective_id()
        return _protocol(
            _PLATE, _step(20.0, 20.0, 5000.0, objective), _step(80.0, 60.0, 5200.0, objective)
        )

    def test_a_second_click_retargets_the_stage_at_once(self, session):
        motion = session.scope.motion
        motion._driver.set_timing_mode('realistic')
        protocol = self._two_step_protocol(session)

        session.start_go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)
        assert motion.is_any_axis_moving(), 'the started form returned after the stage arrived'
        session.start_go_to_step(
            protocol, 1, step_list_revision=protocol.step_list_revision
        ).result(timeout=_TRAVEL_WAIT_S)

        step_two = session.scope.protocols.step_targets(protocol, 1)
        assert motion.get_current_position('X') == pytest.approx(step_two.x_um, abs=1.0)
        assert motion.get_current_position('Y') == pytest.approx(step_two.y_um, abs=1.0)

    def test_its_one_operation_is_done_once_every_axis_has_arrived(self, session):
        motion = session.scope.motion
        motion._driver.set_timing_mode('realistic')
        protocol = self._two_step_protocol(session)
        step = session.scope.protocols.step_targets(protocol, 1)

        seen = _after(
            session.start_go_to_step(protocol, 1, step_list_revision=protocol.step_list_revision),
            lambda op: {
                'ended': op.exception(),
                'states': {axis: motion.get_axis_state(axis) for axis in 'XYZ'},
                'at': tuple(motion.get_current_position(axis) for axis in 'XYZ'),
            },
        )

        assert seen == {
            'ended': None,
            'states': dict.fromkeys('XYZ', AxisState.IDLE),
            'at': tuple(pytest.approx(v, abs=1.0) for v in (step.x_um, step.y_um, step.z_um)),
        }


def _after(operation, then) -> dict:
    """Run ``then(operation)`` as the operation's done-callback; answer what it saw.

    Waits on the callback's own event, so a callback that never runs, or
    one wedged by a wait it made, fails here by name.
    """
    seen: dict = {}
    ran = threading.Event()

    def on_done(op):
        try:
            seen.update(then(op))
        except Exception as e:  # asserted by the caller through seen['error']
            seen['error'] = e
        finally:
            ran.set()

    operation.add_done_callback(on_done)
    assert ran.wait(_TRAVEL_WAIT_S), 'the done-callback never ran, or never returned'
    return seen


class TestAStartedMoveIsAnOperation:
    """A started move is an ``Operation``: done once its axis has been set
    at rest and its position listeners told, its done-callbacks free to read
    the axis and to make a waited move, whichever thread ended it."""

    def test_a_done_callback_after_arrival_sees_the_axis_told_at_rest_and_may_move(self, session):
        motion = session.scope.motion
        target = _z_target(motion)
        told = []
        motion.add_position_listener(
            lambda changed: told.append((changed.axis, changed.axis_position.state))
        )

        def then(op):
            assert op.exception() is None
            seen = {
                'state': motion.get_axis_state('Z'),
                'position': motion.get_current_position('Z'),
                'listener_told_idle': ('Z', AxisState.IDLE) in told,
            }
            motion.move_z(target + 20.0)
            seen['moved_to'] = motion.get_current_position('Z')
            return seen

        seen = _after(motion.start_move_z(target), then)

        assert seen == {
            'state': AxisState.IDLE,
            'position': pytest.approx(target, abs=1.0),
            'listener_told_idle': True,
            'moved_to': pytest.approx(target + 20.0, abs=1.0),
        }

    def test_a_done_callback_of_a_move_superseded_on_the_lane_may_move_another_axis(self, session):
        """The first move is held part of the way, so the second supersedes it
        while it travels however loaded the host (unheld, a 50 um move could
        arrive first and end with no exception); the new target ends the hold."""
        motion = session.scope.motion
        target = _z_target(motion)
        x_target = motion.get_current_position('X') + 500.0
        halted = session.scope.simulation.start_hold_axis('Z')
        first = motion.start_move_z(target)
        halted.result(_TRAVEL_WAIT_S)

        def then(op):
            ended = op.exception()
            motion.move_xy(x_um=x_target)
            return {'ended': getattr(ended, 'reason', ended), 'x': motion.get_current_position('X')}

        second = motion.start_move_z(target + 100.0)
        seen = _after(first, then)
        second.result(timeout=_TRAVEL_WAIT_S)

        assert seen == {'ended': 'superseded', 'x': pytest.approx(x_target, abs=1.0)}

    # The monitor's thread ending is the case under test, so its unhandled-
    # thread warning is expected here.
    @pytest.mark.filterwarnings('ignore::pytest.PytestUnhandledThreadExceptionWarning')
    def test_a_move_whose_arrival_write_ends_the_monitor_is_still_done(self, session):
        # A listener's Exception is reported where it is told; one that is
        # not an Exception leaves the arrival write and ends the monitor's
        # thread. The move it settled is still done: nothing else would end
        # its waiters.
        class _EndsTheThread(BaseException):
            pass

        motion = session.scope.motion
        target = _z_target(motion)
        raised = []

        def listener(changed):
            axis, at = changed.axis, changed.axis_position
            if axis == 'Z' and at.state == AxisState.IDLE and not raised:
                raised.append(True)
                raise _EndsTheThread()

        motion.add_position_listener(listener)
        move = motion.start_move_z(target)

        assert move.result(timeout=_TRAVEL_WAIT_S) is None
        assert raised

    def test_a_callers_expired_wait_raises_timeout_and_the_move_still_arrives(self, session):
        motion = session.scope.motion
        target = _z_target(motion)
        halted = session.scope.simulation.start_hold_axis('Z')
        move = motion.start_move_z(target)
        halted.result(_TRAVEL_WAIT_S)

        with pytest.raises(TimeoutError):
            move.result(timeout=0.05)
        session.scope.simulation.clear()

        assert move.result(timeout=_TRAVEL_WAIT_S) is None
        assert motion.get_current_position('Z') == pytest.approx(target, abs=1.0)
