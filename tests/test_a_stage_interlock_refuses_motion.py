# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A stage interlock's refusal reaches the caller as the API's refusal, the axes truthful.

A stage that guards motion with its own inputs (the LS720's TMCM-6110 reads
its lid before every X or Y move and at every poll of a home, and its power
when a home starts) raises ``MotionInterlockError`` from the driver. The API
had no refusal for it: the driver call sites failed the drive, so a move the
lid refused before anything moved marked its axis UNKNOWN and said the board
did not take the command. Now a refusal before anything moved is
``HardwareCommandRefusedError`` naming the interlock, every axis keeping the
state it had; a lid opened while a home moved fails the home naming the lid;
a Stop that ends a home is named as one; a lid opened while X or Y moves
stops the stage, and the move ends ``'lid_open_mid_move'``.

Each test drives a real ``Lumascope(simulate=True)`` through the public
members, with the simulated board standing in for one that has interlocks,
except the lid-during-a-move test, which runs the LS720's own driver.
"""

from __future__ import annotations

import threading
import time

import pytest

from _lumascope.drivers.exceptions import MotionInterlockError, MotionNotCompletedError
from _lumascope.lib.stage_interlock import INTERLOCK_TITLES, REFUSED_BEFORE_MOTION
from _lumascope.modules.exceptions import (
    HARDWARE_STATE_REASONS,
    INTERLOCK_REASONS,
    HardwareCommandRefusedError,
    HomingFailedError,
    HomingFaultError,
    HomingStoppedError,
    MoveNotCompletedError,
    MoveStoppedError,
)
from _lumascope.modules.lumascope_api import Interlock
from _lumascope.modules.axes import AxisState
from _lumascope.modules.sequential_io_executor import IOTask
from tests.scope_fakes import bind_settings_like_a_session, build_scope, home_sim_scope
from tests.case_walk import failing_cases

LID_WORDS = "The microscope's lid is open. Please close it to move or home the stage."
POWER_WORDS = "The stage has no power. Please check the stage's power supply, then home."


@pytest.fixture
def scope():
    scope = home_sim_scope(build_scope(simulate=True, sim_model='LS850', register_atexit=False))
    bind_settings_like_a_session(scope)
    yield scope
    scope.disconnect()


def _refuse(reason, *, moved=False, stopping=None):
    """A driver call the interlock refuses; ``stopping``, the scope whose
    stage it stopped in refusing, told as the 6110's driver tells it."""

    def refused(*args, **kwargs):
        if stopping is not None:
            stopping.motion._record_interlock_stop(reason)
        raise MotionInterlockError(reason, moved=moved)

    return refused


class TestTheRefusalsWords:
    def test_each_interlock_reason_has_its_title_and_words(self):
        lid = HardwareCommandRefusedError('lid_open_before_motion', 'move_xy')
        power = HardwareCommandRefusedError('stage_unpowered_before_motion', 'home')

        assert (lid.title, str(lid)) == ('Lid Open', LID_WORDS)
        assert (power.title, str(power)) == ('No Stage Power', POWER_WORDS)

    def test_the_hardware_state_reasons_are_no_board_an_unread_position_unknown_fans_and_the_interlocks(
        self,
    ):
        assert {'lid_open_before_motion', 'stage_unpowered_before_motion'} == INTERLOCK_REASONS
        assert {
            'not_connected',
            'position_unread',
            'fans_not_known',
            'lid_open_before_motion',
            'stage_unpowered_before_motion',
        } == HARDWARE_STATE_REASONS

    def test_a_home_the_lid_ended_and_one_a_stop_ended_say_so(self):
        lid = HomingFaultError('ALL', 'lid_open', ('X', 'Y', 'Z'))
        stopped = HomingStoppedError('Z', 'stopped', ('Z',))

        assert str(lid) == (
            "Homing stopped: the microscope's lid was opened. X, Y, Z have no known position. "
            'Please close the lid, then home the microscope again.'
        )
        assert str(stopped) == (
            'Z axis homing was stopped: Z has no known position. '
            'Please home the microscope before moving it.'
        )


class TestAMoveTheLidRefuses:
    @pytest.mark.parametrize('member', ['move_xy', 'move_xy_by'])
    def test_is_refused_naming_the_lid_and_the_axis_stays_known(self, scope, monkeypatch, member):
        monkeypatch.setattr(
            scope._motion_driver, 'move_abs_pos', _refuse('lid_open', stopping=scope)
        )

        with pytest.raises(HardwareCommandRefusedError) as raised:
            getattr(scope.motion, member)(1000.0)

        assert (raised.value.reason, raised.value.member) == ('lid_open_before_motion', member)
        assert isinstance(raised.value.__cause__, MotionInterlockError)
        assert scope.motion.get_axis_state('X') == AxisState.IDLE
        assert 'X' not in scope.motion.axes_without_position

    def test_a_z_move_in_flight_that_the_refusal_stopped_ends_idle_where_it_stopped(
        self, scope, monkeypatch
    ):
        board = scope._motion_driver
        board.set_timing_mode('realistic')
        start_z = scope.motion.get_current_position('Z')
        scope.motion.start_move_z(start_z + 2000.0)
        assert scope.motion.get_axis_state('Z') == AxisState.MOVING

        def lid_open_stops_every_motor(*args, **kwargs):
            # What the 6110's driver does on an open lid: the one stop on
            # every axis, told to the API, then the refusal.
            board._update_actual('Z')
            board.exchange_command('STOP')
            board._move_end_time['Z'] = 0.0
            scope.motion._record_interlock_stop('lid_open')
            raise MotionInterlockError('lid_open', moved=False)

        monkeypatch.setattr(board, 'move_abs_pos', lid_open_stops_every_motor)
        with pytest.raises(HardwareCommandRefusedError):
            scope.motion.move_xy(x_um=1000.0)

        scope.motion.wait_until_finished_moving(timeout_s=10)
        assert scope.motion.get_axis_state('Z') == AxisState.IDLE
        stopped_at = scope.motion.get_current_position('Z')
        assert start_z <= stopped_at < start_z + 2000.0

    def test_a_move_in_flight_on_the_refused_axis_ends_idle_where_it_stopped(
        self, scope, monkeypatch
    ):
        # The move body disarms its axis before the drive; a refusal sent no
        # drive, so the axis must be armed again at the move in flight, or
        # the monitor never ends that move and it stays MOVING.
        board = scope._motion_driver
        board.set_timing_mode('realistic')
        start_z = scope.motion.get_current_position('Z')
        scope.motion.start_move_z(start_z + 2000.0)
        assert scope.motion.get_axis_state('Z') == AxisState.MOVING

        def lid_open_stops_every_motor(*args, **kwargs):
            board._update_actual('Z')
            board.exchange_command('STOP')
            board._move_end_time['Z'] = 0.0
            scope.motion._record_interlock_stop('lid_open')
            raise MotionInterlockError('lid_open', moved=False)

        monkeypatch.setattr(board, 'move_abs_pos', lid_open_stops_every_motor)
        with pytest.raises(HardwareCommandRefusedError):
            scope.motion.move_z(start_z + 1000.0)

        scope.motion.wait_until_finished_moving(timeout_s=5)
        assert scope.motion.get_axis_state('Z') == AxisState.IDLE
        stopped_at = scope.motion.get_current_position('Z')
        assert start_z <= stopped_at < start_z + 2000.0

    def test_a_refusal_after_the_command_moved_fails_the_drive(self, scope, monkeypatch):
        monkeypatch.setattr(
            scope._motion_driver, 'move_abs_pos', _refuse('lid_open', moved=True, stopping=scope)
        )

        with pytest.raises(MoveNotCompletedError) as raised:
            scope.motion.move_xy(x_um=1000.0)

        assert raised.value.reason == 'driver_failed'
        assert scope.motion.get_axis_state('X') == AxisState.UNKNOWN


class TestAHomeTheInterlockRefuses:
    @pytest.mark.parametrize('route, call', [('ALL', 'home'), ('Z', 'zhome')])
    def test_before_anything_moved_is_refused_and_every_axis_keeps_its_state(
        self, scope, monkeypatch, route, call
    ):
        def check(reason):
            before = {axis: scope.motion.get_axis_state(axis) for axis in scope.capabilities.axes}
            monkeypatch.setattr(scope._motion_driver, call, _refuse(reason))

            with pytest.raises(HardwareCommandRefusedError) as raised:
                scope.motion.home(route)

            assert (raised.value.reason, raised.value.member) == (
                REFUSED_BEFORE_MOTION[reason],
                'home',
            )
            assert {axis: scope.motion.get_axis_state(axis) for axis in before} == before

        failed = failing_cases(sorted(INTERLOCK_TITLES), check)
        assert not failed, failed

    def test_a_turret_keeps_its_slot(self, monkeypatch):
        scope = home_sim_scope(
            build_scope(simulate=True, sim_model='LS850T', register_atexit=False)
        )
        bind_settings_like_a_session(scope)
        try:
            assert scope.motion.turret_status.slot == 1
            monkeypatch.setattr(scope._motion_driver, 'home', _refuse('lid_open'))

            with pytest.raises(HardwareCommandRefusedError):
                scope.motion.home('ALL')

            assert scope.motion.turret_status.slot == 1
        finally:
            scope.disconnect()

    def test_a_turret_home_whose_z_park_is_refused_keeps_the_turret_as_it_was(self, monkeypatch):
        scope = home_sim_scope(
            build_scope(simulate=True, sim_model='LS850T', register_atexit=False)
        )
        bind_settings_like_a_session(scope)
        try:
            before = scope.motion.turret_status
            monkeypatch.setattr(scope._motion_driver, 'move_abs_pos', _refuse('lid_open'))

            with pytest.raises(HardwareCommandRefusedError) as raised:
                scope.motion.home('T')

            assert raised.value.reason == 'lid_open_before_motion'
            assert scope.motion.turret_status == before
        finally:
            scope.disconnect()

    def test_an_unhomed_axis_refused_stays_unknown_not_homed(self, monkeypatch):
        scope = build_scope(simulate=True, sim_model='LS850', register_atexit=False)
        bind_settings_like_a_session(scope)
        try:
            monkeypatch.setattr(scope._motion_driver, 'home', _refuse('lid_open'))

            with pytest.raises(HardwareCommandRefusedError):
                scope.motion.home('ALL')

            assert scope.motion.get_axis_state('X') == AxisState.UNKNOWN
        finally:
            scope.disconnect()

    @pytest.mark.parametrize('route, call', [('ALL', 'home'), ('Z', 'zhome')])
    def test_a_lid_opened_while_it_moved_fails_it_naming_the_lid(
        self, scope, monkeypatch, route, call
    ):
        monkeypatch.setattr(
            scope._motion_driver, call, _refuse('lid_open', moved=True, stopping=scope)
        )

        with pytest.raises(HomingFailedError) as raised:
            scope.motion.home(route)

        assert raised.value.reason == 'lid_open'
        assert 'lid was opened' in str(raised.value)
        for axis in raised.value.axes:
            assert scope.motion.get_axis_state(axis) == AxisState.UNKNOWN

    @pytest.mark.parametrize('route, call', [('ALL', 'home'), ('Z', 'zhome')])
    def test_a_stop_that_ended_it_is_named_as_a_stop(self, scope, monkeypatch, route, call):
        # a stand-in by design: on a board that can take a STOP mid-home; the
        # LS850's refuses one (tests/test_a_stop_just_after_home_ends_the_home.py).
        monkeypatch.setattr(scope._motion_driver, 'supports_stopping_a_home', lambda: True)

        def stopped_mid_home():
            scope.motion.stop_motion()
            raise MotionNotCompletedError('the home was aborted')

        monkeypatch.setattr(scope._motion_driver, call, stopped_mid_home)

        with pytest.raises(HomingFailedError) as raised:
            scope.motion.home(route)

        assert raised.value.reason == 'stopped'
        for axis in raised.value.axes:
            assert scope.motion.get_axis_state(axis) == AxisState.UNKNOWN


class TestALidOpenedDuringAMove:
    @pytest.mark.slow
    def test_stops_the_ls720s_stage_and_ends_the_move_naming_the_lid(self):
        """The production TMCM-6110 driver over its simulated board: the lid is
        read on every arrival poll of an X or Y move, not only at its start, and
        the move it ends says the lid, not a Stop: no one pressed one."""
        ls720 = build_scope(simulate=True, sim_model='LS720', register_atexit=False)
        bind_settings_like_a_session(ls720)
        try:
            ls720.motion.home()
            limits = ls720.motion.axis_limits('X')
            start = ls720.motion.get_current_position('X')
            far = limits.min_um if start - limits.min_um > limits.max_um - start else limits.max_um
            driver = ls720._motion_driver
            polled, written = driver.target_status, driver.move_abs_pos
            x_written = threading.Event()

            def write_and_say(axis, pos):
                written(axis, pos)
                if axis == 'X':
                    x_written.set()

            def lid_opens_once_x_is_moving(axis):
                # The axis is MOVING before its target is written, so the
                # monitor may poll it before the write; a lid opened then is
                # read by the write itself, the move refused before motion.
                if axis == 'X' and x_written.is_set():
                    ls720.simulation.interlock(lid_open=True)
                return polled(axis)

            # The X move lasts about 0.5 s of wall time on the simulator; the
            # monitor polls at 50 Hz, so its first poll after the write comes
            # well before arrival.
            driver.move_abs_pos = write_and_say
            driver.target_status = lid_opens_once_x_is_moving
            move = ls720.motion.start_move_xy(x_um=far)

            with pytest.raises(MoveStoppedError) as ended:
                move.result()

            assert (ended.value.reason, ended.value.title) == ('lid_open_mid_move', 'Lid Open')
            assert 'lid was opened' in str(ended.value)
            stopped_at = ls720.motion.get_current_position('X')
            assert abs(stopped_at - far) > 10_000
            assert ls720.motion.get_axis_state('X') == AxisState.IDLE
        finally:
            ls720.disconnect()


class TestTheInterlocksRead:
    def test_a_board_without_interlocks_answers_none(self, scope):
        assert scope.motion.read_interlocks() == frozenset()

    def test_an_open_interlock_is_answered_as_the_member(self):
        ls720 = build_scope(simulate=True, sim_model='LS720', register_atexit=False)
        bind_settings_like_a_session(ls720)
        try:
            ls720.simulation.interlock(lid_open=True, powered=False)

            answered = ls720.motion.read_interlocks()

            assert sorted((type(i), i) for i in answered) == [
                (Interlock, 'lid_open'),
                (Interlock, 'stage_unpowered'),
            ]
        finally:
            ls720.disconnect()

    def test_is_answered_while_the_motion_lane_is_busy(self, scope, monkeypatch):
        monkeypatch.setattr(scope._motion_driver, 'interlocks', lambda: frozenset({'lid_open'}))
        running, release = threading.Event(), threading.Event()

        def busy():
            running.set()
            release.wait(10)

        done = scope.motion_lane().put(IOTask(action=busy), return_future=True)
        assert running.wait(5), 'the lane never started the task holding it'
        try:
            started = time.monotonic()
            assert scope.motion.read_interlocks() == {'lid_open'}
            assert time.monotonic() - started < 1.0
        finally:
            release.set()
            done.result(timeout=5)
