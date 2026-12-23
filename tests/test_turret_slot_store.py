# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The turret slot in the light path has one store, and it tells the truth.

The turret has no encoder. The only thing that can say which slot is in the
light path is the last turret command that returned without error: the
turret move, or a home. ``MotionAPI.turret_status`` answers from that
record, and from nothing else -- never the controller's step counter, which
reports steps issued and reads a whole slot halfway between two.

The record is unknown from the moment a turret command starts until it
succeeds, after any failure, after a stop lands on it, and whenever the
turret's position is lost. Nothing else may move the turret: the public
generic movers refuse T, and the diagnostics channel refuses every motor
verb that moves, stops or repositions a motor, so the support report homes
through the motion API.
"""

import threading
import time

import pytest

from _lumascope.drivers.exceptions import MotionNotCompletedError
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    HardwareCommandRefusedError,
    HomingStoppedError,
    MoveNotCompletedError,
    PositionOutOfRangeError,
)
from _lumascope.modules.axes import AxisState
from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings


@pytest.fixture
def session(tmp_path):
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
        yield s
    finally:
        s.shutdown()
        s.scope.disconnect()


def _wait_for_state(motion, axis, state, timeout=5.0):
    deadline = time.monotonic() + timeout
    while motion.get_axis_state(axis) != state:
        if time.monotonic() > deadline:
            raise AssertionError(f'{axis} never reached {state}')
        time.sleep(0.005)


def _move_turret_in_thread(motion, slot):
    outcome = {}

    def _run():
        try:
            motion.move_turret(slot)
            outcome['returned'] = True
        except Exception as e:
            outcome['raised'] = e

    t = threading.Thread(target=_run)
    t.start()
    return t, outcome


class TestTheCommandedSlot:
    def test_a_home_leaves_slot_1(self, session):
        assert session.scope.motion.turret_status.slot == 1

    def test_a_turret_move_records_its_slot(self, session):
        motion = session.scope.motion
        motion.move_turret(2)
        assert motion.turret_status.slot == 2

    def test_a_started_turret_change_records_its_slot_once_done(self, session):
        motion = session.scope.motion

        assert motion.start_move_turret(2).result(timeout=10) is None

        assert motion.turret_status.slot == 2

    def test_a_started_turret_change_to_no_slot_is_refused_at_its_call(self, session):
        """Refused to the caller, never handed back as an operation that fails."""
        motion = session.scope.motion

        with pytest.raises(PositionOutOfRangeError) as refused:
            motion.start_move_turret(5)

        assert refused.value.reason == 'position_out_of_range'
        assert motion.turret_status.slot == 1

    def test_a_started_turret_change_without_a_turret_is_refused_at_its_call(self, tmp_path):
        s = ScopeSession.create(
            complete_settings(live_folder=str(tmp_path), microscope='LS850'), simulate=True
        )
        try:
            with pytest.raises(HardwareCommandRefusedError) as refused:
                s.scope.motion.start_move_turret(2)
        finally:
            s.shutdown()

        assert refused.value.reason == 'axis_absent'

    def test_a_stalled_turret_move_leaves_no_slot(self, session, monkeypatch):
        motion = session.scope.motion
        real_status = motion._read_target_status
        monkeypatch.setattr(
            motion, '_read_target_status', lambda ax: False if ax == 'T' else real_status(ax)
        )
        monkeypatch.setattr(motion, '_MOVE_STALL_WINDOW_S', 0.3)

        with pytest.raises(MoveNotCompletedError):
            motion.move_turret(2)

        assert motion.turret_status.slot is None

    def test_losing_the_turret_position_loses_the_slot(self, session):
        motion = session.scope.motion
        motion._set_axis_state('T', AxisState.UNKNOWN)
        assert motion.turret_status.slot is None


class TestAStopIsNotAnArrival:
    def _halt_on_stop(self, motion, monkeypatch):
        """The sim's STOP is a no-op; stand in for the firmware's, which
        sets target = actual so the next status poll reports "reached"."""
        stopped = threading.Event()
        real_status = motion._read_target_status
        monkeypatch.setattr(
            motion,
            '_read_target_status',
            lambda ax: stopped.is_set() if ax == 'T' else real_status(ax),
        )

        def _motor_stop():
            stopped.set()
            return True

        monkeypatch.setattr(motion._driver, 'motor_stop', _motor_stop)

    def test_a_stop_during_a_turret_move_raises_and_leaves_no_slot(self, session, monkeypatch):
        motion = session.scope.motion
        self._halt_on_stop(motion, monkeypatch)

        t, outcome = _move_turret_in_thread(motion, 2)
        _wait_for_state(motion, 'T', AxisState.MOVING)
        motion.stop_motion()
        t.join(timeout=10)

        assert isinstance(outcome.get('raised'), MoveNotCompletedError), outcome
        assert outcome['raised'].reason == 'stopped'
        assert motion.turret_status.slot is None


class TestNothingElseMovesTheTurret:
    @pytest.mark.parametrize(
        'command',
        [
            'HOME',
            'thome',
            ' ZHOME ',
            'CENTER',
            'STOP',
            'TARGET_WT80000',
            'ACTUAL_WZ0',
            'xTARGET_WX5',
            'SPIZ0xA100000000',
            'SPIZ',
        ],
    )
    def test_the_diagnostics_channel_refuses_motor_verbs(self, session, command):
        diag = session.scope.diagnostics
        for send in (diag.send_diagnostic_command, diag.send_diagnostic_command_multiline):
            with pytest.raises(ArgumentRefusedError) as refused:
                send('motor', command)
            assert refused.value.reason == 'command_moves_a_motor'
            assert 'motion API' in str(refused.value)

    @pytest.mark.parametrize('command', ['INFO', 'ACTUAL_RT', 'TARGET_RZ', 'SPIZ0x3500000000'])
    def test_the_diagnostics_channel_still_carries_reads(self, session, command):
        assert isinstance(session.scope.diagnostics.send_diagnostic_command('motor', command), str)

    def test_the_led_board_is_not_the_motor_board(self, session):
        assert isinstance(session.scope.diagnostics.send_diagnostic_command('led', 'HOME'), str)

    def test_the_support_report_homes_through_the_motion_api(self, session):
        from _lumascope.modules.tech_support_report import TechSupportReport

        motion = session.scope.motion
        motion.move_turret(2)

        result = TechSupportReport(session).diag.run_homing_test()

        assert result['passed'] is True, result
        # The turret home left the turret in slot 1, and the record says so.
        assert motion.turret_status.slot == 1


class TestTheRecordIsLostWhenTheTurretIs:
    def test_a_stop_during_a_turret_home_leaves_no_slot(self, session, monkeypatch):
        """On a board that can take a STOP mid-home, a home it cut short did
        not reach slot 1."""
        motion = session.scope.motion
        # a stand-in by design: no shipped board both stops a home and has a
        # turret; the EL-0940's firmware will once its driver can send one.
        monkeypatch.setattr(motion._driver, 'supports_stopping_a_home', lambda: True)
        real_thome = motion._driver.thome

        def _thome_interrupted():
            result = real_thome()
            motion.stop_motion()
            return result

        monkeypatch.setattr(motion._driver, 'thome', _thome_interrupted)

        motion._home_turret_impl()

        assert motion.turret_status.slot is None

    def test_a_stop_during_the_full_home_leaves_no_slot(self, session, monkeypatch):
        motion = session.scope.motion
        # a stand-in by design, as above.
        monkeypatch.setattr(motion._driver, 'supports_stopping_a_home', lambda: True)
        motion.move_turret(2)

        def _home_interrupted():
            motion.stop_motion()
            raise MotionNotCompletedError('the home was stopped')

        monkeypatch.setattr(motion._driver, 'home', _home_interrupted)

        with pytest.raises(HomingStoppedError):
            motion._home_impl()

        assert motion.turret_status.slot is None

    def test_disconnect_loses_the_slot(self, session):
        motion = session.scope.motion
        assert motion.turret_status.slot == 1
        motion._disconnect()
        assert motion.turret_status.slot is None


def test_a_run_names_the_slot_not_the_step_counter(tmp_path, monkeypatch):
    """The engineering filename token is the slot in the light path. The
    step counter, parked between two slots, is not read."""
    from tests.test_composite_run_e2e import (
        headless_settings,
        open_composite_session,
        single_run_dir,
    )

    settings = headless_settings(tmp_path)
    with open_composite_session(settings, engineering_mode=True) as (session, runner):
        motion = session.scope.motion
        slot = motion.turret_status.slot
        assert slot is not None, 'the session left the turret in no known slot'
        real_position = motion.get_current_position

        def _counter_between_slots(axis=None):
            if axis == 'T':
                return slot + 1.5
            return real_position(axis)

        monkeypatch.setattr(motion, 'get_current_position', _counter_between_slots)
        runner.run_composite(parent_dir=str(tmp_path))

    frames = sorted(p.name for p in single_run_dir(tmp_path).glob('*.tiff'))
    assert frames, 'the run wrote no frames'
    for name in frames:
        assert f'Slot{slot}' in name, name
        assert f'Slot{int(slot + 1.5)}' not in name, name
