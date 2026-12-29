# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A run whose part is lost ends on the loss, naming the part, and tells it once.

``run_outcome.lost_parts_ending`` is the one question a run asks about its
parts, asked of the scope's presence record and never of the failure in
hand; the step machine asks it on every tick. So a step that keeps a
failure for itself cannot carry the run past a lost part: an autofocus
sweep whose camera left was once recorded as a focus that failed, and
Autofocus All drove the stage on to every remaining step before the run
noticed; a single autofocus ended ``autofocus_failed`` naming no part.

The run's cleanup does not send a leg to a part its ending names as gone:
the leg's refusal would tell the loss a second time, as "Protocol cleanup
issues" beside the ending. The outcome still names each such leg as not
put back.

A time-lapse's move back to its first step between scans is judged when it
ends, not at the next scan: a motor board lost while it travels ends the
run as the move fails, and a Stop sent while it travels is not held for
its arrival.

Driven end to end on the simulated scope: the part leaves as the run's
first step starts, or while the between-scan move travels.
"""

import contextlib
import datetime
import threading
import time

import pytest

from _lumascope.lib.lumascope_error import LumascopeError
from _lumascope.modules.exceptions import AutofocusZNotRestoredError, RunCleanupFailedError
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.scope_session import ScopeSession

from tests.test_autofocus_all_steps_writes_the_focus import (
    WAIT_S,
    _focusing_session,
    _reports_of,
    _three_steps,
)
from tests.test_composite_run_e2e import headless_settings, open_composite_session
from tests.test_run_refusal_contract import _build_real_protocol
from tests.test_a_stop_press_ends_the_live_run import (  # noqa: F401 -- fixture
    _HOLD_WAIT_S,
    _steps,
    session,
)


@contextlib.contextmanager
def _camera_lost_as_the_first_step_starts(tmp_path):
    """A focusing session, the steps each run started, and the events that remove the camera at step 0."""
    with _focusing_session(tmp_path) as (session, runner):
        started = []

        def _step_started(step):
            started.append(step.step_index)
            if step.step_index == 0:
                session.scope.simulation.remove_camera()

        yield runner, started, RunEvents(step_started=_step_started)


def _told(reported):
    """The outcomes shown or recorded that speak of the lost camera."""
    return [
        outcome
        for outcome in reported
        if getattr(outcome, 'reason', None) in ('not_connected', 'camera_disconnected')
    ]


class TestAutofocusAllStopsAtTheStepThatLostTheCamera:
    def test_the_run_ends_camera_disconnected_and_drives_to_no_later_step(self, tmp_path):
        with (
            _reports_of(LumascopeError) as reported,
            _camera_lost_as_the_first_step_starts(tmp_path) as (runner, started, events),
        ):
            outcome = runner.start_autofocus_all_steps(_three_steps(), events=events).result(
                timeout=WAIT_S
            )

        assert outcome.reason == 'camera_disconnected', outcome
        assert outcome.unconnected_parts == (Board.CAMERA,), outcome
        assert started == [0], f'the scan drove on to steps {started[1:]} with no camera'
        assert not outcome.focus_failures, 'the lost camera was recorded as focus failures'
        assert [o.reason for o in _told(reported)] == ['camera_disconnected'], _told(reported)


class TestASingleAutofocusNamesTheLostCamera:
    def test_it_ends_camera_disconnected_told_once(self, tmp_path):
        with (
            _reports_of(LumascopeError) as reported,
            _camera_lost_as_the_first_step_starts(tmp_path) as (runner, _started, events),
        ):
            outcome = runner.start_autofocus('BF', events=events).result(timeout=WAIT_S)

        assert outcome.reason == 'camera_disconnected', outcome
        assert outcome.unconnected_parts == (Board.CAMERA,), outcome
        assert [o.reason for o in _told(reported)] == ['camera_disconnected'], _told(reported)


class TestAPutBackTheRunsHaltCutsIsNotToldBesideTheLostCamera:
    def test_the_camera_lost_mid_sweep_is_told_once_and_nothing_about_z(self, tmp_path):
        """The camera leaves on the sweep's third frame; the sweep puts Z back
        and the run's halt cuts that move. The run's ending tells the loss;
        the cut put-back, with a part lost, is not told as "Z Position Not
        Restored" beside it."""
        with (
            _reports_of(LumascopeError) as reported,
            _focusing_session(tmp_path) as (session, runner),
        ):
            simulation = session.scope.simulation
            imaging_type = type(session.scope.imaging)
            real_capture = imaging_type.capture_still
            frames = []
            put_back_held = []

            # a stand-in by design: only the sweep knows its third frame, and
            # the camera leaves there, with the next Z move -- the put-back --
            # held, so the run's halt finds it moving.
            def losing_the_camera(imaging, *args, **kwargs):
                if threading.current_thread().name == 'autofocus_thread':
                    frames.append(None)
                    if len(frames) == 3:
                        put_back_held.append(simulation.start_hold_axis('Z', 0.5))
                        simulation.remove_camera()
                return real_capture(imaging, *args, **kwargs)

            motion = session.scope.motion
            real_halt = motion.halt

            # The ordering held: the run's halt is sent once the put-back has
            # halted at its hold, so it cuts the put-back every run rather
            # than when scheduling allows.
            def halt_once_the_put_back_is_held():
                assert put_back_held, 'the run halted before the camera left'
                put_back_held[0].result(timeout=WAIT_S)
                real_halt()

            imaging_type.capture_still = losing_the_camera
            motion.halt = halt_once_the_put_back_is_held
            try:
                outcome = runner.start_autofocus('BF').result(timeout=WAIT_S)
            finally:
                imaging_type.capture_still = real_capture
                del motion.halt

        assert outcome.reason == 'camera_disconnected', outcome
        assert outcome.unconnected_parts == (Board.CAMERA,), outcome
        assert put_back_held and put_back_held[0].done(), 'the put-back never reached its hold'
        assert put_back_held[0].exception() is None, put_back_held[0].exception()
        assert [o for o in reported if isinstance(o, AutofocusZNotRestoredError)] == []
        assert [o.reason for o in _told(reported)] == ['camera_disconnected'], _told(reported)


@contextlib.contextmanager
def _session_on(tmp_path, tier, **settings_over):
    """A headless session on *tier* with *settings_over*, homed, its timing fast on the fast tier."""
    settings = headless_settings(tmp_path)
    settings.update(settings_over)
    if tier == 'fast':
        with open_composite_session(settings) as opened:
            yield opened
        return
    settings['simulator_tier'] = tier
    session = ScopeSession.create(settings, simulate=True)
    try:
        session.startup_motion()
        yield session, session.protocol_runner
    finally:
        session.shutdown()


class TestTheCleanupSendsNothingToAPartTheEndingNamesGone:
    # A z-stack: the run that returns the stage, to where the stack was
    # centered, once it ends.
    def test_a_lost_motor_board_gets_no_return_move(self, tmp_path):
        with (
            _reports_of(RunCleanupFailedError) as cleanup_reported,
            _session_on(
                tmp_path, 'fast', zstack={'step_size_um': 2, 'range_um': 10, 'position': 'center'}
            ) as (session, runner),
        ):

            def _step_started(step):
                if step.step_index == 0:
                    session.scope.simulation.unplug(Board.MOTOR)

            outcome = runner.start_zstack(
                'BF', events=RunEvents(step_started=_step_started)
            ).result(timeout=WAIT_S)

        assert outcome.reason == 'hardware_disconnected', outcome
        assert outcome.unconnected_parts == (Board.MOTOR,), outcome
        assert 'Return to position' in outcome.cleanup_failures, outcome.cleanup_failures
        assert cleanup_reported == [], cleanup_reported

    # The firmware tier: the fast LED board takes no unplug. A z-stack: its
    # end puts back the light it found, where a scan's fatal end leaves the
    # LEDs off and sends the board nothing.
    @pytest.mark.slow
    @pytest.mark.firmware_tier
    def test_a_lost_led_controller_gets_no_led_restore(self, tmp_path):
        with (
            _reports_of(RunCleanupFailedError) as cleanup_reported,
            _session_on(
                tmp_path,
                'firmware',
                zstack={'step_size_um': 2, 'range_um': 10, 'position': 'center'},
            ) as (session, runner),
        ):
            # Pulled while the first slice's light is on: a board pulled
            # before any light ends the run dark, with nothing to put back.
            def _step_started(step):
                if step.step_index == 1:
                    session.scope.simulation.unplug(Board.LED)

            outcome = runner.start_zstack(
                'BF', events=RunEvents(step_started=_step_started)
            ).result(timeout=WAIT_S)

        assert outcome.reason == 'hardware_disconnected', outcome
        assert outcome.unconnected_parts == (Board.LED,), outcome
        assert 'Restore LED states' in outcome.cleanup_failures, outcome.cleanup_failures
        assert cleanup_reported == [], cleanup_reported


def _a_timelapse_of_two_places(period_s):
    """Three scans of two steps at different X, so the move back to the first step drives X."""
    protocol = _build_real_protocol(_steps(40.0, 80.0))
    protocol.modify_time_params(
        period=datetime.timedelta(seconds=period_s),
        duration=datetime.timedelta(seconds=2.5 * period_s),
    )
    return protocol


@contextlib.contextmanager
def _the_return_held_after_scan_0(session):
    """Events that hold the X move after the first scan, and an event set once it travels, held.

    The hold is the simulator's: the move's command is accepted and X halts
    part of the way, never arriving, so what follows lands while the
    between-scan move is in flight.
    """
    held = threading.Event()
    waiters = []

    def _scan_ended(ended):
        if ended.scan_index != 0:
            return
        hold = session.scope.simulation.start_hold_axis('X')

        def _wait_for_the_hold():
            hold.result(_HOLD_WAIT_S)
            held.set()

        waiter = threading.Thread(target=_wait_for_the_hold, name='hold waiter')
        waiter.start()
        waiters.append(waiter)

    try:
        yield RunEvents(scan_ended=_scan_ended), held
    finally:
        for waiter in waiters:
            waiter.join(_HOLD_WAIT_S)


class TestABetweenScanMoveIsJudgedWhenItEnds:
    @pytest.mark.slow
    def test_a_motor_board_lost_during_it_ends_the_run_as_the_move_fails(self, session, tmp_path):
        """Before: the run went on into its period wait and ended at the next
        scan's refusal or the 30 s connection check, about 30 s after the
        loss at a one-minute period. The move fails 3 s after the loss (the
        motion monitor's lost-board fault)."""
        with _the_return_held_after_scan_0(session) as (events, held):
            run = session.protocol_runner.start_protocol(
                _a_timelapse_of_two_places(period_s=60.0),
                parent_dir=str(tmp_path),
                events=events,
            )
            assert held.wait(_HOLD_WAIT_S), 'the between-scan move never reached its hold'
            session.scope.simulation.unplug(Board.MOTOR)
            lost_at = time.monotonic()
            outcome = run.result(timeout=WAIT_S)
            ended_after_s = time.monotonic() - lost_at

        assert (outcome.status, outcome.reason) == ('failed', 'hardware_disconnected'), outcome
        assert outcome.unconnected_parts == (Board.MOTOR,), outcome
        assert ended_after_s < 10.0, (
            f'the run ended {ended_after_s:.1f} s after the motor board was lost '
            'mid-move: it waited for the next scan or the connection check'
        )

    def test_a_stop_sent_during_it_is_not_held_for_its_arrival(self, session, tmp_path):
        """The held move never arrives, so a run that waited for the move
        before hearing its Stop would not end at all."""
        with _the_return_held_after_scan_0(session) as (events, held):
            run = session.protocol_runner.start_protocol(
                _a_timelapse_of_two_places(period_s=60.0),
                parent_dir=str(tmp_path),
                events=events,
            )
            assert held.wait(_HOLD_WAIT_S), 'the between-scan move never reached its hold'
            stopped_at = time.monotonic()
            run.stop()
            outcome = run.result(timeout=WAIT_S)
            ended_after_s = time.monotonic() - stopped_at

        assert (outcome.status, outcome.reason) == ('aborted', 'stopped'), outcome
        assert ended_after_s < 5.0, (
            f'the run ended {ended_after_s:.1f} s after its Stop, sent while the '
            'between-scan move travelled'
        )
