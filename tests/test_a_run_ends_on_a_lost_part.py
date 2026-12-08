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

Driven end to end on the simulated scope: the part leaves as the run's
first step starts.
"""

import contextlib
import threading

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
    # centred, once it ends.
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
    @pytest.mark.firmware_tier
    @pytest.mark.slow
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
