# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A run takes the camera only once the camera lane, and the file lane a still's files are written on, have finished what they hold.

A run closes the camera lane to new work and then drives the camera from its
own thread. What the lane already held -- a still mid-grab, a gain write, a
settings widget's task -- keeps running on the lane's worker. Before this
the run touched the camera anyway: two threads in the driver at once, and
the run's first LED landing under a still's grab, which frame validity
turned into a failed still after its budget. Now the run loop's first act
waits for the lane to go idle, and only then snapshots the camera and
writes to it. A still's files are written on the file lane after its frame
is taken, so the run waits for them too: its own writes queued behind a
stuck save would count its images lost to a healthy disk.

The tests here drive the real engine on simulated hardware. The lane is
held two ways: by a real still with a long exposure, and by a task that
holds the worker until released, which makes the wait as wide as a test
needs without reaching into the engine.
"""

import queue
import threading
from unittest.mock import patch

import pytest

from _lumascope.modules.lumascope_api.illumination import LedState

import _lumascope.modules.sequenced_capture_runner as runner_module
from _lumascope.modules.exceptions import HardwareCommandRefusedError
from _lumascope.modules.sequential_io_executor import IOTask
from tests.test_composite_run_e2e import headless_settings, open_composite_session
from _lumascope.modules.run_events import RunEvents
from tests.scope_fakes import channel_reading

RESULT_TIMEOUT_S = 30.0
STILL_EXPOSURE_MS = 800.0


@pytest.fixture
def lane_session(tmp_path):
    settings = headless_settings(tmp_path)
    settings['separate_folder_per_channel'] = False
    # The simulator honours exposure as the frame interval, so a long
    # exposure is a still that holds the lane long enough to see.
    settings['BF']['exposure_ms'] = STILL_EXPOSURE_MS
    with open_composite_session(settings) as (session, runner):
        yield session, runner, tmp_path


class _LaneHold:
    """Hold a lane (the camera's, or the file lane a still's files are written on) with a task of its own until released."""

    def __init__(self, lane):
        self._release = threading.Event()
        self._running = threading.Event()
        lane.put(IOTask(action=self._hold))
        assert self._running.wait(5.0), f'the hold never reached {lane.executor_name}'

    def _hold(self):
        self._running.set()
        self._release.wait(RESULT_TIMEOUT_S)

    def release(self):
        self._release.set()


class _LateWorker:
    """Keep the camera lane's worker from taking its next task until released.

    A stand-in by design: the worker waking late on a loaded host, which the
    simulator cannot produce. It parks the worker before it takes a task off
    the queue, so a task put meanwhile is on an idle lane and not yet running;
    released, the parked wait comes back empty, as a wait that timed out does,
    and the worker goes round its loop again in whatever mode the lane is now.
    """

    def __init__(self, session):
        self._queue = session.camera_executor.queue
        self._get = self._queue.get
        self._parked = threading.Event()
        self._go = threading.Event()
        self._queue.get = self._late_get
        # An idle worker waits on the lane's wake, not in a get: woken once,
        # it goes round its loop and parks in the get above.
        session.camera_executor._wake.set()
        assert self._parked.wait(5.0), 'the camera worker never came back for work'

    def _late_get(self, *args, **kwargs):
        if not self._go.is_set():
            self._parked.set()
            self._go.wait(RESULT_TIMEOUT_S)
            raise queue.Empty
        return self._get(*args, **kwargs)

    def release(self):
        self._go.set()
        del self._queue.get


def _first_step_observer(session):
    """Record what the lane and the still looked like at the run's first step."""
    seen = {}

    def _on_step(_started):
        if 'lane_busy' not in seen:
            seen['lane_busy'] = session.camera_executor.is_busy()
            seen['still_in_flight'] = session.manual_capture.in_flight

    return seen, RunEvents(step_started=_on_step)


class TestAStillInFlightFinishesFirst:
    @pytest.mark.slow
    def test_the_still_saves_and_the_run_starts_after_it(self, lane_session):
        session, runner, tmp_path = lane_session
        still = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
        assert session.manual_capture.in_flight, 'the still never reached the lane'
        seen, events = _first_step_observer(session)

        outcome = runner.start_composite(parent_dir=str(tmp_path), events=events)

        paths = still.result(timeout=RESULT_TIMEOUT_S)
        assert paths and paths[0].file.exists(), 'the still under a starting run saved nothing'
        assert session._sequenced_capture_runner.wait_for_run_idle(timeout_s=RESULT_TIMEOUT_S)
        result = outcome.result(timeout=RESULT_TIMEOUT_S)
        assert result is not None and result.status == 'completed', result
        assert seen['still_in_flight'] is False, (
            "the run's first step ran while the still was still on the lane"
        )
        assert seen['lane_busy'] is False, "the run's first step ran while the lane held work"

    @pytest.mark.slow
    def test_a_still_longer_than_the_stall_limit_is_not_a_stuck_camera(self, lane_session):
        """A still states how long it may take, so a run started behind one
        longer than the lane's stall limit waits for it, where it failed
        ``'camera_lane_stalled'`` and asked for a restart."""
        session, runner, tmp_path = lane_session
        # The bound is 30 s; shortened at the one name the takeover reads,
        # below the still's one 800 ms frame.
        with patch.object(runner_module, 'WRITE_STALL_FATAL_S', 0.5):
            still = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            outcome = runner.start_composite(parent_dir=str(tmp_path))
            result = outcome.result(timeout=RESULT_TIMEOUT_S)

        assert result.status == 'completed', result
        assert still.result(timeout=RESULT_TIMEOUT_S)[0].file.exists()

    @pytest.mark.slow
    def test_a_still_on_an_idle_lane_is_kept_however_late_the_worker_wakes(self, lane_session):
        """Order decides, never thread timing: a still put on an idle camera
        lane is next, so a run that takes the scope before the worker has
        taken the still waits for it instead of refusing it."""
        session, runner, tmp_path = lane_session
        late = _LateWorker(session)
        try:
            still = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            outcome = runner.start_composite(parent_dir=str(tmp_path))
        finally:
            late.release()
        paths = still.result(timeout=RESULT_TIMEOUT_S)
        assert paths and paths[0].file.exists(), 'the run refused a still put on an idle lane'
        assert session._sequenced_capture_runner.wait_for_run_idle(timeout_s=RESULT_TIMEOUT_S)
        result = outcome.result(timeout=RESULT_TIMEOUT_S)
        assert result is not None and result.status == 'completed', result


class TestAStillQueuedBehindCameraWork:
    @pytest.mark.slow
    def test_a_run_that_takes_the_scope_refuses_it_and_lets_go_of_it(self, lane_session):
        """A still not yet running when a run takes the scope is refused, as
        ``ManualCaptureController.start_save_still`` documents: its Future says so and
        the guard is free."""
        session, runner, tmp_path = lane_session
        hold = _LaneHold(session.camera_executor)
        try:
            still = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            assert session.camera_executor.queue_size() == 1, (
                'the still was not on the lane when start_save_still returned'
            )
            outcome = runner.start_composite(parent_dir=str(tmp_path))
        finally:
            hold.release()

        with pytest.raises(HardwareCommandRefusedError) as refused:
            still.result(timeout=RESULT_TIMEOUT_S)
        assert refused.value.reason == 'scope_held'
        assert not session.manual_capture.in_flight, 'a refused still kept the guard'
        assert session._sequenced_capture_runner.wait_for_run_idle(timeout_s=RESULT_TIMEOUT_S)
        result = outcome.result(timeout=RESULT_TIMEOUT_S)
        assert result is not None and result.status == 'completed', result


class TestAHeldLane:
    @pytest.mark.slow
    def test_a_stop_during_the_wait_ends_the_run_stopped_and_restores_nothing(self, lane_session):
        session, runner, tmp_path = lane_session
        scope = session.scope
        # A channel lit by the user before the click: cleanup must leave it
        # lit, not read the missing snapshot as "nothing was lit" and
        # darken the sample.
        scope.illumination.led_on('BF', 20.0)
        gain_before = scope.camera.read_gain_db()
        leds_before = scope.illumination.led_states
        assert channel_reading(scope.illumination, 'BF').state is LedState.LIT, (
            'the fixture could not light a channel'
        )
        hold = _LaneHold(session.camera_executor)
        try:
            outcome = runner.start_composite(parent_dir=str(tmp_path))
            assert session._activity_claim.run_holder is not None
            # The run is waiting on the protocol thread; Stop it there.
            outcome.stop()
            assert session._sequenced_capture_runner.wait_for_run_idle(timeout_s=RESULT_TIMEOUT_S)
        finally:
            hold.release()
        result = outcome.result(timeout=RESULT_TIMEOUT_S)
        assert result is not None and result.status == 'aborted', result
        assert result.reason == 'stopped'
        assert scope.camera.read_gain_db() == gain_before, 'cleanup wrote the camera'
        assert scope.illumination.led_states == leds_before, 'cleanup changed an LED'

    @pytest.mark.slow
    def test_a_stuck_lane_ends_the_run_failed_at_start_and_leaves_the_leds_be(self, lane_session):
        session, runner, tmp_path = lane_session
        scope = session.scope
        scope.illumination.led_on('BF', 20.0)
        leds_before = scope.illumination.led_states
        completions = []
        hold = _LaneHold(session.camera_executor)
        try:
            # The bound is the file lane's wedge threshold; a test cannot
            # wait it out, so it is shortened at the one name the takeover reads.
            with patch.object(runner_module, 'WRITE_STALL_FATAL_S', 0.2):
                outcome = runner.start_composite(
                    parent_dir=str(tmp_path),
                    events=RunEvents(run_ended=lambda *ended: completions.append(ended)),
                )
                assert session._sequenced_capture_runner.wait_for_run_idle(
                    timeout_s=RESULT_TIMEOUT_S
                )
        finally:
            hold.release()
        result = outcome.result(timeout=RESULT_TIMEOUT_S)
        assert result is not None and result.status == 'failed_at_start', result
        assert result.reason == 'camera_lane_stalled'
        assert len(completions) == 1, completions
        assert scope.illumination.led_states == leds_before, (
            'a run that did not begin changed an LED'
        )


class TestAStillBeingSaved:
    """The file lane is held, as a slow save drive holds it, ahead of the
    still's write; the still's frame is taken and its files wait."""

    @pytest.mark.slow
    def test_the_run_waits_for_the_stills_files_and_starts_after_them(self, lane_session):
        session, runner, tmp_path = lane_session
        seen = {}

        def _on_step(_started):
            seen.setdefault('files_lane_busy', session.file_io_executor.is_busy())
            seen.setdefault('still_in_flight', session.manual_capture.in_flight)

        files = _LaneHold(session.file_io_executor)
        try:
            still = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            outcome = runner.start_composite(
                parent_dir=str(tmp_path), events=RunEvents(step_started=_on_step)
            )
        finally:
            files.release()

        paths = still.result(timeout=RESULT_TIMEOUT_S)
        assert paths and paths[0].file.exists()
        assert session._sequenced_capture_runner.wait_for_run_idle(timeout_s=RESULT_TIMEOUT_S)
        result = outcome.result(timeout=RESULT_TIMEOUT_S)
        assert result is not None and result.status == 'completed', result
        assert seen == {'files_lane_busy': False, 'still_in_flight': False}, seen

    @pytest.mark.slow
    def test_a_stuck_save_ends_the_run_failed_at_start_in_words_naming_the_save(self, lane_session):
        session, runner, tmp_path = lane_session
        files = _LaneHold(session.file_io_executor)
        try:
            still = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            # Once the still's frame is taken only its files are left: a
            # marker behind it on the serial camera lane runs after its
            # camera stage, which puts the write on the file lane first.
            taken = threading.Event()
            session.camera_executor.put(IOTask(action=taken.set))
            assert taken.wait(RESULT_TIMEOUT_S), "the still's frame was never taken"
            # The bound is the file lane's wedge threshold, shortened at the
            # one name the takeover reads.
            with patch.object(runner_module, 'WRITE_STALL_FATAL_S', 0.2):
                outcome = runner.start_composite(parent_dir=str(tmp_path))
                assert session._sequenced_capture_runner.wait_for_run_idle(
                    timeout_s=RESULT_TIMEOUT_S
                )
        finally:
            files.release()
        result = outcome.result(timeout=RESULT_TIMEOUT_S)

        assert (result.status, result.reason) == ('failed_at_start', 'save_stalled'), result
        assert 'A save to the capture folder did not finish' in result.message
        assert 'camera' not in result.message.lower()
        assert still.result(timeout=RESULT_TIMEOUT_S)[0].file.exists()


class TestARunThatAlreadyEnded:
    def test_takes_nothing(self):
        # A reset in the gap between the run's commit and its loop's
        # dispatch tears the run down inline; the loop then still runs,
        # and its first act must not write the camera for a run that is
        # gone or snapshot a state nothing will restore.
        from _lumascope.modules.protocol_state_machine import ProtocolState
        from tests.protocol_drives import bare_capture_runner

        runner = bare_capture_runner()
        runner._state = ProtocolState.IDLE

        assert runner._take_camera() is None
        assert runner._scope.camera.save_camera_state.call_count == 0
        assert runner._scope.camera.set_auto_gain.call_count == 0


class TestATakeoverWriteThatRaises:
    def test_ends_the_run_failed_with_one_completion(self, lane_session):
        session, runner, tmp_path = lane_session
        completions = []

        def _boom(*args, **kwargs):
            raise RuntimeError('camera snapshot failed')

        with patch.object(session.scope.camera, 'save_camera_state', _boom):
            outcome = runner.start_composite(
                parent_dir=str(tmp_path),
                events=RunEvents(run_ended=lambda *ended: completions.append(ended)),
            )
            assert session._sequenced_capture_runner.wait_for_run_idle(timeout_s=RESULT_TIMEOUT_S)
        result = outcome.result(timeout=RESULT_TIMEOUT_S)
        assert result is not None and result.status == 'failed', result
        assert result.reason == 'run_loop_crashed'
        assert len(completions) == 1, completions
        assert session._activity_claim.run_holder is None
