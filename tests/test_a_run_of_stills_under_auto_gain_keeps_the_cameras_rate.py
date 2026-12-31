# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Stills taken one after another under auto-gain share one lock, at the camera's rate.

The first still settles and locks the camera's loop. While nothing changes,
each still after it is the camera's next frame under that lock. A change, or
the lock's age, turns the loop on to settle again before the next still, and
a quiet spell gives live view its loop back.
"""

import threading

import pytest

from _lumascope.modules.frame_validity import FrameValiditySource
from _lumascope.modules.lumascope_api.camera import (
    AutoGainConvergence,
    AutoGainSettings,
    CameraAutoMode,
)
from _lumascope.modules.lumascope_api.simulation import FrameChunk
from tests.scope_fakes import wait_for_auto_gain_to_hold

AUTO_GAIN = AutoGainSettings(
    target_brightness=0.3,
    min_gain_db=0.0,
    max_gain_db=20.0,
    max_exposure_ms=100.0,
    min_exposure_ms=0.1,
)
# The bench's mark for a still against a settled one, in percent.
SETTLED_PCT = 5.0
BRIGHT_MA, DIM_MA = 20.0, 5.0


@pytest.fixture
def session(sim_session):
    """Auto-gain armed and settled on the bright light, as live view stands."""
    scope = sim_session.scope
    scope.illumination.led_on('BF', BRIGHT_MA)
    scope.camera.set_auto_gain(CameraAutoMode.CONTINUOUS, AUTO_GAIN)
    wait_for_auto_gain_to_hold(scope)
    return sim_session


def _still(session, **asked):
    return session.scope.imaging.capture_still(**asked).record


def _frames_waited(session):
    """The frames the last still passed over before the one it kept."""
    return session.scope.imaging.last_capture_info['drained']


def _off_pct(record, exposure_ms):
    assert record.gain_db == 0.0
    return 100.0 * (record.exposure_ms / exposure_ms - 1.0)


def _settled_exposure_ms(session):
    """Where the loop, left to run, holds still on the scene as it is."""
    _wait_for_the_loop(session)
    wait_for_auto_gain_to_hold(session.scope)
    return session.scope.imaging.capture_still().record.exposure_ms


def _wait_for_the_loop(session):
    """Return once a frame arrives with the camera's auto-gain running."""
    running = threading.Event()

    def watch(_frame):
        if session.scope.camera.auto_gain is CameraAutoMode.CONTINUOUS:
            running.set()

    session.scope.imaging.add_frame_listener(watch)
    try:
        assert running.wait(20), 'auto-gain was not turned back on'
    finally:
        session.scope.imaging.remove_frame_listener(watch)


@pytest.mark.slow
def test_stills_with_nothing_changed_between_them_wait_for_no_frame(session):
    first = _still(session)
    for _ in range(9):
        record = _still(session)
        assert _frames_waited(session) == 0
        assert record.auto_gain_convergence is AutoGainConvergence.CONVERGED
        assert record.exposure_ms == first.exposure_ms


@pytest.mark.slow
def test_a_light_change_inside_a_run_is_settled_on_before_the_next_still(session):
    _still(session)
    _still(session)
    session.scope.illumination.led_on('BF', DIM_MA)

    record = _still(session)

    assert record.auto_gain_convergence is AutoGainConvergence.CONVERGED
    assert abs(_off_pct(record, _settled_exposure_ms(session))) < SETTLED_PCT


@pytest.mark.slow
def test_a_gain_written_inside_a_run_is_auto_gains_to_take_back(session):
    first = _still(session)
    session.scope.camera.set_gain_db(6.0)

    record = _still(session)

    assert record.gain_db == first.gain_db
    assert abs(_off_pct(record, first.exposure_ms)) < SETTLED_PCT


@pytest.mark.slow
def test_a_light_the_scope_is_not_told_of_is_followed_during_a_run(session):
    """The lock is renewed with age, so a run never outlives the scene it was locked on."""
    session.scope.illumination.leds_off()
    session.scope.simulation.light_outside(DIM_MA)
    locked = _still(session)
    session.scope.simulation.light_outside(BRIGHT_MA)

    followed = [_still(session) for _ in range(120)][-1]

    # Four times the light: a quarter of the exposure.
    assert abs(_off_pct(followed, locked.exposure_ms / 4)) < 2 * SETTLED_PCT


@pytest.mark.slow
def test_the_loop_is_back_on_after_a_quiet_spell_under_a_held_session_and_nothing_is_told(
    session, center_posts
):
    held = session.take_control('Micro-Manager').control_session_id
    with session.acting_in_control(held):
        _still(session)
        _still(session)

    _wait_for_the_loop(session)

    assert [post.reason for post in center_posts] == []


@pytest.mark.slow
def test_a_still_that_did_not_settle_keeps_no_lock(session):
    """Frames that report no exposure cannot say the loop held still."""
    session.scope.simulation.withhold_chunk(FrameChunk.EXPOSURETIME, 1_000)
    session.scope.illumination.led_on('BF', DIM_MA)
    assert _still(session).auto_gain_convergence is AutoGainConvergence.NOT_SETTLED
    assert session.scope.camera.auto_gain is CameraAutoMode.CONTINUOUS
    session.scope.simulation.clear()

    record = _still(session)

    assert _frames_waited(session) > 0
    assert record.auto_gain_convergence is AutoGainConvergence.CONVERGED
    assert abs(_off_pct(record, _settled_exposure_ms(session))) < SETTLED_PCT


@pytest.mark.slow
def test_a_camera_state_saved_during_a_run_restores_auto_gain_on(session):
    camera = session.scope.camera
    _still(session)
    snapshot = camera.save_camera_state('test')
    camera.set_auto_gain(CameraAutoMode.OFF)

    camera.restore_camera_state(snapshot)

    assert camera.auto_gain is CameraAutoMode.CONTINUOUS


@pytest.mark.slow
def test_turning_auto_gain_off_during_a_run_answers_what_the_stills_were_taken_at(session):
    record = _still(session)

    lock = session.scope.camera.lock_auto_gain()

    assert (lock.state, lock.exposure_ms) == (AutoGainConvergence.CONVERGED, record.exposure_ms)
    assert session.scope.camera.lock_auto_gain().state is None


@pytest.mark.slow
def test_a_recording_started_during_a_run_has_auto_gain_running_from_its_first_frame(session):
    _still(session)
    seen = []
    first = threading.Event()

    def watch(_frame):
        if session.manual_recording.is_recording and not first.is_set():
            seen.append(session.scope.camera.auto_gain)
            first.set()

    session.scope.imaging.add_frame_listener(watch)
    operation = session.manual_recording.start()
    try:
        assert first.wait(20)
    finally:
        session.scope.imaging.remove_frame_listener(watch)
        operation.stop()
        operation.result(timeout=30)

    assert seen == [CameraAutoMode.CONTINUOUS]


@pytest.mark.slow
def test_the_callers_wait_allows_for_the_settle_a_still_may_owe(session, monkeypatch):
    """The settle is owed only once the still is on the lane, after the wait is sized."""
    imaging = session.scope.imaging
    lane = session.scope.camera_lane()
    waits = []
    call = lane.call

    # a stand-in by design: the bound is read as the lane is handed it, since
    # a wait that long cannot be run out in a test.
    def record_bound(task, member, timeout_s):
        waits.append(timeout_s)
        return call(task, member, timeout_s)

    monkeypatch.setattr(lane, 'call', record_bound)
    settle_s = (
        session.scope.capabilities.frame_rules[FrameValiditySource.AUTO_GAIN].skip
        * imaging._CAPTURE_DEADLINE_MIN_FRAME_PERIOD_S
        * imaging._CAPTURE_DEADLINE_MARGIN
    )

    _still(session)  # under a settled loop
    _still(session)  # under the lock the first kept
    _still(session, exposed_after_call=True)

    assert min(waits) >= imaging._CAPTURE_WAIT_TIMEOUT_S + settle_s
