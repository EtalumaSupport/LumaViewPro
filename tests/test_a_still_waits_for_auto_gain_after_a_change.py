# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A still under auto-gain is exposed for the scene it pictures, or says it is not.

After any change the still waits for the change, then for the camera's loop
to hold still again, then is taken. On an LS850T, 10 of 10 stills straight
after a light change kept the exposure of the light before it and were
recorded ``converged``. A loop still moving when the still's time is spent
does not refuse it: the still is kept, recorded ``not_settled``, and a person
is told once.
"""

import threading

import pytest

from _lumascope.modules.lumascope_api.camera import (
    AutoGainConvergence,
    AutoGainSettings,
    CameraAutoMode,
)
from _lumascope.modules.lumascope_api.simulation import FrameChunk
from tests.scope_fakes import home_sim_scope, wait_for_auto_gain_to_hold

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
def scope(sim_scope):
    """Auto-gain armed and settled on the bright light, as live view stands."""
    sim_scope.illumination.led_on('BF', BRIGHT_MA)
    sim_scope.camera.set_auto_gain(CameraAutoMode.CONTINUOUS, AUTO_GAIN)
    wait_for_auto_gain_to_hold(sim_scope)
    return sim_scope


def _still(scope):
    return scope.imaging.capture_still().record


def _off_settled_pct(scope, record):
    """How far the still's exposure is from where the loop then settles."""
    wait_for_auto_gain_to_hold(scope)
    settled = _still(scope)
    assert (record.gain_db, settled.gain_db) == (0.0, 0.0)
    return 100.0 * (record.exposure_ms / settled.exposure_ms - 1.0)


def _once_the_loop_is_locked(scope, act):
    """Run ``act`` once, on its own thread, as the first frame arrives after a
    capture turned the loop off to take its picture."""
    acted = threading.Event()

    def watch(_frame):
        if scope.camera.auto_gain is CameraAutoMode.OFF and not acted.is_set():
            acted.set()
            threading.Thread(target=act).start()

    scope.imaging.add_frame_listener(watch)
    return acted


@pytest.mark.slow
def test_a_still_straight_after_a_light_change_is_exposed_for_the_new_light(scope):
    for current_ma in (DIM_MA, BRIGHT_MA):
        scope.illumination.led_on('BF', current_ma)
        record = _still(scope)
        assert record.auto_gain_convergence is AutoGainConvergence.CONVERGED
        assert abs(_off_settled_pct(scope, record)) < SETTLED_PCT


@pytest.mark.slow
def test_a_still_straight_after_a_stage_move_is_exposed_for_the_field_it_arrives_at(sim_scope):
    """The new field is brighter: the light the sample gives changes with the
    move, and the scope records the move alone."""
    home_sim_scope(sim_scope)
    sim_scope.simulation.light_outside(DIM_MA)
    sim_scope.camera.set_auto_gain(CameraAutoMode.CONTINUOUS, AUTO_GAIN)
    wait_for_auto_gain_to_hold(sim_scope)

    sim_scope.simulation.light_outside(BRIGHT_MA)
    sim_scope.motion.move_xy(50_000.0, 40_000.0)
    record = _still(sim_scope)

    assert record.auto_gain_convergence is AutoGainConvergence.CONVERGED
    assert abs(_off_settled_pct(sim_scope, record)) < SETTLED_PCT


@pytest.mark.slow
def test_a_light_change_after_the_lock_is_settled_on_before_the_picture(scope):
    changed = _once_the_loop_is_locked(scope, lambda: scope.illumination.led_on('BF', DIM_MA))

    record = _still(scope)

    assert changed.is_set()
    assert record.auto_gain_convergence is AutoGainConvergence.CONVERGED
    assert abs(_off_settled_pct(scope, record)) < SETTLED_PCT


@pytest.mark.slow
def test_changes_that_keep_coming_end_in_a_still_that_says_it_had_not_settled(scope):
    stop = threading.Event()

    def flicker():
        current_ma = DIM_MA
        while not stop.is_set():
            scope.illumination.led_on('BF', current_ma)
            current_ma = BRIGHT_MA + DIM_MA - current_ma
            stop.wait(0.15)

    changed = _once_the_loop_is_locked(scope, flicker)
    try:
        record = _still(scope)
    finally:
        stop.set()

    assert changed.is_set()
    assert record.auto_gain_convergence is AutoGainConvergence.NOT_SETTLED


@pytest.mark.slow
def test_a_loop_never_seen_to_hold_still_is_kept_marked_and_told_once(scope, center_posts):
    """Frames that report no exposure cannot say the loop held still."""
    scope.simulation.withhold_chunk(FrameChunk.EXPOSURETIME, 1_000)
    scope.illumination.led_on('BF', DIM_MA)

    record = _still(scope)

    assert record.auto_gain_convergence is AutoGainConvergence.NOT_SETTLED
    assert [post.reason for post in center_posts] == ['auto_gain_still_moving']
