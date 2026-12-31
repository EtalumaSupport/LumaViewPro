# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An auto-gain capture waits until the camera's loop holds still, its count only a ceiling.

An arm records an ``auto_gain`` change; a capture under it drains frames
until that change is met. The change is met once the brightness the
frames' own reported gain and exposure give holds within the steady rule's
tolerance over its window (``FrameValidity.STEADY_RULES``), or at its count
for a loop that never holds still. The frame's record and the lock say
which. A loop armed again where it had already arrived holds still from its
first frame: a capture waits the window, not the ceiling.

Driven on the simulated scope through the camera and imaging members.
"""

import threading

import pytest

from _lumascope.modules.frame_validity import FrameValidity, FrameValiditySource, MetBy
from _lumascope.modules.lumascope_api.camera import AutoGainSettings, CameraAutoMode
from _lumascope.modules.lumascope_api.simulation import FrameChunk
from tests.scope_fakes import wait_for_auto_gain_to_hold

AUTO_GAIN = AutoGainSettings(
    target_brightness=0.5,
    min_gain_db=0.0,
    max_gain_db=20.0,
    max_exposure_ms=100.0,
    min_exposure_ms=0.1,
)
STEADY = FrameValidity.STEADY_RULES[FrameValiditySource.AUTO_GAIN]


def _arm_where_the_loop_holds(scope):
    """Arm auto-gain on a lit field whose loop has already arrived."""
    scope.simulation.light_outside(10.0)
    scope.camera.set_auto_gain(CameraAutoMode.CONTINUOUS, AUTO_GAIN)
    wait_for_auto_gain_to_hold(scope)
    scope.camera.set_auto_gain(CameraAutoMode.CONTINUOUS, AUTO_GAIN)


def _arms_judgment(record):
    return next(j for j in record.judgments if j.change.source == 'auto_gain')


@pytest.mark.slow
def test_a_capture_under_a_held_loop_waits_its_steady_window_not_its_ceiling(sim_scope):
    _arm_where_the_loop_holds(sim_scope)

    record = sim_scope.imaging.capture_still(accept_dark=True).record

    arm = _arms_judgment(record)
    assert arm.counts
    assert arm.change.met_by(None) is MetBy.STEADY
    assert len(arm.change.credits) == STEADY.frames, arm.fields()['counted_by']
    assert arm.fields()['steady_after'] == arm.change.credits[-1].seq - arm.change.at_seq


@pytest.mark.slow
def test_a_loop_whose_frames_report_no_exposure_is_waited_to_its_ceiling(sim_scope):
    """A frame that cannot say what the loop held cannot say it held still."""
    sim_scope.simulation.withhold_chunk(FrameChunk.EXPOSURETIME, 1_000)
    sim_scope.camera.set_auto_gain(CameraAutoMode.CONTINUOUS, AUTO_GAIN)

    record = sim_scope.imaging.capture_still(accept_dark=True).record

    arm = _arms_judgment(record)
    assert arm.change.met_by(None) is MetBy.COUNT
    assert 'steady_after' not in arm.fields()


@pytest.mark.slow
def test_the_lock_says_the_loop_held_still(sim_scope):
    """The lock reads how the settle ended once it has turned the loop off.

    The wait is for the arm's change to be met, never for a frame number
    past the window: a frame dropped before it is stored leaves its number
    unused, so a number past the window does not say the window was counted.
    """
    held = threading.Event()
    camera = sim_scope.camera
    _arm_where_the_loop_holds(sim_scope)

    def watch(frame):
        if sim_scope.imaging.recorded_changes()[FrameValiditySource.AUTO_GAIN].met_before(None):
            held.set()

    sim_scope.imaging.add_frame_listener(watch)
    try:
        sim_scope.imaging.enable_streaming()
        assert held.wait(10), "the arm's change was not met within 10 s"
    finally:
        sim_scope.imaging.remove_frame_listener(watch)

    assert camera.lock_auto_gain().settle is MetBy.STEADY
