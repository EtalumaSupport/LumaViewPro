# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The simulated camera free-runs at a real camera's rate: its ceiling, no faster, no slower.

A real camera's readout and link bandwidth bound its frame rate however
short the exposure. Without that bound the simulator free-runs at
1/exposure -- 1000 fps at 1 ms -- so a recording that keeps every
delivered frame would see a rate no bench ever produces. And a real
camera's frame period does not include host work: a pump that sleeps a
full interval AFTER generating each frame runs slower than its ceiling
by the generation time, so a full-size sim frame (~15 ms to build)
delivered 25 fps against a 40 fps ceiling.
"""

import itertools
import threading
import time

import pytest

from _lumascope.drivers.simulated_camera import SimulatedCamera

# Stand-in for the cost of building a full-size frame; large enough that a
# pump adding it to the interval misses the ceiling by a wide margin.
GENERATION_COST_S = 0.015

# Frames whose exposure starts are compared, and the wait for them: the
# ceiling delivers them in half a second.
_FRAMES = 20
_FRAMES_WAIT_S = 10.0


def _free_run_rate(cam, seconds=1.0):
    arrivals = []
    cam.register_frame_callback(lambda frame: arrivals.append(time.monotonic()))
    try:
        time.sleep(seconds)
    finally:
        cam.stop_grabbing()
    assert len(arrivals) >= 2, 'pump did not deliver; the rest of this test proves nothing'
    return (len(arrivals) - 1) / (arrivals[-1] - arrivals[0])


def _slow_generation(cam):
    generate = cam._generate_image

    def slow_generate(*args, **kwargs):
        time.sleep(GENERATION_COST_S)
        return generate(*args, **kwargs)

    cam._generate_image = slow_generate


def test_short_exposure_free_run_stays_under_the_delivery_ceiling():
    """No two exposures start closer than the ceiling's period, on the camera's clock.

    Read from each frame's exposure-start chunk, not its arrival at the
    host: a loaded host hands frames over late and back to back, which
    reads as a faster rate the camera never ran at.
    """
    cam = SimulatedCamera(width=32, height=24)
    cam.exposure_t(1.0)
    starts, enough = [], threading.Event()

    def _stamp(frame):
        starts.append(frame.chunks['Timestamp'])
        if len(starts) >= _FRAMES:
            enough.set()

    cam.register_frame_callback(_stamp)
    cam.start_grabbing()
    try:
        assert enough.wait(_FRAMES_WAIT_S), f'{len(starts)} frames came of {_FRAMES}'
    finally:
        cam.stop_grabbing()
    period_ticks = cam.timestamp_tick_frequency_hz / SimulatedCamera._MAX_DELIVERY_FPS
    gaps = [later - earlier for earlier, later in itertools.pairwise(starts)]
    assert min(gaps) >= period_ticks, f'exposures started {min(gaps)} ticks apart: {gaps}'


@pytest.mark.slow
def test_generation_time_does_not_lower_the_delivered_rate():
    cam = SimulatedCamera(width=32, height=24)
    cam.exposure_t(1.0)
    _slow_generation(cam)
    cam.start_grabbing()
    # Adding the generation cost to the 25 ms period would give 25 fps;
    # scheduled frames absorb it and hold the ceiling.
    assert _free_run_rate(cam) >= SimulatedCamera._MAX_DELIVERY_FPS * 0.85
