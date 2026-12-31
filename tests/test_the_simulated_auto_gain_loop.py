# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The simulated camera's auto-gain follows the light over several frames, as a camera's does.

On an LS850T's daA3840-45um a 4 times light change took auto-gain 33 frames
(brighter) and 45 (dimmer) to hold still. A simulated loop that jumped to its
end as it was turned on hid every defect of a still taken while it moved.
"""

from __future__ import annotations

import itertools
import threading
import time

import pytest

from _lumascope.drivers.camera import AutoGainProfile
from _lumascope.drivers.simulated_camera import SimulatedCamera

TARGET = 0.3
ARM = {
    'target_brightness': TARGET,
    'min_gain_db': 0.0,
    'max_gain_db': 20.0,
    'ae_min_exposure_ms': 0.1,
    'ae_max_exposure_ms': 5.0,
}


class _Watched:
    """Each frame a grabbing simulated camera delivers: its exposure and gain
    as its chunks state them, in order."""

    def __init__(self, cam: SimulatedCamera):
        self.cam = cam
        self.frames: list[tuple[float, float]] = []
        self._arrived = threading.Condition()
        cam.register_frame_callback(self._take)

    def _take(self, frame) -> None:
        with self._arrived:
            self.frames.append((frame.chunks['ExposureTime'] / 1000.0, frame.chunks['Gain']))
            self._arrived.notify_all()

    def next(self, count: int) -> list[tuple[float, float]]:
        """The next ``count`` frames delivered from now."""
        with self._arrived:
            start = len(self.frames)
            assert self._arrived.wait_for(lambda: len(self.frames) >= start + count, timeout=20), (
                f'{len(self.frames) - start} of {count} frames arrived'
            )
            return self.frames[start : start + count]

    def brightness(self) -> float:
        """The newest frame's brightness, from what the sensor exposed it under."""
        shown = self.cam.exposed_under(self.cam.grab().chunks['FrameID'])
        return shown.exposure_ms / 1000.0 * 10.0 ** (shown.gain_db / 20.0) * shown.light


@pytest.fixture
def watched(monkeypatch):
    # The loop's path is counted in frames, so a faster sensor shows the same
    # path sooner.
    monkeypatch.setattr(SimulatedCamera, '_MAX_DELIVERY_FPS', 200.0)
    cam = SimulatedCamera(width=64, height=48)
    cam.set_illumination(100.0)
    cam.start_grabbing()
    yield _Watched(cam)
    cam.disconnect()


def _steady_at(frames: list[tuple[float, float]]) -> int:
    """The frame at which exposure times gain has held within 3 % for 5
    frames, looked for once it has first moved."""
    product = [ms * 10.0 ** (db / 20.0) for ms, db in frames]
    moved = next(i for i, p in enumerate(product) if abs(p / product[0] - 1) > 1e-6)
    for end in range(moved + 5, len(product) + 1):
        window = product[end - 5 : end]
        if max(window) <= min(window) * 1.03:
            return end
    raise AssertionError(f'never steady: {product}')


@pytest.mark.slow
@pytest.mark.parametrize(('before_ma', 'after_ma'), [(100.0, 25.0), (25.0, 100.0)])
def test_a_light_change_is_followed_over_the_frames_a_camera_takes(watched, before_ma, after_ma):
    watched.cam.set_illumination(before_ma)
    watched.cam.auto_gain(True, **ARM)
    watched.next(100)
    assert watched.brightness() == pytest.approx(TARGET, rel=0.01)

    watched.cam.set_illumination(after_ma)
    frames = watched.next(100)

    # The wait of 20 frames that shipped does not cover it; the 45 the bench
    # took is the longest any loop measured took.
    assert 20 < _steady_at(frames) <= 45
    assert watched.brightness() == pytest.approx(TARGET, rel=0.01)


@pytest.mark.parametrize(
    ('profile', 'first', 'second'),
    [
        # The first axis to move, as (its place in a frame, its end), and
        # the other, as (its place, where it waits).
        (AutoGainProfile.MINIMIZE_GAIN, (0, 5.0), (1, 0.0)),
        (AutoGainProfile.MINIMIZE_EXPOSURE, (1, 20.0), (0, 0.1)),
    ],
)
def test_a_dark_field_spends_the_first_axis_then_the_other(watched, profile, first, second):
    cam = watched.cam
    cam.exposure_t(0.1)
    cam.gain(0.0)
    cam.set_illumination(0.0)
    cam.auto_gain(True, **ARM, profile=profile)
    frames = watched.next(120)

    axis, spent = first
    other, waits_at = second
    moving = [f for f in frames[3:] if f[axis] < spent * 0.999]
    assert moving, 'the first axis was at its end from the start'
    assert all(f[other] == pytest.approx(waits_at) for f in moving)
    assert frames[-1] == (pytest.approx(5.0), pytest.approx(20.0))


def test_a_one_shot_runs_to_where_it_settles_and_turns_itself_off(watched):
    cam = watched.cam
    cam.auto_gain_once(True, **ARM)
    assert (cam.get_auto_gain_mode(), cam.get_auto_exposure_mode()) == ('Once', 'Once')
    watched.next(120)

    assert (cam.get_auto_gain_mode(), cam.get_auto_exposure_mode()) == ('Off', 'Off')
    assert watched.brightness() == pytest.approx(TARGET, rel=0.01)
    held = watched.next(1)[0]
    cam.set_illumination(25.0)
    assert set(watched.next(20)) == {held}


def test_with_auto_exposure_off_the_gain_alone_moves(watched):
    cam = watched.cam
    cam.exposure_t(0.5)
    cam.set_illumination(20.0)
    cam.auto_gain(True, **ARM)
    cam.auto_exposure_t(False)
    frames = watched.next(120)

    assert {ms for ms, _ in frames[3:]} == {cam.get_exposure_t()}
    assert cam.get_auto_exposure_mode() == 'Off'
    assert watched.brightness() == pytest.approx(TARGET, rel=0.01)


def test_turned_off_it_holds_where_it_was(watched):
    cam = watched.cam
    cam.auto_gain(True, **ARM)
    watched.next(10)
    cam.auto_gain(False)
    held = (cam.get_exposure_t(), cam.get_gain())
    assert set(watched.next(20)[2:]) == {held}


@pytest.fixture
def late_host(monkeypatch):
    """A grabbing camera whose sensor thread is held as each frame starts, by
    the frame periods ``held_periods`` gives next. The objective is asked on
    that thread, so a slow answer is a host late to every event after it."""
    monkeypatch.setattr(SimulatedCamera, '_MAX_DELIVERY_FPS', 200.0)

    class LateHost:
        held_periods = itertools.repeat(0.0)

    def slow_answer():
        time.sleep(next(LateHost.held_periods) / SimulatedCamera._MAX_DELIVERY_FPS)
        return 0.5

    cam = SimulatedCamera(width=64, height=48, numerical_aperture_func=slow_answer)
    cam.set_illumination(100.0)
    cam.start_grabbing()
    LateHost.watched = _Watched(cam)
    yield LateHost
    LateHost.held_periods = itertools.repeat(0.0)
    cam.disconnect()


@pytest.mark.slow
def test_a_late_host_does_not_change_the_loops_path(late_host):
    """Held past a frame's start by less and by more than a whole frame, the
    loop still holds each value it moves through for no more than the two
    frames it holds it for on time."""
    watched = late_host.watched
    watched.cam.auto_gain(True, **ARM)
    watched.next(100)
    late_host.held_periods = itertools.cycle((0.0, 0.0, 1.5, 0.0, 0.0, 2.5))
    watched.cam.set_illumination(25.0)
    frames = watched.next(100)

    held = [len(list(run)) for _, run in itertools.groupby(frames)]
    # The first is held until the new light arrives, the last for good.
    moving = held[1:-1]
    assert len(moving) > 5, f'the loop hardly moved: {held}'
    assert max(moving) <= 2, f'frames each value was held for: {held}'


def test_a_host_late_to_every_frame_still_gets_frames_that_say_where_z_ended(late_host):
    watched = late_host.watched
    late_host.held_periods = itertools.repeat(2.5)
    watched.next(5)

    shown = watched.cam.exposed_under(watched.cam.grab().chunks['FrameID'])
    assert shown.z_end_um == watched.cam.get_z_position()
