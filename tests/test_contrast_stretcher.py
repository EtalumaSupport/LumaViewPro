# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Tests for ContrastStretcher.

Regression coverage for the deque-window invariant: rolling average
must use only the last `window_len` samples; old samples must be
dropped automatically when the window is full. Pre-deque code used a
list with .pop(0) -- fine functionally but O(n) per drop, and it's
easy to break the rolling-window invariant when refactoring.

And the gain cap: the live view's stretch multiplies an image by at most
x10, so a near-flat frame's sensor noise is not blown up into flicker.
"""

import numpy as np
import pytest

from _lumascope.modules.contrast_stretcher import ContrastStretcher


class TestRollingWindow:
    def test_window_drops_oldest_when_full(self):
        cs = ContrastStretcher(window_len=3, bottom_pct=0, top_pct=0)
        # Four frames spanning 0 to 50, 100, 150 and 200; a window of 3
        # averages the last three spans alone, 150.
        for level in (50, 100, 150, 200):
            img = np.full((40, 40), 0, dtype=np.uint8)
            img[0, 0] = level
            black, white = cs.window(img, 255.0)
        assert black == 0.0
        assert white == pytest.approx(150 / 255)

    def test_window_average_uses_only_recent_samples(self):
        """The black point is the average of the window's frames alone, not of history."""
        cs = ContrastStretcher(window_len=2, bottom_pct=0, top_pct=0)

        def frame(base: int) -> np.ndarray:
            # Half at ``base``, half 40 above: a span the gain cap leaves alone.
            img = np.full((40, 40), base, dtype=np.uint8)
            img[:20] += 40
            return img

        for _ in range(2):
            black, _ = cs.window(frame(100), 255.0)
        assert black == pytest.approx(100 / 255)
        black, _ = cs.window(frame(180), 255.0)
        assert black == pytest.approx(140 / 255)
        black, _ = cs.window(frame(180), 255.0)
        assert black == pytest.approx(180 / 255)


def test_the_window_is_a_fraction_of_full_scale_whatever_the_bit_depth():
    """A 12-bit frame and its 8-bit copy are given one window, as fractions of each one's full scale.

    The live view stretches a frame of any bit depth on the GPU from these
    two points.
    """
    rng = np.random.default_rng(3)
    twelve = rng.integers(400, 3200, (200, 200), dtype=np.uint16)
    eight = (twelve >> 4).astype(np.uint8)
    deep, shallow = (ContrastStretcher(window_len=3, bottom_pct=0.3, top_pct=0.3) for _ in range(2))
    for _ in range(3):
        deep_points = deep.window(twelve, 4095.0)
        shallow_points = shallow.window(eight, 255.0)
    assert deep_points == pytest.approx(shallow_points, abs=2 / 255)
    assert 0.0 < deep_points[0] < deep_points[1] < 1.0


def _window_on(levels: tuple[int, int], frames: int = 3) -> tuple[float, float]:
    """The live view's window, in 8-bit levels, after ``frames`` frames spread
    evenly over ``levels``, enough to fill the 3-frame average."""
    lo, hi = levels
    rng = np.random.default_rng(0)
    # As ``qt/live_view.py`` makes its own.
    stretcher = ContrastStretcher(window_len=3, bottom_pct=0.3, top_pct=0.3)
    for _ in range(frames):
        frame = rng.integers(lo, hi + 1, (200, 200), dtype=np.uint8)
        black, white = stretcher.window(frame, 255.0)
    return black * 255.0, white * 255.0


class TestGainCap:
    """The stretch multiplies by at most x10; a capped window sits on the
    frame's center, held inside full scale."""

    def test_a_near_flat_frame_is_stretched_by_ten_about_its_center(self):
        # The field report's frame: BF 2 mA / 1 ms, pixels 58-67, stretched
        # x28 before the cap.
        black, white = _window_on((58, 67))
        assert white - black == pytest.approx(25.5)
        assert (black + white) / 2 == pytest.approx(62.5, abs=1)

    def test_a_flat_frame_is_shown_through_the_capped_window(self):
        black, white = _window_on((128, 128))
        assert (black, white) == pytest.approx((128 - 12.75, 128 + 12.75))

    def test_a_capped_frame_keeps_its_brightness_at_the_ends(self):
        # A window past either end would draw a dark frame mid-grey.
        assert _window_on((0, 6)) == pytest.approx((0.0, 25.5))
        assert _window_on((249, 255)) == pytest.approx((229.5, 255.0))

    def test_a_frame_with_content_is_stretched_to_its_own_range(self):
        # 33-199: a 4x BF capture, x1.5, far under the cap.
        assert _window_on((33, 199)) == pytest.approx((33, 199), abs=1)
