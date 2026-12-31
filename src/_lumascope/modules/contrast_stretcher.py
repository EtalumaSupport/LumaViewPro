# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

from collections import deque

import numpy as np

# The most the stretch multiplies an image by. A near-flat frame (a field
# report's BF at 58-67) was stretched x28 and its sensor noise shown as
# flicker and moving bands; captures with content measure up to about x13.
MAX_GAIN = 10.0
# The narrowest window, as a fraction of full scale.
_MIN_RANGE = 1.0 / MAX_GAIN


class ContrastStretcher:
    def __init__(
        self,
        window_len: int,
        bottom_pct: float,
        top_pct: float,
    ):
        self._window_len = window_len
        self._bottom_pct = bottom_pct
        self._top_pct = top_pct

        # deque(maxlen=window_len) is O(1) for both append and the
        # implicit drop of the oldest entry once the window is full.
        # Pre-deque code used a list with .pop(0), which is O(n) -- fine
        # at window_len=3 today, but this future-proofs against larger
        # window sizes without changing semantics.
        # Each held as a fraction of full scale, so frames of any bit depth share the window.
        self._data = {
            'min': deque([0.0], maxlen=window_len),
            'range': deque([1.0], maxlen=window_len),
        }

    def window(self, image: np.ndarray, full_scale: float) -> tuple[float, float]:
        """The stretch's black and white points for ``image``, as fractions of ``full_scale``.

        The image's percentiles at each end, averaged with the frames before
        it in the window, and widened to at most ``MAX_GAIN`` about its center.
        The live view's shader stretches the frame between the two points.

        Args:
            image: One frame, its values from 0 to ``full_scale``.
            full_scale: The value the frame's own full white is, such as 255
                for 8 bits or 4095 for 12.
        """
        # Subsample for faster percentile calculation (~16x fewer pixels)
        sampled = image[::4, ::4]
        low, high = np.percentile(sampled, (self._bottom_pct, 100 - self._top_pct))

        self._data['min'].append(low / full_scale)
        self._data['range'].append((high - low) / full_scale)

        black = float(np.average(self._data['min']))
        span = float(np.average(self._data['range']))
        if span < _MIN_RANGE:
            # Capped: the window sits on the frame's center, held inside
            # full scale, so a dark frame stays dark and a saturated one bright.
            center = black + span / 2
            black = min(max(center - _MIN_RANGE / 2, 0.0), 1.0 - _MIN_RANGE)
            span = _MIN_RANGE
        return black, black + span
