# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``ImagingAPI.display_pixels``: a delivered frame as the live view shows it.

The result is 2-D ``uint8``, scaled from the frame's own depth, no wider
than ``max_width`` (half the frame when None, never wider than the frame),
a color frame shown as the mean of its channels: the pixels the REST live
view encodes. A ``max_width`` below 1 is refused.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from _lumascope.drivers.camera import Frame
from _lumascope.modules import image_utils
from _lumascope.modules.exceptions import ArgumentRefusedError
from _lumascope.modules.lumascope_api.imaging import ImagingAPI


def _delivered(image: np.ndarray, significant_bits: int) -> Frame:
    """A frame as the camera's store records it: the real record, its pixels read-only."""
    image.flags.writeable = False
    return Frame(
        image=image,
        seq=1,
        stored=1,
        arrived_ns=0,
        wall_ns=0,
        significant_bits=significant_bits,
        white_bits=significant_bits,
        chunks=None,
    )


def test_a_frame_is_scaled_from_its_own_depth_to_the_live_views_pixels():
    image = np.zeros((100, 200), dtype=np.uint16)
    image[:, :100] = 1023
    frame = _delivered(image, 10)

    shown = ImagingAPI.display_pixels(frame, max_width=50)

    assert (shown.dtype, shown.shape) == (np.uint8, (25, 50))
    assert (int(shown[12, 5]), int(shown[12, 45])) == (255, 0)
    live = cv2.imdecode(
        np.frombuffer(image_utils.preview_jpeg(frame.image, 10, 50), np.uint8),
        cv2.IMREAD_GRAYSCALE,
    )
    assert live.shape == shown.shape
    assert (int(live[12, 5]), int(live[12, 45])) == (255, 0)


def test_the_width_is_half_the_frame_by_default_and_never_wider_than_the_frame():
    frame = _delivered(np.zeros((100, 200), dtype=np.uint16), 12)

    assert ImagingAPI.display_pixels(frame).shape == (50, 100)
    assert ImagingAPI.display_pixels(frame, max_width=500).shape == (100, 200)


def test_a_color_frame_is_shown_as_the_mean_of_its_channels_in_two_dimensions():
    image = np.zeros((100, 200, 3), dtype=np.uint16)
    image[..., 0] = 4095
    frame = _delivered(image, 12)

    shown = ImagingAPI.display_pixels(frame, max_width=200)

    assert shown.shape == (100, 200)
    assert int(shown[50, 100]) == 85


def test_a_max_width_below_1_is_refused():
    frame = _delivered(np.zeros((10, 20), dtype=np.uint16), 12)

    with pytest.raises(ArgumentRefusedError) as refused:
        ImagingAPI.display_pixels(frame, max_width=0)

    assert (refused.value.reason, refused.value.argument) == ('out_of_range', 'max_width')
