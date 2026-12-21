# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A saved image under the live folder previews as it is shown, read a band at a time.

``ScopeSession.live_folder_preview`` answers a file the way the live view
answers a frame (``preview_pixels``): shrunk to ``max_width``, then 8-bit
from the file's own depth and white. It reads a TIFF a band of rows at a
time in floating point rather than decoding it whole, so its pixels are
within 2 grey levels of the whole image shrunk by cv2, whose 8-bit resize
is fixed point (Eric 2026-12-21: "Within 2 grey levels"). A value above the
file's depth anywhere in it is refused, as the whole image's is.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest
import tifffile as tf

from _lumascope.modules import image_utils
from _lumascope.modules.exceptions import ArgumentRefusedError, FrameDepthError
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings

# LVP's private depth tag: a 12-bit payload in a 16-bit container.
_DEPTH_12 = [(65123, 'H', 1, 12, True)]


@pytest.fixture
def session(tmp_path):
    s = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    yield s
    s.shutdown()


def _camera_like(height: int, width: int, peak: int, channels: int = 0) -> np.ndarray:
    """A frame with a camera's spatial texture: blurred structure and a little noise."""
    rng = np.random.default_rng(height * width)
    shape = (height, width, channels) if channels else (height, width)
    structure = cv2.GaussianBlur(rng.random(shape).astype(np.float32), (0, 0), 4)
    structure = (structure - structure.min()) / np.ptp(structure)
    noisy = structure * 0.9 * peak + rng.normal(0, peak * 0.01, shape)
    return np.clip(noisy, 0, peak).astype(np.uint8 if peak < 256 else np.uint16)


def _cases(folder):
    """Each file shape a preview reads, by name, with the file whose whole read it previews as."""
    mono12 = _camera_like(1037, 1501, 4095)  # no multiple of any strip's rows
    one_channel = np.zeros((600, 800, 3), np.uint16)
    one_channel[..., 1] = _camera_like(600, 800, 4095)
    written = {
        'stripped 12-bit.tif': (mono12, {'compression': 'adobe_deflate', 'extratags': _DEPTH_12}),
        '8-bit.tif': (_camera_like(999, 1300, 255), {}),
        'tiled.tif': (_camera_like(700, 900, 4095), {'tile': (64, 64), 'extratags': _DEPTH_12}),
        'one populated channel.tif': (one_channel, {'photometric': 'rgb', 'extratags': _DEPTH_12}),
        'colour.tif': (
            _camera_like(600, 800, 4095, channels=3),
            {'photometric': 'rgb', 'extratags': _DEPTH_12},
        ),
    }
    for name, (pixels, options) in written.items():
        tf.imwrite(folder / name, pixels, **options)
    cv2.imwrite(str(folder / 'still.png'), _camera_like(480, 640, 255))
    # The colour file's pixels stored a channel to a plane, as another program
    # may: previewed as the colour file is, where a whole read is (3, H, W).
    tf.imwrite(
        folder / 'separate planes.tif',
        np.moveaxis(written['colour.tif'][0], 2, 0),
        photometric='rgb',
        planarconfig='separate',
        extratags=_DEPTH_12,
    )
    return {
        **{name: name for name in written},
        'still.png': 'still.png',
        'separate planes.tif': 'colour.tif',
    }


def test_a_preview_is_the_whole_image_shrunk_within_two_grey_levels(session, tmp_path):
    far = []
    for name, reference in _cases(tmp_path).items():
        image, bits, white = image_utils.load_pixels(tmp_path / reference)
        for max_width in (None, 100, 333, 10_000):
            whole = image_utils.preview_pixels(image, bits, max_width, white_bits=white)
            banded = session.live_folder_preview(name, max_width)
            if banded.shape != whole.shape:
                far.append(f'{name} at {max_width}: {banded.shape} against {whole.shape}')
                continue
            off = int(np.abs(banded.astype(int) - whole.astype(int)).max())
            if off > 2:
                far.append(f'{name} at {max_width}: {off} grey levels off')
    assert far == []


def test_a_value_above_the_files_depth_in_its_last_band_is_refused(session, tmp_path):
    pixels = _camera_like(1037, 1501, 4095)
    pixels[-1, -1] = 4096
    tf.imwrite(tmp_path / 'past.tif', pixels, extratags=_DEPTH_12)

    with pytest.raises(FrameDepthError) as refused:
        session.live_folder_preview('past.tif', 100)

    assert refused.value.reason == 'frame_depth_exceeded'
    assert refused.value.value == 4096


def test_a_width_below_one_pixel_is_refused(session, tmp_path):
    tf.imwrite(tmp_path / 'still.tif', np.zeros((8, 8), np.uint8))

    with pytest.raises(ArgumentRefusedError) as refused:
        session.live_folder_preview('still.tif', 0)

    assert refused.value.reason == 'out_of_range'
