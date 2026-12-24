# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""JPG export: encode_display_jpg bakes the displayed channel color into
8-bit JPEG pixels (the "save what I see" convenience format), and
save_image routes the JPG output format to that encoder.

JPEG is 8-bit and cannot carry the mono-plus-color-metadata form the
TIFF path uses, so the channel color is rendered into the pixels. The
critical correctness risk is the RGB->BGR axis: add_false_color emits
RGB while cv2 (encode_image) expects BGR, so a missed swap would save
red as blue and vice versa. These tests pin the colors and the
extension routing.
"""

from __future__ import annotations

import dataclasses
import logging
import pathlib
import sys
import threading

import cv2
import numpy as np


REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from _lumascope.modules import image_utils
from tests.frame_records import frame_record, plate
from _lumascope.modules.channel_record import release_color
from _lumascope.modules.channel_record import release_colors
from tests.stock_channels import LED0, LED1, LED2


def _bright_mono(value: int = 200) -> np.ndarray:
    img = np.zeros((32, 32), dtype=np.uint8)
    img[8:24, 8:24] = value
    return img


def _decode_bgr(jpg_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)  # 3-channel BGR


def _region_means(bgr: np.ndarray):
    region = bgr[8:24, 8:24]
    # cv2 channel order is BGR: index 0=Blue, 1=Green, 2=Red.
    return {
        'blue': region[:, :, 0].mean(),
        'green': region[:, :, 1].mean(),
        'red': region[:, :, 2].mean(),
    }


def test_green_channel_bakes_green():
    jpg = image_utils.encode_display_jpg(
        _bright_mono(), release_color(LED1), significant_bits=8, jpeg_quality=95
    )
    m = _region_means(_decode_bgr(jpg))
    assert m['green'] > m['blue'] + 40
    assert m['green'] > m['red'] + 40


def test_red_channel_bakes_red_not_blue():
    # The RGB->BGR swap guard: a wrong swap would surface as blue here.
    jpg = image_utils.encode_display_jpg(
        _bright_mono(), release_color(LED2), significant_bits=8, jpeg_quality=95
    )
    m = _region_means(_decode_bgr(jpg))
    assert m['red'] > m['blue'] + 40
    assert m['red'] > m['green'] + 40


def test_blue_channel_bakes_blue_not_red():
    jpg = image_utils.encode_display_jpg(
        _bright_mono(), release_color(LED0), significant_bits=8, jpeg_quality=95
    )
    m = _region_means(_decode_bgr(jpg))
    assert m['blue'] > m['red'] + 40
    assert m['blue'] > m['green'] + 40


def test_bf_is_grayscale():
    jpg = image_utils.encode_display_jpg(
        _bright_mono(), release_color('BF'), significant_bits=8, jpeg_quality=95
    )
    m = _region_means(_decode_bgr(jpg))
    # Grayscale: the three channels are approximately equal.
    assert abs(m['blue'] - m['green']) < 12
    assert abs(m['green'] - m['red']) < 12


def test_quality_affects_file_size():
    rng = np.random.default_rng(0)
    noisy = (rng.random((128, 128)) * 255).astype(np.uint8)
    hi = image_utils.encode_display_jpg(
        noisy, release_color('BF'), significant_bits=8, jpeg_quality=95
    )
    lo = image_utils.encode_display_jpg(
        noisy, release_color('BF'), significant_bits=8, jpeg_quality=10
    )
    assert len(lo) < len(hi)


def test_save_image_routes_jpg_to_encoder(tmp_path):
    # The save path must route the JPG format to the display encoder and
    # resolve a .jpg extension -- proven by saving and decoding the file.
    from _lumascope.modules import image_save

    path = image_save.save_image(
        _scope_with_depth(),
        _bright_mono(),
        save_folder=str(tmp_path),
        file_root='snap_',
        append='BF',
        channel='BF',
        false_color_on=False,
        tail_id_mode=None,
        output_format='JPG',
        jpeg_quality=95,
        save_encoding='8bit',
        significant_bits=8,
        objective_id='4x Oly',
        frame_record=frame_record(),
        labware=plate(),
        well_label=None,
        channel_colors=release_colors(),
        white_bits=None,
        fallback_focus=None,
    )
    saved = pathlib.Path(path)
    assert saved.suffix == '.jpg', 'JPG format must resolve a .jpg extension'
    assert saved.exists(), 'the JPG file must land on disk'
    bgr = _decode_bgr(saved.read_bytes())
    assert bgr is not None and bgr.shape[:2] == (32, 32), (
        'the saved file must be a decodable JPEG of the input frame'
    )


# --- Default significant-bits rule: one helper, three save paths ---
#
# The manual still takes the payload depth from its frame's record
# (CapturedStill.significant_bits) and hands it down; a distinctive value (not
# 8 / 12 / 16) proves the camera's reported depth flows through unchanged into
# the post-save log line, rather than any hand-written constant.
_CAMERA_DEPTH = 11


def _scope_with_depth(significant_bits: int = _CAMERA_DEPTH):
    from types import SimpleNamespace

    imaging = SimpleNamespace(
        significant_bits=significant_bits,
        binning=1,
        _state_lock=threading.Lock(),
        _last_frame_summing=None,
    )
    return SimpleNamespace(
        imaging=imaging,
        runtime_state=SimpleNamespace(resolve_current_objective=lambda: ('4x Oly', {})),
    )


def test_manual_capture_log_reports_captured_depth(monkeypatch, tmp_path, caplog):
    # The post-save log line reports the depth that was written; for a single
    # (non-summed) wide frame it must log the depth resolved at capture.
    import _lumascope.modules.image_mode as image_mode
    from _lumascope.modules import manual_capture
    from tests.log_capture import records_of
    from tests.test_manual_capture_member import _capture, _open_session, _settings

    settings = _settings(tmp_path)
    settings['image_mode'] = image_mode.ImageMode.SCIENTIFIC
    with caplog.at_level(logging.INFO), _open_session(settings) as session:
        # Each frame carries a depth no image mode gives, so the log can only
        # have it from the captured frame itself.
        camera = session.scope._camera_driver
        real_grab_new_capture = camera.grab_new_capture

        def a_frame_of_its_own_depth(timeout_s):
            frame = real_grab_new_capture(timeout_s)
            if frame is None:
                return None
            return dataclasses.replace(
                frame, significant_bits=_CAMERA_DEPTH, white_bits=_CAMERA_DEPTH
            )

        monkeypatch.setattr(camera, 'grab_new_capture', a_frame_of_its_own_depth)
        _capture(session, bullseye=False, crosshairs=False)

    messages = [
        r.getMessage() for r in records_of(caplog, manual_capture) if r.levelno == logging.INFO
    ]
    assert any(f'capture_bits={_CAMERA_DEPTH}' in m for m in messages), messages
