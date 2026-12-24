# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A frame is shown and saved against the white it states, on every path.

A camera whose frames carry values past one pixel's full scale (a 2x2 bin
multiplied to its sum: 14 bits of payload, white at 12) states both, as
``Frame.significant_bits`` and ``Frame.white_bits``. Every reader draws the
frame against the white and none loses a value above it: shown against the
depth instead, the frame is four times too dark.
"""

import numpy as np
import pandas as pd
import pytest

from _lumascope.modules import image_mode, image_utils
from _lumascope.modules.channel_record import release_colors
from _lumascope.modules.image_mode import ImageCaptureConfig
from _lumascope.modules.lumascope_api import ImagingAPI
from _lumascope.modules.stack_builder import StackBuilder
from _lumascope.rest import live
from tests.camera_fakes import delivered_frame
from tests.frame_records import recorded_record, write_recorded
from tests.scope_fakes import bind_settings_like_a_session, build_scope
from tests.stock_channels import LED0
from tests.video_step_drives import record_first_frame, record_first_mp4_frame

# One pixel's dim gray, times four; as shown against 12 bits.
DIM, SHOWN = 4 * 500, 124
FULL = 4 * 4095


def _halves(shape):
    image = np.full(shape, FULL, dtype=np.uint16)
    image[:, : shape[1] // 2] = DIM
    return image


def _ends(image):
    row = image[image.shape[0] // 2]
    return int(row[2]), int(row[-3])


@pytest.fixture
def scope_delivering(monkeypatch):
    """A simulated scope whose every frame is ``draw(shape)``, 14 bits deep and white at 12."""
    built = []

    def make(draw=_halves):
        scope = build_scope(simulate=True, sim_model='LS850')
        built.append(scope)
        bind_settings_like_a_session(scope)
        camera = scope._camera_driver
        camera.set_timing_mode('fast')
        scope.camera.set_image_mode(image_mode.ImageMode.SCIENTIFIC)
        # a stand-in by design: the simulator has no pattern that is dim on one
        # half and past its white on the other, so what the camera hands its
        # store is replaced.
        handler = camera.cam_image_handler
        store = handler._store_frame

        def multiplied(image, chunks=None, **facts):
            facts |= {'significant_bits': 14, 'white_bits': 12}
            return store(draw(image.shape), chunks, **facts)

        monkeypatch.setattr(handler, '_store_frame', multiplied)
        scope.imaging.enable_streaming()
        return scope

    yield make
    for scope in built:
        scope.imaging.disable_streaming()
        scope.disconnect()


def test_a_still_keeps_every_value_and_states_both_depths(scope_delivering):
    still = scope_delivering().imaging.capture_still(
        force_to_8bit=False, accept_dark=True, timeout_s=5.0
    )

    assert _ends(still.image) == (DIM, FULL)
    assert still.significant_bits == 14
    assert (still.record.frame_significant_bits, still.record.frame_white_bits) == (14, 12)


def test_every_8_bit_reading_of_a_frame_is_against_its_white(scope_delivering):
    imaging = scope_delivering().imaging
    still = imaging.capture_image(force_to_8bit=True)
    summed = imaging.capture_image(force_to_8bit=True, frames_summed=2)
    buffered, frame = imaging.buffered_image(force_to_8bit=True)
    shown = ImagingAPI.display_pixels(frame, max_width=frame.image.shape[1])

    assert _ends(still) == (SHOWN, 255)
    assert _ends(summed) == (2 * SHOWN + 1, 255)
    assert _ends(buffered) == (SHOWN, 255)
    assert _ends(shown) == (SHOWN, 255)


def test_a_still_is_judged_dark_against_its_white(scope_delivering):
    # 200 is above 3 % of the white (4095) and below 3 % of the depth (16383).
    scope = scope_delivering(lambda shape: np.full(shape, 200, dtype=np.uint16))
    scope.illumination.led_on('BF', 50)

    still = scope.imaging.capture_still(force_to_8bit=False, timeout_s=5.0)

    assert still.record.dark is False


def test_the_rest_live_view_encodes_a_frame_against_its_white():
    frame = delivered_frame(_halves((64, 64)), significant_bits=14, white_bits=12)
    held = live.Frame(1, frame.image, frame.significant_bits, frame.white_bits, None)

    jpeg = live.encode(held, 64)

    assert jpeg == image_utils.preview_jpeg(frame.image, 14, 64, white_bits=12)
    assert jpeg != image_utils.preview_jpeg(frame.image, 14, 64)


def test_a_bar_over_a_frame_past_half_its_white_is_black(sim_scope):
    # 4000 is bright against a white of 4095 and dark against 16383.
    drawn = image_utils.add_scale_bar(
        np.full((400, 400), 4000, dtype=np.uint16),
        sim_scope.runtime_state.get_current_objective(),
        1,
        frames_summed=1,
        frame_bits=14,
        white_bits=12,
        capabilities=sim_scope.capabilities,
    )
    assert (int(drawn.min()), int(drawn.max())) == (0, 4000)


def _recorded(scope, path, frame_number=0):
    write_recorded(
        scope,
        _halves((64, 64)),
        path,
        channel=LED0,
        record=recorded_record(frame_significant_bits=14, frame_white_bits=12),
        save_encoding='right_aligned',
        frame_number=frame_number,
    )


def test_a_recorded_frame_reopens_against_its_white(sim_scope, tmp_path):
    path = tmp_path / 'clip_Frame_0000.tiff'
    _recorded(sim_scope, path)

    image, depth, white = image_utils.load_pixels(path)

    assert (_ends(image), depth, white) == ((DIM, FULL), 14, 12)


def test_a_hyperstack_keeps_its_frames_white(sim_scope, tmp_path):
    rows = []
    for n in range(2):
        path = tmp_path / f'f{n}.tiff'
        _recorded(sim_scope, path, n)
        rows.append({'Filepath': path.name, 'Scan Count': n, 'channel': LED0, 'Z-Slice': 0})
    stack = tmp_path / 'stack.ome.tiff'

    result = StackBuilder.create_single_recording_stack(
        pd.DataFrame(rows),
        tmp_path,
        stack,
        save_encoding='right_aligned',
        channel_colors=release_colors(),
    )

    assert result['status'], result
    assert image_utils.read_tiff_depth_and_record(stack)[:2] == (14, 12)


_FULL_DEPTH = ImageCaptureConfig.from_image_mode(image_mode.ImageMode.SCIENTIFIC)


def test_a_video_step_carries_each_frames_white_to_its_files(
    scope_delivering, tmp_path, monkeypatch
):
    _step, written = record_first_frame(
        scope_delivering(), tmp_path, monkeypatch, capture_config=_FULL_DEPTH
    )
    record = written[0].record
    assert (record.frame_significant_bits, record.frame_white_bits) == (14, 12)


def test_a_video_steps_mp4_takes_a_frame_past_its_white(scope_delivering, tmp_path, monkeypatch):
    encoded = []
    convert = image_utils.convert_to_8bit

    def recorded(*args, **kwargs):
        shown = convert(*args, **kwargs)
        encoded.append(_ends(shown))
        return shown

    monkeypatch.setattr(image_utils, 'convert_to_8bit', recorded)

    record_first_mp4_frame(scope_delivering(), tmp_path, monkeypatch, capture_config=_FULL_DEPTH)

    assert set(encoded) == {(SHOWN, 255)}
