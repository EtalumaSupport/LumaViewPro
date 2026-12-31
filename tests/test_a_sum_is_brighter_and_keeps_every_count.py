"""A sum is brighter and keeps every count, on every camera (#786).

Summing is for a brighter image, primarily in luminescence. A sum of N frames
of b bits is stored in a uint16 array on every camera, an 8-bit one included,
tagged with the bits it can reach, N x (2^b - 1); every 8-bit rendering of it
is drawn against one frame's white, so it looks N times brighter; and its
saturation is measured against what it can hold, not against its tag's power
of two. The count and the per-frame depth are the capture's own, recorded with
the frame, so no caller restates them. A saved sum states that white beside
its depth, so it reopens as it was taken, in LVP and in Fiji, and a product
that keeps its inputs' values (a stitch, a projection, a video, each channel
of a composite) shows them against it too.

Before this, an 8-bit camera's sum was clipped to 255 (the counts lost from
every file), a 12-bit sum was tagged 16 (rendered at about a quarter of one
frame's brightness), a capture's depth after a sum answered one
frame's depth, a sum z-projection of 12-bit slices was tagged 12 and failed
its read-back, a hyperstack mixing 8-bit and 16-bit planes was refused, and
an 8-bit camera was offered only the 8-bit image mode.
"""

from __future__ import annotations

import concurrent.futures
import datetime
import pathlib

import numpy as np
import pandas as pd
import pytest
import tifffile as tf

from _lumascope.modules import image_mode, image_utils, zprojection
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    FrameDepthError,
    Limits,
    ValueClampedNotice,
)
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.stack_builder import StackBuilder
from _lumascope.modules.zprojector import ZProjector
from tests.peak_memory import measured_alone
from tests.scope_fakes import bind_settings_like_a_session, build_scope, stock_unit
from tests.settings_fixtures import complete_settings
from _lumascope.modules.channel_record import release_color
from _lumascope.modules.channel_record import GRAY, release_colors
from _lumascope.modules.zproject_method import ZProjectMethod
from tests.stock_channels import LED0, LED1, LED2

WHITE = {'Mono8': 255, 'Mono12': 4095}


def white_scope(pixel_format):
    """A simulated scope whose camera delivers uniform white frames in one format."""
    scope = build_scope(simulate=True)
    bind_settings_like_a_session(scope)
    scope._camera_driver.profile.pixel_formats = [pixel_format]
    cam = scope._camera_driver
    cam.set_timing_mode('fast')
    # The format is chosen through the image mode, as a caller chooses it.
    scope.camera.set_image_mode({'Mono8': '8bit', 'Mono12': '12bit_scientific'}[pixel_format])
    cam.set_test_pattern(True, 'White')
    scope.imaging.enable_streaming()
    return scope


@pytest.fixture
def sim_camera():
    """``white_scope``, by its pixel format."""
    return white_scope


# --- the rule -----------------------------------------------------------------


@pytest.mark.parametrize(
    ('frames', 'bits', 'tag'),
    [(1, 8, 8), (1, 12, 12), (3, 8, 10), (4, 8, 10), (4, 12, 14), (9, 12, 16), (17, 12, 16)],
)
def test_a_sum_is_tagged_with_the_bits_it_can_reach(frames, bits, tag):
    assert image_utils.summed_significant_bits(frames, bits) == tag


@pytest.mark.parametrize(
    ('frames', 'bits', 'full_scale'),
    [(1, 8, 255), (3, 8, 765), (4, 12, 16380), (30, 12, 65535)],
)
def test_a_sum_saturates_at_what_it_can_hold(frames, bits, full_scale):
    assert image_utils.summed_full_scale(frames, bits) == full_scale


def test_a_sum_renders_against_one_frames_white():
    three_8bit_frames = np.array([[0, 64, 255, 765]], dtype=np.uint16)
    rendered = image_utils.convert_sum_to_8bit(three_8bit_frames, 3, 8, white_bits=8)
    assert rendered.tolist() == [[0, 64, 255, 255]]


def test_a_single_frame_renders_as_it_always_has():
    frame = np.array([[0, 2048, 4095]], dtype=np.uint16)
    assert np.array_equal(
        image_utils.convert_sum_to_8bit(frame, 1, 12, white_bits=12),
        image_utils.convert_to_8bit(frame, 12),
    )


def test_a_value_past_what_the_sum_can_reach_is_still_refused():
    with pytest.raises(FrameDepthError):
        image_utils.convert_sum_to_8bit(np.array([[1024]], dtype=np.uint16), 4, 8, white_bits=8)


# --- the capture --------------------------------------------------------------


def test_an_8bit_cameras_sum_keeps_every_count(sim_camera):
    scope = sim_camera('Mono8')
    still = scope.imaging.capture_still(
        frames_summed=4, force_to_8bit=False, accept_dark=True, timeout_s=2.0
    )
    assert still.image.dtype == np.uint16
    assert int(still.image.max()) == 4 * WHITE['Mono8']
    assert still.significant_bits == 10
    assert still.full_scale == 4 * WHITE['Mono8']


def test_a_12bit_sum_renders_brighter_not_dimmer(sim_camera):
    scope = sim_camera('Mono12')
    one = scope.imaging.capture_image(force_to_8bit=True, frames_summed=1)
    two = scope.imaging.capture_image(force_to_8bit=True, frames_summed=2)
    assert int(one.max()) == 255
    assert int(two.max()) == 255


def test_the_depth_of_a_sum_needs_no_count(sim_camera):
    scope = sim_camera('Mono12')
    still = scope.imaging.capture_still(
        frames_summed=4, force_to_8bit=False, accept_dark=True, timeout_s=2.0
    )
    assert int(still.image.max()) == 4 * WHITE['Mono12']
    assert still.significant_bits == 14
    # The depth answered is one the frame honours: no value lies past it.
    assert int(still.image.max()) <= (1 << still.significant_bits) - 1


# Prints the peak of a 30-frame sum and one frame's bytes.
_SUM_PEAK = """
import json
from tests.peak_memory import peak_of
from tests.test_a_sum_is_brighter_and_keeps_every_count import white_scope

scope = white_scope('Mono12')
imaging = scope.imaging
frame_bytes = imaging.capture_image(force_to_8bit=False, frames_summed=1).nbytes
peak = peak_of(lambda: imaging.capture_image(force_to_8bit=False, frames_summed=30))
scope.disconnect()
print(json.dumps([peak, frame_bytes]))
"""


@pytest.mark.slow
def test_a_sum_holds_its_total_not_every_frame(tmp_path):
    """A sum adds each frame as it is kept, so the capture's memory does not
    grow with the count: a 30-frame sum peaks near one frame's total and two
    frames, not 30 frames held until the last."""
    peak, frame_bytes = measured_alone(tmp_path, _SUM_PEAK)
    # A uint32 total is two frames' bytes; with the first, the current and
    # the uint16 result, about five. Thirty frames held would be thirty.
    assert peak < 10 * frame_bytes, (peak, frame_bytes)


def test_the_record_carries_the_count_and_each_frames_depth(sim_camera):
    scope = sim_camera('Mono12')
    record = scope.imaging.capture_still(
        frames_summed=3, force_to_8bit=False, accept_dark=True, timeout_s=2.0
    ).record
    assert record.frames_summed == 3
    assert record.frame_significant_bits == 12


def test_a_sum_of_fewer_than_one_frame_is_refused(sim_camera):
    """A count is a whole number of at least 1, as a stored sum is; under it,
    both capture members refuse the count by name before the camera is asked."""
    imaging = sim_camera('Mono12').imaging
    members = {'capture_still': imaging.capture_still, 'capture_image': imaging.capture_image}
    taken = {}
    for name, member in members.items():
        for count in (0, -1):
            try:
                member(frames_summed=count, force_to_8bit=False)
            except ArgumentRefusedError as refusal:
                taken[name, count] = (refusal.reason, refusal.argument)
            else:
                taken[name, count] = 'taken'
    assert taken == dict.fromkeys(taken, ('out_of_range', 'frames_summed'))
    assert len(taken) == 4


def _clamp_notices(center_posts):
    return [post.detail for post in center_posts if post.reason == ValueClampedNotice.reason]


_SUM_HELD = str(ValueClampedNotice([('camera', 'frames_summed', 101.0, 100.0)], stock_unit()))


@pytest.mark.slow
def test_a_still_asked_for_more_than_100_frames_sums_100_and_is_told(sim_camera, center_posts):
    """A sum holds 1 to 100 frames, as a stored sum does; a caller's count
    above it is summed at 100, the record says so, and the still tells it once."""
    still = sim_camera('Mono8').imaging.capture_still(
        frames_summed=101, force_to_8bit=False, accept_dark=True, timeout_s=2.0
    )
    assert still.record.frames_summed == 100
    assert int(still.image.max()) == 100 * WHITE['Mono8']
    assert _clamp_notices(center_posts) == [_SUM_HELD]


@pytest.mark.slow
def test_an_image_asked_for_more_than_100_frames_sums_100_and_is_told(sim_camera, center_posts):
    image = sim_camera('Mono8').imaging.capture_image(frames_summed=101, force_to_8bit=False)
    assert int(image.max()) == 100 * WHITE['Mono8']
    assert _clamp_notices(center_posts) == [_SUM_HELD]


def test_a_refused_capture_of_more_than_100_frames_tells_no_clamp(sim_camera, center_posts):
    """The sum is held before the waits are judged, so a still refused by
    its wait was held and never taken: nothing says it was set at 100."""
    with pytest.raises(ArgumentRefusedError) as refused:
        sim_camera('Mono8').imaging.capture_still(frames_summed=101, timeout_s=-1.0)
    assert (refused.value.reason, refused.value.argument) == ('out_of_range', 'timeout_s')
    assert _clamp_notices(center_posts) == []


def test_a_lane_still_of_more_than_100_frames_is_refused_by_its_range(sim_camera):
    """``submit_still``'s count is a channel's stored sum, which a write
    already holds at 100; one above it from a hand-edited file is refused
    (Eric 2026-11-17, "Keep refusing"), never summed short and untold."""
    waiter = concurrent.futures.Future()
    waiter.set_running_or_notify_cancel()
    with pytest.raises(ArgumentRefusedError) as refused:
        sim_camera('Mono8').imaging.submit_still(
            lambda: None,
            'submit_still',
            waiter=waiter,
            ended=waiter,
            timeout_s=0.0,
            frames_summed=101,
            sum_delay_s=0.0,
            write_bound_s=1.0,
        )
    assert (refused.value.reason, refused.value.argument, refused.value.limits) == (
        'out_of_range',
        'frames_summed',
        Limits(1, 100),
    )


@pytest.mark.parametrize(('pixel_format', 'frames'), [('Mono8', 3), ('Mono8', 4), ('Mono12', 3)])
def test_a_sum_of_blown_frames_reads_saturated(sim_camera, pixel_format, frames):
    """Measured per frame at its own depth, so a sum, whose counts run past
    one frame's white, still reads blown."""
    scope = sim_camera(pixel_format)
    record = scope.imaging.capture_still(
        frames_summed=frames,
        measure_saturation=True,
        force_to_8bit=False,
        accept_dark=True,
        timeout_s=2.0,
    ).record
    assert record.saturated_fraction == 1.0


@pytest.fixture(scope='module')
def ls620_session():
    settings = complete_settings(microscope='LS620')
    settings['image_mode'] = image_mode.ImageMode.SCIENTIFIC
    session = ScopeSession.create(settings, simulate=True)
    yield session
    session.shutdown()


@pytest.mark.slow
def test_an_ls620_sum_is_16bit_and_tagged_by_its_reach(ls620_session):
    # Under a channel that sums: the session comes up showing brightfield.
    ls620_session.show_channel(LED0)
    imaging = ls620_session.scope.imaging
    still = imaging.capture_still(
        frames_summed=4, force_to_8bit=False, accept_dark=True, timeout_s=2.0
    )
    assert still.image.dtype == np.uint16
    assert still.significant_bits == 10
    assert still.record.frame_significant_bits == 8


def test_every_camera_is_offered_every_mode():
    assert image_mode.available_modes() == [
        image_mode.ImageMode.EIGHT_BIT,
        image_mode.ImageMode.SCIENTIFIC,
        image_mode.ImageMode.SCALED,
        image_mode.ImageMode.FALSE_COLOR_RGB,
    ]


@pytest.mark.parametrize(
    ('mode', 'formats', 'warned'),
    [
        ('12bit_scientific', ('JPG', 'TIFF'), True),
        ('12bit_false_color_rgb', ('TIFF', 'JPG'), True),
        ('12bit_scaled', ('TIFF', 'OME-TIFF'), False),
        ('8bit', ('JPG', 'JPG'), False),
    ],
)
def test_a_jpg_beside_a_full_depth_mode_is_warned(mode, formats, warned):
    assert image_mode.jpg_depth_warning_active(mode, formats) is warned


# --- the products -------------------------------------------------------------


def _write(
    path: pathlib.Path,
    array: np.ndarray,
    bits: int,
    encoding: str,
    color: str = LED0,
    *,
    white: int | None = None,
    ome: bool = False,
    frames_summed: int | None = None,
):
    counted = {} if frames_summed is None else {'frames_summed': frames_summed}
    image_utils.write_tiff(
        data=array,
        file_loc=path,
        metadata={
            **counted,
            'datetime': datetime.datetime(2026, 10, 4, 12, 0, 0),
            'plate_pos_mm': {'x': 0.0, 'y': 0.0},
            'z_um': 0.0,
            'exposure_ms': 50.0,
            'gain_db': 0.0,
            'illumination_ma': 0.0,
            'pixel_size_um': 0.5,
            'channel': color,
            'objective': {
                'id': '20x Oly',
                'magnification': 20,
                'numerical_aperture': 0.45,
                'working_distance_mm': 8.1,
            },
            'instrument': {
                'manufacturer': 'Etaluma',
                'model': 'LS620',
                'serial_number': 'SN0',
                'camera_model': 'MT9P031',
            },
            'labware': {'id': '96-well', 'rows': 8, 'columns': 12, 'well_label': 'A1'},
        },
        ome=ome,
        color=release_color(color),
        significant_bits=bits,
        save_encoding=encoding,
        white_bits=white,
    )


def test_a_sum_projection_of_8bit_slices_keeps_its_counts():
    slices = [np.full((4, 4), 200, dtype=np.uint8) for _ in range(3)]
    projected = zprojection.zproject(slices, ZProjectMethod.SUM)
    assert projected.dtype == np.uint16
    assert int(projected.max()) == 600


def test_a_colour_sum_projection_does_not_wrap():
    slices = []
    for _ in range(3):
        rgb = np.zeros((4, 4, 3), dtype=np.uint8)
        rgb[:, :, 2] = 200
        slices.append(rgb)
    result = ZProjector(has_turret=False)._zproject_for_multi_channel(slices, ZProjectMethod.SUM)
    assert result['image'].dtype == np.uint16
    assert int(result['image'][:, :, 2].max()) == 600


def test_a_12bit_sum_projection_is_tagged_by_its_reach_and_reads_back(tmp_path):
    rows = []
    for z in range(3):
        name = f'A1_{LED0}_Z{z}.tiff'
        _write(tmp_path / name, np.full((8, 8), 4000, dtype=np.uint16), 12, 'right_aligned')
        rows.append({'channel': LED0, 'Filepath': name})
    result = ZProjector(has_turret=False)._zproject(
        path=tmp_path,
        df=pd.DataFrame(rows),
        method='sum',
        output_file_loc=pathlib.Path('projected.tiff'),
        channel_colors=release_colors(),
    )
    assert result['significant_bits'] == 14
    pixels, bits, white = image_utils.load_pixels(tmp_path / 'projected.tiff')
    assert bits == 14
    assert int(pixels.max()) == 12000
    # A projected sum is shown against one slice's white, as a captured sum is.
    assert white == 12


def _project_summed_slices(tmp_path: pathlib.Path, method: str) -> dict:
    """Project three slices, each a 4-frame sum, and read back what the output states."""
    rows = []
    for z in range(3):
        name = f'A1_{LED0}_Z{z}.tiff'
        _write(
            tmp_path / name,
            np.full((8, 8), 4000, dtype=np.uint16),
            14,
            'right_aligned',
            white=12,
            frames_summed=4,
        )
        rows.append({'channel': LED0, 'Filepath': name})
    ZProjector(has_turret=False)._zproject(
        path=tmp_path,
        df=pd.DataFrame(rows),
        method=method,
        output_file_loc=pathlib.Path('projected.tiff'),
        channel_colors=release_colors(),
    )
    return image_utils.read_file_record(tmp_path / 'projected.tiff')


def test_a_sum_projection_states_no_frame_count(tmp_path):
    # Three slices of four frames each, summed: the slice's count beside a
    # per-frame exposure would state a third of what each pixel integrates.
    stated = _project_summed_slices(tmp_path, 'sum')
    assert stated['exposure_ms'] == 50.0
    assert 'frames_summed' not in stated


def test_a_max_projection_keeps_its_slices_frame_count(tmp_path):
    # Each output pixel is one slice's pixel, still a sum of four frames.
    assert _project_summed_slices(tmp_path, 'max')['frames_summed'] == 4


MIXED_PLANES = pytest.mark.parametrize(
    ('encoding', 'unsummed', 'summed'),
    [
        # Scientific keeps counts: the single frame beside the 4-sum, 1:4.
        ('right_aligned', 200, 800),
        # Scaled fills each plane's container, as each plane's own file does.
        ('msb_aligned', 200 << 8, 800 << 6),
    ],
)


def _mixed_planes(path: pathlib.Path, encoding: str) -> pd.DataFrame:
    """An unsummed 8-bit LED0 plane beside a 4-sum 10-bit Lumi plane, on disk."""
    _write(path / 'blue.tiff', np.full((4, 4), 200, dtype=np.uint8), 8, encoding)
    _write(path / 'lumi.tiff', np.full((4, 4), 800, dtype=np.uint16), 10, encoding, 'Lumi')
    return pd.DataFrame(
        [
            {'Filepath': 'blue.tiff', 'channel': LED0, 'Scan Count': 0, 'Z-Slice': 0},
            {'Filepath': 'lumi.tiff', 'channel': 'Lumi', 'Scan Count': 0, 'Z-Slice': 0},
        ]
    ).assign(X=0.0, Y=0.0, Z=0.0)


def _plane_maxima(stack_file: pathlib.Path) -> list[int]:
    stack = tf.imread(str(stack_file))
    assert stack.dtype == np.uint16
    return sorted(int(plane.max()) for plane in stack.reshape(-1, *stack.shape[-2:]))


@MIXED_PLANES
def test_a_hyperstack_of_8bit_and_16bit_planes_is_built_at_16bit(
    tmp_path, encoding, unsummed, summed
):
    result = StackBuilder._create_stack(
        path=tmp_path,
        df=_mixed_planes(tmp_path, encoding),
        output_file_loc=pathlib.Path('stack.ome.tiff'),
        save_encoding=encoding,
        channel_colors=release_colors(),
    )
    assert result['status'], result.get('error')
    assert _plane_maxima(tmp_path / 'stack.ome.tiff') == sorted([unsummed, summed])


@MIXED_PLANES
def test_a_runs_stack_is_built_in_the_runs_encoding(tmp_path, encoding, unsummed, summed):
    # The run's post-run build reaches the stack through the group algorithm.
    result = StackBuilder(has_turret=False)._group_algorithm(
        path=tmp_path,
        df=_mixed_planes(tmp_path, encoding),
        output_file_loc=pathlib.Path('stack.ome.tiff'),
        save_encoding=encoding,
        channel_colors=release_colors(),
        on_progress=None,
        total_groups=1,
        current_group=1,
    )
    assert result.status, result.error
    assert _plane_maxima(tmp_path / 'stack.ome.tiff') == sorted([unsummed, summed])


@MIXED_PLANES
def test_a_manual_recordings_stack_is_built_in_its_encoding(tmp_path, encoding, unsummed, summed):
    # One recording is one channel over time: the two planes are its frames.
    df = _mixed_planes(tmp_path, encoding).assign(channel='Lumi', **{'Scan Count': [0, 1]})
    result = StackBuilder(has_turret=False).create_single_recording_stack(
        df=df,
        path=tmp_path,
        output_file_loc=tmp_path / 'stack.ome.tiff',
        save_encoding=encoding,
        channel_colors=release_colors(),
    )
    assert result['status'], result.get('error')
    assert _plane_maxima(tmp_path / 'stack.ome.tiff') == sorted([unsummed, summed])


# --- reopened: the white saved beside the depth --------------------------------

# A 4-sum of 12-bit frames, black to one frame's white and on past it.
_FOUR_SUM = np.tile(np.linspace(0, 16380, 64).astype(np.uint16), (8, 1))


@pytest.mark.parametrize(
    ('encoding', 'ome', 'stored_white', 'tolerance'),
    [
        # Each container and shift is its own path through the write and read.
        ('right_aligned', False, 12, 0),
        ('right_aligned', True, 12, 0),
        # The fill shifts the payload by 2; the white moves with it, and the
        # rendering is one count off where 4095 << 2 is 16380, not 16383.
        ('msb_aligned', False, 14, 1),
        ('rgb', False, 14, 1),
    ],
)
def test_a_saved_sum_reopens_against_one_frames_white(
    tmp_path, encoding, ome, stored_white, tolerance
):
    file = tmp_path / ('sum.ome.tiff' if ome else 'sum.tiff')
    _write(file, _FOUR_SUM, 14, encoding, white=12, ome=ome)

    pixels, bits, white = image_utils.load_pixels(file)

    assert white == stored_white
    reopened = image_utils.convert_to_8bit(pixels, bits, white_bits=white)
    captured = image_utils.convert_sum_to_8bit(_FOUR_SUM, 4, 12, white_bits=12)
    assert int(np.abs(reopened.astype(int) - captured.astype(int)).max()) <= tolerance


def test_a_file_that_states_no_white_renders_at_its_depth(tmp_path):
    _write(tmp_path / 'enhanced.tiff', _FOUR_SUM, 14, 'right_aligned', white=None)
    _, bits, white = image_utils.load_pixels(tmp_path / 'enhanced.tiff')
    assert (bits, white) == (14, None)


def test_a_white_above_its_depth_is_refused(tmp_path):
    with pytest.raises(ValueError, match='white at 14 bits lies outside 1 to the 12-bit payload'):
        _write(tmp_path / 'bad.tiff', np.zeros((4, 4), np.uint16), 12, 'right_aligned', white=14)


def test_fiji_opens_a_file_at_the_white_lvp_shows_it_against(tmp_path):
    """Fiji stretches a file that states no display range to its own darkest
    and brightest pixel, which LVP never does; every ImageJ-container write
    states the range LVP renders against."""
    cases = {
        'a 4-sum of 12-bit frames': (_FOUR_SUM, 14, 'right_aligned', 12, 4095),
        'one 12-bit frame': (np.full((8, 8), 1000, np.uint16), 12, 'right_aligned', 12, 4095),
        'a scaled 4-sum': (_FOUR_SUM, 14, 'msb_aligned', 12, 16383),
        'a file that states no white': (_FOUR_SUM, 14, 'right_aligned', None, 16383),
    }
    wrong = {}
    for name, (array, bits, encoding, white, expected_max) in cases.items():
        file = tmp_path / f'{name}.tiff'
        _write(file, array, bits, encoding, white=white)
        with tf.TiffFile(file) as tif:
            shown = (tif.imagej_metadata['min'], tif.imagej_metadata['max'])
        if shown != (0, expected_max):
            wrong[name] = shown
    assert not wrong, wrong


def test_a_video_of_summed_frames_shows_them_as_taken(tmp_path):
    import av

    from _lumascope.modules.video_builder import VideoBuilder

    # Four frames of 1024 each: one frame's white, about a quarter of the sum's tag.
    rows = []
    for scan in range(2):
        name = f'A1_BF_{scan}.tiff'
        _write(
            tmp_path / name, np.full((24, 32), 4096, np.uint16), 14, 'right_aligned', 'BF', white=12
        )
        # Every record row carries its time; these state none.
        rows.append({'Filepath': name, 'Scan Count': scan, 'Timestamp': ''})

    VideoBuilder(has_turret=False)._create_video(
        stop_requested=None,
        path=tmp_path,
        df=pd.DataFrame(rows),
        frame_rate_fps=10,
        vfr=False,
        enable_timestamp_overlay=False,
        output_file_loc=pathlib.Path('out.mp4'),
        color=GRAY,
    )

    with av.open(str(tmp_path / 'out.mp4')) as container:
        frame = next(iter(container.decode(video=0))).to_ndarray(format='gray')
    assert frame.mean() > 200


def test_each_channel_of_a_composite_is_shown_at_its_own_sum(tmp_path):
    """A 4-sum LED1 beside an unsummed LED2, each at one frame's white: both
    render full, where one shared depth showed the unsummed channel dark."""
    from _lumascope.modules.composite_generation import CompositeGeneration

    _write(
        tmp_path / 'green.tiff',
        np.full((8, 8), 4095, np.uint16),
        14,
        'right_aligned',
        LED1,
        white=12,
    )
    _write(
        tmp_path / 'red.tiff',
        np.full((8, 8), 4095, np.uint16),
        12,
        'right_aligned',
        LED2,
        white=12,
    )
    df = pd.DataFrame(
        [{'Filepath': 'green.tiff', 'channel': LED1}, {'Filepath': 'red.tiff', 'channel': LED2}]
    )

    result = CompositeGeneration._create_composite_image(
        path=tmp_path,
        df=df,
        brightness_thresholds_percent={},
        channel_colors=release_colors(),
    )

    assert result['status'] is True, result['error']
    red, green = result['image'][..., 0], result['image'][..., 1]
    assert int(red.min()) == 255
    assert int(green.min()) == 255


def test_a_stitch_keeps_its_tiles_white(tmp_path):
    from _lumascope.modules.stitching_core import simple_position_stitcher

    rows = []
    for i, x in enumerate((0.0, 1.0)):
        name = f'tile{i}.tiff'
        _write(tmp_path / name, np.full((8, 8), 4095, np.uint16), 14, 'right_aligned', white=12)
        rows.append({'Filepath': name, 'X': x, 'Y': 0.0, 'channel': LED0})

    result = simple_position_stitcher(
        tmp_path,
        pd.DataFrame(rows),
        pathlib.Path('stitched.tiff'),
        channel_colors=release_colors(),
    )

    assert result['status'] is True, result['error']
    _, bits, white = image_utils.load_pixels(tmp_path / 'stitched.tiff')
    assert (bits, white) == (14, 12)


# --- the renderings and the hand-offs -----------------------------------------


def test_a_sums_jpg_is_rendered_against_one_frames_white(tmp_path):
    """A JPG is the frame as it is shown: three 8-bit frames summed to 255 are
    one frame's white, so the JPG is white, not 255 of the sum's 1023."""
    import cv2

    from _lumascope.modules import image_save
    from tests.frame_records import frame_record, plate
    from tests.test_jpg_export import _scope_with_depth

    path = image_save.save_image(
        _scope_with_depth(),
        np.full((32, 32), 255, dtype=np.uint16),
        save_folder=str(tmp_path),
        file_root='snap_',
        append='BF',
        channel='BF',
        false_color_on=False,
        tail_id_mode=None,
        output_format='JPG',
        jpeg_quality=95,
        save_encoding='right_aligned',
        significant_bits=10,
        white_bits=8,
        objective_id='4x Oly',
        frame_record=frame_record(frames_summed=3, frame_significant_bits=8),
        labware=plate(),
        well_label=None,
        channel_colors=release_colors(),
        fallback_focus=None,
    )
    jpg = cv2.imdecode(np.frombuffer(pathlib.Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert int(jpg.min()) >= 250


def test_a_single_frames_depth_is_its_own_stamp(sim_camera):
    scope = sim_camera('Mono12')
    still = scope.imaging.capture_still(force_to_8bit=False, accept_dark=True, timeout_s=2.0)
    assert (still.significant_bits, still.full_scale) == (12, 4095)


def test_the_post_run_build_is_told_the_runs_encoding(monkeypatch, tmp_path, post_processing):
    from _lumascope.modules import stack_builder

    asked = {}

    def _load_folder(self, path, **kwargs):
        asked.update(kwargs)
        # Only what it was asked matters here.
        return {'message': 'not built in this test'}

    monkeypatch.setattr(stack_builder.StackBuilder, 'load_folder', _load_folder)
    post_processing.run_hyperstack(
        tmp_path,
        save_encoding='msb_aligned',
        channel_colors=release_colors(),
        written=lambda: None,
        stills=True,
        recordings=False,
    ).result(timeout=5.0)
    assert asked['save_encoding'] == 'msb_aligned'
