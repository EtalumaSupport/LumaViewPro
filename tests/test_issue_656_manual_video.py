# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""Create Video from a manually recorded ("Frames") folder.

A manual recording writes ManualVideo_Frame_<NNNN>_<ts>.tiff frames plus a
session_manifest.json, but no protocol_record.tsv. The protocol post-processing
pipeline requires that record, so "Create Video" used to fail outright. These
tests cover the record-less dispatch (build_from_folder) and the timestamp
move from burned-into-pixels to a build-time, toggle-controlled overlay sourced
from each frame's own metadata.
"""

import datetime
import json
import pathlib

import cv2
import numpy as np
import pandas as pd
import tifffile as tf

import _lumascope.modules.image_utils as image_utils
from _lumascope.modules.lumascope_api.frame_record import FrameTime, TimestampSource
from _lumascope.modules.video_builder import VideoBuilder
from _lumascope.modules.channel_record import GRAY, release_colors
from tests.frame_records import recorded_record, write_recorded
from tests.stock_channels import LED0, LED1, LED2
from tests.installation_fixtures import shipped_grids


def _ts(frame_num: int) -> datetime.datetime:
    return datetime.datetime(2026, 5, 30, 14, 22, 0) + datetime.timedelta(seconds=frame_num)


def _find_video(folder, stem):
    # VideoWriter emits .mp4 when PyAV is present and falls back to .avi (cv2)
    # when it is not, so the encode tests stay backend-agnostic: locate whatever
    # was written and decode with cv2, which reads both. This lets the encode
    # path run locally on macOS (cv2 fallback, no PyAV/OpenCV ffmpeg dylib
    # collision) as well as on CI where PyAV is installed.
    for ext in ('.mp4', '.avi'):
        candidate = folder / f'{stem}{ext}'
        if candidate.is_file():
            return candidate
    raise AssertionError(f'no video output for {stem}: {sorted(folder.glob(stem + ".*"))}')


def _frame_count(video_path) -> int:
    cap = cv2.VideoCapture(str(video_path))
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    return count


def _first_frame(video_path):
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    assert ok, f'could not decode first frame of {video_path}'
    return frame


def _write_manual_frame(scope, folder, frame_num, *, value=20000, significant_bits=16):
    """Write one frame the way the manual recording path does: through the
    one recorded-frame writer, its time the host's arrival, with its offset."""
    ts = _ts(frame_num).astimezone()
    record = recorded_record(
        captured_at=FrameTime(at=ts, source=TimestampSource.HOST_ARRIVAL),
        frame_significant_bits=significant_bits,
    )
    stamp = ts.strftime('%Y-%m-%d_%H-%M-%S-%f')[:-3]
    file_loc = folder / f'ManualVideo_Frame_{frame_num:04}_{stamp}.tiff'
    write_recorded(
        scope,
        np.full((64, 64), value, dtype=np.uint16),
        file_loc,
        save_encoding='right_aligned',
        record=record,
        frame_number=frame_num,
    )
    return file_loc, ts


def _write_legacy_protocol_frame(folder, frame_num, *, value=20000):
    """A protocol video-step frame as written before frames shared the still's
    writer: its description a flat JSON dict with 'timestamp' and 'datetime'
    and no ISO key. Recordings already on disk keep this shape."""
    ts = _ts(frame_num)
    file_loc = folder / f'clip_video_Frame_{frame_num:04}.tiff'
    description = {
        'datetime': ts.strftime('%Y:%m:%d %H:%M:%S'),
        'timestamp': ts.strftime('%Y:%m:%d %H:%M:%S.%f'),
        'frame_num': frame_num,
    }
    # The old write handed the dict to tifffile as shaped metadata.
    tf.imwrite(str(file_loc), np.full((64, 64), value, dtype=np.uint16), metadata=description)
    return file_loc, ts


def _make_manual_folder(scope, tmp_path, n_frames=3, include_hyperstack=True, channel_color=None):
    folder = tmp_path / 'MyRecording'
    folder.mkdir(parents=True)
    for i in range(n_frames):
        _write_manual_frame(scope, folder, i)
    if include_hyperstack:
        # A multi-page OME stack container that build_from_folder must NOT
        # treat as a frame.
        stack = np.zeros((2, 64, 64), dtype=np.uint16)
        tf.imwrite(str(folder / 'ManualVideo_Frame_HyperStack.ome.tiff'), stack)
    manifest = {'manifest_version': 1}
    if channel_color is not None:
        manifest['recording'] = {'channel_color': channel_color}
    (folder / 'session_manifest.json').write_text(json.dumps(manifest))
    return folder


# ---------------------------------------------------------------------------
# A frame's time, as Create Video reads it, from each metadata shape
# ---------------------------------------------------------------------------


def test_a_frames_time_reads_manual_iso(sim_scope, tmp_path):
    file_loc, ts = _write_manual_frame(sim_scope, tmp_path, 0)
    assert image_utils.load_pixels_with_timestamp(file_loc)[3] == ts


def test_a_frames_time_reads_protocol_video_no_iso(tmp_path):
    # Protocol video-step frames written before the shared writer carry
    # 'timestamp' / 'datetime' but no iso key.
    file_loc, ts = _write_legacy_protocol_frame(tmp_path, 7)
    recovered = image_utils.load_pixels_with_timestamp(file_loc)[3]
    # 'timestamp' is microsecond precision; the recovered value matches exactly.
    assert recovered == ts


def test_a_frames_time_reads_no_metadata_returns_none(tmp_path):
    bare = tmp_path / 'bare.tiff'
    tf.imwrite(str(bare), np.zeros((8, 8), dtype=np.uint16))
    assert image_utils.load_pixels_with_timestamp(bare)[3] is None


# ---------------------------------------------------------------------------
# build_from_folder -- manual recordings route to the record-less build
# ---------------------------------------------------------------------------


def test_build_from_folder_manual_creates_video_excluding_hyperstack(sim_scope, tmp_path):
    folder = _make_manual_folder(sim_scope, tmp_path, n_frames=3, include_hyperstack=True)

    builder = VideoBuilder(has_turret=False)
    result = builder.build_from_folder(
        folder,
        shipped_grids(),
        None,
        frame_rate_fps=5,
        enable_timestamp_overlay=False,
        channel_colors=release_colors(),
    )

    assert result['status'] is True
    out = _find_video(folder, folder.name)
    # 3 numbered frames; the HyperStack.ome.tiff must be excluded.
    assert _frame_count(out) == 3
    # It says what it made, as a protocol folder's build does: the file, where it landed.
    assert [pathlib.Path(p) for p in result['artifact_paths']] == [pathlib.Path(out)]
    assert (len(result['artifact_paths']), result['output_folder']) == (1, str(folder))


def _build(folder):
    return VideoBuilder(has_turret=False).build_from_folder(
        folder,
        shipped_grids(),
        None,
        frame_rate_fps=5,
        enable_timestamp_overlay=False,
        channel_colors=release_colors(),
    )


def test_a_rebuild_keeps_the_earlier_video_at_the_next_free_name(sim_scope, tmp_path):
    folder = _make_manual_folder(sim_scope, tmp_path, n_frames=2, include_hyperstack=False)

    first, second = _build(folder), _build(folder)

    assert first['artifact_paths'] == [str(folder / 'MyRecording.mp4')]
    assert second['artifact_paths'] == [str(folder / 'MyRecording_001.mp4')]
    assert _frame_count(folder / 'MyRecording.mp4') == 2


def test_a_rebuild_with_every_name_taken_is_refused_names_exhausted(sim_scope, tmp_path):
    import pytest

    from _lumascope.modules.exceptions import PostProcessingRefusedError
    from _lumascope.modules.path_utils import MAX_COLLISION_SUFFIX

    folder = _make_manual_folder(sim_scope, tmp_path, n_frames=2, include_hyperstack=False)
    taken = [folder / 'MyRecording.mp4'] + [
        folder / f'MyRecording_{n:03d}.mp4' for n in range(1, MAX_COLLISION_SUFFIX + 1)
    ]
    for path in taken:
        path.write_bytes(b'an earlier video')

    with pytest.raises(PostProcessingRefusedError) as refused:
        _build(folder)

    assert refused.value.reason == 'names_exhausted'
    assert sorted(folder.glob('*.mp4')) == sorted(taken)
    assert all(path.read_bytes() == b'an earlier video' for path in taken)


def test_a_video_that_cannot_be_finished_fails_the_build_as_a_folders_does(
    sim_scope, tmp_path, monkeypatch
):
    """A recording's video that the disk cannot finish fails the build with
    ``PostProcessingFailedError``, the one fault a build declares, naming the
    video and the system's words, and leaves no file."""
    import pytest

    from _lumascope.modules.exceptions import PostProcessingFailedError
    from tests.video_close_faults import fail_the_close

    folder = _make_manual_folder(sim_scope, tmp_path, n_frames=2, include_hyperstack=False)
    failing = fail_the_close(monkeypatch, of=lambda path: True)

    with pytest.raises(PostProcessingFailedError) as failed:
        _build(folder)

    told = str(failed.value)
    assert failed.value.reason == 'post_processing_failed', failed.value.reason
    assert 'could not be finished' in told and 'No space left on device' in told, told
    assert 'MyRecording.mp4' in told, told
    assert failed.value.produced_paths == ()
    assert len(failing) == 1 and list(folder.glob('*.mp4')) == []


def test_a_frame_that_cannot_be_read_leaves_the_video_short_and_says_so(sim_scope, tmp_path):
    import pytest

    from _lumascope.modules.exceptions import PostProcessingFailedError

    folder = _make_manual_folder(sim_scope, tmp_path, n_frames=2, include_hyperstack=False)
    (folder / 'ManualVideo_Frame_0002_2026-05-30_14-22-02-000.tiff').write_bytes(b'not a tiff')

    with pytest.raises(PostProcessingFailedError) as incomplete:
        _build(folder)

    assert '1 frame(s) could not be added' in str(incomplete.value)
    assert list(incomplete.value.produced_paths) == [str(folder / 'MyRecording.mp4')]
    assert _frame_count(folder / 'MyRecording.mp4') == 2


def test_a_twelve_bit_recording_is_scaled_by_its_own_depth(sim_scope, tmp_path):
    # A right-aligned 12-bit frame at full scale is white; scaled as the
    # 16-bit container it would encode near black (4095 -> about 16 of 255).
    folder = tmp_path / 'MyRecording'
    folder.mkdir()
    _write_manual_frame(sim_scope, folder, 0, value=4095, significant_bits=12)
    (folder / 'session_manifest.json').write_text(json.dumps({'manifest_version': 1}))

    _build(folder)

    assert _first_frame(folder / 'MyRecording.mp4').mean() > 240


def test_build_from_folder_empty_is_refused(tmp_path):
    import pytest

    from _lumascope.modules.exceptions import PostProcessingRefusedError

    folder = tmp_path / 'empty'
    folder.mkdir()
    builder = VideoBuilder(has_turret=False)
    # No manual frames -> falls through to load_folder, which refuses a
    # folder holding no protocol data.
    with pytest.raises(PostProcessingRefusedError):
        builder.build_from_folder(folder, shipped_grids(), None, channel_colors=release_colors())


def test_build_from_folder_routes_protocol_to_load_folder(tmp_path, monkeypatch):
    # A folder with no manual frames must take the protocol load_folder path.
    folder = tmp_path / 'protocol_run'
    folder.mkdir()
    tf.imwrite(str(folder / f'scan_step1_{LED0}.tiff'), np.zeros((8, 8), dtype=np.uint16))

    builder = VideoBuilder(has_turret=False)
    assert builder._is_manual_recording_folder(folder) is False

    called = {}

    def fake_load_folder(path, tiling_grids, on_progress=None, **kwargs):
        called['path'] = path
        return {'status': True, 'message': 'Success'}

    monkeypatch.setattr(builder, 'load_folder', fake_load_folder)
    builder.build_from_folder(folder, shipped_grids(), None, channel_colors=release_colors())
    assert called['path'] == folder


# ---------------------------------------------------------------------------
# Timestamp toggle -- the overlay is build-time and controllable
# ---------------------------------------------------------------------------


def test_timestamp_overlay_toggle_changes_output(sim_scope, tmp_path):
    off_folder = _make_manual_folder(
        sim_scope, tmp_path / 'off', n_frames=2, include_hyperstack=False
    )
    on_folder = _make_manual_folder(
        sim_scope, tmp_path / 'on', n_frames=2, include_hyperstack=False
    )

    builder = VideoBuilder(has_turret=False)
    builder.build_from_folder(
        off_folder,
        shipped_grids(),
        None,
        frame_rate_fps=5,
        enable_timestamp_overlay=False,
        channel_colors=release_colors(),
    )
    builder.build_from_folder(
        on_folder,
        shipped_grids(),
        None,
        frame_rate_fps=5,
        enable_timestamp_overlay=True,
        channel_colors=release_colors(),
    )

    # The overlay draws a timestamp into the bottom-left; the frames must differ.
    off_frame = _first_frame(_find_video(off_folder, off_folder.name))
    on_frame = _first_frame(_find_video(on_folder, on_folder.name))
    assert not np.array_equal(off_frame, on_frame)


# ---------------------------------------------------------------------------
# Channel color -- a false-colored recording must render in color, not gray
# (the color is recovered from session_manifest.json; the frames are mono)
# ---------------------------------------------------------------------------


def _channel_means_bgr(frame):
    # cv2 decodes BGR; return (B, G, R) channel means.
    return frame[:, :, 0].mean(), frame[:, :, 1].mean(), frame[:, :, 2].mean()


def test_manual_video_renders_channel_color_from_manifest(sim_scope, tmp_path):
    folder = _make_manual_folder(
        sim_scope, tmp_path, n_frames=2, include_hyperstack=False, channel_color=LED2
    )
    builder = VideoBuilder(has_turret=False)
    result = builder.build_from_folder(
        folder, shipped_grids(), None, frame_rate_fps=5, channel_colors=release_colors()
    )
    assert result['status'] is True
    b, g, r = _channel_means_bgr(_first_frame(_find_video(folder, folder.name)))
    # LED 2's red false-color -> red channel dominates; NOT grayscale (the bug).
    assert r > g + 10 and r > b + 10, f'expected red-dominant frame, got B={b} G={g} R={r}'


def test_manual_video_grayscale_without_channel_color(sim_scope, tmp_path):
    # No channel_color in the manifest (old recording / brightfield) -> gray.
    folder = _make_manual_folder(
        sim_scope, tmp_path, n_frames=2, include_hyperstack=False, channel_color=None
    )
    builder = VideoBuilder(has_turret=False)
    result = builder.build_from_folder(
        folder, shipped_grids(), None, frame_rate_fps=5, channel_colors=release_colors()
    )
    assert result['status'] is True
    b, g, r = _channel_means_bgr(_first_frame(_find_video(folder, folder.name)))
    assert abs(r - g) < 8 and abs(g - b) < 8, f'expected gray frame, got B={b} G={g} R={r}'


def test_read_manifest_channel_color(tmp_path):
    builder = VideoBuilder(has_turret=False)
    folder = tmp_path / 'rec'
    folder.mkdir()
    # No manifest -> None.
    assert builder._read_recording_manifest(folder)['channel_color'] is None
    # Manifest without the key -> None.
    (folder / 'session_manifest.json').write_text(json.dumps({'manifest_version': 1}))
    assert builder._read_recording_manifest(folder)['channel_color'] is None
    # Manifest with the key -> the color.
    (folder / 'session_manifest.json').write_text(
        json.dumps({'recording': {'channel_color': LED1}})
    )
    assert builder._read_recording_manifest(folder)['channel_color'] == LED1


def test_overlay_build_opens_each_tiff_once(sim_scope, tmp_path, monkeypatch):
    from collections import Counter

    folder = _make_manual_folder(sim_scope, tmp_path, n_frames=3, include_hyperstack=False)

    opens = []
    real_tifffile = image_utils.tf.TiffFile

    def spy_tifffile(path, *args, **kwargs):
        opens.append(str(path))
        return real_tifffile(path, *args, **kwargs)

    monkeypatch.setattr(image_utils.tf, 'TiffFile', spy_tifffile)

    builder = VideoBuilder(has_turret=False)
    result = builder.build_from_folder(
        folder,
        shipped_grids(),
        None,
        frame_rate_fps=5,
        enable_timestamp_overlay=True,
        channel_colors=release_colors(),
    )
    assert result['status'] is True

    frame_opens = [p for p in opens if p.lower().endswith(('.tiff', '.tif'))]
    counts = Counter(frame_opens)
    # All three source frames are read -- and each exactly once -- even though the
    # overlay needs pixels, depth, AND the per-frame timestamp from every file.
    assert len(counts) == 3, f'expected 3 distinct frames opened, got {dict(counts)}'
    assert all(c == 1 for c in counts.values()), (
        f'a frame was opened more than once: {dict(counts)}'
    )


def _overlay_frame(folder, cells, *, overlay=True):
    """The first frame of a video built over frames that state no time of
    their own, each row's record time one of ``cells``. Wide enough that the
    overlay's whole time is drawn: on a narrow frame only its first
    characters are."""
    folder.mkdir()
    for i in range(len(cells)):
        tf.imwrite(str(folder / f'frame_{i:04}.tiff'), np.full((64, 512), 12000, dtype=np.uint16))
    df = pd.DataFrame(
        {
            'Filepath': [f'frame_{i:04}.tiff' for i in range(len(cells))],
            'Scan Count': range(len(cells)),
            'Timestamp': pd.Series(cells, dtype=object),
        }
    )
    result = VideoBuilder(has_turret=False)._create_video(
        stop_requested=None,
        path=folder,
        df=df,
        frame_rate_fps=5,
        vfr=False,
        enable_timestamp_overlay=overlay,
        output_file_loc=pathlib.Path('out.mp4'),
        on_progress=None,
        total_groups=1,
        current_group=1,
        color=GRAY,
    )
    assert result['status'] is True
    return _first_frame(_find_video(folder, 'out'))


def test_a_frame_with_no_time_of_its_own_is_overlaid_with_its_record_rows_time(tmp_path):
    """The overlay prints the record row's time whether pandas holds the
    cell as its own Timestamp (a run with one offset) or as the record's
    datetime (a run across a daylight-saving change): the same time prints
    the same either way, and another time prints differently."""
    pdt = datetime.timezone(datetime.timedelta(hours=-7))
    pst = datetime.timezone(datetime.timedelta(hours=-8))
    across_the_change = [
        datetime.datetime(2026, 11, 1, 1, 50, tzinfo=pdt),
        datetime.datetime(2026, 11, 1, 1, 10, tzinfo=pst),
    ]
    as_timestamps = [pd.Timestamp(when) for when in across_the_change]
    an_hour_later = [pd.Timestamp(when + datetime.timedelta(hours=1)) for when in across_the_change]

    from_datetime = _overlay_frame(tmp_path / 'datetime', across_the_change)
    from_timestamp = _overlay_frame(tmp_path / 'timestamp', as_timestamps)
    from_later = _overlay_frame(tmp_path / 'later', an_hour_later)

    assert np.array_equal(from_datetime, from_timestamp)
    assert not np.array_equal(from_timestamp, from_later)


def test_a_frame_that_states_no_time_is_overlaid_with_none(tmp_path):
    """With the overlay on, a frame whose file and record row state no time
    is drawn as it would be with the overlay off: no other time, the
    build's own, is printed in its place."""
    assert np.array_equal(
        _overlay_frame(tmp_path / 'on', ['', '']),
        _overlay_frame(tmp_path / 'off', ['', ''], overlay=False),
    )


def test_create_video_missing_timestamp_no_crash(tmp_path):
    # Frames with no recoverable timestamp + an empty df Timestamp (the value
    # the loader fills for missing data). Overlay ON must degrade to no overlay
    # rather than crash on ''.to_pydatetime().
    folder = tmp_path / 'no_ts'
    folder.mkdir()
    for i in range(2):
        tf.imwrite(str(folder / f'frame_{i:04}.tiff'), np.full((64, 64), 12000, dtype=np.uint16))

    df = pd.DataFrame(
        {
            'Filepath': [f'frame_{i:04}.tiff' for i in range(2)],
            'Scan Count': range(2),
            'Timestamp': '',
        }
    )
    builder = VideoBuilder(has_turret=False)
    result = builder._create_video(
        stop_requested=None,
        path=folder,
        df=df,
        frame_rate_fps=5,
        vfr=False,
        enable_timestamp_overlay=True,
        output_file_loc=pathlib.Path('out.mp4'),
        on_progress=None,
        total_groups=1,
        current_group=1,
        color=GRAY,
    )
    assert result['status'] is True
    assert _find_video(folder, 'out').is_file()


def test_a_video_of_composites_builds_from_their_rgb(tmp_path):
    """A protocol's composites are grouped under the channel 'Composite',
    which is no channel of the release: the group's video is built from
    their own RGB, not refused for want of a channel colour."""
    folder = tmp_path / 'composites'
    folder.mkdir()
    for i in range(2):
        tf.imwrite(str(folder / f'frame_{i:04}.tiff'), np.full((64, 64, 3), 90, dtype=np.uint8))
    df = pd.DataFrame(
        {
            'Filepath': [f'frame_{i:04}.tiff' for i in range(2)],
            'Scan Count': range(2),
            'Timestamp': '',
            'channel': 'Composite',
        }
    )
    result = VideoBuilder(has_turret=False)._group_algorithm(
        stop_requested=None,
        path=folder,
        df=df,
        frame_rate_fps=5,
        enable_timestamp_overlay=False,
        output_file_loc=pathlib.Path('out.mp4'),
        on_progress=None,
        total_groups=1,
        current_group=1,
        channel_colors=release_colors(),
    )
    assert result.status is True
    assert _find_video(folder, 'out').is_file()
