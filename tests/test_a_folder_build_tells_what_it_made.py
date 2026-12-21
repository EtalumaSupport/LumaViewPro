# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Cell count and Quick Enhance over a folder answer with what they made.

Cell count's folder pass returned nothing, so the button read every
success as "FAILED" (#763); a folder with nothing it could read rewrote
an existing ``results.csv`` with only a header (#765); a failed write was
logged and swallowed. Quick Enhance's folder pass said "complete" with
images skipped. Each now returns only a complete result: nothing to work
on is a refusal that leaves the previous results alone, and a partial
pass is a failure that carries what it did save. A cell count writes the
method it counted by beside its results, and a folder never holds a
method beside results it did not make.
"""

from __future__ import annotations

import datetime
import errno
import os

import numpy as np
import pytest

from _lumascope.modules.cell_count_method import CellCountMethod
from _lumascope.modules import post_derivation
from _lumascope.modules import image_utils
from _lumascope.modules.exceptions import PostProcessingFailedError, PostProcessingRefusedError
from _lumascope.modules import path_utils, post_processing
from _lumascope.modules.post_processing import PostProcessing
from _lumascope.modules.quick_enhance import QuickEnhancer
from tests.settings_fixtures import quick_enhance_settings
from _lumascope.modules.channel_record import release_color
from _lumascope.modules.channel_record import release_colors
from tests.stock_channels import LED1
from tests.installation_fixtures import shipped_grids

OLD_RESULTS = 'file,time,num_cells\nold.tif,yesterday,7\n'


def _write_tiff(path):
    image_utils.write_tiff(
        data=np.full((8, 8), 200, dtype=np.uint8),
        file_loc=path,
        metadata={
            'pixel_size_um': 0.5,
            'channel': LED1,
            'objective': {'id': '10x'},
            'exposure_ms': 50.0,
            'gain_db': 0.0,
            'illumination_ma': 100.0,
            'z_um': 1000.0,
            'plate_pos_mm': {'x': 10.0, 'y': 20.0},
            'datetime': datetime.datetime(2026, 6, 18, 12, 0, 0),
            'significant_bits': 8,
        },
        ome=False,
        color=release_color(LED1),
        significant_bits=8,
        save_encoding='right_aligned',
        white_bits=None,
    )


@pytest.fixture
def counter(monkeypatch):
    post = PostProcessing()

    def counted(image, method, *, pixels_per_um, name, color, include_images):
        return {}, {
            'summary': {
                'num_regions': 3,
                'total_object_area_px2': 1.0,
                'total_object_area_um2': None,
                'total_object_intensity': 2.0,
            }
        }

    # a stand-in by design: the subject is what the folder count writes and
    # answers, not the count of one image.
    monkeypatch.setattr(post, '_count', counted)
    return post


def _old_results(folder):
    (folder / 'results.csv').write_text(OLD_RESULTS)


def test_a_counted_folder_answers_with_its_results(counter, tmp_path):
    _write_tiff(tmp_path / 'a.tif')
    _write_tiff(tmp_path / 'b.tif')
    seen = []

    result = counter.apply_cell_count_to_folder(
        str(tmp_path),
        CellCountMethod(),
        tiling_grids=shipped_grids(),
        on_progress=lambda percent, text: seen.append(percent),
    )

    assert result['counted'] == 2
    assert result['results_path'] == os.path.join(str(tmp_path), 'results.csv')
    assert 'a.tif' in (tmp_path / 'results.csv').read_text()
    assert seen[-1] == 100


# Not the default, so a file holding the default method cannot pass.
COUNTED_BY = CellCountMethod(pixels_per_um=2.5, fluorescent_mode=False, threshold_pct=35)


def _old_method(folder):
    post_processing.save_cell_count_method(
        CellCountMethod(threshold_pct=60), folder / 'results_method.json'
    )
    return (folder / 'results_method.json').read_bytes()


def test_a_count_writes_the_method_it_counted_by_beside_its_results(counter, tmp_path):
    _write_tiff(tmp_path / 'a.tif')

    result = counter.apply_cell_count_to_folder(
        str(tmp_path), COUNTED_BY, tiling_grids=shipped_grids()
    )

    method_path = os.path.join(str(tmp_path), 'results_method.json')
    assert result['method_path'] == method_path
    assert post_processing.load_cell_count_method(method_path) == COUNTED_BY
    assert method_path in result['message']
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        'a.tif',
        'results.csv',
        'results_method.json',
    ]


# Each of the two writes fails before either file takes its name, by its own
# branch, and each must name its own file.
@pytest.mark.parametrize('named', ['results_001.csv', 'results_001_method.json'])
def test_a_file_that_cannot_be_written_keeps_the_previous_results_and_method(
    counter, tmp_path, monkeypatch, named
):
    _old_results(tmp_path)
    old_method = _old_method(tmp_path)
    _write_tiff(tmp_path / 'a.tif')
    real_open = open

    # a stand-in by design: a disk that refuses one file, which no folder
    # in a test produces portably (a read-only folder refuses both).
    def refuse_one(file, *args, **kwargs):
        # The temporary written whole onto *named* (path_utils.written_whole).
        if os.path.basename(file).startswith(f'{named}.') and str(file).endswith('.tmp'):
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), file)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(post_processing, 'open', refuse_one, raising=False)
    with pytest.raises(PostProcessingFailedError) as raised:
        counter.apply_cell_count_to_folder(str(tmp_path), COUNTED_BY, tiling_grids=shipped_grids())

    assert f'could not be written to {tmp_path / named}' in str(raised.value)
    assert raised.value.produced_paths == ()
    assert (tmp_path / 'results.csv').read_text() == OLD_RESULTS
    assert (tmp_path / 'results_method.json').read_bytes() == old_method
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        'a.tif',
        'results.csv',
        'results_method.json',
    ]


def test_a_method_that_cannot_take_its_name_leaves_the_new_results_without_one(
    counter, tmp_path, monkeypatch
):
    _old_results(tmp_path)
    old_method = _old_method(tmp_path)
    _write_tiff(tmp_path / 'a.tif')
    real_replace = os.replace

    # a stand-in by design: a rename that fails after the one before it
    # succeeded, which no folder in a test produces.
    def refuse_the_method(src, dst):
        if str(dst).endswith('results_001_method.json'):
            raise OSError(errno.EACCES, os.strerror(errno.EACCES), dst)
        real_replace(src, dst)

    monkeypatch.setattr(os, 'replace', refuse_the_method)
    with pytest.raises(PostProcessingFailedError) as raised:
        counter.apply_cell_count_to_folder(str(tmp_path), COUNTED_BY, tiling_grids=shipped_grids())

    assert raised.value.reason == 'post_processing_incomplete'
    assert raised.value.produced_paths == (os.path.join(str(tmp_path), 'results_001.csv'),)
    assert 'a.tif' in (tmp_path / 'results_001.csv').read_text()
    # The earlier pair is the earlier count's, untouched.
    assert (tmp_path / 'results.csv').read_text() == OLD_RESULTS
    assert (tmp_path / 'results_method.json').read_bytes() == old_method
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        'a.tif',
        'results.csv',
        'results_001.csv',
        'results_method.json',
    ]


def test_a_second_count_keeps_the_first_and_writes_the_next_numbered_pair(counter, tmp_path):
    _write_tiff(tmp_path / 'a.tif')
    first = counter.apply_cell_count_to_folder(
        str(tmp_path), CellCountMethod(), tiling_grids=shipped_grids()
    )
    first_pair = {
        name: (tmp_path / name).read_bytes() for name in ('results.csv', 'results_method.json')
    }

    second = counter.apply_cell_count_to_folder(
        str(tmp_path), COUNTED_BY, tiling_grids=shipped_grids()
    )

    assert first['results_path'] == os.path.join(str(tmp_path), 'results.csv')
    assert second['results_path'] == os.path.join(str(tmp_path), 'results_001.csv')
    assert second['method_path'] == os.path.join(str(tmp_path), 'results_001_method.json')
    assert second['results_path'] in second['message']
    assert second['method_path'] in second['message']
    assert post_processing.load_cell_count_method(second['method_path']) == COUNTED_BY
    assert {name: (tmp_path / name).read_bytes() for name in first_pair} == first_pair


def test_a_number_either_file_of_the_pair_holds_is_skipped(counter, tmp_path):
    """An orphan method takes its number with it: the next pair never sits
    beside a method it was not counted by."""
    _write_tiff(tmp_path / 'a.tif')
    _old_results(tmp_path)
    (tmp_path / 'results_001_method.json').write_text('{}', encoding='utf-8')

    result = counter.apply_cell_count_to_folder(
        str(tmp_path), CellCountMethod(), tiling_grids=shipped_grids()
    )

    assert result['results_path'] == os.path.join(str(tmp_path), 'results_002.csv')
    assert result['method_path'] == os.path.join(str(tmp_path), 'results_002_method.json')


def test_a_folder_whose_every_results_name_is_taken_is_refused(counter, tmp_path):
    _write_tiff(tmp_path / 'a.tif')
    _old_results(tmp_path)
    for i in range(1, path_utils.MAX_COLLISION_SUFFIX + 1):
        (tmp_path / f'results_{i:03d}.csv').write_text(OLD_RESULTS)

    with pytest.raises(PostProcessingRefusedError) as refused:
        counter.apply_cell_count_to_folder(
            str(tmp_path), CellCountMethod(), tiling_grids=shipped_grids()
        )

    assert refused.value.reason == 'names_exhausted'


def test_an_empty_folder_is_refused_and_keeps_the_previous_results(counter, tmp_path):
    _old_results(tmp_path)
    with pytest.raises(PostProcessingRefusedError):
        counter.apply_cell_count_to_folder(
            str(tmp_path), CellCountMethod(), tiling_grids=shipped_grids()
        )
    assert (tmp_path / 'results.csv').read_text() == OLD_RESULTS


def test_a_folder_of_unreadable_images_is_refused_and_keeps_the_previous_results(counter, tmp_path):
    _old_results(tmp_path)
    (tmp_path / 'broken.tif').write_bytes(b'not a tiff')
    with pytest.raises(PostProcessingRefusedError):
        counter.apply_cell_count_to_folder(
            str(tmp_path), CellCountMethod(), tiling_grids=shipped_grids()
        )
    assert (tmp_path / 'results.csv').read_text() == OLD_RESULTS


def test_some_unreadable_images_make_the_count_incomplete_with_its_results(counter, tmp_path):
    _write_tiff(tmp_path / 'good.tif')
    (tmp_path / 'broken.tif').write_bytes(b'not a tiff')
    with pytest.raises(PostProcessingFailedError) as raised:
        counter.apply_cell_count_to_folder(
            str(tmp_path), CellCountMethod(), tiling_grids=shipped_grids()
        )
    assert raised.value.produced_paths == (
        os.path.join(str(tmp_path), 'results.csv'),
        os.path.join(str(tmp_path), 'results_method.json'),
    )
    assert 'good.tif' in (tmp_path / 'results.csv').read_text()


def test_a_failed_results_write_raises_and_keeps_the_previous_results(
    counter, tmp_path, monkeypatch
):
    _old_results(tmp_path)
    _write_tiff(tmp_path / 'a.tif')

    def refuse(src, dst):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), dst)

    monkeypatch.setattr(os, 'replace', refuse)
    with pytest.raises(PostProcessingFailedError) as raised:
        counter.apply_cell_count_to_folder(
            str(tmp_path), CellCountMethod(), tiling_grids=shipped_grids()
        )
    # Why, in the system's words, not Python's rendering of the error.
    assert os.strerror(errno.ENOSPC) in str(raised.value)
    assert '[Errno' not in str(raised.value)
    assert (tmp_path / 'results.csv').read_text() == OLD_RESULTS
    assert sorted(p.name for p in tmp_path.iterdir()) == ['a.tif', 'results.csv']


def test_an_enhance_of_a_folder_with_no_images_is_refused(tmp_path):
    with pytest.raises(PostProcessingRefusedError):
        QuickEnhancer().export_folder(
            tmp_path,
            quick_enhance_settings(),
            channel_colors=release_colors(),
            save_encoding='right_aligned',
        )


def test_an_enhance_that_skips_an_image_is_incomplete_with_what_it_saved(tmp_path):
    _write_tiff(tmp_path / 'good.tif')
    (tmp_path / 'broken.tif').write_bytes(b'not a tiff')
    with pytest.raises(PostProcessingFailedError) as raised:
        QuickEnhancer().export_folder(
            tmp_path,
            quick_enhance_settings(),
            channel_colors=release_colors(),
            save_encoding='right_aligned',
        )
    assert len(raised.value.produced_paths) == 1
    assert 'good_enhanced' in raised.value.produced_paths[0]


def test_an_enhance_of_one_image_answers_with_its_folder_progress_and_display(tmp_path):
    from _lumascope.modules.post_processing_api import PostProcessingAPI

    _write_tiff(tmp_path / 'one.tif')
    texts = []
    shown = []

    result = PostProcessingAPI._enhance(
        tmp_path / 'one.tif',
        lambda percent, text: texts.append((percent, text)),
        lambda image, significant_bits: shown.append(significant_bits),
        channel_colors=release_colors(),
        settings=quick_enhance_settings(),
        save_encoding='right_aligned',
    )

    assert result.output_folder == tmp_path
    assert result.message == 'Enhance complete.'
    assert texts[-1] == (100, 'Image 1 of 1')
    assert shown == [8]


def test_an_enhance_of_one_image_that_fails_is_typed(tmp_path, monkeypatch):
    import cv2

    from _lumascope.modules.post_processing_api import PostProcessingAPI

    source = tmp_path / 'image.tif'
    source.write_bytes(b'decoded by the stand-in below')

    # a stand-in by design: an image the enhance itself fails on, which no
    # file on disk produces reliably; a file that cannot be decoded is
    # refused instead (the test below).
    def fail(self, *args, **kwargs):
        raise cv2.error('codec')

    monkeypatch.setattr(QuickEnhancer, 'export_file', fail)

    with pytest.raises(PostProcessingFailedError) as failure:
        PostProcessingAPI._enhance(
            source,
            None,
            None,
            channel_colors=release_colors(),
            settings=quick_enhance_settings(),
            save_encoding='right_aligned',
        )
    assert failure.value.produced_paths == ()


def test_an_enhance_of_one_file_that_cannot_be_decoded_is_refused_as_the_count_refuses_it(
    tmp_path,
):
    from _lumascope.modules.post_processing import read_cell_count_image
    from _lumascope.modules.post_processing_api import PostProcessingAPI

    source = tmp_path / 'broken.tif'
    source.write_bytes(b'not a tiff')

    with pytest.raises(PostProcessingRefusedError) as enhance:
        PostProcessingAPI._enhance(
            source,
            None,
            None,
            channel_colors=release_colors(),
            settings=quick_enhance_settings(),
            save_encoding='right_aligned',
        )
    with pytest.raises(PostProcessingRefusedError) as count:
        read_cell_count_image(source)

    assert enhance.value.reason == count.value.reason == 'image_unreadable'
    assert 'broken.tif' in str(enhance.value)


class _ScriptedBuild:
    """A folder build whose groups all succeed, driven through the base loop."""

    @staticmethod
    def make(name):
        import pandas as pd

        from _lumascope.modules.common_utils import PostFunction
        from _lumascope.modules.protocol_post_processing_result import PostProcResult
        from _lumascope.modules.protocol_post_processor import ProtocolPostProcessor

        def _groups(self, df):
            return [(key, group) for key, group in df.groupby('GroupKey')]

        cls = type(
            name,
            (ProtocolPostProcessor,),
            {
                '_get_groups': _groups,
                '_generate_filename': lambda self, df, **kw: df.iloc[0]['OutName'],
                '_filter_ignored_types': lambda self, df: df,
                '_derivation_step': lambda self, group, **kw: post_derivation.Step(
                    self._post_function, None
                ),
                '_places': lambda self, group: None,
                '_group_algorithm': lambda self, path, df, **kw: PostProcResult.ok(
                    significant_bits=8
                ),
                '_add_record': lambda self, *a, **kw: None,
            },
        )
        build = cls(post_function=PostFunction.STITCHED, has_turret=False)
        rows = []
        for g in range(2):
            for i in range(2):
                row = {'Filepath': f'g{g}_f{i}.tiff', 'GroupKey': g, 'OutName': f'out{g}.tiff'}
                row.update(post_derivation.raw_columns())
                rows.append(row)
        return build, pd.DataFrame(rows)


def _drive_scripted(name, tmp_path, monkeypatch, **kwargs):
    from unittest.mock import MagicMock

    build, df = _ScriptedBuild.make(name)
    record = MagicMock()
    record.file_exists_in_records.return_value = False
    monkeypatch.setattr(
        build._post_processing_helper,
        'load_folder',
        lambda **kw: {
            'status': True,
            'images_df': df,
            'root_path': tmp_path,
            'protocol_post_record': record,
            'protocol': None,
        },
    )
    seen = []
    build.load_folder(
        path=tmp_path,
        tiling_grids=shipped_grids(),
        on_progress=lambda percent, text: seen.append((percent, text)),
        **kwargs,
        channel_colors=release_colors(),
    )
    return seen


def test_a_folder_build_reports_each_group_then_done(tmp_path, monkeypatch):
    seen = _drive_scripted('ZProjector', tmp_path, monkeypatch)
    assert [percent for percent, _ in seen] == [50.0, 100.0, 100]
    assert all(text is None for _, text in seen)


def test_a_stitch_says_which_group_it_is_on_and_what_is_left(tmp_path, monkeypatch):
    seen = _drive_scripted('Stitcher', tmp_path, monkeypatch, stitching_mode='quality')
    # After the first group lands, the line names the group now starting.
    assert 'group 2/2' in seen[0][1]
    assert 'Estimated remaining time' in seen[0][1]


def test_a_stitchs_time_estimate_counts_the_group_now_starting(tmp_path, monkeypatch):
    import itertools
    from types import SimpleNamespace

    import _lumascope.modules.protocol_post_processor as protocol_post_processor

    # Every group takes 10 s by the build's own clock: the module's own name
    # for time, so no other thread reads these ticks.
    ticks = itertools.count(step=10.0)
    monkeypatch.setattr(
        protocol_post_processor, 'time', SimpleNamespace(perf_counter=lambda: next(ticks))
    )

    seen = _drive_scripted('Stitcher', tmp_path, monkeypatch, stitching_mode='quality')

    # One of two groups done, so one 10 s group is still to run.
    assert 'about 10 seconds' in seen[0][1]
    # Both done: nothing left.
    assert 'about 0 seconds' in seen[1][1]


def test_a_protocol_video_hands_its_progress_to_the_encoder(tmp_path, monkeypatch):
    import pandas as pd

    from _lumascope.modules.video_builder import VideoBuilder

    seen = {}

    def encode(self, **kwargs):
        seen.update(kwargs)
        return {'status': True, 'error': None, 'metadata': {}, 'significant_bits': 8}

    monkeypatch.setattr(VideoBuilder, '_create_video', encode)

    def progress(percent, text):
        pass

    df = pd.DataFrame(
        {'Filepath': ['a.tiff'], 'Scan Count': [0], 'Timestamp': [''], 'channel': ['BF']}
    )
    try:
        VideoBuilder(has_turret=False)._group_algorithm(
            stop_requested=None,
            path=tmp_path,
            df=df,
            frame_rate_fps=5,
            enable_timestamp_overlay=False,
            output_file_loc=tmp_path / 'out.mp4',
            on_progress=progress,
            total_groups=1,
            current_group=1,
            channel_colors=release_colors(),
        )
    except Exception:
        # The result shape is the encoder's business; this pins only what
        # the encoder was handed.
        pass
    assert seen['on_progress'] is progress
