"""Quick Enhance through the Session: a missing target is refused, progress counts, outputs reach the viewer."""

import datetime
import ast
from pathlib import Path
from _lumascope.modules.channel_record import release_color
from _lumascope.modules.channel_record import release_colors
from tests.settings_fixtures import quick_enhance_settings


REPO = Path(__file__).resolve().parents[1]


def _class_method_source(path, class_name, method_name):
    source = (REPO / path).read_text(encoding='utf-8')
    tree = ast.parse(source)
    cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    method = next(
        node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name
    )
    return ast.get_source_segment(source, method)


def _write_source(path):
    import numpy as np

    from _lumascope.modules import image_utils

    image_utils.write_tiff(
        data=np.full((8, 8), 100, dtype=np.uint8),
        file_loc=path,
        metadata={
            'pixel_size_um': 0.5,
            'channel': 'BF',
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
        color=release_color('BF'),
        significant_bits=8,
        save_encoding='right_aligned',
        white_bits=None,
    )


def test_a_target_that_is_not_there_is_refused_on_the_lane(tmp_path, monkeypatch):
    import threading

    import pytest

    import _lumascope.modules.path_utils as path_utils
    from _lumascope.modules.exceptions import PathRefusedError
    from _lumascope.modules.scope_session import ScopeSession
    from tests.settings_fixtures import complete_settings

    session = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path / 'live')), simulate=True
    )
    ran_on = []
    real = path_utils.existing_file

    def recording(*args, **kwargs):
        ran_on.append(threading.current_thread().name)
        return real(*args, **kwargs)

    try:
        monkeypatch.setattr(path_utils, 'existing_file', recording)
        with pytest.raises(PathRefusedError) as caught:
            session.post_processing.enhance(tmp_path / 'gone.tif')
    finally:
        session.shutdown()

    assert caught.value.reason == 'path_not_found'
    assert 'gone.tif' in str(caught.value)
    assert ran_on and ran_on[0] != threading.main_thread().name, (
        'refused on the lane, not the caller'
    )


def test_a_target_under_a_folder_it_may_not_search_is_refused_in_the_systems_words(tmp_path):
    """A target that cannot be looked at is not "not there": it is read,
    and the read's refusal says why."""
    import os
    import sys

    import pytest

    from _lumascope.modules.exceptions import PostProcessingRefusedError
    from _lumascope.modules.scope_session import ScopeSession
    from tests.settings_fixtures import complete_settings

    if sys.platform == 'win32' or os.geteuid() == 0:
        pytest.skip('a folder mode binds neither on Windows nor for root')
    shut = tmp_path / 'shut'
    shut.mkdir()
    _write_source(shut / 'source.tif')
    session = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path / 'live')), simulate=True
    )
    shut.chmod(0)
    try:
        with pytest.raises(PostProcessingRefusedError) as refused:
            session.post_processing.enhance(shut / 'source.tif')
    finally:
        shut.chmod(0o700)
        session.shutdown()

    assert refused.value.reason == 'image_unreadable'
    assert 'source.tif' in str(refused.value) and 'Permission denied' in str(refused.value)


def test_enhance_progress_is_counted_and_each_saved_image_reaches_the_main_viewer(tmp_path):
    from _lumascope.modules.post_processing_api import PostProcessingAPI

    _write_source(tmp_path / 'a.tif')
    _write_source(tmp_path / 'b.tif')
    texts = []
    shown = []

    PostProcessingAPI._enhance(
        tmp_path,
        lambda percent, text: texts.append(text),
        lambda image, significant_bits: shown.append(significant_bits),
        channel_colors=release_colors(),
        settings=quick_enhance_settings(),
        save_encoding='right_aligned',
    )

    assert texts == ['Image 1 of 2', 'Image 2 of 2']
    assert len(shown) == 2
    panel = (REPO / 'ui' / 'post_processing.py').read_text(encoding='utf-8')
    assert 'hold_derived_image' in panel

    viewer_method = _class_method_source(
        'ui/scope_display.py', 'ScopeDisplay', 'hold_derived_image'
    )
    assert 'image_to_texture' in viewer_method


def test_enhance_completion_hides_the_derived_output_path(tmp_path):
    from _lumascope.modules.post_processing_api import PostProcessingAPI

    source = tmp_path / 'source.tif'
    _write_source(source)

    result = PostProcessingAPI._enhance(
        source,
        None,
        None,
        channel_colors=release_colors(),
        settings=quick_enhance_settings(),
        save_encoding='right_aligned',
    )

    assert result.message == 'Enhance complete.'
    assert str(tmp_path) not in result.message


def test_an_enhance_runs_its_steps_as_the_stored_switches_say(tmp_path):
    """Every client turns a step off the one way, the settings write, and an
    enhance reads the stored switches: sharpening written off, the copy's
    recipe states it off. A switch that is not true or false is refused."""
    import json

    import pytest

    from _lumascope.modules.exceptions import SettingRefusedError
    from _lumascope.modules.scope_session import ScopeSession
    from tests.settings_fixtures import complete_settings

    source = tmp_path / 'source.tif'
    _write_source(source)
    session = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path / 'live')), simulate=True
    )
    try:
        session.set_setting('quick_enhance.sharpen_enabled', False)
        with pytest.raises(SettingRefusedError) as caught:
            session.set_setting('quick_enhance.denoise_enabled', 'yes')
        made = session.post_processing.enhance(source).created[0]
    finally:
        session.shutdown()

    assert caught.value.reason == 'wrong_kind'
    operations = json.loads(made.recipe_path.read_text())['operations']
    assert operations['sharpen']['enabled'] is False
    assert operations['illumination_correction']['enabled'] is True


def test_a_started_enhance_ends_with_the_derived_file_and_a_missing_target_in_its_operation(
    tmp_path,
):
    """``start_enhance`` puts the same enhance on the lane without waiting:
    its operation ends with the derived file beside the source; a target
    that is not there is refused on the lane, so the operation raises it."""
    import pytest

    from _lumascope.modules.exceptions import PathRefusedError
    from _lumascope.modules.scope_session import ScopeSession
    from tests.settings_fixtures import complete_settings

    source = tmp_path / 'source.tif'
    _write_source(source)
    session = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path / 'live')), simulate=True
    )
    try:
        made = session.post_processing.start_enhance(source).result(timeout=30).created[0]
        missing = session.post_processing.start_enhance(tmp_path / 'gone.tif')
        with pytest.raises(PathRefusedError) as caught:
            missing.result(timeout=30)
    finally:
        session.shutdown()

    assert made.output_path.is_file()
    assert made.output_path.parent == tmp_path
    assert caught.value.reason == 'path_not_found'


def test_an_enhance_is_written_in_the_image_mode_settings_hold(tmp_path):
    """The image mode is read from settings when the enhance is asked, as the
    switches are: a 12-bit image enhanced under the 8-bit mode is an 8-bit
    file, under the Scaled mode one filling the 16-bit container."""
    import numpy as np

    from _lumascope.modules import image_utils
    from _lumascope.modules.image_mode import ImageMode
    from _lumascope.modules.scope_session import ScopeSession
    from tests.settings_fixtures import complete_settings

    source = tmp_path / 'source.tif'
    image_utils.write_tiff(
        data=np.linspace(0, 4095, 64, dtype=np.uint16).reshape(8, 8),
        file_loc=source,
        metadata={
            'pixel_size_um': 0.5,
            'channel': 'BF',
            'objective': {'id': '10x'},
            'exposure_ms': 50.0,
            'gain_db': 0.0,
            'illumination_ma': 100.0,
            'z_um': 0.0,
            'plate_pos_mm': {'x': 0.0, 'y': 0.0},
            'datetime': datetime.datetime(2026, 12, 20),
        },
        ome=False,
        color=release_color('BF'),
        significant_bits=12,
        save_encoding='right_aligned',
        white_bits=None,
    )
    written = {}
    session = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path / 'live')), simulate=True
    )
    try:
        for mode in (ImageMode.EIGHT_BIT, ImageMode.SCALED):
            session.scope.camera.set_image_mode(mode)
            made = session.post_processing.start_enhance(source).result(timeout=30).created[0]
            pixels, bits, _ = image_utils.load_pixels(made.output_path)
            written[mode] = (pixels.dtype, bits)
    finally:
        session.shutdown()

    assert written == {
        ImageMode.EIGHT_BIT: (np.dtype(np.uint8), 8),
        ImageMode.SCALED: (np.dtype(np.uint16), 16),
    }


def test_the_mode_router_keeps_a_stitcher_for_every_mode():
    # Previously also asserted docs/STITCHING.md described these modes. That
    # doc is not published in this repo, so the prose half of the check cannot
    # live here; what remains is that the router still routes to each stitcher.
    router = (REPO / 'src/_lumascope/modules' / 'stitching_core.py').read_text(encoding='utf-8')

    assert 'mode == StitchMode.FAST_PREVIEW' in router
    assert 'fft_phase_stitcher' in router
    assert 'overlap_stitcher' in router
    assert 'stage_position_stitcher' in router
    assert 'StitchAlgorithm.QUALITY_LOCAL_NCC' in router
