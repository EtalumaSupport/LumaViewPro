# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every post-processing build is a session member any caller reaches.

The builds were module classes only the GUI drove: it chose the tiling
file, the turret flag, the lane, the composite's settings and whether a
playback rate was valid, so a script or REST could reach a build only by
re-deciding all of that. Each build is now ``session.post_processing.<build>``:
it supplies those itself, runs on the post-processing lane, and answers
with its result or raises the typed outcome. No ``ui`` import here.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

import _lumascope.modules.sequential_io_executor as sie
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    LeftOutReason,
    PostProcessingRefusedError,
)
from _lumascope.modules.post_processing_api import (
    CellCountResult,
    DegradedOutput,
    LeftOutImage,
    Stitch,
    ZProject,
)
from _lumascope.modules.stitch_mode import StitchAlgorithm, StitchMode
from _lumascope.modules.zproject_method import ZProjectMethod


@pytest.fixture
def session(tmp_path):
    from _lumascope.modules.scope_session import ScopeSession
    from tests.settings_fixtures import complete_settings

    session = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    yield session
    session.shutdown()


def _spy_build(monkeypatch, cls, method_name):
    """Replace *cls.method_name* with a recorder; returns what it was called with."""
    seen = {}

    def record(self, path, **kwargs):
        seen.update(kwargs, path=path)
        seen['lane'] = getattr(sie._lane_worker, 'executor', None)
        seen['has_turret'] = self._has_turret
        return {
            'status': True,
            'message': 'Success.',
            'output_folder': str(path),
            'artifact_paths': [],
            'excluded_inputs': (),
        }

    monkeypatch.setattr(cls, method_name, record)
    return seen


@pytest.mark.parametrize(
    ('member', 'module', 'cls', 'method', 'kwargs'),
    [
        ('stitch', '_lumascope.modules.stitcher', 'Stitcher', 'load_folder', {}),
        ('zproject', '_lumascope.modules.zprojector', 'ZProjector', 'load_folder', {}),
        (
            'composite',
            '_lumascope.modules.composite_generation',
            'CompositeGeneration',
            'load_folder',
            {},
        ),
        ('video', '_lumascope.modules.video_builder', 'VideoBuilder', 'build_from_folder', {}),
    ],
)
def test_a_build_runs_on_its_lane_with_the_installations_tiling(
    session, monkeypatch, tmp_path, member, module, cls, method, kwargs
):
    import importlib

    if member == 'zproject':
        kwargs = {'method': ZProjectMethod.MIN}
    seen = _spy_build(monkeypatch, getattr(importlib.import_module(module), cls), method)

    # A turret scope, so a build told False is caught; and the caller's own
    # progress callback, so a build that drops it is caught.
    import dataclasses

    turret_scope = dataclasses.replace(session.scope.capabilities, has_turret=True)
    monkeypatch.setattr(session.scope, 'capabilities', turret_scope)

    told = []

    def progress(percent, text):
        told.append((percent, text))

    result = getattr(session.post_processing, member)(tmp_path, on_progress=progress, **kwargs)

    assert result.message == 'Success.'
    assert result.output_folder == tmp_path
    assert seen['lane'] is session.post_processing.lane
    assert seen['lane'] is not session.file_io_executor
    assert seen['tiling_grids'] is session.scope.protocols.tiling_grids()
    assert seen['has_turret'] is True
    # What the build is handed reaches the caller's own callback.
    seen['on_progress'](42, 'Image 42')
    assert told == [(42, 'Image 42')]


def test_the_composite_takes_the_users_thresholds(session, monkeypatch, tmp_path):
    # Its format is its channels', never the settings'
    # (tests/test_a_derived_file_follows_its_inputs_format.py).
    import _lumascope.modules.config_helpers as config_helpers
    from _lumascope.modules.composite_generation import CompositeGeneration

    seen = _spy_build(monkeypatch, CompositeGeneration, 'load_folder')
    session.post_processing.composite(tmp_path)

    settings = session.settings_snapshot
    assert seen['brightness_thresholds_percent'] == (
        config_helpers.get_composite_blend_thresholds(settings)
    )


def test_a_folder_with_nothing_to_stitch_is_refused(session, tmp_path):
    with pytest.raises(PostProcessingRefusedError):
        session.post_processing.stitch(tmp_path)


@pytest.mark.parametrize(
    ('member', 'kwargs'),
    [
        ('video', {'frame_rate_fps': 0}),
        ('video', {'frame_rate_fps': 0.5}),
        ('video', {'frame_rate_fps': '-3'}),
        ('video', {'frame_rate_fps': 'fast'}),
        # An infinite rate passed 'at least 1' and overflowed the encoder's rate.
        ('video', {'frame_rate_fps': 'inf'}),
        ('video', {'frame_rate_fps': '1e999'}),
        ('video', {'frame_rate_fps': float('inf')}),
    ],
)
def test_a_setting_the_build_cannot_use_is_refused_not_adjusted(session, tmp_path, member, kwargs):
    with pytest.raises(PostProcessingRefusedError) as raised:
        getattr(session.post_processing, member)(tmp_path, **kwargs)
    assert raised.value.reason == 'invalid_setting'


def test_each_offered_mode_and_method_is_taken(session, tmp_path):
    """The stitch modes and projection methods are the session's reads, and
    each one offered is a setting the build takes: refused for the empty
    folder, never for the setting. Any other word is refused by the build's
    settings record (below)."""
    post = session.post_processing
    assert post.stitch_modes() == (StitchMode.QUALITY, StitchMode.FAST_PREVIEW)
    assert post.projection_methods() == tuple(ZProjectMethod)
    chosen = [{'stitch': Stitch(mode=mode)} for mode in post.stitch_modes()]
    chosen += [{'zproject': ZProject(method=method)} for method in post.projection_methods()]
    for build in chosen:
        with pytest.raises(PostProcessingRefusedError) as refused:
            post.build(tmp_path, **build)
        assert refused.value.reason != 'invalid_setting', build


def test_a_stitch_record_built_with_a_word_that_is_no_mode_is_refused():
    with pytest.raises(ArgumentRefusedError) as refused:
        Stitch(mode='sideways')
    assert (refused.value.reason, refused.value.argument) == ('not_offered', 'Stitch.mode')
    assert Stitch(mode='fast_preview').mode is StitchMode.FAST_PREVIEW


def test_a_zproject_record_built_with_a_word_that_is_no_method_is_refused():
    with pytest.raises(ArgumentRefusedError) as refused:
        ZProject(method='Max')
    assert (refused.value.reason, refused.value.argument) == ('not_offered', 'ZProject.method')
    assert ZProject(method='sum').method is ZProjectMethod.SUM


def test_a_degraded_output_names_its_algorithms_by_the_set(tmp_path):
    built = DegradedOutput(
        tmp_path / 'stitched.tiff', 'simple_position_stitcher', 'quality_local_ncc', 'reason'
    )
    assert (built.algorithm, built.fallback_from) == (
        StitchAlgorithm.SIMPLE_POSITION,
        StitchAlgorithm.QUALITY_LOCAL_NCC,
    )
    assert type(built.algorithm) is StitchAlgorithm
    with pytest.raises(ArgumentRefusedError) as refused:
        DegradedOutput(tmp_path / 'stitched.tiff', 'simple_position_stitcher', 'magic', 'reason')
    assert (refused.value.reason, refused.value.argument) == (
        'not_offered',
        'DegradedOutput.fallback_from',
    )


def test_a_typed_playback_rate_reaches_the_build_as_a_number(session, monkeypatch, tmp_path):
    from _lumascope.modules.video_builder import VideoBuilder

    seen = _spy_build(monkeypatch, VideoBuilder, 'build_from_folder')
    session.post_processing.video(tmp_path, frame_rate_fps='12', timestamp_overlay=True)
    assert seen['frame_rate_fps'] == 12.0
    assert seen['enable_timestamp_overlay'] is True
    session.post_processing.video(tmp_path, frame_rate_fps=1)
    assert seen['frame_rate_fps'] == 1.0


def test_no_playback_rate_leaves_the_recordings_own_rate_to_the_build(
    session, monkeypatch, tmp_path
):
    from _lumascope.modules.video_builder import VideoBuilder

    seen = _spy_build(monkeypatch, VideoBuilder, 'build_from_folder')
    session.post_processing.video(tmp_path)
    assert seen['frame_rate_fps'] is None
    assert seen['enable_timestamp_overlay'] is True


def test_a_blank_playback_rate_is_no_rate_in_python_and_over_rest(session, monkeypatch, tmp_path):
    """A rate typed as nothing (``''``, or only spaces) is no rate: the build
    plays the recording at its own rate, as None does, where it was refused
    as not a playback rate."""
    from fastapi.testclient import TestClient

    from _lumascope.modules.video_builder import VideoBuilder
    from _lumascope.rest.app import build_app

    seen = _spy_build(monkeypatch, VideoBuilder, 'build_from_folder')
    rates = []
    for blank in ('', '  '):
        session.post_processing.video(tmp_path, frame_rate_fps=blank)
        rates.append(seen.pop('frame_rate_fps'))
    (tmp_path / 'frames').mkdir()
    with TestClient(build_app(session)) as client:
        answer = client.post(
            '/api/v1/post_processing/start_build',
            json={'folder': 'frames', 'video': {'frame_rate_fps': ' ', 'timestamp_overlay': True}},
        ).json()
        while answer.get('ended', True) is None:
            answer = client.get(
                f'/api/v1/jobs/{answer["id"]}', headers={'Prefer': 'wait=60'}
            ).json()
    rates.append(seen.pop('frame_rate_fps', answer))

    assert rates == [None, None, None]


def test_a_cell_count_takes_the_callers_method_channel_and_progress(session, monkeypatch, tmp_path):
    from _lumascope.modules.cell_count_method import CellCountMethod
    from _lumascope.modules.post_processing import PostProcessing

    seen = {}

    def record(self, path, method, *, tiling_grids, channel, on_progress=None):
        seen.update(
            path=path,
            method=method,
            tiling_grids=tiling_grids,
            channel=channel,
            on_progress=on_progress,
        )
        seen['lane'] = getattr(sie._lane_worker, 'executor', None)
        return {
            'message': 'counted',
            'results_path': str(path / 'results.csv'),
            'method_path': str(path / 'results_method.json'),
            'counted': 3,
            'left_out': [('copy.tif', LeftOutReason.NOT_IN_RECORD)],
        }

    monkeypatch.setattr(PostProcessing, 'apply_cell_count_to_folder', record)
    method = CellCountMethod(threshold_pct=35)

    told = []

    def progress(percent, text):
        told.append((percent, text))

    assert session.post_processing.count_cells(
        tmp_path, method=method, channel='BF', on_progress=progress
    ) == CellCountResult(
        message='counted',
        results_path=tmp_path / 'results.csv',
        method_path=tmp_path / 'results_method.json',
        counted=3,
        left_out=(LeftOutImage(path=Path('copy.tif'), reason=LeftOutReason.NOT_IN_RECORD),),
    )
    assert seen['method'] is method
    assert seen['channel'] == 'BF'
    # The run's protocol is read against the scope's own tiling grids.
    assert seen['tiling_grids'] is session.scope.protocols.tiling_grids()
    # What the build is handed reaches the caller's own callback.
    seen['on_progress'](42, 'Image 42')
    assert told == [(42, 'Image 42')]
    assert seen['lane'] is session.post_processing.lane


def test_the_default_cell_count_method_is_the_one_the_count_and_rest_take(session, tmp_path):
    """A script or REST client starts from the method the panel starts from, and counts with it."""
    from fastapi.testclient import TestClient

    from _lumascope.modules.cell_count_method import CellCountMethod
    from _lumascope.rest.app import build_app

    method = session.post_processing.default_cell_count_method
    assert method == CellCountMethod()

    (tmp_path / 'empty').mkdir()
    with TestClient(build_app(session)) as client:
        answer = client.get('/api/v1/post_processing/default_cell_count_method')
        assert (answer.status_code, answer.json()) == (200, method.to_dict())
        # The wire's method, sent back as it came, is built as the record:
        # refused for the empty folder, never for the method.
        counted = client.post(
            '/api/v1/post_processing/start_count_cells',
            json={'folder': 'empty', 'method': answer.json()},
        ).json()
        while counted.get('ended', True) is None:
            # Still running when the route stopped waiting: its job's end is the answer.
            counted = client.get(
                f'/api/v1/jobs/{counted["id"]}', headers={'Prefer': 'wait=60'}
            ).json()
    problem = counted.get('error', counted)
    assert problem.get('reason') == 'no_images', counted

    # Taken as it is in Python: the same refusal.
    with pytest.raises(PostProcessingRefusedError) as refused:
        session.post_processing.count_cells(tmp_path / 'empty', method=method)
    assert refused.value.reason == 'no_images'


def test_a_folder_with_no_images_is_no_images_for_the_count_and_the_enhance(session, tmp_path):
    """A folder holding no image is one reason whichever build is asked, in Python and over REST.

    A build of the folder says ``'no_images'``; the count and Quick Enhance
    say the same, so a client branching on the reason meets one string for
    one fact.
    """
    from fastapi.testclient import TestClient

    from _lumascope.rest.app import build_app

    (tmp_path / 'empty').mkdir()
    (tmp_path / 'empty' / 'notes.txt').write_text('not an image')

    method = session.post_processing.default_cell_count_method
    for build in (
        lambda folder: session.post_processing.count_cells(folder, method=method),
        session.post_processing.enhance,
    ):
        with pytest.raises(PostProcessingRefusedError) as refused:
            build(tmp_path / 'empty')
        assert refused.value.reason == 'no_images', refused.value.operation

    with TestClient(build_app(session)) as client:
        for route, body in (
            ('start_count_cells', {'folder': 'empty', 'method': method.to_dict()}),
            ('start_enhance', {'target': 'empty'}),
        ):
            answer = client.post(f'/api/v1/post_processing/{route}', json=body).json()
            while answer.get('ended', True) is None:
                answer = client.get(
                    f'/api/v1/jobs/{answer["id"]}', headers={'Prefer': 'wait=60'}
                ).json()
            assert answer.get('error', answer).get('reason') == 'no_images', (route, answer)


def test_the_session_lists_and_stops_the_post_processing_lane(tmp_path):
    from _lumascope.modules.scope_session import ScopeSession
    from tests.settings_fixtures import complete_settings

    session = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    lane = session.post_processing.lane
    try:
        assert 'POSTPROC' in session.executor_bundle.snapshot()
        assert lane.worker_alive
    finally:
        session.shutdown()
    deadline = time.monotonic() + 5.0
    while lane.worker_alive and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not lane.worker_alive


def test_the_stitcher_plugin_stitches_through_the_session(session, monkeypatch, tmp_path):
    import functools

    from _lumascope.modules.plugins.builtin import stitcher_plugin
    from _lumascope.modules.stitcher import Stitcher

    seen = _spy_build(monkeypatch, Stitcher, 'load_folder')
    processor = functools.partial(stitcher_plugin._stitcher_processor, session.post_processing)

    result = processor(str(tmp_path), {}, '')

    assert result.success
    assert seen['lane'] is session.post_processing.lane
    assert seen['tiling_grids'] is session.scope.protocols.tiling_grids()
