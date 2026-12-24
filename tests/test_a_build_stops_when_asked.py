# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A post-processing build stops when asked, and a call of one build is that build.

The contract is ``PostProcessingAPI.start_build``'s, ``start_enhance``'s and
``start_count_cells``'s: the operation's ``stop()`` lets the build finish
the unit it is on and begin no other, and the operation raises
``PostProcessingStoppedError`` naming what was made; a build stopped while
it waits never starts. And ``build``'s: a call of one build reads and
refuses as that build's own member.

Each test runs the real builds on the run folder of
``test_a_derived_image_says_how_it_was_made``: a 2x2 tiled scan, a 3-slice
Z-stack at each tile, BF and LED 0 -- 24 images, 8 projections.
"""

from __future__ import annotations

import pathlib
import threading

import pytest

from _lumascope.modules.exceptions import (
    PostProcessingFaultError,
    PostProcessingOperation,
    PostProcessingRefusedError,
    PostProcessingStoppedError,
)
from _lumascope.modules.post_processing_api import Stitch, Video, ZProject
from _lumascope.modules.protocol_post_record import ProtocolPostRecord
from tests.stock_channels import LED0, LED1
from tests.test_a_derived_image_says_how_it_was_made import (  # noqa: F401 -- fixtures
    run_folder,
    session,
)


def _stopping_at(when):
    """A progress callback that stops its operation the first time *when* holds.

    The operation is handed in once its start has returned (``started``):
    the build runs on the lane, so its progress can come before that.
    """
    started = threading.Event()
    held = {}

    def on_progress(percent: float, detail: str | None = None) -> None:
        if 'stopped' in held or not when(percent, detail):
            return
        started.wait()
        held['stopped'] = True
        held['operation'].stop()

    def hand(operation):
        held['operation'] = operation
        started.set()
        return operation

    return on_progress, hand


def test_a_call_of_one_stitch_stitches_the_folders_projections(session, run_folder):
    """As ``stitch`` does: the first build of a chain takes raw captures
    only when a later build follows it."""
    session.post_processing.zproject(run_folder)

    result = session.post_processing.start_build(run_folder, stitch=Stitch()).result()

    (step,) = result.built
    assert any('Stitched-ZProject' in str(path) for path in step.result.artifact_paths)


def test_a_call_of_one_build_with_nothing_to_do_refuses_no_data(session, run_folder):
    """A video on a single-scan run is refused, as ``video`` refuses it;
    only beside other builds is it skipped."""
    with pytest.raises(PostProcessingRefusedError) as refused:
        session.post_processing.start_build(run_folder, video=Video()).result()
    assert refused.value.reason == 'no_data'


def test_a_stopped_build_keeps_what_it_made_and_a_rerun_resumes(session, run_folder):
    """Stopped after its first projection: that one is kept and named, and
    the same build again makes only the seven left."""
    on_progress, hand = _stopping_at(lambda percent, detail: percent > 0)

    operation = hand(
        session.post_processing.start_build(
            run_folder, zproject=ZProject(), on_progress=on_progress
        )
    )
    with pytest.raises(PostProcessingStoppedError) as stopped:
        operation.result()

    assert stopped.value.reason == 'stopped'
    assert stopped.value.operation == PostProcessingOperation.Z_PROJECTION
    assert len(stopped.value.produced_paths) == 1
    again = session.post_processing.build(run_folder, zproject=ZProject())
    assert len(again.built[0].result.artifact_paths) == 7


def test_a_chain_stopped_in_its_second_build_ends_as_that_build(session, run_folder):
    """The projections stay; the stitch, told at its first progress, which
    comes once its first group is made, keeps that one and begins no other."""
    on_progress, hand = _stopping_at(
        lambda percent, detail: detail is not None and detail.startswith('Building 2 of 2')
    )

    operation = hand(
        session.post_processing.start_build(
            run_folder, zproject=ZProject(), stitch=Stitch(), on_progress=on_progress
        )
    )
    with pytest.raises(PostProcessingStoppedError) as stopped:
        operation.result()

    assert stopped.value.operation == PostProcessingOperation.STITCH
    assert len(stopped.value.produced_paths) == 1
    assert len(list(pathlib.Path(run_folder, 'ZProject').glob('*.tif*'))) == 8


def test_a_build_stopped_while_it_waits_never_starts(session, run_folder):
    """The build ahead is held on the lane; the one behind it, stopped,
    never reads the folder, and the one ahead ends as it would have."""
    release = threading.Event()

    def hold(percent: float, detail: str | None = None) -> None:
        release.wait()

    ahead = session.post_processing.start_build(run_folder, zproject=ZProject(), on_progress=hold)
    behind = session.post_processing.start_build(run_folder, stitch=Stitch())
    behind.stop()
    release.set()

    with pytest.raises(PostProcessingStoppedError) as stopped:
        behind.result()
    assert stopped.value.produced_paths == ()
    # A call of one build is stopped as that build, as its own member is.
    assert stopped.value.operation == PostProcessingOperation.STITCH
    assert len(ahead.result().built[0].result.artifact_paths) == 8


def test_a_stopped_enhance_keeps_the_copies_it_made(session, run_folder):
    """Stopped after its first image: that copy is named, the rest not made."""
    on_progress, hand = _stopping_at(lambda percent, detail: percent > 0)

    operation = hand(session.post_processing.start_enhance(run_folder, on_progress=on_progress))
    with pytest.raises(PostProcessingStoppedError) as stopped:
        operation.result()

    assert stopped.value.operation == PostProcessingOperation.QUICK_ENHANCE
    assert len(stopped.value.produced_paths) == 1


def test_a_stopped_count_writes_no_results(session, run_folder):
    """A part of a count is never written as the whole."""
    on_progress, hand = _stopping_at(lambda percent, detail: percent > 0)
    method = session.post_processing.default_cell_count_method

    operation = hand(
        session.post_processing.start_count_cells(
            run_folder, method=method, on_progress=on_progress
        )
    )
    with pytest.raises(PostProcessingStoppedError) as stopped:
        operation.result()

    assert stopped.value.operation == PostProcessingOperation.CELL_COUNT
    assert stopped.value.produced_paths == ()
    assert not list(pathlib.Path(run_folder).glob('results*.csv'))


def test_a_stop_after_a_failed_group_is_the_failure_saying_so(session, run_folder):
    """A failure is never told as the quiet stop that followed it: the
    first group the build takes (BF at A1) lacks a slice and fails, the
    second is made, and the stop then ends the build as its fault."""
    next(run_folder.glob('custom0000_BF_TA1_Z1_*.tiff')).unlink()
    on_progress, hand = _stopping_at(lambda percent, detail: percent > 0)

    operation = hand(
        session.post_processing.start_build(
            run_folder, zproject=ZProject(), on_progress=on_progress
        )
    )
    with pytest.raises(PostProcessingFaultError) as failed:
        operation.result()

    assert failed.value.reason == 'post_processing_incomplete'
    assert 'The build was then stopped.' in str(failed.value), str(failed.value)
    assert len(failed.value.produced_paths) == 1


def _two_recordings():
    """An LED 0 and an LED 1 recording at one place: two videos' groups."""
    from tests.test_a_late_write_records_its_frame import _step

    steps = []
    for index, color in enumerate((LED0, LED1)):
        step = _step('P1', index, x=20.0, gain=1.0)
        step['channel'] = color
        step['Acquire'] = 'video'
        steps.append(step)
    return steps


@pytest.mark.slow
def test_a_video_stopped_mid_frames_keeps_the_video_before_it(tmp_path):
    """Stopped among the second video's frames: its unfinished file is gone,
    and the first video is kept, named and in the completed record."""
    from tests.test_a_late_write_records_its_frame import _protocol
    from tests.test_composite_run_e2e import headless_settings, open_composite_session

    settings = headless_settings(tmp_path)
    settings['video_recording_format'] = 'frames'
    # Past half the build is the second video, past its first frame.
    on_progress, hand = _stopping_at(lambda percent, detail: percent > 50)
    with open_composite_session(settings) as (session, runner):
        pending = runner.start_single_scan(
            protocol=_protocol(_two_recordings()), parent_dir=str(tmp_path / 'runs')
        )
        assert pending.result(timeout=60).status == 'completed'
        assert pending.files.result(timeout=60) is not None, "the run's files never finished"
        (record,) = (tmp_path / 'runs').rglob('protocol_record.tsv')
        folder = record.parent

        operation = hand(
            session.post_processing.start_build(folder, video=Video(), on_progress=on_progress)
        )
        with pytest.raises(PostProcessingStoppedError) as stopped:
            operation.result()

    (kept,) = stopped.value.produced_paths
    assert sorted(folder.rglob('*.mp4')) == [pathlib.Path(kept)]
    rows = ProtocolPostRecord.read_rows(folder / 'protocol_post_record.tsv')
    assert [pathlib.Path(folder, name) for name in rows['Filepath']] == [pathlib.Path(kept)]


def test_a_recordings_video_stopped_mid_frames_leaves_nothing(session, tmp_path):
    """A manual recording is one video: stopped among its frames, its
    unfinished file is gone and nothing is named."""
    from tests.test_issue_656_manual_video import _make_manual_folder

    folder = _make_manual_folder(session.scope, tmp_path, n_frames=4, include_hyperstack=False)
    on_progress, hand = _stopping_at(lambda percent, detail: percent > 0)

    operation = hand(
        session.post_processing.start_build(folder, video=Video(), on_progress=on_progress)
    )
    with pytest.raises(PostProcessingStoppedError) as stopped:
        operation.result()

    assert stopped.value.produced_paths == ()
    assert list(folder.glob('*.mp4')) == []


@pytest.mark.slow
def test_a_builds_rest_job_stopped_reads_stopped(session, run_folder):
    """``POST /api/v1/jobs/<id>/stop`` on a ``start_build`` job stops the
    build: the job reads ``stopped``, its error the stopped notice. The
    build waits behind another held on the lane, so the stop meets it
    before it starts."""
    from fastapi.testclient import TestClient

    from _lumascope.rest.app import build_app

    release = threading.Event()

    def hold(percent: float, detail: str | None = None) -> None:
        release.wait()

    ahead = session.post_processing.start_build(run_folder, zproject=ZProject(), on_progress=hold)
    try:
        # A REST client names the folder under the live folder.
        under_live = run_folder.relative_to(run_folder.parents[1]).as_posix()
        with TestClient(build_app(session)) as client:
            job = client.post(
                '/api/v1/post_processing/start_build',
                json={'folder': under_live, 'stitch': {}},
                headers={'Prefer': 'respond-async'},
            ).json()
            location = f'/api/v1/jobs/{job["id"]}'

            stopping = client.post(f'{location}/stop')
            assert stopping.status_code == 202, stopping.json()

            release.set()
            ended = client.get(location, headers={'Prefer': 'wait=30'}).json()
    finally:
        release.set()
    ahead.result()

    assert ended['status'] == 'stopped', ended
    assert (ended['error']['kind'], ended['error']['reason']) == ('notice', 'stopped'), ended


def _a_folder_whose_first_image_is_unreadable(tmp_path, run_folder):
    """Three images, the first by name one no reader can open."""
    folder = tmp_path / 'images'
    folder.mkdir()
    (folder / 'a_unreadable.tiff').write_bytes(b'not an image')
    for source in sorted(run_folder.glob('custom0000_BF_TA1_Z*.tiff'))[:2]:
        (folder / f'b_{source.name}').write_bytes(source.read_bytes())
    return folder


def test_an_enhance_stopped_after_a_failed_image_is_the_failure_saying_so(
    session, run_folder, tmp_path
):
    folder = _a_folder_whose_first_image_is_unreadable(tmp_path, run_folder)
    on_progress, hand = _stopping_at(lambda percent, detail: percent > 0)

    operation = hand(session.post_processing.start_enhance(folder, on_progress=on_progress))
    with pytest.raises(PostProcessingFaultError) as failed:
        operation.result()

    assert 'The enhance was then stopped.' in str(failed.value), str(failed.value)
    assert 'a_unreadable.tiff' in str(failed.value), str(failed.value)


def test_a_count_stopped_after_a_failed_image_is_the_failure_and_writes_nothing(
    session, run_folder, tmp_path
):
    folder = _a_folder_whose_first_image_is_unreadable(tmp_path, run_folder)
    on_progress, hand = _stopping_at(lambda percent, detail: percent > 0)
    method = session.post_processing.default_cell_count_method

    operation = hand(
        session.post_processing.start_count_cells(folder, method=method, on_progress=on_progress)
    )
    with pytest.raises(PostProcessingFaultError) as failed:
        operation.result()

    assert 'The count was then stopped' in str(failed.value), str(failed.value)
    assert failed.value.produced_paths == ()
    assert not list(folder.glob('results*.csv'))
