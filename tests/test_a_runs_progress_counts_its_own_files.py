# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A run's progress counts its own files still being written, and names a stuck write.

The contract (``RunProgress.files_left`` / ``files_stuck_write``): read from
the run's own writes, never a later run's; a count from the run's start
until every write has landed, then None; the stuck write named, as the live
work names it, from the moment it is stuck. A window over REST reads the
same fields, so the button that started a run shows its drain without
joining the live work to which run is the engine's last.
"""

import pathlib

import _lumascope.modules.sequenced_capture_runner as sequenced_capture_runner
from _lumascope.modules import live_work, wire_encoding
from tests.test_a_late_write_records_its_frame import _protocol, _step
from tests.test_a_runs_unwritten_images_are_counted_when_given_up import _hold_saves
from tests.test_composite_run_e2e import headless_settings, open_composite_session

WAIT_S = 30.0


def _finished_run(runner, run_parent, name):
    """A one-image scan, run to its end; its writes may still be going."""
    run = runner.start_single_scan(
        protocol=_protocol([_step(name, 0, x=20.0, gain=1.0)]),
        parent_dir=str(run_parent),
    )
    result = run.result(timeout=WAIT_S)
    assert result is not None and result.status == 'completed', result
    assert runner.session._sequenced_capture_runner.wait_for_run_idle(WAIT_S)
    return run


def _run_files(session):
    (item,) = [i for i in session.live_work.work if i.kind == live_work.WorkKind.RUN_FILES]
    return item


def test_a_finished_runs_drain_is_counted_until_its_files_land(tmp_path, monkeypatch):
    run_parent = tmp_path / 'runs'
    with open_composite_session(headless_settings(tmp_path)) as (session, runner):
        release, started, _real_save = _hold_saves(monkeypatch)
        try:
            run = _finished_run(runner, run_parent, 'C1')
            assert started.acquire(timeout=WAIT_S), 'the image save never started'
            draining = run.progress()
            work = _run_files(session)
            # Any write in flight is stuck past a zero threshold.
            monkeypatch.setattr(sequenced_capture_runner, 'WRITE_STALL_FATAL_S', 0.0)
            stuck = run.progress()
            wire = wire_encoding.encode(
                stuck, live_folder=pathlib.Path(tmp_path), handle=id, job=id
            )
        finally:
            release.set()
        files = run.files.result(timeout=WAIT_S)
        landed = run.progress()

    assert not draining.is_live
    assert draining.files_left is not None and draining.files_left >= 1, draining
    assert draining.files_left == work.left, 'the run and the live work count one drain'
    assert draining.files_stuck_write is None, 'a write in flight is not stuck until it is'
    assert stuck.files_stuck_write is not None and 'C1' in stuck.files_stuck_write, stuck
    assert (wire['files_left'], wire['files_stuck_write']) == (
        stuck.files_left,
        stuck.files_stuck_write,
    ), 'REST reads the same two fields'
    assert files.status == 'written', files
    assert (landed.files_left, landed.files_stuck_write) == (None, None)


def test_a_finished_run_counts_its_own_files_not_the_next_runs(tmp_path, monkeypatch):
    run_parent = tmp_path / 'runs'
    with open_composite_session(headless_settings(tmp_path)) as (_session, runner):
        first = _finished_run(runner, run_parent, 'C1')
        assert first.files.result(timeout=WAIT_S).status == 'written'
        release, started, _real_save = _hold_saves(monkeypatch)
        try:
            second = _finished_run(runner, run_parent, 'C2')
            assert started.acquire(timeout=WAIT_S), "the second run's save never started"
            first_now, second_now = first.progress(), second.progress()
        finally:
            release.set()
        second.files.result(timeout=WAIT_S)

    assert first_now.files_left is None, "the first run's files are on disk"
    assert second_now.files_left is not None and second_now.files_left >= 1, second_now
