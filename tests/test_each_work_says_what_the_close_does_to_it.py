# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Each piece of live work says what the session's close does to it, and the close does that.

The exit question said one sentence for all of it, "Exiting stops a running
protocol or recording, keeping what it captured, and lets the rest finish",
false for a plugin's run (stopped), for images behind a dead save drive
(given up on) and for a plugin's processing not yet begun (skipped). Each
case here reads ``at_close`` with the work under way, closes the session,
and compares what became of the work with what it said.
"""

import concurrent.futures
import threading

import pytest

from _lumascope.modules.exceptions import PanelRunStoppedError
from _lumascope.modules.live_work import AtClose, LiveWork, SessionLifecycle, WorkItem, WorkKind
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.sequential_io_executor import IOTask
from tests.test_composite_run_e2e import headless_settings, open_composite_session
from tests.test_the_session_hosts_the_plugins import (
    _load,
    _one_scan_protocol,
    _plugin,
    _recording_processor,
)

WAIT_S = 30.0


@pytest.fixture
def hosted(tmp_path):
    with open_composite_session(headless_settings(tmp_path)) as (session, runner):
        yield session, runner


def _at_close(session):
    return {item.kind: item.at_close for item in session.live_work.work}


def _closing(session):
    """The close, begun on a thread of its own; returned once it has begun."""
    pool = concurrent.futures.ThreadPoolExecutor(1)
    begun = threading.Event()
    real = session._activity_claim.begin_closing
    session._activity_claim.begin_closing = lambda: (real(), begun.set())[0]
    closing = pool.submit(session.shutdown)
    pool.shutdown(wait=False)
    assert begun.wait(WAIT_S), 'the close never began'
    return closing


def _images(folder):
    return sorted(p.name for p in folder.rglob('*.tif*'))


@pytest.mark.parametrize(
    ('saving', 'said'), [(True, AtClose.STOPPED_KEPT), (False, AtClose.STOPPED)]
)
def test_a_stopped_run_keeps_its_images_only_when_it_saves_them(hosted, tmp_path, saving, said):
    session, runner = hosted
    session.set_channel_settings('BF', acquire='image')
    protocol = session.create_empty_protocol()
    for _ in range(40):
        session.add_step(protocol)
    # The second step begins once the first one's capture is over.
    begun = threading.Semaphore(0)
    run = runner.start_single_scan(
        protocol,
        parent_dir=str(tmp_path / 'runs'),
        enable_image_saving=saving,
        events=RunEvents(step_started=lambda _step: begun.release()),
    )
    for _ in range(2):
        assert begun.acquire(timeout=WAIT_S), 'the run never reached its second step'
    read = _at_close(session)[WorkKind.PROTOCOL]

    session.shutdown()

    outcome = run.result(timeout=WAIT_S)
    assert read == said
    assert (outcome.status, outcome.reason) == ('aborted', 'shutdown')
    assert bool(_images(tmp_path / 'runs')) is saving


def test_an_autofocus_is_stopped_and_claims_to_keep_nothing(hosted):
    session, runner = hosted
    run = runner.start_autofocus('BF')
    read = _at_close(session)[WorkKind.PROTOCOL]

    session.shutdown()

    assert read == AtClose.STOPPED
    assert run.result(timeout=WAIT_S).status == 'aborted'


def test_a_recording_is_stopped_and_its_file_kept(hosted, tmp_path, monkeypatch):
    session, _runner = hosted
    wrote = threading.Event()
    write = session.manual_recording._write_mp4_frame
    monkeypatch.setattr(
        session.manual_recording,
        '_write_mp4_frame',
        lambda *args, **kwargs: (write(*args, **kwargs), wrote.set())[0],
    )
    recording = session.manual_recording.start()
    assert wrote.wait(WAIT_S), 'no frame was written'
    read = _at_close(session)[WorkKind.RECORDING]

    session.shutdown()

    assert read == AtClose.STOPPED_KEPT
    assert recording.result(timeout=WAIT_S).end_reason == 'stopped'
    assert len(list(tmp_path.rglob('*.mp4'))) == 1


def test_a_recording_that_goes_live_during_the_close_is_stopped(hosted, monkeypatch):
    """Its set-up began before the close did, so the close finds it not yet recording."""
    import _lumascope.modules.manual_recording as manual_recording

    session, _runner = hosted
    setting_up, let_go = threading.Event(), threading.Event()
    wait_for_changes = manual_recording.wait_for_changes_in_force

    def held(*args, **kwargs):
        setting_up.set()
        let_go.wait(WAIT_S)
        return wait_for_changes(*args, **kwargs)

    monkeypatch.setattr(manual_recording, 'wait_for_changes_in_force', held)
    # The close's own wait turns, so the set-up is let go only once the close is waiting.
    waiting = threading.Event()
    live_work_of = type(session).live_work.fget

    def read(self):
        if session._activity_claim.lifecycle == SessionLifecycle.CLOSING:
            waiting.set()
        return live_work_of(self)

    monkeypatch.setattr(type(session), 'live_work', property(read))
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        starting = pool.submit(session.manual_recording.start)
        try:
            assert setting_up.wait(WAIT_S), 'the recording never began its set-up'
            said = _at_close(session)[WorkKind.RECORDING]
            closing = _closing(session)
            assert waiting.wait(WAIT_S), 'the close never waited'
        finally:
            let_go.set()
        recording = starting.result(timeout=WAIT_S)
        try:
            closing.result(timeout=WAIT_S)
        finally:
            session.manual_recording.stop()

    assert said == AtClose.STOPPED_KEPT
    assert recording.result(timeout=WAIT_S).end_reason == 'stopped'


def test_a_plugins_run_is_stopped(hosted):
    from tests.test_plugin_panel import _Held, _load as load_panels, _one_run_panel

    session, _runner = hosted
    run = _Held()

    def ends_at_its_stop(inputs):
        inputs.on_stop(lambda _closing: run.release.set())
        return run(inputs)

    started = load_panels(session, ('bench', _one_run_panel(ends_at_its_stop))).start_run(
        'bench', 'go', {}
    )
    assert run.started.wait(WAIT_S)
    read = _at_close(session)[WorkKind.PLUGIN_RUN]

    session.shutdown()

    assert read == AtClose.STOPPED
    with pytest.raises(PanelRunStoppedError):
        started.result(timeout=WAIT_S)


def test_a_runs_images_finish_until_their_write_is_stuck_and_then_are_given_up_on(
    hosted, tmp_path, monkeypatch
):
    from _lumascope.modules import protocol_image_writer
    from tests.test_a_runs_unwritten_images_are_counted_when_given_up import (
        _finish_one_run,
        _hold_saves,
    )

    session, runner = hosted
    release, started, _saved = _hold_saves(monkeypatch)
    files = concurrent.futures.Future()
    try:
        _finish_one_run(runner, tmp_path / 'runs', 'C1', RunEvents(files_written=files.set_result))
        assert started.acquire(timeout=WAIT_S)
        slow = _at_close(session)
        monkeypatch.setattr(protocol_image_writer, 'WRITE_STALL_FATAL_S', 0.0)
        stuck = _at_close(session)

        session.shutdown()
        written = files.result(timeout=WAIT_S)
    finally:
        release.set()

    assert slow == {WorkKind.RUN_FILES: AtClose.FINISHES}
    assert stuck == {WorkKind.RUN_FILES: AtClose.GIVEN_UP}
    assert written.status == 'incomplete'


def test_a_plugins_processing_is_skipped_until_it_begins_and_then_finishes(
    hosted, tmp_path, monkeypatch
):
    from tests.test_a_runs_unwritten_images_are_counted_when_given_up import _hold_saves

    session, runner = hosted
    begun, let_go = threading.Event(), threading.Event()
    record = _recording_processor()

    def held(*args):
        begun.set()
        let_go.wait(WAIT_S)
        return record(*args)

    _load(session, _plugin('stitchy', processor=held, auto_run=True))
    release, started, _saved = _hold_saves(monkeypatch)
    try:
        runner.start_protocol(
            protocol=_one_scan_protocol(), parent_dir=str(tmp_path / 'runs')
        ).result(timeout=WAIT_S)
        assert started.acquire(timeout=WAIT_S)
        waiting = _at_close(session)
        release.set()
        assert begun.wait(WAIT_S), 'the processor never began'
        running = _at_close(session)
        closing = _closing(session)
        let_go.set()
        closing.result(timeout=WAIT_S)
    finally:
        release.set()
        let_go.set()

    assert waiting == {
        WorkKind.RUN_FILES: AtClose.FINISHES,
        WorkKind.PLUGIN_PROCESSING: AtClose.SKIPPED,
    }
    assert running == {WorkKind.POST_PROCESSING: AtClose.FINISHES}
    assert len(record.calls) == 1


def test_a_plugins_processing_not_begun_at_the_close_is_never_run(hosted, tmp_path):
    session, runner = hosted
    processor = _recording_processor()
    _load(session, _plugin('stitchy', processor=processor, auto_run=True))
    ahead, let_go = threading.Event(), threading.Event()
    run = runner.start_protocol(protocol=_one_scan_protocol(), parent_dir=str(tmp_path / 'runs'))
    # A build ahead of the processors, so they wait in the lane's queue.
    build = session.post_processing.lane.submit(
        IOTask(action=lambda: (ahead.set(), let_go.wait(WAIT_S))), 'ahead'
    )
    try:
        run.files.result(timeout=WAIT_S)
        assert ahead.wait(WAIT_S)
        read = _at_close(session)
        closing = _closing(session)
        let_go.set()
        closing.result(timeout=WAIT_S)
        build.result(timeout=WAIT_S)
    finally:
        let_go.set()

    assert read == {
        WorkKind.POST_PROCESSING: AtClose.FINISHES,
        WorkKind.PLUGIN_PROCESSING: AtClose.SKIPPED,
    }
    assert processor.calls == []


def test_the_rest_finishes(hosted):
    """A diagnostic, a still and a build: the close returns only once each has ended by itself."""
    session, _runner = hosted
    building, let_go = threading.Event(), threading.Event()
    held = session._activity_claim.try_claim('diagnostic')
    session.manual_capture._in_flight.acquire()
    session.post_processing.lane.submit(
        IOTask(action=lambda: (building.set(), let_go.wait(WAIT_S))), 'build'
    )
    assert building.wait(WAIT_S)
    read = _at_close(session)
    closing = _closing(session)
    assert not closing.done()
    held.release()
    assert not closing.done()
    session.manual_capture._in_flight.release()
    assert not closing.done()
    let_go.set()
    closing.result(timeout=WAIT_S)

    assert read == {
        WorkKind.DIAGNOSTIC: AtClose.FINISHES,
        WorkKind.STILL: AtClose.FINISHES,
        WorkKind.POST_PROCESSING: AtClose.FINISHES,
    }


def test_the_exit_warning_says_each_piece_of_work_and_what_exiting_does_to_it():
    work = (
        WorkItem(WorkKind.PROTOCOL, 'Running the protocol', keeps_captures=True),
        WorkItem(WorkKind.PLUGIN_RUN, 'Running a plugin'),
        WorkItem(WorkKind.RUN_FILES, "Saving the run's images", left=3, stuck_write='a write'),
        WorkItem(WorkKind.PLUGIN_PROCESSING, "Plugins' post-processing waiting to start", left=1),
        WorkItem(WorkKind.POST_PROCESSING_QUEUED, 'Post-processing waiting to start', left=2),
    )

    assert LiveWork(work, SessionLifecycle.OPEN).exit_warning == (
        'LumaViewPro is still doing:\n'
        '- Running the protocol: exiting stops it and keeps what it captured\n'
        '- Running a plugin: exiting stops it\n'
        "- Saving the run's images (3 left): exiting gives up on the images not yet saved\n"
        "- Plugins' post-processing waiting to start (1 left): exiting skips it\n"
        '- Post-processing waiting to start (2 left): finishes before LumaViewPro closes'
    )
    assert LiveWork((), SessionLifecycle.OPEN).exit_warning == ''
