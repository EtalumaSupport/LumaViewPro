# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Closing a session finishes what it is doing, then tears down, for every host.

``shutdown`` tore down without ending or waiting for the session's work,
and the GUI ended some of it itself before calling it, so every other host
-- a script, the headless REST server -- got a close that cut its files
(the close probes, at the plan's pin): a live recording left a 48-byte MP4
(F1); a live run's complete images were recorded ``write_batch_abandoned``
(F2); a run started on another thread during the close stayed live for ever
(F3); a post-processing build and a run's post-run build kept writing after
it returned (F4, F5); two closes both tore down (F6). Each case is run here
through ``shutdown`` alone, as a script or the REST server calls it.
"""

import pathlib
import threading
import time

import pytest

from _lumascope.modules.cell_count_method import CellCountMethod
from _lumascope.modules.exceptions import (
    HardwareCommandRefusedError,
    PluginProcessorSkippedError,
    PostProcessingOperation,
    SessionClosingError,
)
from _lumascope.modules.live_work import SessionLifecycle
from _lumascope.modules.post_processing_api import BuildResult

SETTLE_S = 30.0


def _session(tmp_path, model='LS850'):
    from _lumascope.modules.scope_session import ScopeSession
    from tests.scope_fakes import home_sim_scope
    from tests.settings_fixtures import complete_settings
    from tests.test_a_run_needs_every_axis_position import _settings

    session = ScopeSession.create(
        complete_settings(**_settings(tmp_path), microscope=model), simulate=True
    )
    home_sim_scope(session.scope)
    return session


@pytest.fixture
def sim_session(tmp_path):
    session = _session(tmp_path)
    try:
        yield session
    finally:
        session.shutdown()


def _one_step_protocol(session):
    session.set_channel_settings('BF', acquire='image')
    return session.new_protocol(duration_s=0, period_s=0)


@pytest.mark.slow
def test_a_live_recording_is_stopped_and_its_file_finished(sim_session, tmp_path):
    recording = sim_session.manual_recording
    write = recording._write_mp4_frame
    recording._write_mp4_frame = lambda *a, **k: (time.sleep(0.05), write(*a, **k))[1]
    recording.start()
    time.sleep(2.0)
    assert sim_session.manual_recording.pending_writes > 0, 'no backlog for the close to finish'

    sim_session.shutdown()

    assert not recording.is_busy
    videos = sorted(tmp_path.rglob('*.mp4'))
    assert len(videos) == 1, videos
    data = videos[0].read_bytes()
    assert b'moov' in data, 'the MP4 was cut before its index was written'
    assert (videos[0].parent / f'{videos[0].stem}_manifest.json').exists(), 'no manifest'


@pytest.mark.slow
def test_a_live_runs_captured_images_are_written_not_called_incomplete(sim_session, tmp_path):
    protocol = sim_session.create_empty_protocol()
    sim_session.set_channel_settings('BF', acquire='image')
    for _ in range(40):
        sim_session.add_step(protocol)
    run = sim_session.protocol_runner.start_single_scan(protocol, parent_dir=str(tmp_path / 'runs'))
    time.sleep(1.0)

    sim_session.shutdown()

    outcome = run.result(timeout=SETTLE_S)
    assert (outcome.status, outcome.reason) == ('aborted', 'shutdown')
    files = run.files.result(timeout=SETTLE_S)
    assert files.not_written_reason != 'write_batch_abandoned', files
    assert files.written == outcome.captures.captured, files


def _race_a_start_against_the_close(session, close_delay_s):
    protocol = _one_step_protocol(session)
    runner = session.protocol_runner
    go = threading.Barrier(2)
    box = {}

    def starter():
        go.wait()
        try:
            box['run'] = runner.start_single_scan(protocol)
        except Exception as refused:
            box['refused'] = refused

    def closer():
        go.wait()
        time.sleep(close_delay_s)
        session.shutdown()

    threads = [threading.Thread(target=starter), threading.Thread(target=closer)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(SETTLE_S)
    return box


def test_a_run_started_while_the_close_runs_is_never_left_live(tmp_path):
    for trial in range(10):
        session = _session(tmp_path / f'trial{trial}')
        box = _race_a_start_against_the_close(session, 0.002 * (trial % 3))

        assert session._activity_claim.holder is None, f'trial {trial}: the scope is still held'
        assert not session._sequenced_capture_runner.run_live, f'trial {trial}: a run is live'
        if 'run' in box:
            assert box['run'].result(timeout=SETTLE_S) is not None


def test_two_closes_at_once_tear_down_once(tmp_path):
    session = _session(tmp_path)
    teardowns = []
    real = session.executor_bundle.shutdown
    session.executor_bundle.shutdown = lambda: (teardowns.append(1), real())[1]
    go = threading.Barrier(2)
    returned = []

    def closer():
        go.wait()
        session.shutdown()
        returned.append(session.live_work.lifecycle == SessionLifecycle.CLOSED)

    threads = [threading.Thread(target=closer) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(SETTLE_S)

    assert teardowns == [1]
    assert returned == [True, True], 'each close returned only once the session was closed'


def test_a_runs_post_run_build_ends_before_the_close_returns(sim_session, tmp_path):
    built = threading.Event()

    def written():
        # The run's images take a while to land; the build waits for them.
        time.sleep(0.5)
        built.set()

    sim_session.post_processing.run_hyperstack(
        tmp_path,
        save_encoding='8bit',
        channel_colors=sim_session.channel_colors,
        written=written,
        stills=True,
        recordings=False,
    )

    sim_session.shutdown()

    assert built.is_set(), 'the close returned while the post-run build still ran'


@pytest.mark.slow
def test_a_running_and_a_queued_build_both_finish(sim_session, tmp_path):
    post = sim_session.post_processing
    results = {}

    def slow(folder, *, on_progress):
        time.sleep(0.5)
        return BuildResult(
            message=f'built {pathlib.Path(folder).name}',
            output_folder=pathlib.Path(folder),
            artifact_paths=(),
            degraded_outputs=(),
            excluded_inputs=(),
        )

    def build(name):
        # The lane refuses a folder that is not there, so each build gets one.
        folder = tmp_path / name
        folder.mkdir()
        results[name] = post._run(
            slow,
            'stitch',
            folder,
            operation=PostProcessingOperation.STITCH,
            writes_beside=False,
            saved_in=lambda result: None,
        ).message

    threads = [threading.Thread(target=build, args=(name,)) for name in ('a', 'b')]
    threads[0].start()
    time.sleep(0.1)
    threads[1].start()
    time.sleep(0.1)

    sim_session.shutdown()

    assert results == {'a': 'built a', 'b': 'built b'}
    for thread in threads:
        thread.join(SETTLE_S)


def test_a_scripts_logs_zip_is_waited_for(sim_session, monkeypatch, tmp_path):
    from _lumascope.modules.tech_support_report import TechSupportReport

    started = threading.Event()
    finished = threading.Event()

    def slow_zip(self, callback=None, output_dir=None):
        started.set()
        time.sleep(0.5)
        finished.set()
        return str(tmp_path / 'logs.zip')

    monkeypatch.setattr(TechSupportReport, 'generate_logs_only', slow_zip)
    script = threading.Thread(target=sim_session.make_logs_zip, kwargs={'output_dir': tmp_path})
    script.start()
    assert started.wait(SETTLE_S)

    sim_session.shutdown()

    assert finished.is_set(), 'the close returned while the logs zip was still being written'
    script.join(SETTLE_S)


@pytest.mark.slow
def test_discard_ends_the_wait_on_a_recordings_frames(sim_session, tmp_path):
    recording = sim_session.manual_recording
    write = recording._write_mp4_frame
    recording._write_mp4_frame = lambda *a, **k: (time.sleep(0.2), write(*a, **k))[1]
    recording.start()
    time.sleep(2.0)
    closed = threading.Event()
    closer = threading.Thread(target=lambda: (sim_session.shutdown(), closed.set()))
    closer.start()
    time.sleep(0.5)
    assert not closed.is_set(), 'nothing was left for the close to wait on'

    sim_session.discard_pending_video()

    assert closed.wait(SETTLE_S), 'Discard did not end the wait'
    videos = sorted(tmp_path.rglob('*.mp4'))
    assert len(videos) == 1 and b'moov' in videos[0].read_bytes()


def test_a_runs_processor_skipped_by_the_unload_is_reported(monkeypatch):
    from unittest.mock import MagicMock

    from _lumascope.modules.notification_center import notifications
    from _lumascope.modules.plugins import PluginRegistry

    reported = []
    monkeypatch.setattr(notifications, 'report_outcome', lambda ex, **kw: reported.append(ex))
    registry = PluginRegistry(object())  # a stand-in by design: no scope member is reached
    registry._track('stitcher', MagicMock(unregister=lambda host: None))
    spec = MagicMock(auto_run_on_protocol_complete=True)
    spec.name = 'stitcher'
    processor = MagicMock()
    registry.post_processing.handlers = MagicMock(return_value=[(spec, processor)])

    registry.unload(host=None)
    registry.run_protocol_complete_processors(
        input_dir='/runs/plate1',
        manifest={'protocol_name': 'plate1'},
        files='written',
    )

    processor.assert_not_called()
    assert len(reported) == 1 and isinstance(reported[0], PluginProcessorSkippedError)
    assert reported[0].plugin_name == 'stitcher' and reported[0].run == 'plate1'


def test_after_the_close_nothing_new_takes_the_scope_for_good(tmp_path):
    """The close's refusal outlasts it: a finished session never lets an
    activity take the scope again."""
    session = _session(tmp_path)
    session.shutdown()

    assert session.live_work.lifecycle == SessionLifecycle.CLOSED
    with pytest.raises(SessionClosingError) as refused:
        session.scope.motion.home('Z')
    assert (refused.value.reason, refused.value.activity) == ('session_closing', 'home')


def test_after_the_close_a_start_form_is_refused_at_its_call(tmp_path):
    """Each start form puts its work on a session lane, so once the close has
    run it is refused at the call and starts nothing, never handed back as
    an operation that fails later. A turret move is refused as its waiting
    form is: the close disconnected the scope. Selecting an objective writes
    a setting, refused as every write is once the session has closed."""
    session = _session(tmp_path, model='LS850T')
    session.assign_turret_objective(2, '4x Oly')
    session.shutdown()
    starts = {
        'start_move_turret': lambda: session.scope.motion.start_move_turret(2),
        'start_select_objective': lambda: session.start_select_objective('4x Oly'),
        'start_make_logs_zip': lambda: session.start_make_logs_zip(output_dir=tmp_path / 'o'),
        'start_make_support_report': lambda: session.start_make_support_report(
            output_dir=tmp_path / 'o'
        ),
        'start_enhance': lambda: session.post_processing.start_enhance(tmp_path / 'a.tif'),
        'start_build': lambda: session.post_processing.start_build(tmp_path, composite=True),
        'start_count_cells': lambda: session.post_processing.start_count_cells(
            tmp_path, method=CellCountMethod()
        ),
    }

    answered = {}
    for name, start in starts.items():
        try:
            answered[name] = start()
        except (SessionClosingError, HardwareCommandRefusedError) as refused:
            answered[name] = refused.reason

    assert answered == {
        **dict.fromkeys(starts, 'session_closing'),
        'start_move_turret': 'scope_disconnected',
    }


def test_a_run_that_passed_its_checks_before_the_close_finished_is_refused_when_it_takes_the_scope(
    tmp_path,
):
    """prepare() found the scope connected; the close then finished, and the
    claim taken last must refuse the run, or it holds a closed session's
    scope for ever with no outcome (a run started at the close's instant,
    1 in 100 under load)."""
    session = _session(tmp_path)
    protocol = _one_step_protocol(session)
    runner = session._sequenced_capture_runner
    prepare = runner.prepare

    # a stand-in by design: it places the close's end in the window between
    # a run's checks and its taking of the scope, which a race finds rarely.
    def prepared_then_the_close_finishes(**kwargs):
        plan = prepare(**kwargs)
        session.shutdown()
        return plan

    runner.prepare = prepared_then_the_close_finishes

    with pytest.raises(SessionClosingError) as refused:
        session.protocol_runner.start_single_scan(protocol)

    assert (refused.value.reason, refused.value.activity) == ('session_closing', 'protocol')
    assert session._activity_claim.holder is None
    assert not runner.run_live


@pytest.mark.slow
def test_a_close_waits_for_a_composites_run_ended_handler(tmp_path):
    """The merge has answered, and what its answer set off is still going:
    the close returns once the handler has, not before."""
    from _lumascope.modules.run_events import RunEvents

    session = _session(tmp_path)
    for channel in ('BF', 'Ex488'):
        session.set_channel_settings(channel, acquire='image')
    handling, release, closed = threading.Event(), threading.Event(), threading.Event()
    closed_meanwhile = []

    def handler(_ended):
        handling.set()
        release.wait(SETTLE_S)
        # Long enough for a close that does not wait to return.
        closed_meanwhile.append(closed.wait(0.5))

    def close():
        session.shutdown()
        closed.set()

    session.protocol_runner.start_composite(events=RunEvents(run_ended=handler))
    assert handling.wait(SETTLE_S), 'the composite never ended'
    closer = threading.Thread(target=close)
    closer.start()
    release.set()
    closer.join(SETTLE_S)

    assert not closer.is_alive(), 'the close never returned'
    assert closed_meanwhile == [False]


def test_a_close_from_run_ended_with_no_dispatcher_completes(tmp_path):
    """With no UI dispatcher, ``run_ended`` runs on the thread that sends it,
    which a script's or the REST server's handler may close the session
    from; the close must not wait on, or join, the thread it runs on."""
    from _lumascope.modules.run_events import RunEvents

    session = _session(tmp_path)
    protocol = session.create_empty_protocol()
    session.set_channel_settings('BF', acquire='image')
    session.add_step(protocol)
    closed, failed, took, ran_on = threading.Event(), [], [], []

    def close_the_session(*_args):
        ran_on.append(threading.current_thread())
        began = time.monotonic()
        try:
            session.shutdown()
        except Exception as ex:
            failed.append(ex)
        took.append(time.monotonic() - began)
        closed.set()

    session.protocol_runner.start_single_scan(
        protocol,
        parent_dir=str(tmp_path / 'runs'),
        events=RunEvents(run_ended=close_the_session),
    )

    assert closed.wait(SETTLE_S), 'the close from run_ended did not return'
    assert failed == [], failed
    assert session.live_work.lifecycle == SessionLifecycle.CLOSED
    assert took[0] < 2.0, f'the close from run_ended took {took[0]:.1f} s'
    ran_on[0].join(SETTLE_S)
    assert not ran_on[0].is_alive(), 'the thread the close ran on never ended'
