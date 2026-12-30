# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What a session is still doing is one read, from every place work runs.

A close has to wait for all of the session's work, and a closing host has
to show it; the work runs in seven places (the claim; a recording's and a
run's video finish; a finished run's image writes; its post-run builds;
post-processing builds; reports; a still), and before ``live_work`` only
some of them were readable at all -- a run's post-run builds and every
post-processing build were not, so a close returned while they still
wrote. Each source is put into its working state here and read back
through the one record, with its count or progress, and gone once it ends.
"""

import contextlib
import pathlib
import concurrent.futures
import threading
from unittest.mock import MagicMock

import pytest

from _lumascope.modules import live_work
from _lumascope.modules.exceptions import ArgumentRefusedError, PostProcessingOperation
from _lumascope.modules.live_work import SessionLifecycle
from _lumascope.modules.post_processing_api import BuildResult
from _lumascope.modules.sequential_io_executor import IOTask

SETTLE_S = 10.0


@pytest.fixture
def sim_session(tmp_path):
    from _lumascope.modules.scope_session import ScopeSession
    from tests.scope_fakes import home_sim_scope
    from tests.settings_fixtures import complete_settings
    from tests.test_a_run_needs_every_axis_position import _settings

    session = ScopeSession.create(complete_settings(**_settings(tmp_path)), simulate=True)
    try:
        home_sim_scope(session.scope)
        yield session
    finally:
        session.shutdown()


def _kinds(session):
    return [item.kind for item in session.live_work.work]


def _item(session, kind):
    items = [item for item in session.live_work.work if item.kind == kind]
    assert len(items) == 1, f'expected one {kind!r} item, read {session.live_work.work}'
    return items[0]


def test_an_idle_session_is_doing_nothing_and_says_closed_once_shut_down(sim_session):
    assert sim_session.live_work.work == ()
    assert sim_session.live_work.lifecycle == SessionLifecycle.OPEN

    sim_session.shutdown()

    assert sim_session.live_work.lifecycle == SessionLifecycle.CLOSED


def test_what_holds_the_scope_is_named_as_a_status(sim_session):
    """A holder is named as what is being done, not as a refusal's sentence opens ('A diagnostic')."""
    held = sim_session._activity_claim.try_claim('diagnostic')
    try:
        item = _item(sim_session, live_work.WorkKind.DIAGNOSTIC)
        assert item.name == 'Running a diagnostic'
        assert type(item.kind) is live_work.WorkKind
    finally:
        held.release()
    assert sim_session.live_work.work == ()


def test_a_work_item_is_of_a_kind_of_the_set():
    assert type(live_work.WorkItem('run_files', "A run's images").kind) is live_work.WorkKind
    with pytest.raises(ArgumentRefusedError) as refused:
        live_work.WorkItem('nap', 'A nap')
    assert (refused.value.reason, refused.value.argument) == ('not_offered', 'WorkItem.kind')


def test_a_work_items_text_is_its_name_then_its_first_figure_unpadded():
    """``WorkItem.text``: seconds (of a length) before a percent, a percent
    before a count left, the name alone with none; so a recording step that
    also reports progress shows its seconds, never a percent."""
    kind = live_work.WorkKind.PROTOCOL
    items = [
        live_work.WorkItem(kind, 'Recording', elapsed_s=0.04),
        live_work.WorkItem(kind, 'A video step', elapsed_s=12.34, total_s=30, progress_pct=41),
        live_work.WorkItem(kind, 'A build', progress_pct=42.4, left=3),
        live_work.WorkItem(kind, "A run's images", left=3),
        live_work.WorkItem(kind, 'Running the protocol'),
    ]

    assert [item.text for item in items] == [
        'Recording (0.0s)',
        'A video step (12.3s of 30s)',
        'A build (42%)',
        "A run's images (3 left)",
        'Running the protocol',
    ]


def test_the_records_lifecycle_is_of_the_set():
    """The close state is one of three: no record holds a state outside them."""
    with pytest.raises(ArgumentRefusedError) as refused:
        live_work.LiveWork(work=(), lifecycle='nap')
    assert (refused.value.reason, refused.value.argument) == ('not_offered', 'LiveWork.lifecycle')


def test_a_run_lent_a_diagnostics_claim_is_named_beside_it(sim_session):
    from tests.protocol_drives import run_identity

    held = sim_session._activity_claim.try_claim('diagnostic')
    try:
        run = held.lend().try_claim('protocol', run=run_identity())
        try:
            work = sim_session.live_work.work
        finally:
            run.release()
        after = _kinds(sim_session)
    finally:
        held.release()

    assert [item.kind for item in work] == [
        live_work.WorkKind.DIAGNOSTIC,
        live_work.WorkKind.PROTOCOL,
    ]
    assert work[1].name == 'Running a scan'
    assert after == [live_work.WorkKind.DIAGNOSTIC]


def test_each_kind_of_run_is_named_by_what_it_does(sim_session):
    """Every run kind holding the scope reads as its status, from the run's own mode."""
    from _lumascope.modules.protocol_state_machine import SequencedCaptureRunMode as Mode
    from tests.protocol_drives import run_identity

    expected = {
        Mode.FULL_PROTOCOL: 'Running the protocol',
        Mode.SINGLE_SCAN: 'Running a scan',
        Mode.SINGLE_ZSTACK: 'Running a Z-stack',
        Mode.SINGLE_AUTOFOCUS: 'Autofocusing',
        Mode.SINGLE_AUTOFOCUS_SCAN: 'Autofocusing all steps',
        Mode.SINGLE_COMPOSITE: 'Capturing a composite',
    }
    read = {}
    for mode in Mode:
        held = sim_session._activity_claim.try_claim('protocol', run=run_identity(mode=mode))
        try:
            read[mode] = _item(sim_session, live_work.WorkKind.PROTOCOL).name
        finally:
            held.release()

    assert read == expected


def test_a_recording_holding_the_scope_is_named_by_where_it_has_got(sim_session):
    """A recording holds the scope from the press through its set-up, while
    it records, and while the frames it took drain after Stop.

    Before its first frame and while its frames drain it is not recording,
    so it says where it is rather than a recording's 0.0 s (the line read
    "A recording (0.0s) | A recording's file (119 left)" after a Stop).
    """
    held = sim_session._activity_claim.try_claim('recording')
    read = {}
    try:
        for recording, draining in ((False, False), (True, False), (False, True)):
            # A stand-in by design: the simulator cannot yet hold a
            # recording's set-up or its drain open, as the counting tests below.
            sim_session.manual_recording._engine = MagicMock(
                is_recording=recording, is_draining=draining, pending_writes=0
            )
            item = _item(sim_session, live_work.WorkKind.RECORDING)
            read[(recording, draining)] = (item.name, item.elapsed_s is not None)
    finally:
        sim_session.manual_recording._engine = None
        held.release()

    assert read == {
        (False, False): ('Starting the recording', False),
        (True, False): ('Recording', True),
        (False, True): ('Stopping the recording', False),
    }


def test_a_run_unwinding_after_its_claim_is_still_work(sim_session, monkeypatch):
    from _lumascope.modules.protocol_state_machine import ProtocolState

    monkeypatch.setattr(sim_session._sequenced_capture_runner, '_state', ProtocolState.COMPLETING)
    assert _kinds(sim_session) == [live_work.WorkKind.PROTOCOL]


def test_a_recordings_finish_counts_its_frames_down(sim_session):
    engine = MagicMock(is_recording=False, is_draining=True, pending_writes=5)
    sim_session.manual_recording._engine = engine
    try:
        assert _item(sim_session, live_work.WorkKind.RECORDING_FINISH).left == 5
        engine.pending_writes = 2
        assert _item(sim_session, live_work.WorkKind.RECORDING_FINISH).left == 2
    finally:
        sim_session.manual_recording._engine = None


def test_a_live_recording_is_its_claim_not_its_finish(sim_session):
    held = sim_session._activity_claim.try_claim('recording')
    sim_session.manual_recording._engine = MagicMock(is_recording=True, is_draining=False)
    try:
        assert _kinds(sim_session) == [live_work.WorkKind.RECORDING]
    finally:
        sim_session.manual_recording._engine = None
        held.release()


def test_a_runs_video_finish_counts_its_frames(sim_session, monkeypatch):
    writer = MagicMock(video_busy=True, video_draining=True, video_pending_writes=7)
    monkeypatch.setattr(sim_session._sequenced_capture_runner, '_image_writer', writer)
    assert _item(sim_session, live_work.WorkKind.RUN_VIDEO_FINISH).left == 7


def test_only_the_video_finishes_are_discardable(sim_session, monkeypatch):
    """The discard drops a recording's file and a run's video frames, and
    those two items alone say so, so a host offers the discard only while
    there is something for it to drop."""
    held = sim_session._activity_claim.try_claim('diagnostic')
    # Stand-ins by design: the simulator cannot yet hold a recording's or a
    # run's video drain open, as the counting tests above.
    sim_session.manual_recording._engine = MagicMock(
        is_recording=False, is_draining=True, pending_writes=3
    )
    writer = MagicMock(video_busy=True, video_draining=True, video_pending_writes=4)
    monkeypatch.setattr(sim_session._sequenced_capture_runner, '_image_writer', writer)
    try:
        work = sim_session.live_work.work
        assert {item.kind: item.discardable for item in work} == {
            live_work.WorkKind.DIAGNOSTIC: False,
            live_work.WorkKind.RECORDING_FINISH: True,
            live_work.WorkKind.RUN_VIDEO_FINISH: True,
        }
    finally:
        sim_session.manual_recording._engine = None
        held.release()


def test_a_finish_past_its_drain_is_listed_with_nothing_left_to_discard(sim_session, monkeypatch):
    """A recording closing its file or building its stack, and a run's video
    step finishing, are still work the close waits on, but have no frames
    left, so they say none and offer no discard (a discard offered then
    dropped nothing and stopped nothing, bundle 'logs-LVP wont close')."""
    # Stand-ins by design: the simulator cannot yet hold a recording's or a
    # run's video finish open past its drain.
    sim_session.manual_recording._engine = MagicMock(
        is_recording=False, is_draining=False, pending_writes=0
    )
    monkeypatch.setattr(sim_session.manual_recording, '_finishing', True)
    writer = MagicMock(video_busy=True, video_draining=False, video_pending_writes=0)
    monkeypatch.setattr(sim_session._sequenced_capture_runner, '_image_writer', writer)
    try:
        work = {item.kind: item for item in sim_session.live_work.work}
    finally:
        sim_session.manual_recording._engine = None

    said = {
        kind: (item.name, item.left, item.discardable)
        for kind, item in work.items()
        if kind in (live_work.WorkKind.RECORDING_FINISH, live_work.WorkKind.RUN_VIDEO_FINISH)
    }
    assert said == {
        live_work.WorkKind.RECORDING_FINISH: ('Finishing the recording', None, False),
        live_work.WorkKind.RUN_VIDEO_FINISH: ("Finishing the run's video", None, False),
    }


def test_a_manual_recording_says_how_long_it_has_recorded(sim_session):
    recording = sim_session.manual_recording.start()
    try:
        item = _item(sim_session, live_work.WorkKind.RECORDING)
    finally:
        sim_session.manual_recording.stop()
        recording.result(timeout=SETTLE_S)

    assert item.elapsed_s is not None and item.elapsed_s >= 0, item
    assert item.total_s is None, 'a manual recording records until it is stopped'


def test_a_runs_recording_step_says_how_long_it_has_recorded_of_its_length(
    sim_session, monkeypatch
):
    from types import SimpleNamespace

    from tests.protocol_drives import run_identity

    # Stand-ins by design: the subject is the session's reading of the step
    # in flight, which the run's own video tests record for real.
    step = SimpleNamespace(elapsed_s=3.0, total_s=10.0)
    writer = MagicMock(video_busy=False, recording_video_step=step)
    monkeypatch.setattr(sim_session._sequenced_capture_runner, '_image_writer', writer)
    held = sim_session._activity_claim.try_claim('protocol', run=run_identity())
    try:
        item = _item(sim_session, live_work.WorkKind.PROTOCOL)
    finally:
        held.release()

    assert (item.elapsed_s, item.total_s) == (3.0, 10.0)


@pytest.mark.slow
def test_a_runs_video_step_is_read_while_it_records(tmp_path):
    """A real run's video step, read from inside its recording: the run's item
    carries the step's seconds so far and its length."""
    from _lumascope.modules.run_events import RunEvents, VideoPhase
    from tests.test_composite_run_e2e import headless_settings, open_composite_session
    from tests.test_what_a_run_keeps_is_bounded_by_its_protocol import _protocol, _run, _videos

    read = []
    with open_composite_session(headless_settings(tmp_path)) as (session, runner):

        def video_progress(progress):
            # Delivered on the run's thread from inside the recording.
            if progress.phase == VideoPhase.RECORDING and not read:
                read.append(_item(session, live_work.WorkKind.PROTOCOL))

        outcome = _run(
            runner, tmp_path, _protocol(_videos(1), 1), RunEvents(video_progress=video_progress)
        )

    assert outcome.status == 'completed', outcome
    (item,) = read
    assert item.elapsed_s is not None and item.elapsed_s >= 0, item
    assert item.total_s == 0.4, item


def test_a_finished_runs_images_count_down(sim_session):
    from _lumascope.modules.protocol_image_writer import RunWriteBatch

    gate = threading.Event()
    batch = RunWriteBatch(sim_session.file_io_executor)
    for _ in range(3):
        batch.submit(lambda: gate.wait(SETTLE_S), {}, what='an image', pace_until=None)
    sim_session._sequenced_capture_runner._write_batch = batch
    batch.close()
    try:
        assert _item(sim_session, live_work.WorkKind.RUN_FILES).left == 3
    finally:
        gate.set()
    assert batch.wait_complete(SETTLE_S), 'the images never landed'
    assert live_work.WorkKind.RUN_FILES not in _kinds(sim_session)


def test_a_runs_hyperstack_is_post_processing_work_until_it_ends(sim_session, tmp_path):
    # A run's own build is the lane's work, named as the lane's: there is no
    # second kind of work for a build a run asked for.
    started, gate = threading.Event(), threading.Event()

    def written():
        started.set()
        gate.wait(SETTLE_S)

    build = sim_session.post_processing.run_hyperstack(
        tmp_path,
        save_encoding='8bit',
        channel_colors=sim_session.channel_colors,
        written=written,
        stills=True,
        recordings=False,
    )
    assert started.wait(SETTLE_S), 'the lane never began the build'
    assert (
        _item(sim_session, live_work.WorkKind.POST_PROCESSING).name
        == f"Building a run's hyperstacks in {tmp_path.name}"
    )
    gate.set()
    concurrent.futures.wait([build], SETTLE_S)
    assert build.done()
    assert sim_session.live_work.work == ()


def test_a_build_reports_its_progress_and_the_builds_behind_it_wait(sim_session, tmp_path):
    post = sim_session.post_processing
    # The lane refuses a folder that is not there.
    folder_a = tmp_path / 'folder-a'
    folder_a.mkdir()
    said, go_on, finish = threading.Event(), threading.Event(), threading.Event()
    said_sixty = threading.Event()
    seen_by_caller = []
    answers = {}

    def built(folder):
        return BuildResult(
            message='built',
            output_folder=pathlib.Path(folder),
            artifact_paths=(),
            degraded_outputs=(),
            excluded_inputs=(),
        )

    def slow_build(folder, *, on_progress):
        on_progress(10, 'Image 1 of 10')
        said.set()
        go_on.wait(SETTLE_S)
        on_progress(60, 'Image 6 of 10')
        said_sixty.set()
        finish.wait(SETTLE_S)
        return built(folder)

    first = threading.Thread(
        target=lambda: answers.__setitem__(
            'stitch',
            post._run(
                slow_build,
                'stitch',
                folder_a,
                operation=PostProcessingOperation.STITCH,
                writes_beside=False,
                saved_in=lambda result: None,
                on_progress=lambda p, d: seen_by_caller.append(p),
            ),
        )
    )
    first.start()
    assert said.wait(SETTLE_S)
    # A build behind it: submit returns once the task is on the lane, so the
    # read after it finds it waiting, whoever queued it.
    behind = sim_session.post_processing.lane.submit(IOTask(action=lambda: None), 'queued build')

    running = _item(sim_session, live_work.WorkKind.POST_PROCESSING)
    # A person's words and the folder's own name, never a member or a path.
    assert running.name == f'Stitching in {folder_a.name}'
    assert running.progress_pct == 10
    assert _item(sim_session, live_work.WorkKind.POST_PROCESSING_QUEUED).left == 1

    go_on.set()
    # The build's own report has returned, so the lane has recorded it.
    assert said_sixty.wait(SETTLE_S), 'the build never reported 60'
    assert _item(sim_session, live_work.WorkKind.POST_PROCESSING).progress_pct == 60
    finish.set()
    first.join(SETTLE_S)
    behind.result(SETTLE_S)

    assert seen_by_caller == [10, 60], "the caller's own progress callback is still called"
    # The build answered its caller: one that raised on the lane has no answer.
    assert answers == {'stitch': built(folder_a)}
    assert sim_session.live_work.work == ()


def test_a_protocols_processors_on_the_lane_are_named_without_progress(sim_session):
    gate, started = threading.Event(), threading.Event()
    lane = sim_session.post_processing.lane

    def processors():
        started.set()
        gate.wait(SETTLE_S)

    waiter = lane.submit(IOTask(action=processors), 'processors')
    try:
        assert started.wait(SETTLE_S), 'the processors never started'
        assert live_work.WorkKind.POST_PROCESSING in _kinds(sim_session)
        item = _item(sim_session, live_work.WorkKind.POST_PROCESSING)
        assert item.name == "Post-processing the protocol's images"
        assert item.progress_pct is None
    finally:
        gate.set()
    waiter.result(SETTLE_S)


def test_a_scripts_logs_zip_is_seen_on_its_own_thread(sim_session, monkeypatch, tmp_path):
    from _lumascope.modules.tech_support_report import TechSupportReport

    started, gate = threading.Event(), threading.Event()

    def slow_zip(self, callback=None, output_dir=None):
        started.set()
        gate.wait(SETTLE_S)
        return str(tmp_path / 'logs.zip')

    monkeypatch.setattr(TechSupportReport, 'generate_logs_only', slow_zip)
    script = threading.Thread(target=sim_session.make_logs_zip, kwargs={'output_dir': tmp_path})
    script.start()
    assert started.wait(SETTLE_S)
    try:
        assert _item(sim_session, live_work.WorkKind.LOGS_ZIP).name == 'Writing a logs zip'
    finally:
        gate.set()
    script.join(SETTLE_S)
    assert sim_session.live_work.work == ()


def test_a_still_being_saved_is_work(sim_session):
    sim_session.manual_capture._in_flight.acquire()
    try:
        assert _kinds(sim_session) == [live_work.WorkKind.STILL]
    finally:
        sim_session.manual_capture._in_flight.release()


def _still_read_at_each_summed_frame(session, also=None):
    """The session's still item as read when the grab starts and after each frame its sum keeps, on the lane.

    The real lane capture, observed: its own per-frame callback is called
    first, then the session is read, then ``also`` (handed the progress).
    """
    seen = []
    imaging = session.scope.imaging
    real = imaging.capture_holding_channel_on_lane

    def observed(channel, member, **capture):
        seen.append(_item(session, live_work.WorkKind.STILL))
        own = capture['sum_iteration_callback']

        def each_frame(progress):
            own(progress)
            seen.append(_item(session, live_work.WorkKind.STILL))
            if also is not None:
                also(progress)

        capture['sum_iteration_callback'] = each_frame
        return real(channel, member, **capture)

    imaging.capture_holding_channel_on_lane = observed
    return seen


@contextlib.contextmanager
def _still_session(tmp_path, sum_count):
    from tests.test_manual_capture_member import _open_session, _settings, _show_summing

    with _open_session(_settings(tmp_path)) as session:
        _show_summing(session, sum_count)
        yield session


def _read_as_the_still_is_shown(session, read):
    from _lumascope.modules.run_events import RunEvents

    return RunEvents(
        frame_captured=lambda *_frame: read.append(_item(session, live_work.WorkKind.STILL))
    )


def test_a_summed_still_counts_its_frames_down_and_is_gone_once_saved(tmp_path):
    with _still_session(tmp_path, sum_count=4) as session:
        seen = _still_read_at_each_summed_frame(session)
        shown = []

        session.manual_capture.start_save_still(
            bullseye=False,
            crosshairs=False,
            events=_read_as_the_still_is_shown(session, shown),
        ).result(timeout=30)

        # Named a sum from the grab's start, with all its frames left.
        assert [(item.name, item.left, item.total_count) for item in seen] == [
            ('Capturing a summed still', 4, 4),
            ('Capturing a summed still', 3, 4),
            ('Capturing a summed still', 2, 4),
            ('Capturing a summed still', 1, 4),
            ('Capturing a summed still', None, 4),
        ]
        # Its frames all taken, it is named as any still is while its files are written.
        assert [(item.name, item.left, item.total_count) for item in shown] == [
            ('Capturing or saving a still', None, None)
        ]
        assert live_work.WorkKind.STILL not in _kinds(session)
        assert session.manual_capture.sum_progress is None


def test_a_still_of_one_frame_is_named_with_no_count(tmp_path):
    with _still_session(tmp_path, sum_count=1) as session:
        shown = []

        session.manual_capture.start_save_still(
            bullseye=False,
            crosshairs=False,
            events=_read_as_the_still_is_shown(session, shown),
        ).result(timeout=30)

        assert [(item.name, item.left) for item in shown] == [('Capturing or saving a still', None)]


@pytest.mark.slow
def test_a_change_mid_sum_starts_the_count_again_and_never_runs_past_the_sum(tmp_path):
    from _lumascope.modules.frame_validity import FrameValiditySource

    with _still_session(tmp_path, sum_count=3) as session:

        def change_once(progress):
            # A gain change landing while the sum is taken: the sum is taken again.
            if progress.kept == 1 and not changed:
                changed.append(True)
                session.scope.imaging._frame_validity.invalidate(
                    FrameValiditySource.GAIN, began_ns=None
                )

        changed = []
        seen = _still_read_at_each_summed_frame(session, also=change_once)

        session.manual_capture.start_save_still(bullseye=False, crosshairs=False).result(timeout=30)

        lefts = [item.left for item in seen]
        assert lefts == [3, 2, 1, None, 2, 1, None], lefts


@pytest.mark.slow
def test_a_camera_removed_mid_sum_leaves_no_still_and_no_count(tmp_path):
    from _lumascope.modules.exceptions import HardwareCommandRefusedError

    with _still_session(tmp_path, sum_count=3) as session:
        _still_read_at_each_summed_frame(
            session, also=lambda _progress: session.scope.simulation.remove_camera()
        )

        with pytest.raises(HardwareCommandRefusedError) as refused:
            session.manual_capture.start_save_still(bullseye=False, crosshairs=False).result(
                timeout=30
            )

        assert refused.value.reason == 'not_connected'
        assert live_work.WorkKind.STILL not in _kinds(session)
        assert session.manual_capture.sum_progress is None


def test_a_plugins_own_count_of_its_run_warns_its_caller_to_use_a_panel_run(sim_session):
    """The deprecated member still counts, and warns at the plugin's own line, naming what replaces it."""
    with (
        pytest.warns(FutureWarning, match=r'5\.0\.0.*PanelRegistry\.start_run') as warned,
        sim_session.plugin_run_in_flight(),
    ):
        assert _kinds(sim_session) == [live_work.WorkKind.PLUGIN_RUN]

    assert [w.filename for w in warned] == [__file__]


@pytest.mark.filterwarnings('ignore:ScopeSession.plugin_run_in_flight:FutureWarning')
def test_a_plugin_run_is_work_counted_until_each_ends(sim_session):
    """Each plugin run under way is its own item, named as what is being done, with no count left."""

    def plugin_runs():
        return [
            (item.name, item.left)
            for item in sim_session.live_work.work
            if item.kind == live_work.WorkKind.PLUGIN_RUN
        ]

    one = ('Running a plugin', None)
    with sim_session.plugin_run_in_flight():
        assert plugin_runs() == [one]
        with sim_session.plugin_run_in_flight():
            assert plugin_runs() == [one, one]
        assert plugin_runs() == [one]
    assert sim_session.live_work.work == ()


def test_a_skipped_startup_motions_count_is_gone_from_the_live_work_when_its_result_returns(
    tmp_path,
):
    """The skip is live work (``'startup'``) until it ends, and let go before
    its operation is done, so a caller told it has ended finds it gone."""
    from _lumascope.modules.scope_session import ScopeSession
    from tests.settings_fixtures import complete_settings

    session = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    try:
        session.start_startup_motion(skip_motion=True).result(timeout=SETTLE_S)

        assert [w.kind for w in session.live_work.work] == []
    finally:
        session.shutdown()


# ---------------------------------------------------------------------------
# One piece of work is one line: ``listed``
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_a_panels_run_with_its_diagnostic_and_autofocus_is_one_line(sim_session):
    from _lumascope.modules.exceptions import PanelRunStoppedError
    from _lumascope.modules.plugins.panel import PanelRunResult
    from tests.test_plugin_panel import _load, _one_run_panel

    ending, let_go = threading.Event(), threading.Event()
    runner = sim_session._sequenced_capture_runner
    cleanup = runner._cleanup_inner

    def held_cleanup(*args, **kwargs):
        ending.set()
        let_go.wait(SETTLE_S)
        return cleanup(*args, **kwargs)

    # The autofocus is held at its end, so it is live when the list is read.
    runner._cleanup_inner = held_cleanup

    def characterize(inputs):
        with sim_session.diagnostic_claim() as claim:
            sim_session.protocol_runner.run_autofocus('BF', claim=claim)
        return PanelRunResult('done')

    panels = _load(sim_session, ('bench_plugin', _one_run_panel(characterize)))
    started = panels.start_run('bench_plugin', 'go', {})
    try:
        assert ending.wait(SETTLE_S), 'the autofocus never reached its end'
        read = sim_session.live_work
    finally:
        let_go.set()
        with contextlib.suppress(PanelRunStoppedError):
            started.result(timeout=SETTLE_S)

    assert {item.kind for item in read.work} == {
        live_work.WorkKind.DIAGNOSTIC,
        live_work.WorkKind.PROTOCOL,
        live_work.WorkKind.PLUGIN_RUN,
    }
    # Named by the panel's title ('Hello'), not by the plugin's module.
    assert [item.name for item in read.listed] == ['Running Hello: Go']
    assert read.exit_warning.splitlines()[1:] == ['- Running Hello: Go. Exiting stops it.']


def test_a_support_report_with_its_diagnostic_is_one_line(sim_session, tmp_path, monkeypatch):
    # The report lists the host's serial ports; the suite touches no real one.
    monkeypatch.setattr('serial.tools.list_ports.comports', lambda include_links: [])
    reads = []
    # Told at each change of what holds the scope, the report's claim among them.
    sim_session.add_status_listener(lambda: reads.append(sim_session.live_work))

    sim_session.make_support_report(output_dir=str(tmp_path))

    held = [read for read in reads if read.has(live_work.WorkKind.DIAGNOSTIC)]
    assert held, 'the report was never read while it held the scope'
    assert {tuple(item.kind for item in read.listed) for read in held} == {
        (live_work.WorkKind.SUPPORT_REPORT,)
    }


def test_a_recording_still_saving_after_its_stop_is_one_line(sim_session, monkeypatch):
    recording = sim_session.manual_recording
    writing, let_go = threading.Event(), threading.Event()
    write = recording._write_mp4_frame

    def held_write(*args, **kwargs):
        writing.set()
        let_go.wait(SETTLE_S)
        return write(*args, **kwargs)

    monkeypatch.setattr(recording, '_write_mp4_frame', held_write)
    started = recording.start()
    try:
        assert writing.wait(SETTLE_S), 'no frame reached the writer'
        recording.stop()
        read = sim_session.live_work
    finally:
        let_go.set()
        started.result(timeout=SETTLE_S)

    assert [item.kind for item in read.work] == [
        live_work.WorkKind.RECORDING,
        live_work.WorkKind.RECORDING_FINISH,
    ]
    assert [item.kind for item in read.listed] == [live_work.WorkKind.RECORDING_FINISH]


@pytest.mark.slow
def test_a_runs_video_step_is_one_line_the_runs(sim_session, tmp_path, monkeypatch):
    from _lumascope.modules.protocol_recording import ProtocolVideoStep
    from tests.test_what_a_run_keeps_is_bounded_by_its_protocol import _protocol, _videos

    writing, let_go = threading.Event(), threading.Event()
    write = ProtocolVideoStep._write_frame

    def held_write(*args, **kwargs):
        writing.set()
        let_go.wait(SETTLE_S)
        return write(*args, **kwargs)

    monkeypatch.setattr(ProtocolVideoStep, '_write_frame', held_write)
    run = sim_session.protocol_runner.start_single_scan(
        _protocol(_videos(1), 1), parent_dir=str(tmp_path / 'runs')
    )
    try:
        assert writing.wait(SETTLE_S), "the run's video wrote no frame"
        read = sim_session.live_work
    finally:
        let_go.set()
        run.result(timeout=30)

    assert [item.kind for item in read.work] == [
        live_work.WorkKind.PROTOCOL,
        live_work.WorkKind.RUN_VIDEO_FINISH,
    ]
    assert [item.kind for item in read.listed] == [live_work.WorkKind.PROTOCOL]


def test_a_scripts_diagnostic_and_the_run_it_lent_its_claim_to_are_both_listed():
    # Neither is part of anything larger: the close stops the run and waits for the diagnostic.
    work = (
        live_work.WorkItem(live_work.WorkKind.DIAGNOSTIC, 'Running a diagnostic'),
        live_work.WorkItem(live_work.WorkKind.PROTOCOL, 'Autofocusing'),
    )
    assert live_work.LiveWork(work, SessionLifecycle.OPEN).listed == work
