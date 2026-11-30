# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Regression tests for the sequenced-run start contract.

The start sequence is prepare() -> start(plan):

- prepare() performs every refusal gate and raises
  ProtocolRunRefusedError (after notifying the user exactly once)
  without committing any runner state or touching disk. A refused
  prepare is observationally a no-op: every getter still answers for
  the previous run.
- start(plan) is the commitment point: once entered, the terminal
  run_ended event fires exactly once on every path -- normal
  completion, abort, or a setup failure that unwinds as an
  immediately-failed run (status 'failed_at_start'). No caller can
  wait forever on a run that never started.

Covered here:
1. A refused headless run raises instead of silently wedging the
   session in protocol-running state.
2. A failure after the commitment point (run-dir init) unwinds as a
   failed-at-start run: terminal callback with failed status, no
   orphan empty run directory, runner reusable. The prepare-side twin
   confirms a refusal preserves the previous run's state and disk.
3. A failure in the last commit step before dispatch cannot
   half-start the runner.
4. Every refusal reason notifies exactly once and the raised error
   carries the matching reason code.
5. A run prepared without the autofocus snapshot it would restore from
   is refused at the signature, so no partial run reaches disk.
6. A run whose data root cannot be resolved fails at start -- one
   notification, the terminal callback, nothing left on disk -- rather
   than proceeding and failing later on a post-run background thread.

The caller-ordering half of the contract (UI starters commit
running-state only between prepare and start, inside the shared
refusal boundary) is locked by tests/test_protocol_start_refusal_ui_gate.py.
"""

from tests.protocol_drives import a_claim_its_scope_asks, no_post_run_builds
import ast
import datetime
import threading
import time
from concurrent.futures import Future
from unittest.mock import MagicMock

import pytest

from tests.settings_fixtures import complete_settings
from tests.protocol_drives import bare_capture_runner, run_identity, scr_run_kwargs


from _lumascope.modules.scope_parts import Board
from _lumascope.modules.activity_claim import acting
from _lumascope.modules.caller import Caller, calling
from _lumascope.modules.autofocus_thread import AutofocusSweep
from _lumascope.modules.exceptions import (
    INTERNAL_FAULT_SENTENCE,
    ControlSessionRefusedError,
    ProtocolNotSavedError,
    ProtocolRunRefusedError,
    RunCheckFailedError,
)
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.protocol_image_writer import RunWriteBatch
from _lumascope.modules.protocol_state_machine import ProtocolState
from tests.protocol_drives import wait_until_not_running
from tests.scope_fakes import build_scope, configure_turret_like_bringup, home_sim_scope, swap_lanes
from _lumascope.modules.image_mode import ImageCaptureConfig
from _lumascope.modules.protocol import Protocol
from _lumascope.modules.sequenced_capture_runner import SequencedCaptureRunner
from _lumascope.modules.sequenced_capture_runner import SequencedCaptureRunMode
from _lumascope.modules.lumascope_api._lumascope import scope_lane_closed
from _lumascope.modules.executor_registry import session_lane_closed
from _lumascope.modules.sequential_io_executor import SequentialIOExecutor
from _lumascope.modules.channel_record import release_colors
from tests.stock_channels import LED0, LED2
from tests.protocol_fixtures import protocol_of
from _lumascope.modules.lumascope_api.camera import AutoGainSettings

COMPLETION_TIMEOUT = 60  # seconds -- a hang guard: a run's length is not its pass
# A bound only on a stuck file lane: a loaded host can take seconds to write.
FILES_WAIT_S = 60


# ---------------------------------------------------------------------------
# Harness (mirrors tests/test_protocol_execution.py)
# ---------------------------------------------------------------------------


def _make_simulated_scope():
    # The data root is the scope's, given at construction; a runner over a
    # bare scope reads its catalogues and tiling config from it.
    s = build_scope(simulate=True, source_path='.')
    # A bare scope skipped bring-up, which fills the turret from the
    # persisted slots; an empty turret addresses no glass at all.
    configure_turret_like_bringup(s)
    s._led_driver.set_timing_mode('fast')
    s._motion_driver.set_timing_mode('fast')
    s._camera_driver.set_timing_mode('fast')
    s.imaging.enable_streaming()
    return s


def _make_executors():
    from _lumascope.modules.protocol_thread import ProtocolThread

    execs = {
        'io': SequentialIOExecutor(closed_answer=scope_lane_closed, name='REFUSAL_IO'),
        'file_io': SequentialIOExecutor(closed_answer=session_lane_closed, name='REFUSAL_FILE'),
        'camera': SequentialIOExecutor(closed_answer=scope_lane_closed, name='REFUSAL_CAMERA'),
        'autofocus': SequentialIOExecutor(closed_answer=scope_lane_closed, name='REFUSAL_AF'),
    }
    for e in execs.values():
        e.start()
    pt = ProtocolThread()
    pt.start()
    execs['protocol'] = pt
    return execs


def _shutdown_executors(execs):
    for name, e in execs.items():
        try:
            if name == 'protocol':
                e.stop(timeout=2.0)
            else:
                e.shutdown()
        except Exception:
            pass


def _make_autogain_settings():
    return AutoGainSettings(target_brightness=0.3, min_gain_db=0.0, max_gain_db=20.0)


def _make_image_capture_config():
    return ImageCaptureConfig.from_image_mode('8bit')


def _build_real_protocol(rows, period_min=1.0, duration_hrs=1.0):
    import pandas as pd

    df = pd.DataFrame(rows)
    config = {
        'version': Protocol.CURRENT_VERSION,
        'steps': df,
        'period': datetime.timedelta(minutes=period_min),
        'duration': datetime.timedelta(hours=duration_hrs),
        'labware_id': '6 well microplate',
        'capture_root': '',
        'tiling': '1x1',
    }
    return protocol_of(config=config)


def _make_single_step_protocol(color='BF'):
    step = {
        'Name': 'A1_test',
        'X': 10.0,
        'Y': 20.0,
        'Z': 5000.0,
        'Auto_Focus': False,
        'channel': color,
        'False_Color': False,
        'Illumination': 50.0,
        'Gain': 1.0,
        'Auto_Gain': False,
        'Exposure': 10.0,
        'Sum': 1,
        'Objective': '10x Oly',
        'Well': 'A1',
        'Tile': '',
        'Z-Slice': 0,
        'Custom Step': True,
        'Tile Group ID': 0,
        'Z-Stack Group ID': 0,
        'Acquire': 'image',
        'Video Config': {'duration': 1},
        'Step Index': 0,
        'Label': 'A1_test',
        'Channel Group ID': 0,
        'Turret Slot': -1,
        'Z-Stack Offset': 0.0,
        'Auto_Named': False,
    }
    return _build_real_protocol([step])


def _make_two_objective_protocol():
    """Two steps naming two DIFFERENT objectives, both of which exist.

    Both must be real entries in objectives.json: an objective that does
    not exist is caught by pre-run validation, which is a different gate
    with a different reason code, so an invented name would test that one
    instead.
    """
    base = _make_single_step_protocol().steps().iloc[0].to_dict()
    second = {**base, 'Objective': '20x Oly', 'Name': 'A1_second', 'Step Index': 1}
    second['Label'] = 'A1_second'
    return _build_real_protocol([{**base, 'Label': base['Name']}, second])


@pytest.fixture
def scope():
    s = _make_simulated_scope()
    yield s
    # disconnect() stops the stream itself; a stop sent through the camera
    # lane would be refused once the test's own lanes are shut.
    s.disconnect()


@pytest.fixture
def executors():
    execs = _make_executors()
    yield execs
    _shutdown_executors(execs)


@pytest.fixture
def executor(scope, executors):

    mock_af = MagicMock()
    mock_af.reset = MagicMock()
    mock_af.in_progress = MagicMock(return_value=False)
    mock_af.complete = MagicMock(return_value=False)
    mock_af.is_running = MagicMock(return_value=False)
    mock_af.result = MagicMock(return_value=None)
    mock_af.best_focus_position = MagicMock(return_value=5000.0)
    mock_af.run_in_progress = MagicMock(return_value=False)

    swap_lanes(scope, io=executors['io'], camera=executors['camera'])
    exc = SequencedCaptureRunner(
        on_saved=lambda folder: None,
        set_channel_settings=lambda channel, **fields: None,
        scope=scope,
        protocol_thread=executors['protocol'],
        file_io_executor=executors['file_io'],
        autofocus_thread=MagicMock(in_flight_sweep=None),
        activity_claim=a_claim_its_scope_asks(scope),
        autofocus_runner=mock_af,
        channel_colors=release_colors,
        post_processing=no_post_run_builds(),
    )
    return exc


def _prepare(executor, protocol, tmp_path, events=None, sequence_name='refusal_contract'):
    return executor.prepare(
        protocol=protocol,
        run_mode=SequencedCaptureRunMode.SINGLE_SCAN,
        sequence_name=sequence_name,
        image_capture_config=_make_image_capture_config(),
        autogain_settings=_make_autogain_settings(),
        parent_dir=tmp_path / 'output',
        max_scans=1,
        events=events,
        # The snapshot carries its own restorer, so cleanup never reaches
        # the global settings module that other test files replace with
        # import-order-dependent stand-ins.
    )


def _run_to_completion(executor, protocol, tmp_path):
    done = threading.Event()
    plan = _prepare(
        executor, protocol, tmp_path, events=RunEvents(run_ended=lambda *_ended: done.set())
    )
    handle = executor.start(plan)
    assert done.wait(timeout=COMPLETION_TIMEOUT), 'run did not complete within timeout'
    # Its files land after it lets go of the scope, and prepare() refuses
    # the next run until they have.
    assert handle.files.result(timeout=FILES_WAIT_S) is not None, "the run's files never landed"


def _wait_for_executors_out_of_protocol_mode(executor, timeout=5.0):
    """protocol_finish drains asynchronously (dispatcher cycle), so poll.

    Only the IO lane enters run mode; a run's file writes are its batch's.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not executor._io_executor.is_protocol_running():
            return True
        time.sleep(0.05)
    return False


def _a_closed_batch_still_writing(*, stuck_write=None):
    """The last run's write batch, closed with one write outstanding.

    A real batch over a stand-in lane that never runs the write, so the
    batch stays draining; ``stuck_write`` is a write in flight past the
    stall threshold, as the lane's ``running_work`` gives it (its file and
    seconds), for the stalled answer.
    """
    lane = MagicMock()
    lane.in_flight_task_stalled.return_value = stuck_write is not None
    lane.running_work.return_value = stuck_write
    batch = RunWriteBatch(lane)
    batch.submit(lambda: None, {}, what='a capture', pace_until=None)
    batch.close()
    return batch


class _WarningsAndErrors:
    """The warnings and errors the centre posts from the moment this is made, read when asked."""

    def __init__(self, posts):
        self._posts = posts
        self._start = len(posts)

    def _seen(self):
        from _lumascope.modules.notification_center import Severity

        return [
            n
            for n in self._posts[self._start :]
            if n.severity in (Severity.WARNING, Severity.ERROR)
        ]

    def __len__(self):
        return len(self._seen())

    def __getitem__(self, index):
        return self._seen()[index]

    def __repr__(self):
        return repr(self._seen())


def _capture_notifications(centre_posts):
    """The warnings and errors posted from now on, seen through ``centre_posts``."""
    return _WarningsAndErrors(centre_posts)


# ---------------------------------------------------------------------------
# 1. A refused headless run raises; the session never wedges in
#    protocol-running state and stays usable.
# ---------------------------------------------------------------------------


class TestHeadlessRefusalDoesNotHang:
    def test_refused_single_scan_raises_and_session_stays_usable(self, tmp_path):
        from _lumascope.modules.scope_session import ScopeSession

        settings = {
            'stage_offset': {'x': 5500.0, 'y': 4000.0},
            'live_folder': str(tmp_path),
            # The objective this file's protocols name: a scope with no turret
            # refuses a protocol for any glass other than the selected one.
            'objective_id': '10x Oly',
            'protocol': {
                'autogain': {
                    'target_brightness': 0.3,
                    'min_gain_db': 0.0,
                    'max_gain_db': 20.0,
                },
            },
        }
        session = ScopeSession.create(complete_settings(**settings), simulate=True)
        # A headless session does not home: an unhomed scope refuses every
        # XY move, and the run would end on its three-strike ceiling instead.
        home_sim_scope(session.scope)
        runner = session.protocol_runner()
        try:
            # First: a valid run that completes.
            done = threading.Event()
            first = runner.start_single_scan(
                protocol=_make_single_step_protocol(),
                sequence_name='refusal_headless_first',
                parent_dir=str(tmp_path),
                events=RunEvents(run_ended=lambda *_ended: done.set()),
            )
            assert done.wait(timeout=COMPLETION_TIMEOUT), 'first run did not end'
            settled = first.result(timeout=COMPLETION_TIMEOUT)
            assert settled is not None, 'the first run never reported an outcome'
            assert (settled.status, settled.reason) == ('completed', 'completed'), (
                f'the first run reported {settled.status!r} ({settled.reason!r})'
            )
            assert wait_until_not_running(session)
            # The completed run is still writing its files, and prepare()
            # refuses a new run until they land -- a refusal this test is
            # not about.
            assert first.files.result(timeout=FILES_WAIT_S) is not None

            # A refused run raises out of start_single_scan; nothing waits.
            with pytest.raises(ProtocolRunRefusedError) as excinfo:
                runner.start_single_scan(
                    protocol=_build_real_protocol([]),
                    sequence_name='refusal_headless_refused',
                    parent_dir=str(tmp_path),
                )
            assert excinfo.value.reason == 'empty_protocol'
            assert session._activity_claim.run_holder is None, (
                'a refused run must not leave the session reporting a live run'
            )

            # The session is not wedged: a subsequent valid run works.
            done2 = threading.Event()
            runner.start_single_scan(
                protocol=_make_single_step_protocol(),
                sequence_name='refusal_headless_second',
                parent_dir=str(tmp_path),
                events=RunEvents(run_ended=lambda *_ended: done2.set()),
            )
            assert done2.wait(timeout=COMPLETION_TIMEOUT), (
                'a valid run after a refusal must start and complete'
            )
            assert wait_until_not_running(session)
        finally:
            session.shutdown()


# ---------------------------------------------------------------------------
# 2. Late failure (run-dir init) unwinds as failed-at-start; refusal
#    (prepare) preserves the previous run entirely.
# ---------------------------------------------------------------------------


class TestLateFailurePreservesNothingAndLeavesNoOrphan:
    def test_run_dir_init_failure_fails_at_start_no_orphan_dir(
        self, executor, tmp_path, monkeypatch, centre_posts
    ):
        _run_to_completion(executor, _make_single_step_protocol(), tmp_path)
        output_dir = tmp_path / 'output'
        listing_after_first = sorted(p.name for p in output_dir.iterdir())

        captured = _capture_notifications(centre_posts)

        def _boom():
            raise OSError('protocol file write failed')

        monkeypatch.setattr(executor, '_initialize_run_dir', _boom)
        completions = []
        plan = _prepare(
            executor,
            _make_single_step_protocol(),
            tmp_path,
            events=RunEvents(run_ended=lambda outcome, *_: completions.append(outcome)),
        )
        executor.start(plan)

        assert len(completions) == 1, (
            f'run_ended must fire exactly once for a failed-at-start run; got {completions}'
        )
        assert completions[0].status == 'failed_at_start', (
            f'run_ended must carry the failed-at-start status; got {completions[0]}'
        )
        assert len(captured) == 1, f'a failed-at-start run must notify exactly once; got {captured}'
        assert not executor.run_in_progress()

        # The half-created run directory was empty and must not remain as
        # an orphan in the capture location.
        listing_after_failure = sorted(p.name for p in output_dir.iterdir())
        assert listing_after_failure == listing_after_first, (
            'a failed-at-start run must not leave an orphan directory; '
            f'before={listing_after_first} after={listing_after_failure}'
        )
        empty_dirs = [p for p in output_dir.iterdir() if p.is_dir() and not any(p.iterdir())]
        assert not empty_dirs, f'empty orphan run dirs remain: {empty_dirs}'

        # Executors are out of protocol mode, so the next run can start.
        assert _wait_for_executors_out_of_protocol_mode(executor), (
            'executors stuck in protocol mode after a failed-at-start run'
        )
        monkeypatch.undo()
        _run_to_completion(executor, _make_single_step_protocol(), tmp_path)

    def test_a_run_whose_protocol_copy_cannot_be_written_fails_at_start(
        self, executor, tmp_path, centre_posts, monkeypatch
    ):
        """The run's folder holds the protocol it ran; without it the images
        cannot be traced to the steps that took them, so the run does not
        begin. The file system refuses the copy."""
        captured = _capture_notifications(centre_posts)
        completions = []
        plan = _prepare(
            executor,
            _make_single_step_protocol(),
            tmp_path,
            events=RunEvents(run_ended=lambda outcome, *_: completions.append(outcome)),
        )

        def _refused(file_path):
            # As Protocol.to_file answers a write the file system refused.
            raise ProtocolNotSavedError(file_path, OSError(28, 'No space left on device'))

        monkeypatch.setattr(plan.protocol, 'to_file', _refused)
        outcome = executor.start(plan).result(COMPLETION_TIMEOUT)

        assert (outcome.status, outcome.reason) == ('failed_at_start', 'run_dir_init_failed')
        assert 'The protocol was not saved' in outcome.message
        assert 'No space left on device' in outcome.message
        assert [c.status for c in completions] == ['failed_at_start']
        assert len(captured) == 1, f'a failed-at-start run must notify exactly once; got {captured}'
        assert _wait_for_executors_out_of_protocol_mode(executor)

    def test_a_defect_in_the_run_folders_setup_is_not_named_a_folder_failure(
        self, executor, tmp_path, monkeypatch
    ):
        plan = _prepare(executor, _make_single_step_protocol(), tmp_path)

        def _defect(file_path):
            # a stand-in by design: our own defect in the protocol's copy,
            # which no file system answer produces
            raise TypeError('scripted defect')

        monkeypatch.setattr(plan.protocol, 'to_file', _defect)
        outcome = executor.start(plan).result(COMPLETION_TIMEOUT)

        assert (outcome.status, outcome.reason) == ('failed_at_start', 'start_failed')
        assert _wait_for_executors_out_of_protocol_mode(executor)

    def test_a_capture_location_it_may_not_write_fails_at_start_naming_it(self, executor, tmp_path):
        locked = tmp_path / 'locked'
        locked.mkdir()
        plan = _prepare(executor, _make_single_step_protocol(), locked)
        locked.chmod(0o500)
        try:
            outcome = executor.start(plan).result(COMPLETION_TIMEOUT)
        finally:
            locked.chmod(0o700)

        assert (outcome.status, outcome.reason) == ('failed_at_start', 'capture_location_failed')
        assert _wait_for_executors_out_of_protocol_mode(executor)

    def test_refused_prepare_preserves_previous_run_state(self, executor, tmp_path, monkeypatch):
        _run_to_completion(executor, _make_single_step_protocol(), tmp_path)
        output_dir = tmp_path / 'output'
        first_run_dir = executor.run_dir()
        first_num_scans = executor.num_scans
        # The completed run released the scope, so nobody holds it -- the
        # state the refused prepare below must also leave untouched.
        assert executor.run_started_by() is None, (
            'a settled run still names itself as the holder of the scope'
        )
        listing_after_first = sorted(p.name for p in output_dir.iterdir())

        protocol2 = _make_single_step_protocol()

        def _crash(**kwargs):
            raise OSError('labware config unreadable')

        monkeypatch.setattr(protocol2, 'validate_for_run', _crash)
        # A crashed check is a fault, not a refusal, and it too must leave
        # the previous run's record alone.
        with pytest.raises(RunCheckFailedError) as excinfo:
            _prepare(executor, protocol2, tmp_path)
        assert excinfo.value.reason == 'validation_crashed'
        # The crash is chained for the log, never quoted to the person.
        assert 'OSError' not in str(excinfo.value)
        assert 'labware config unreadable' not in str(excinfo.value)
        # Its words say whose failure it is: LumaViewPro's, sent to us in a
        # support report, never the person's labware or objectives configuration.
        assert INTERNAL_FAULT_SENTENCE in str(excinfo.value)
        assert 'configuration' not in str(excinfo.value)

        # Observationally a no-op: the record getters still answer for
        # the FIRST run, nothing holds the scope, and the disk is
        # untouched.
        assert executor.run_dir() == first_run_dir, (
            'a refused prepare must not disturb run_dir(); callers saving '
            'into it would target the wrong location'
        )
        assert executor.num_scans == first_num_scans
        assert executor.run_started_by() is None, (
            'a refused prepare must not make the runner claim to hold the scope'
        )
        assert sorted(p.name for p in output_dir.iterdir()) == listing_after_first, (
            'a refused prepare must not touch the capture location'
        )
        assert not executor.run_in_progress()


class TestTheCompositeChannelFloor:
    """A composite that could merge nothing is refused where every run refusal is.

    The merge skips groups of one, so a composite of fewer than two channels
    produces no file at all. prepare() refuses it for every caller -- the
    GUI's Composite button and ProtocolRunner.start_composite alike -- ahead
    of the empty-protocol gate, so no channel at all still gets the answer
    its user can act on.
    """

    @staticmethod
    def _prepare_composite(executor, protocol, tmp_path):
        return executor.prepare(
            protocol=protocol,
            run_mode=SequencedCaptureRunMode.SINGLE_COMPOSITE,
            sequence_name='composite_floor',
            image_capture_config=_make_image_capture_config(),
            autogain_settings=_make_autogain_settings(),
            parent_dir=tmp_path / 'output',
            max_scans=1,
        )

    @pytest.mark.parametrize(
        'protocol_factory',
        [lambda: _build_real_protocol([]), lambda: _make_single_step_protocol(LED0)],
        ids=['no_channel', 'one_channel'],
    )
    def test_fewer_than_two_channels_is_refused_and_posts_nothing(
        self, executor, tmp_path, protocol_factory, centre_posts
    ):
        captured = _capture_notifications(centre_posts)
        with pytest.raises(ProtocolRunRefusedError) as excinfo:
            self._prepare_composite(executor, protocol_factory(), tmp_path)
        assert excinfo.value.reason == 'composite_needs_two_channels'
        assert list(captured) == [], captured
        assert not executor.run_in_progress()

    def test_two_transmitted_channels_are_refused_before_any_capture(
        self, executor, tmp_path, centre_posts
    ):
        # A composite takes one transmitted plane; with BF and PC both set
        # to capture, the run would take both and its composite be refused.
        steps = [
            _make_single_step_protocol(c).step_row(step_index=0).to_dict()
            for c in ('BF', 'PC', LED2)
        ]
        captured = _capture_notifications(centre_posts)
        with pytest.raises(ProtocolRunRefusedError) as excinfo:
            self._prepare_composite(executor, _build_real_protocol(steps), tmp_path)
        assert excinfo.value.reason == 'composite_two_transmitted_channels'
        assert list(captured) == [], captured
        assert not executor.run_in_progress()


# ---------------------------------------------------------------------------
# 3. start() cannot silently half-start.
# ---------------------------------------------------------------------------


class TestStartCannotSilentlyHalfStart:
    def test_commit_step_failure_fires_terminal_callback_and_recovers(
        self, executor, scope, tmp_path, monkeypatch
    ):
        def _boom(*args, **kwargs):
            raise RuntimeError('the protocol thread refused the dispatch')

        completions = []
        with monkeypatch.context() as mp:
            # The dispatch is the last step of start()'s committed block
            # (the camera writes that once followed it belong to the run
            # loop now), so the fault is injected there.
            mp.setattr(executor.protocol_thread, 'run_protocol', _boom)
            plan = _prepare(
                executor,
                _make_single_step_protocol(),
                tmp_path,
                events=RunEvents(run_ended=lambda outcome, *_: completions.append(outcome)),
            )
            executor.start(plan)

        assert len(completions) == 1, (
            'a failure in the last commit step must fire the terminal '
            f'callback exactly once; got {completions}'
        )
        assert completions[0].status == 'failed_at_start', (
            f'the terminal callback must carry the failed status; got {completions[0]}'
        )
        assert not executor.run_in_progress(), (
            'the run-in-progress latch must not stay set after a start failure'
        )
        assert _wait_for_executors_out_of_protocol_mode(executor), (
            'executors stuck in protocol mode after a start failure'
        )

        # Not wedged: the next prepare/start succeeds end to end.
        _run_to_completion(executor, _make_single_step_protocol(), tmp_path)


# ---------------------------------------------------------------------------
# 4. The refusal funnel: each refusal reason is raised carrying its reason
#    and posts nothing; the boundary the caller sits behind reports it.
# ---------------------------------------------------------------------------

_FUNNEL_LOOP = 'test_each_refusal_reason_is_raised_with_its_reason_and_posts_nothing'

# A check that crashed is a fault, not a refusal, so it declares no cause;
# its one reason rides the same census and coverage map.
_RUN_CHECK_FAILED_REASONS = frozenset({'validation_crashed'})

# Every refusal reason the runner can raise, mapped to the test that pins
# its raise. test_every_runner_refusal_reason_is_covered
# diffs this map against the runner's source, so a reason added to the
# runner reds the suite until it gets a scenario or a dedicated test AND
# a row here; a reason retired from the runner reds until its row is
# removed. The map cannot silently drift from production.
RUNNER_REFUSAL_COVERAGE = {
    'already_running': _FUNNEL_LOOP,
    'files_writing': _FUNNEL_LOOP,
    'files_writing_stalled': _FUNNEL_LOOP,
    'post_processing_running': (
        'tests/test_a_capture_does_not_start_while_a_build_runs.py::'
        'test_a_run_asked_while_a_build_runs_is_refused_for_its_state'
    ),
    'autofocus_running': _FUNNEL_LOOP,
    'empty_protocol': _FUNNEL_LOOP,
    'turret_objectives_unassigned': _FUNNEL_LOOP,
    'not_on_this_scope': _FUNNEL_LOOP,
    'channel_unknown': (
        'tests/test_an_old_protocol_runs_the_leds_it_was_made_with.py::'
        'test_on_a_unit_without_the_led_an_old_name_is_its_stock_key'
    ),
    'objectives_require_turret': (
        'tests/test_a_protocol_needs_its_objectives_on_the_turret.py::TestTheRuleItself'
    ),
    'objective_not_mounted': (
        'tests/test_a_protocol_needs_its_objectives_on_the_turret.py::TestTheRuleItself'
    ),
    'positions_unreachable': ('tests/test_a_run_needs_the_axes_it_moves.py::test_the_rule'),
    'step_position_missing': (
        'tests/test_a_step_may_have_no_position.py::'
        'test_a_step_without_x_and_y_is_refused_by_every_door_on_a_stage_scope'
    ),
    'positions_outside_travel': (
        'tests/test_a_run_is_refused_outside_the_stage_travel.py::'
        'test_a_step_past_the_end_of_z_is_refused_naming_the_step_and_the_axis'
    ),
    'already_tiled': (
        'tests/test_a_tile_grid_is_the_protocols_to_refuse.py::'
        'test_a_tiled_protocol_refuses_another_grid'
    ),
    'tiling_unknown': (
        'tests/test_a_tile_grid_is_the_protocols_to_refuse.py::'
        'test_a_grid_the_installation_does_not_offer_is_refused'
    ),
    'tiling_scale_unknown': (
        'tests/test_tiling_overlap.py::TestTileCentersWithoutScale::'
        'test_real_grid_still_refuses_without_field_of_view'
    ),
    'objective_not_given': (
        'tests/test_a_protocols_configuration_is_refused_at_the_door.py::'
        'test_steps_with_no_objective_are_refused_and_post_nothing'
    ),
    'focus_not_given': (
        'tests/test_a_protocols_configuration_is_refused_at_the_door.py::'
        'test_a_layer_with_no_focus_and_no_current_z_is_refused_and_posts_nothing'
    ),
    'overlap_out_of_range': (
        'tests/test_a_protocols_configuration_is_refused_at_the_door.py::'
        'test_an_overlap_outside_0_to_50_is_refused_and_posts_nothing'
    ),
    'values_out_of_range': (
        'tests/test_a_protocols_out_of_range_values_are_refused_before_any_store.py::'
        'test_a_file_whose_layer_settings_are_out_of_range_is_refused_at_load_naming_each'
    ),
    'tiles_outside_travel': (
        'tests/test_a_build_outside_the_travel_is_refused.py::'
        'test_a_grid_with_a_tile_outside_the_travel_is_refused'
    ),
    'zslices_outside_travel': (
        'tests/test_a_build_outside_the_travel_is_refused.py::'
        'test_a_stack_with_a_slice_outside_the_travel_is_refused'
    ),
    'camera_range_unread': (
        'tests/test_the_camera_range_follows_each_write.py'
        '::test_a_run_is_refused_while_the_range_is_unread'
    ),
    'validation_failed': _FUNNEL_LOOP,
    # A check that crashed is a fault (RunCheckFailedError), not a refusal:
    # it is not reported where it is raised, so it cannot ride the
    # refusal loop; the named tests pin the raise, the chained crash
    # and the error its caller shows.
    'validation_crashed': (
        'tests/test_audit_fixes.py::TestRunPreValidationFiresNotificationOnException'
    ),
    'not_connected': _FUNNEL_LOOP,
    'camera_not_streaming': _FUNNEL_LOOP,
    'camera_not_delivering': _FUNNEL_LOOP,
    'position_unknown': _FUNNEL_LOOP,
    'lid_open_before_motion': _FUNNEL_LOOP,
    'stage_unpowered_before_motion': _FUNNEL_LOOP,
    # Raised at start(), not prepare(), so it cannot ride the scenario
    # loop (which drives _prepare); it gets the start-tier twin below.
    'recording_active': ('test_start_refused_while_recording_holds_activity_claim'),
    'exclusive_activity_running': ('test_start_refused_while_a_diagnostic_holds_activity_claim'),
    # Raised at prepare() only for a composite run, so the SINGLE_SCAN
    # loop cannot reach it; its own class drives prepare() in that mode.
    'composite_needs_two_channels': (
        'tests/test_run_refusal_contract.py::TestTheCompositeChannelFloor'
    ),
    # Raised by the protocol BUILDER, before prepare() is reached at all:
    # a stack cannot be built from a range of zero, so there is no plan to
    # drive it with. The builder does its own log-notify-raise, and that
    # is what the named tests pin.
    'zstack_not_configured': (
        'tests/test_a_zstack_with_no_range_is_refused.py::TestTheRefusalReachesTheUser'
    ),
    # Raised at prepare() like the loop's own reasons, but it needs a real
    # unusable directory on disk rather than a patched probe -- the whole
    # point of the gate is which filesystem states it can see, and a
    # scenario that stubs the predicate would pin nothing about them.
    # Raised by the protocols API's add-step, before any run exists: a
    # click or a script call that would add nothing is refused where the
    # layer set is known, and the GUI's Add Step handler no longer decides.
    'no_acquiring_channel': ('tests/test_adding_a_step_is_an_api_capability.py::TestTheApiRefuses'),
    # Raised by an update, not a run: the add the step belongs to already
    # takes the channel; its owner's test drives the update.
    'channel_already_in_add': (
        'tests/test_an_add_is_one_channel_group.py::TestAnUpdateCannotDoubleAChannelInItsAdd'
    ),
    # Raised at prepare() only on a turret scope whose steps cannot say
    # which slot they mean; its owner's test drives prepare() and the step
    # navigation alike.
    'turret_slot_ambiguous': ('tests/test_a_step_records_its_turret_slot.py::TestOldProtocols'),
    'turret_slot_reassigned': ('tests/test_a_step_records_its_turret_slot.py::TestAReassignedSlot'),
    # Raised at prepare() only for a composite run, like the channel floor.
    'composite_two_transmitted_channels': (
        'tests/test_run_refusal_contract.py::TestTheCompositeChannelFloor'
    ),
    # Raised at prepare() only for a composite run whose settings set a
    # channel to Video; its owner's test starts the composite from them.
    'composite_video_channel': (
        'tests/test_composite_run_refusals.py::TestEveryChannelSetToCaptureIsInTheComposite'
    ),
    'objective_not_in_catalog': (
        'tests/test_a_tile_grid_is_the_protocols_to_refuse.py::'
        'test_a_step_with_an_unknown_objective_is_refused_not_tiled_at_nan'
    ),
    'capture_location_unusable': (
        'tests/test_a_run_cannot_start_where_it_cannot_save.py::TestTheEngineRefuses'
    ),
    'sequence_name_invalid': (
        'tests/test_a_run_name_is_a_name.py::'
        'test_a_name_that_is_a_path_is_refused_and_nothing_is_written_or_posted'
    ),
    'disk_space_insufficient': (
        'tests/test_write_size.py::test_a_run_too_big_for_its_disk_is_refused_at_its_start'
    ),
    'frame_size_unknown': (
        'tests/test_write_size.py::test_a_run_whose_camera_frame_size_is_unknown_is_refused'
    ),
}


class TestTheRefusalFunnel:
    def _scenarios(self, executor, scope):
        """(reason, setup_fn(mp) -> protocol) for each reachable gate."""

        def already_running(mp):
            executor._set_state(ProtocolState.RUNNING)
            return _make_single_step_protocol()

        def files_writing(mp):
            mp.setattr(executor, '_write_batch', _a_closed_batch_still_writing())
            return _make_single_step_protocol()

        def files_writing_stalled(mp):
            # The stalled branch nests under the draining gate: the last
            # run's batch must be draining AND its write in flight stuck
            # for the stalled refusal to be reachable.
            mp.setattr(
                executor,
                '_write_batch',
                _a_closed_batch_still_writing(stuck_write=('A1_BF', 45.0)),
            )
            return _make_single_step_protocol()

        def empty_protocol(mp):
            return _build_real_protocol([])

        def validation_failed(mp):
            protocol = _make_single_step_protocol()
            mp.setattr(protocol, 'validate_for_run', lambda **kw: ['step 1: out of bounds'])
            return protocol

        def not_connected(mp):
            mp.setattr(type(scope), 'unconnected_parts', property(lambda self: (Board.CAMERA,)))
            return _make_single_step_protocol()

        def camera_not_streaming(mp):
            # Open and connected, its feed stopped: the lane read behind the
            # queued commands says so too.
            mp.setattr(scope.imaging, 'read_streaming', lambda: False)
            return _make_single_step_protocol()

        def camera_not_delivering(mp):
            # Streaming, with no rate measured within the start's wait (this
            # bare scope runs no stream check, so none ever is), and a video
            # step with no Recording max FPS: the disk the step will write
            # cannot be sized.
            row = _make_single_step_protocol().step_row(step_index=0)
            return _build_real_protocol(
                [{**row, 'Acquire': 'video', 'Video Config': {'duration': 1}}]
            )

        def position_unknown(mp):
            # Stated rather than inherited from the fixture's un-homed scope,
            # so the scenario still refuses if the fixture ever homes.
            mp.setattr(
                type(scope.motion), 'axes_without_position', property(lambda self: {'X': 'unknown'})
            )
            return _make_single_step_protocol()

        def lid_open(mp):
            # Homed, so the position gate before it passes; the stage's lid
            # is the board's to report.
            mp.setattr(type(scope.motion), 'axes_without_position', property(lambda self: {}))
            mp.setattr(scope.motion, 'read_interlocks', lambda: frozenset({'lid_open'}))
            return _make_single_step_protocol()

        def stage_unpowered(mp):
            mp.setattr(scope.motion, 'read_interlocks', lambda: frozenset({'stage_unpowered'}))
            return _make_single_step_protocol()

        def autofocus_running(mp):
            # A live interactive autofocus owns Z and the LED lease; a run
            # prepared under it must be refused before any commitment.
            mp.setattr(
                executor.autofocus_thread,
                'in_flight_sweep',
                AutofocusSweep(future=Future(), run=run_identity()),
            )
            return _make_single_step_protocol()

        def turret_objectives_unassigned(mp):
            # Two objectives that both EXIST -- an unknown one is caught by
            # validation first, which is a different gate. The turret
            # carries only the first, so the second has nowhere to be.
            import dataclasses

            mp.setattr(
                scope,
                'capabilities',
                dataclasses.replace(scope.capabilities, has_turret=True),
            )
            mp.setattr(scope.runtime_state, 'turret_config', lambda: {1: '10x Oly'})
            return _make_two_objective_protocol()

        def not_on_this_scope(mp):
            # The suite's scope has no Lumi layer.
            return _build_real_protocol(
                [{**_make_single_step_protocol().step_row(step_index=0), 'channel': 'Lumi'}]
            )

        return [
            ('already_running', already_running),
            ('files_writing', files_writing),
            ('files_writing_stalled', files_writing_stalled),
            ('autofocus_running', autofocus_running),
            ('empty_protocol', empty_protocol),
            ('turret_objectives_unassigned', turret_objectives_unassigned),
            ('validation_failed', validation_failed),
            ('not_connected', not_connected),
            ('camera_not_streaming', camera_not_streaming),
            ('camera_not_delivering', camera_not_delivering),
            ('position_unknown', position_unknown),
            ('not_on_this_scope', not_on_this_scope),
            ('lid_open_before_motion', lid_open),
            ('stage_unpowered_before_motion', stage_unpowered),
        ]

    def test_each_refusal_reason_is_raised_with_its_reason_and_posts_nothing(
        self, executor, scope, tmp_path, monkeypatch, centre_posts
    ):
        scenarios = self._scenarios(executor, scope)
        assert {reason for reason, _ in scenarios} == {
            reason
            for reason, covered_by in RUNNER_REFUSAL_COVERAGE.items()
            if covered_by == _FUNNEL_LOOP
        }, 'the scenario list and RUNNER_REFUSAL_COVERAGE drifted apart'
        for reason, setup in scenarios:
            with monkeypatch.context() as mp:
                captured = _capture_notifications(centre_posts)
                protocol = setup(mp)
                try:
                    with pytest.raises(ProtocolRunRefusedError) as excinfo:
                        _prepare(executor, protocol, tmp_path)
                finally:
                    executor._set_state(ProtocolState.IDLE)
                assert excinfo.value.reason == reason, (
                    f'expected refusal reason {reason!r}, got {excinfo.value.reason!r}'
                )
                assert list(captured) == [], (
                    f"refusal {reason!r} is raised for the caller's boundary to report; "
                    f'got {captured}'
                )
                assert not executor.run_in_progress(), (
                    f'refusal {reason!r} must leave the runner idle'
                )

    def test_start_refused_while_recording_holds_activity_claim(
        self, executor, tmp_path, centre_posts
    ):
        """start()-tier twin of the loop above.

        The session's activity claim is checked at the commitment point,
        after prepare() has already succeeded, so a live video recording
        refuses the run through the same refusal funnel. The refusal
        must not disturb the recording's claim, and the runner must stay
        fully usable once the recording releases it.
        """
        captured = _capture_notifications(centre_posts)
        plan = _prepare(executor, _make_single_step_protocol(), tmp_path)
        recording = executor._activity_claim.try_claim('recording')
        assert recording
        try:
            with pytest.raises(ProtocolRunRefusedError) as excinfo:
                executor.start(plan)
            assert executor._activity_claim.owner == 'recording', (
                "a refused start must not steal or release the recording's claim"
            )
        finally:
            recording.release()
        # A recording holding the scope is the recording's own condition,
        # under the reason a recording start already uses for it.
        assert (excinfo.value.reason, excinfo.value.title) == (
            'recording_active',
            'Recording Active',
        )
        assert 'recording' in excinfo.value.message.lower(), (
            'the recording-holder branch must name the recording, not the '
            f'generic other-activity copy; got {excinfo.value.message!r}'
        )
        assert list(captured) == [], f'the refusal is raised, not posted; got {captured}'
        assert not executor.run_in_progress(), 'a start()-tier refusal must leave the runner idle'
        # Not wedged: with the claim released, the next run completes.
        _run_to_completion(executor, _make_single_step_protocol(), tmp_path)

    def test_start_refused_while_a_diagnostic_holds_activity_claim(
        self, executor, tmp_path, centre_posts
    ):
        """A diagnostic holds the scope the way a run does, so a run start
        during one is refused, names it, and leaves its claim alone."""
        captured = _capture_notifications(centre_posts)
        plan = _prepare(executor, _make_single_step_protocol(), tmp_path)
        diagnostic = executor._activity_claim.try_claim('diagnostic')
        assert diagnostic
        try:
            with pytest.raises(ProtocolRunRefusedError) as excinfo:
                executor.start(plan)
            assert diagnostic.holds, "a refused start must not touch the diagnostic's claim"
        finally:
            diagnostic.release()
        assert excinfo.value.reason == 'exclusive_activity_running'
        assert 'diagnostic' in excinfo.value.message, excinfo.value.message
        assert list(captured) == [], f'the refusal is raised, not posted; got {captured}'

    def test_a_run_is_refused_at_prepare_while_someone_else_holds_control(self, executor, tmp_path):
        """While a client holds the control session, a run asked for by
        anyone else is refused at its first gate with the class every door
        refuses a held session with, naming the session, and the holder's own
        run passes that gate."""
        claim = executor._activity_claim
        with calling(Caller.REST):
            controller = claim.take_control('plate reader', finishing=lambda: None)
        try:
            with pytest.raises(ControlSessionRefusedError) as excinfo:
                _prepare(executor, _make_single_step_protocol(), tmp_path)
            assert excinfo.value.reason == 'control_session_held'
            assert excinfo.value.control_session == 'plate reader'
            assert excinfo.value.holder_trigger == Caller.REST
            assert claim.holder is None, 'a refused run takes nothing'
            with acting(controller):
                _prepare(executor, _make_single_step_protocol(), tmp_path)
        finally:
            claim.end_control(controller.id)


class TestARunThatFailsValidationIsRefusedWithItsErrors:
    """A run whose pre-run validation fails is refused before it starts,
    titled for the person, its words the first five errors. That the
    refusal is raised with its reason and posts nothing is the funnel
    loop's (``TestTheRefusalFunnel``)."""

    def _refused_with(self, errors):
        runner = bare_capture_runner()
        kwargs = scr_run_kwargs()
        kwargs['protocol'].validate_for_run.return_value = errors
        with pytest.raises(ProtocolRunRefusedError) as refused:
            runner.prepare(**kwargs)
        assert refused.value.reason == 'validation_failed'
        return runner, kwargs['protocol'], refused.value

    def test_it_is_titled_for_the_person_and_nothing_starts(self):
        runner, protocol, refusal = self._refused_with(['step 1: X position outside axis limits'])
        assert refusal.title == 'Validation failed', (
            f"the refusal's title must be 'Validation failed'; got {refusal.title!r}"
        )
        assert not protocol.copy_for_execution.called, (
            'run must abort at validation, before snapshotting the protocol'
        )
        assert not runner.run_in_progress(), 'run must not start'

    def test_its_words_list_five_errors_and_count_the_rest(self):
        errors = [f'error number {i}' for i in range(1, 8)]
        _, _, refusal = self._refused_with(errors)
        body = refusal.message
        for i in range(1, 6):
            assert f'error number {i}' in body, f'first five errors must be listed; got: {body}'
        assert 'error number 6' not in body and 'error number 7' not in body, (
            f'errors past the fifth must be truncated from the words; got: {body}'
        )
        assert body.endswith('... and 2 more'), (
            f'the errors past the fifth are counted, never sent to the log; got: {body}'
        )


def test_every_runner_refusal_reason_is_covered():
    """Census guard: the refusal's declared reasons, the source and the coverage map agree.

    Collects every reason literal fed to a _refuse funnel (or a direct
    ProtocolRunRefusedError construction) in every module under src/_lumascope/modules/
    and diffs the set, in both directions, against the reasons
    ProtocolRunRefusedError declares a cause for (with RunCheckFailedError's
    two), and those against RUNNER_REFUSAL_COVERAGE: the type's table is the
    vocabulary, so no second list of the reasons is kept here.
    The modules are discovered, not listed: a hand-kept list once missed
    src/_lumascope/modules/protocol.py for a commit, and a refusal added in a module
    nobody listed escaped the census in silence. A reason the census
    cannot read as a literal fails it, unless it is a funnel handing on
    its own parameter, whose callers' literals are collected instead, or
    an interlock's entry in ``REFUSED_BEFORE_MOTION``, whose values are.
    This is what makes the refusal suite's enumeration unmissable
    instead of remembered: exclusive_activity_running shipped with zero
    coverage because nothing coupled the scenario list to the refusal
    vocabulary.
    """
    import typing

    from _lumascope.lib.stage_interlock import REFUSED_BEFORE_MOTION
    from _lumascope.modules.common_utils import NoRoomToStart
    from _lumascope.modules.sequenced_capture_runner import FilesStillWriting
    from tests import ast_seams

    raised = set()
    unread = []
    # A start's free-space refusal and its file-drain refusal are each one
    # judge's answer, handed on as it came (``reason=no_room.reason``): their
    # reasons are the ones the record's type admits, read from that type,
    # never a second list kept here.
    judges = {
        judge: set(typing.get_args(typing.get_type_hints(record)['reason']))
        for judge, record in (
            ('room_to_start', NoRoomToStart),
            ('files_still_writing', FilesStillWriting),
        )
    }

    class ReasonCollector(ast.NodeVisitor):
        def __init__(self, rel_path):
            self.rel_path = rel_path
            self.params = [set()]
            self.answers = [{}]

        def _visit_def(self, node):
            args = node.args
            names = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
            self.params.append(names)
            # The names this function binds to a judge's answer.
            answers = {}
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call):
                    func = sub.value.func
                    judge = getattr(func, 'attr', None) or getattr(func, 'id', None)
                    if judge in judges:
                        for target in sub.targets:
                            if isinstance(target, ast.Name):
                                answers[target.id] = judges[judge]
            self.answers.append(answers)
            self.generic_visit(node)
            self.answers.pop()
            self.params.pop()

        visit_FunctionDef = visit_AsyncFunctionDef = _visit_def

        def visit_Call(self, node):
            callee = getattr(node.func, 'attr', None) or getattr(node.func, 'id', None)
            # Any _refuse* funnel or _refusal* builder, not one exact spelling:
            # a second refusal site naming its funnel for what it refuses would
            # otherwise be invisible to this census, which is the drift it
            # exists to stop.
            is_funnel = callee is not None and callee.startswith('_refus')
            if is_funnel or callee in ('ProtocolRunRefusedError', 'RunCheckFailedError'):
                for kw in node.keywords:
                    if kw.arg != 'reason':
                        continue
                    handed_on = (
                        isinstance(kw.value, ast.Attribute)
                        and kw.value.attr == 'reason'
                        and isinstance(kw.value.value, ast.Name)
                        and kw.value.value.id in self.answers[-1]
                    )
                    # An open interlock's refusal is read from the interlocks'
                    # one table (``REFUSED_BEFORE_MOTION[interlock]``): its
                    # reasons are the table's values.
                    by_interlock = (
                        isinstance(kw.value, ast.Subscript)
                        and isinstance(kw.value.value, ast.Name)
                        and kw.value.value.id == 'REFUSED_BEFORE_MOTION'
                    )
                    if isinstance(kw.value, ast.Constant):
                        raised.add(kw.value.value)
                    elif by_interlock:
                        raised.update(REFUSED_BEFORE_MOTION.values())
                    elif handed_on:
                        raised.update(self.answers[-1][kw.value.value.id])
                    elif not (isinstance(kw.value, ast.Name) and kw.value.id in self.params[-1]):
                        unread.append(
                            f'{self.rel_path}:{node.lineno} reason={ast.unparse(kw.value)}'
                        )
            self.generic_visit(node)

    for rel_path, tree in ast_seams.iter_package_modules(('src/_lumascope/modules',)):
        ReasonCollector(rel_path).visit(tree)
    assert raised, 'found no refusal reasons in production source; the scan is broken'
    assert not unread, (
        f'refusal reasons this census cannot read: {unread}. Pass the reason as a '
        'literal at the raise, or through a funnel parameter whose callers pass literals.'
    )

    declared = set(ProtocolRunRefusedError.causes) | _RUN_CHECK_FAILED_REASONS
    undeclared = raised - declared
    assert not undeclared, (
        f'refusal reasons raised with no cause declared: {sorted(undeclared)}. '
        'Add each to ProtocolRunRefusedError.causes.'
    )
    unraised = declared - raised
    assert not unraised, (
        f'reasons declared that nothing raises: {sorted(unraised)}. '
        'Retire each from ProtocolRunRefusedError.causes.'
    )

    uncovered = declared - set(RUNNER_REFUSAL_COVERAGE)
    assert not uncovered, (
        f'refusal reasons raised by the runner with no coverage row: {sorted(uncovered)}. '
        'Pin the raise of each (scenario or dedicated test), '
        'then add its row to RUNNER_REFUSAL_COVERAGE.'
    )
    stale = set(RUNNER_REFUSAL_COVERAGE) - declared
    assert not stale, (
        f'coverage rows for reasons the runner no longer raises: {sorted(stale)}. '
        'Retire each row together with its test.'
    )
