# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""Every run ends once, with a reason, and says so to its subscribers.

The defect these cover: the status word was stated at nine sites and
computed at one from a flag that says only "aborted", while the sixteen
sites that know WHY a run died had nowhere to put it. A run could report
'completed' after a writer-lane fault killed it, and no caller could tell
a user Stop from a dead camera.
"""

from __future__ import annotations

import ast
import dataclasses
import threading
from types import SimpleNamespace

import pytest
from unittest.mock import MagicMock

from _lumascope.modules.exceptions import INTERNAL_FAULT_SENTENCE
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.run_outcome import (
    ENDING_TITLES,
    EndingLatch,
    PendingRunOutcome,
    RunEnding,
)
from tests.ast_seams import REPO_ROOT, tracked_files
from tests.protocol_drives import run_identity

MODULES = REPO_ROOT / 'src/_lumascope/modules'


# ---------------------------------------------------------------------------
# The record itself
# ---------------------------------------------------------------------------


class TestEndingLatch:
    def test_the_first_ending_is_the_one_kept(self):
        latch = EndingLatch()
        first = RunEnding(
            'failed', 'position_lost', 'the cause', axes_without_position={'Z': 'unknown'}
        )
        later = RunEnding('failed', 'run_loop_crashed', 'the consequence')

        assert latch.set_if_unset(first) is True
        assert latch.set_if_unset(later) is False, (
            'a later ending overwrote the first; one failure cascades through '
            'several sites and the LAST of them is never the cause'
        )
        assert latch.get() is first

    def test_an_unended_run_has_no_ending(self):
        assert EndingLatch().get() is None

    def test_concurrent_writers_keep_exactly_one_ending(self):
        latch = EndingLatch()
        start = threading.Barrier(8)
        wins, raced = [], []
        # Eight writers of one reason that names no board, each its own
        # message: every one builds its ending and races, and the message
        # says which won.

        def race(i):
            start.wait()
            ending = RunEnding('failed', 'captures_failed', f'writer {i}')
            raced.append(i)
            if latch.set_if_unset(ending):
                wins.append(i)

        threads = [threading.Thread(target=race, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert sorted(raced) == list(range(8)), f'only writers {sorted(raced)} raced'
        assert len(wins) == 1, f'{len(wins)} writers each believed they were first'
        assert latch.get().message == f'writer {wins[0]}'

    def test_a_reason_is_a_member_of_the_published_set_and_any_other_word_is_refused(self):
        # A caller branches on the reason, so it is one closed set the
        # reference lists, and the titles are that set's, not a second list.
        from lumascope import RunEndReason

        assert set(ENDING_TITLES) == set(RunEndReason)
        assert RunEnding('aborted', 'stopped', 'Stopped by test').reason is RunEndReason.STOPPED
        with pytest.raises(TypeError, match="'user_stop'"):
            RunEnding('aborted', 'user_stop', 'not a run ending')

    def test_the_record_cannot_be_mutated_after_the_fact(self):
        ending = RunEnding('aborted', 'stopped', 'Stopped by test')
        with pytest.raises(dataclasses.FrozenInstanceError):
            ending.status = 'completed'


# ---------------------------------------------------------------------------
# The census guard: every site that can end a run names its cause, and no
# site can state an ending without one.
# ---------------------------------------------------------------------------

# Every reason a run may end with is a row of the one table that titles it:
# a new fault site fails this test until its reason has a row -- which is the
# point: the vocabulary is a contract with REST and the SDK, not an ad-hoc
# string, and it is kept in one place.
COVERAGE = set(ENDING_TITLES)

ENDING_FILES = [
    'protocol_run_loop.py',
    'protocol_step_runner.py',
    'protocol_image_writer.py',
    'protocol_recording.py',
    'sequenced_capture_runner.py',
    # The one builder of an ending more than one site makes.
    'run_outcome.py',
]


def _tree(name):
    return ast.parse((MODULES / name).read_text()), name


def _recorded_reasons():
    """Every reason literal handed to the funnel or to a RunEnding."""
    found = set()
    for name in ENDING_FILES:
        tree, _ = _tree(name)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            label = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, 'id', None)
            if label == '_RunStartError':
                # The typed start failure takes its cause first; the fatal
                # funnel takes a RunEnding, read below.
                arg = node.args[0] if node.args else None
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    found.add(arg.value)
            elif label == 'RunEnding':  # noqa: SIM102 -- the call, then its argument, as above
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                    found.add(node.args[1].value)
    return found


def test_every_recorded_reason_is_in_the_vocabulary():
    recorded = _recorded_reasons()
    unknown = recorded - COVERAGE
    assert not unknown, (
        f'these reasons reach a caller but are in no vocabulary: {sorted(unknown)} -- '
        f'add them here and to the API docs, or reuse an existing code'
    )


def test_the_reference_says_what_every_ending_means():
    # Each ending's meaning was once in RunFailedError's docstring for the
    # failures alone; the reference listed the set's values bare.
    from _lumascope.modules.run_outcome import RunEndReason

    reference = (REPO_ROOT / 'docs' / 'api-reference.md').read_text(encoding='utf-8')
    bare = [r.value for r in RunEndReason if f'- `{r.value}` -- ' not in reference]
    assert not bare, f'these endings are listed in the reference with no meaning: {bare}'


def test_every_vocabulary_entry_has_a_producer():
    recorded = _recorded_reasons()
    # 'completed' is built from a module constant rather than at a call site,
    # so it is named here as the one entry with no literal argument.
    dead = COVERAGE - recorded - {'completed'}
    assert not dead, (
        f'these codes are documented but nothing can produce them: {sorted(dead)} -- '
        f'a code no site writes is a promise to a caller that never arrives'
    )


def test_every_ending_that_tells_of_lost_files_is_one_a_site_records():
    # The files report stays quiet after these endings because their popup
    # already told the person; a name no site records would leave that
    # report shown twice, with nothing failing.
    from _lumascope.modules.run_outcome import FILES_LOST_ENDINGS

    unrecorded = FILES_LOST_ENDINGS - _recorded_reasons()
    assert not unrecorded, sorted(unrecorded)


def test_no_cleanup_call_states_an_ending_without_one():
    """_cleanup takes exactly two arguments: the ending and the run it ends.

    Never a bare call, and never a stated None for the run: a cleanup that
    names no run cannot tell its own run from a successor on the same
    runner. The one keyword is ``wait``, which says how to take the lock,
    never what the cleanup ends.
    """
    offenders = []
    for path in [REPO_ROOT / rel for rel in tracked_files(('src/_lumascope/modules',), '*.py')]:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == '_cleanup'
                and (
                    len(node.args) != 2
                    or any(k.arg != 'wait' for k in node.keywords)
                    or (isinstance(node.args[1], ast.Constant) and node.args[1].value is None)
                )
            ):
                offenders.append(f'{path.name}:{node.lineno}')
    assert not offenders, (
        f'these cleanup calls do not pass exactly one ending and the run it ends: '
        f'{offenders} -- a defaulted or omitted ending lets a failure report itself '
        f'as a normal completion to every run_ended subscriber, and a cleanup '
        f'that names no run can end a successor as if it were its own'
    )


def test_every_error_state_write_aborts_the_run_in_the_same_function():
    """ERROR without an abort is the wedge the deleted run-loop gate papered over.

    A step failure that set ERROR but left the loop running re-entered the
    scan path every period, the transition raised, and the run retried
    forever delivering nothing. The gate that caught that is gone; this is
    what replaces it -- the invariant itself, checked at build time.
    """
    offenders = []
    for name in ('protocol_run_loop.py', 'protocol_step_runner.py'):
        tree, _ = _tree(name)
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            sets_error = False
            aborts = False
            for node in ast.walk(fn):
                if isinstance(node, ast.Call):
                    f = node.func
                    label = f.attr if isinstance(f, ast.Attribute) else getattr(f, 'id', None)
                    if label == '_set_state' and any(
                        isinstance(a, ast.Attribute) and a.attr == 'ERROR' for a in node.args
                    ):
                        sets_error = True
                    if label in ('abort_run_fatal', '_abort_run_fatal'):
                        aborts = True
            if sets_error and not aborts:
                offenders.append(f'{name}:{fn.name}')
    assert not offenders, (
        f'these functions put the run in ERROR without aborting it: {offenders} -- '
        f'the loop keeps running, the next period re-enters the scan path, and '
        f'the run retries forever delivering nothing'
    )


# ---------------------------------------------------------------------------
# The endings the runner itself records
# ---------------------------------------------------------------------------


def _stop_stub(loop_ended=False):
    import concurrent.futures

    import _lumascope.modules.sequenced_capture_runner as scr

    cleaned = []
    loop = concurrent.futures.Future()
    if loop_ended:
        loop.set_result(None)
    stub = SimpleNamespace(
        _run_lock=threading.RLock(),
        _is_run_live=lambda: True,
        _run_identity=run_identity(),
        # The handle start() returned for the live run, which a stop names.
        _run_outcome=PendingRunOutcome(),
        _run_handle=None,
        _ending=EndingLatch(),
        protocol_thread=SimpleNamespace(abort=lambda: None),
        # The live run's dispatched loop: still running unless loop_ended.
        _run_loop_future=loop,
        _cleanup=lambda ending, run: cleaned.append(ending),
        LOGGER_NAME='TEST',
    )
    # The runner's own liveness answer, so the stub cannot disagree with it.
    stub._run_handle = scr.EngineRun(stub, stub._run_outcome, scr.RunWriteBatch(MagicMock()))
    stub._last_run = lambda: scr.SequencedCaptureRunner._last_run(stub)
    stub.last_run_started_by = lambda: scr.SequencedCaptureRunner.last_run_started_by(stub)
    stub._is_live_run_locked = lambda run: scr.SequencedCaptureRunner._is_live_run_locked(stub, run)
    return scr, stub, cleaned


class TestTheRunnerRecordsTheStop:
    def test_a_stop_records_that_the_run_was_stopped_and_by_whom(self):
        """A stop names the run, not the caller; the ending records that the
        run was stopped, and its sentence says who stopped it: the caller
        stamped on the stopping thread, code in this process where no host
        stamped it."""
        scr, stub, _cleaned = _stop_stub()
        scr.SequencedCaptureRunner._stop_run(stub, stub._run_handle)

        ending = stub._ending.get()
        assert (ending.status, ending.reason, ending.message) == (
            'aborted',
            'stopped',
            'The run was stopped by code in this process.',
        )

    def test_a_stop_the_gui_makes_says_the_gui_stopped_it(self):
        """The sentence is the stopping thread's stamp, not the starter's."""
        from _lumascope.modules.caller import Caller, calling

        scr, stub, _cleaned = _stop_stub()
        with calling(Caller.GUI):
            scr.SequencedCaptureRunner._stop_run(stub, stub._run_handle)

        assert stub._ending.get().message == 'The run was stopped by LumaViewPro.'

    def test_a_stop_with_nothing_to_stop_records_nothing(self):
        """A Stop that finds its run already ended ended no run, so it must
        leave no reason behind for the NEXT run to report as its own."""
        scr, stub, _ = _stop_stub()
        stub._is_run_live = lambda: False
        scr.SequencedCaptureRunner._stop_run(stub, stub._run_handle)
        assert stub._ending.get() is None

    def test_the_shutdown_unwind_gets_the_same_record(self):
        """A run whose loop ended without unwinding it is unwound by
        force_reset, with the ending it recorded."""
        scr, stub, cleaned = _stop_stub(loop_ended=True)
        scr.SequencedCaptureRunner.force_reset(stub, 'app shutdown')
        assert len(cleaned) == 1
        assert cleaned[0] is stub._ending.get(), (
            'cleanup was handed a different object than the one recorded, so '
            'the two could disagree about how the run ended'
        )

    def test_force_reset_names_itself_and_its_reason(self):
        scr, stub, _ = _stop_stub()
        scr.SequencedCaptureRunner.force_reset(stub, 'app shutdown')

        ending = stub._ending.get()
        assert (ending.status, ending.reason) == ('aborted', 'shutdown')
        assert ending.message == 'app shutdown'


class TestAStartFailureCarriesItsCause:
    def test_a_run_fails_at_its_start_only_for_a_start_failure(self):
        """A ``failed_at_start`` ending is one of the seven a start meets; any other is refused.

        A run that never took a step cannot end for a step's camera failing:
        the ending is refused where it is made, so its outcome event and its
        ``RunFailedToStartError`` never carry a reason only a running run meets.
        """
        from _lumascope.modules.scope_parts import Board

        RunEnding('failed_at_start', 'camera_read_failed', 'The camera did not answer.')
        with pytest.raises(TypeError, match="'steps_failed'"):
            RunEnding('failed_at_start', 'steps_failed', 'Three steps failed.')
        # The one reason both meet: the camera leaving mid-run is a failure too.
        RunEnding('failed', 'camera_disconnected', 'M', unconnected_parts=(Board.CAMERA,))

    def test_each_run_failure_declares_only_the_reasons_it_is_raised_with(self):
        """The start failure's reasons are the start's; a running run's are the rest and the disconnect.

        A REST client maps a fault by the reasons its class publishes: a
        start failure built with ``steps_failed``, a running run's failure
        with ``dispatch_refused``, or the setup's own failure with
        ``camera_lane_stalled`` (the run loop's, never raised) is refused as
        a reason its class does not declare.
        """
        from _lumascope.modules.exceptions import (
            RunFailedError,
            RunFailedToStartError,
            _RunStartError,
        )

        RunFailedToStartError(reason='camera_disconnected', message='m')
        RunFailedError(reason='camera_disconnected', message='m')
        _RunStartError('run_dir_init_failed', 'm')
        wrong = {
            'RunFailedToStartError steps_failed': lambda: RunFailedToStartError(
                reason='steps_failed', message='m'
            ),
            'RunFailedError dispatch_refused': lambda: RunFailedError(
                reason='dispatch_refused', message='m'
            ),
            '_RunStartError camera_lane_stalled': lambda: _RunStartError(
                'camera_lane_stalled', 'm'
            ),
        }
        built = []
        for label, build in wrong.items():
            try:
                build()
            except TypeError:
                continue
            built.append(label)
        assert not built, f'built with a reason its class should not declare: {built}'

    def test_a_typed_start_failure_keeps_its_code_and_sentence(self):
        import _lumascope.modules.sequenced_capture_runner as scr
        from _lumascope.modules.exceptions import _RunStartError

        cleaned = []
        stub = SimpleNamespace(
            _run_dir=None,
            _ending=EndingLatch(),
            _cleanup=lambda ending, run: cleaned.append(ending),
            LOGGER_NAME='TEST',
        )
        stub._unwind_run_not_begun = lambda ending, run: (
            scr.SequencedCaptureRunner._unwind_run_not_begun(stub, ending, run)
        )
        stub.end_run_not_begun = lambda ending, run: scr.SequencedCaptureRunner.end_run_not_begun(
            stub, ending, run
        )
        scr.SequencedCaptureRunner._fail_run_at_start(
            stub,
            _RunStartError('capture_location_failed', 'Pick a folder.'),
            PendingRunOutcome(),
        )

        ending = stub._ending.get()
        assert ending.status == 'failed_at_start'
        assert ending.reason == 'capture_location_failed'
        assert ending.message == 'Pick a folder.'
        # No loop ever ran to unwind it, so start()'s own unwind does, once.
        assert cleaned == [ending]

    def test_an_untyped_failure_does_not_put_a_traceback_in_front_of_the_user(self):
        import _lumascope.modules.sequenced_capture_runner as scr

        stub = SimpleNamespace(
            _run_dir=None,
            _ending=EndingLatch(),
            _unwind_run_not_begun=lambda ending, run: None,
            LOGGER_NAME='TEST',
        )
        stub.end_run_not_begun = lambda ending, run: scr.SequencedCaptureRunner.end_run_not_begun(
            stub, ending, run
        )
        scr.SequencedCaptureRunner._fail_run_at_start(
            stub,
            RuntimeError('SerialException: device reports readiness but returned no data'),
            PendingRunOutcome(),
        )

        ending = stub._ending.get()
        assert ending.reason == 'start_failed'
        assert 'SerialException' not in ending.message, (
            f'a raw exception string reached a field a popup shows and a REST '
            f'handler serialises: {ending.message!r}'
        )
        assert INTERNAL_FAULT_SENTENCE in ending.message, ending.message


# ---------------------------------------------------------------------------
# Which ending wins, and what the sample does about it
# ---------------------------------------------------------------------------


def _cleanup_stub(latched=None, forced_dark=False):
    """A runner far enough along to reach cleanup's single read."""
    fatal = threading.Event()
    if forced_dark:
        fatal.set()
    latch = EndingLatch()
    if latched is not None:
        latch.set_if_unset(latched)
    # MagicMock-backed: _cleanup_inner builds run_cleanup's whole kwarg list
    # before calling it, so every attribute it reads must exist. Only the ones
    # this test reasons about are pinned; the rest are inert.
    import _lumascope.modules.sequenced_capture_runner as scr

    stub = MagicMock()
    stub._behind_schedule_s = lambda: None
    # The run this cleanup is for is the runner's current run.
    stub._last_run.return_value = scr.EngineRun(
        stub, PendingRunOutcome(), scr.RunWriteBatch(MagicMock())
    )
    stub._is_run_live = lambda: True
    stub._ending = latch
    stub._fatal_abort_event = fatal
    stub._image_writer = None  # no video lane to drain
    # The ending is read through the runner's own account of its captures;
    # with no writer it hands the ending back unchanged.
    stub._account_for_captures = lambda ending: scr.SequencedCaptureRunner._account_for_captures(
        stub, ending
    )
    return stub


def _run_cleanup_args(monkeypatch, stub, stated):
    """Drive _cleanup_inner and hand back what it told run_cleanup."""
    import _lumascope.modules.sequenced_capture_runner as scr

    seen = {}

    def _fake_run_cleanup(**kwargs):
        seen.update(kwargs)
        return True

    monkeypatch.setattr(scr, 'run_cleanup', _fake_run_cleanup)
    scr.SequencedCaptureRunner._cleanup_inner(stub, stated, stub._last_run(), [])
    return seen


COMPLETED = RunEnding('completed', 'completed', 'The run finished normally.')
STOPPED = RunEnding('aborted', 'stopped', 'Stopped by test')


class TestTheLatchOutranksTheWordTheLoopStated:
    def test_a_writer_fatal_after_the_loop_said_completed_reports_failed(self, monkeypatch):
        """The writer lanes keep draining after the loop has said its word.
        A disk floor or a dead video writer hit during that drain used to be
        reported as a completed run, because cleanup took the loop's word.
        """
        stub = _cleanup_stub(
            latched=RunEnding('failed', 'video_writer_died', 'the lane died'),
            forced_dark=True,
        )
        seen = _run_cleanup_args(monkeypatch, stub, COMPLETED)

        assert seen['ending'].status == 'failed'
        assert seen['ending'].reason == 'video_writer_died', (
            f'the run reported the word the loop had already stated instead of '
            f'the fault that killed it: {seen["ending"]}'
        )

    def test_an_unended_run_keeps_the_word_its_caller_stated(self, monkeypatch):
        stub = _cleanup_stub(latched=None)
        seen = _run_cleanup_args(monkeypatch, stub, COMPLETED)
        assert seen['ending'] is COMPLETED

    def test_a_stop_then_a_fatal_stays_a_stop_but_still_goes_dark(self, monkeypatch):
        """Two disciplines at once: the user's Stop is why the run ended
        (first-wins), and the fault that darkened the sample still forces the
        LED policy off, whatever the end-state setting says.
        """
        stub = _cleanup_stub(latched=STOPPED, forced_dark=True)
        seen = _run_cleanup_args(monkeypatch, stub, COMPLETED)

        assert (seen['ending'].status, seen['ending'].reason) == ('aborted', 'stopped')
        assert seen['forced_dark'] is True, (
            'the sample was force-darkened by a fault; cleanup must not restore '
            'the pre-run channels over it'
        )

    def test_a_stop_with_no_fault_keeps_the_configured_end_state(self, monkeypatch):
        stub = _cleanup_stub(latched=STOPPED, forced_dark=False)
        seen = _run_cleanup_args(monkeypatch, stub, STOPPED)
        assert seen['forced_dark'] is False, (
            'a user Stop is not a fault; forcing dark here would override the '
            "user's own end-state policy"
        )


class TestTheRunLoopsOwnEndings:
    def test_a_crashed_run_loop_is_told_as_lumaviewpros_failure(self):
        """The safety net used to hand cleanup the bare word 'failed', then
        the exception's own text, a programmer's. The ending names the crash
        and the person reads that LumaViewPro hit an internal fault and to
        send a support report; the text stays in the log."""
        from tests.protocol_drives import protocol_step, run_loop_ready_runner

        runner = run_loop_ready_runner(protocol_step())
        loop = runner._run_loop_executor
        loop._run_loop_inner = MagicMock(side_effect=RuntimeError('the loop died here'))

        loop.run_loop(runner._last_run())

        # Through the funnel, as every run-killing fault: it records the
        # ending and shows it (the writer is this harness's mock).
        ((recorded, domain),) = [
            c.args for c in runner._image_writer._abort_run_fatal.call_args_list
        ]
        assert (recorded.reason, domain) == ('run_loop_crashed', 'Protocol')
        assert INTERNAL_FAULT_SENTENCE in recorded.message
        assert 'the loop died here' not in recorded.message
        ending = runner._cleanup.call_args.args[0]
        assert ending == recorded, (
            'cleanup was handed a different ending than the one the funnel recorded'
        )

    def test_the_disk_floor_aborts_outside_the_handler_that_swallows_probes(self, monkeypatch):
        """The abort used to sit inside the try whose except logs 'proceeding
        anyway'; a raise from the probe dropped the abort and the run walked
        into the next step on a full disk.
        """
        from tests.disk_fakes import free_space_is
        from tests.protocol_drives import a_frame_sizing, protocol_step, run_loop_ready_runner

        runner = run_loop_ready_runner(protocol_step())
        runner._parent_dir = '/tmp'
        # Real numbers: the estimate is added to the headroom and compared
        # against a float, so a mock here raises and the run ends as a crash
        # -- masking the case under test.
        runner._protocol.estimate_write_mb.return_value = 500.0
        runner._protocol.num_steps = 1
        # start() always sets these from the run's plan; the bare harness
        # does not, and the run loop reads them to size the run.
        runner._video_sizing_fps = 30.0
        runner._has_video = False
        runner._frame_sizing = a_frame_sizing()
        free_space_is(monkeypatch, 12.0)

        runner._run_loop_executor.run_loop(runner._last_run())

        aborts = runner._image_writer._abort_run_fatal.call_args_list
        assert len(aborts) >= 1, 'a disk floor below the run estimate must end the run'
        ending, _domain = aborts[0].args
        assert ending.reason == 'disk_space_critical'
        assert 'is too full for a scan of 1 steps' in ending.message, (
            f'the message must name the write it refused; got {ending.message!r}'
        )
        # The step count is bound on the scan's first check and read after
        # it: a dropped binding would say 0 steps, a dropped initialiser crash.
        assert 'a scan of 1 steps' in ending.message, ending.message


# ---------------------------------------------------------------------------
# The ending a caller holds
# ---------------------------------------------------------------------------


def _plain_scan_protocol(session):
    """The steps a composite would capture, for a NON-composite run.

    Borrowed from production assembly rather than hand-rolled: what makes
    this a scan is the run MODE, not which positions it visits.
    """
    import _lumascope.modules.config_helpers as config_helpers

    input_config = config_helpers.get_composite_capture_config_from_settings(
        session.settings_snapshot,
        session.scope.objective_helper,
        position=session.plate_position,
    )
    return session.scope.protocols.create_protocol(input_config=input_config)


def test_only_a_disconnect_ending_names_boards():
    """A run that lost its hardware names each board it lost; no other ending names a board.

    The camera alone is ``'camera_disconnected'``, as a recording's ending is;
    any other board, or several, is ``'hardware_disconnected'``.
    """
    from _lumascope.modules.run_outcome import disconnected_ending
    from _lumascope.modules.scope_parts import Board

    both = disconnected_ending((Board.LED, Board.CAMERA), at_start=False)
    assert (both.reason, both.unconnected_parts) == (
        'hardware_disconnected',
        (Board.LED, Board.CAMERA),
    )
    camera = disconnected_ending((Board.CAMERA,), at_start=True)
    assert (camera.status, camera.reason, camera.title) == (
        'failed_at_start',
        'camera_disconnected',
        'Camera Disconnected',
    )
    for wrong in (
        lambda: RunEnding('failed', 'hardware_disconnected', 'Something disconnected.'),
        lambda: RunEnding(
            'failed', 'hardware_disconnected', 'M', unconnected_parts=(Board.CAMERA,)
        ),
        lambda: RunEnding('failed', 'camera_disconnected', 'M', unconnected_parts=(Board.LED,)),
        lambda: RunEnding('failed', 'position_lost', 'Z lost.', unconnected_parts=(Board.MOTOR,)),
    ):
        with pytest.raises(TypeError):
            wrong()


def test_only_a_lost_position_ending_names_axes():
    """A run that lost a position names each axis without one; no other ending names an axis."""
    from _lumascope.modules.axes import AxisState

    lost = {'X': AxisState.UNKNOWN}
    assert (
        RunEnding(
            'failed', 'position_lost', 'X lost.', axes_without_position=lost
        ).axes_without_position
        == lost
    )
    for wrong in (
        lambda: RunEnding('failed', 'position_lost', 'A position was lost.'),
        lambda: RunEnding('failed', 'captures_failed', 'M', axes_without_position=lost),
    ):
        with pytest.raises(TypeError):
            wrong()


class TestTheCallerHoldsTheEndingOfTheRunItStarted:
    """The run's ending reaches the caller that asked for the run.

    Sixteen sites could end a run and none of the answers left the
    process: start_single_scan dropped what it started, and
    wait_for_completion was one bit with three meanings ("completed",
    "timed out", "never started"). A caller could not tell a user Stop
    from a dead camera from a run that was refused.
    """

    def test_a_scan_hands_back_the_ending_its_subscribers_were_told(self, tmp_path):
        from tests.test_composite_run_e2e import headless_settings, open_composite_session

        reported = {}
        with open_composite_session(headless_settings(tmp_path)) as (session, runner):
            pending = runner.start_single_scan(
                _plain_scan_protocol(session),
                parent_dir=str(tmp_path),
                events=RunEvents(run_ended=lambda ended: reported.update(outcome=ended.outcome)),
            )
            assert pending is not None, (
                'start_single_scan committed a run and handed back nothing; the '
                'caller has no way to learn how its own run ended'
            )
            settled = pending.result(timeout=60)

        assert settled is not None, 'the committed run never settled its outcome'
        # The same fact through both channels. A caller that waits and a
        # subscriber that is called back must not be able to disagree about
        # the run they are both describing.
        assert settled.status == reported['outcome'].status == 'completed', (
            f'the waiter was told {settled.status!r} and the run_ended '
            f'subscriber {reported["outcome"].status!r}'
        )
        assert settled.reason == reported['outcome'].reason

    def test_a_completed_scan_carries_no_merge_verdict(self, tmp_path):
        # A scan has no merge, so the merge fields say nothing rather than
        # inventing a code. 'not_a_composite_run' in the field a caller
        # branches on for merge failures read as one.
        from tests.test_composite_run_e2e import headless_settings, open_composite_session

        with open_composite_session(headless_settings(tmp_path)) as (session, runner):
            pending = runner.start_single_scan(
                _plain_scan_protocol(session),
                parent_dir=str(tmp_path),
            )
            settled = pending.result(timeout=60)

        assert settled is not None
        assert (settled.status, settled.artifact_path, settled.merge_reason) == (
            'completed',
            None,
            None,
        ), (
            f'a scan reported artifact_path={settled.artifact_path!r} '
            f'merge_reason={settled.merge_reason!r}'
        )
