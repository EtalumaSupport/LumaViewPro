# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A composite is a terminal, API-observable outcome.

An L2 caller that starts a composite must learn, through the runner
surface, whether the MERGE succeeded and where the artifact landed -- or
get a typed failure. A run that reports 'completed' while the merged file
is missing, with the merge error reaching only a notification, hides the
failure from every headless caller: exactly the boundary the composite
run kind exists to fix.

The merge itself, and the run-scoped outcome object every terminal path
resolves, are the next build stage. The contract is pinned here first so
that stage has a target it must satisfy, rather than being declared done
against a surface nobody asserted.
"""

import concurrent.futures
import pathlib
from unittest.mock import MagicMock

import pytest

from _lumascope.modules.exceptions import CaptureError
from _lumascope.modules.lumascope_api.illumination import LedEndPolicy
from _lumascope.modules.notification_center import OutcomeKind, outcome_of
from _lumascope.modules.protocol_state_machine import SequencedCaptureRunMode
from _lumascope.modules.operation import Operation
from _lumascope.modules.run_outcome import PendingRunOutcome, RunEnding
from tests.test_composite_run_config import _settings
from tests.objective_records import objective
from _lumascope.modules.coord_transformations import PlateLocation
from tests.stock_channels import LED0


def _runner(acquiring=('BF', LED0)):
    """A ProtocolRunner over a mocked session and engine.

    Real config assembly, mocked engine: this pins what the composite
    surface RETURNS, not what the engine does with the plan.
    """
    from _lumascope.modules.protocol_runner import ProtocolRunner

    session = MagicMock()
    session.settings = _settings(acquiring=acquiring)
    session.capture_settings_snapshot.return_value = session.settings
    session.settings_snapshot = session.settings
    session.plate_position_on.return_value = PlateLocation(x_mm=1.0, y_mm=2.0, z_um=3.0)
    session.scope.objective_helper.get_objective_info.return_value = objective(magnification=10)
    # No control session is held and the scope is free: the engine's judge
    # and its first gate refuse nothing.
    session._sequenced_capture_runner.control_refusal.return_value = None
    session._sequenced_capture_runner.refuse_a_run_now.return_value = None
    return ProtocolRunner(session, engine=session._sequenced_capture_runner)


class TestCompositeRunsAsItsOwnKind:
    def test_the_run_is_prepared_as_a_composite(self):
        runner = _runner()
        runner.run_composite()
        run_mode = runner._executor.prepare.call_args.kwargs['run_mode']
        assert run_mode is SequencedCaptureRunMode.SINGLE_COMPOSITE

    def test_the_run_captures_exactly_one_scan(self):
        runner = _runner()
        runner.run_composite()
        assert runner._executor.prepare.call_args.kwargs['max_scans'] == 1

    def test_pre_run_lit_channels_are_restored_at_the_end(self):
        # A composite ends by handing the scope back as it was found; the
        # scan/protocol default of forcing every LED dark is a different
        # policy and would leave an interactive user's channel off.
        runner = _runner()
        runner.run_composite()
        assert runner._executor.prepare.call_args.kwargs['run_mode'].led_end_policy is (
            LedEndPolicy.RETURN_TO_ORIGINAL
        )

    def test_frames_are_saved(self):
        # The merge reads its per-channel frames back off disk, so a
        # composite that saved nothing has nothing to merge.
        runner = _runner()
        runner.run_composite()
        assert runner._executor.prepare.call_args.kwargs['enable_image_saving'] is True

    def test_the_scan_and_protocol_paths_still_force_leds_dark(self):
        # The end-state became a parameter for the composite's sake; the
        # two callers that had it hardcoded must be unchanged by that.
        from _lumascope.modules.protocol import Protocol

        runner = _runner()
        protocol = MagicMock(spec=Protocol)
        runner.start_single_scan(
            protocol=protocol,
        )
        assert runner._executor.prepare.call_args.kwargs['run_mode'].led_end_policy is (
            LedEndPolicy.OFF
        )

        runner.start_protocol(
            protocol=protocol,
        )
        assert runner._executor.prepare.call_args.kwargs['run_mode'].led_end_policy is (
            LedEndPolicy.OFF
        )


class TestCompositeOutcomeIsObservable:
    """B17: the merge, not the capture, is what the caller learns about."""

    _COMPLETED = RunEnding('completed', 'completed', 'The run finished.')

    def _runner_whose_run(
        self,
        ending,
        *,
        artifact_path=None,
        merge_reason=None,
        merge_failure=None,
        settle=True,
    ):
        runner = _runner()
        settled = PendingRunOutcome()
        if settle and artifact_path is None and merge_reason is None:
            # A run that owes no merge is settled by its cleanup.
            settled.resolve_if_pending(ending)
        elif settle:
            token = settled.arm(ending)
            settled.resolve(
                token,
                artifact_path=artifact_path,
                merge_reason=merge_reason,
                merge_failure=merge_failure,
            )
        # The run's operation, done with the settled outcome when the run
        # has ended.
        run = Operation()
        if settle:
            concurrent.futures.Future.set_result(run, settled.wait(timeout_s=0))
        runner._executor.start.return_value = run
        return runner

    def test_run_composite_returns_the_merged_artifact_path(self):
        runner = self._runner_whose_run(
            self._COMPLETED, artifact_path=pathlib.Path('/runs/1/A1_Composite_1.tiff')
        )

        assert runner.run_composite().artifact_path == pathlib.Path(
            '/runs/1/A1_Composite_1.tiff'
        ), (
            'an L2 caller must learn WHERE the merged composite landed; '
            'returning nothing makes a missing artifact indistinguishable '
            'from a successful merge'
        )

    # The merge's own reason is the failure's; another vocabulary's is its field.
    @pytest.mark.parametrize(
        ('merge_reason', 'merge_failure'),
        [('merge_raised', 'write_batch_timeout'), ('no_run_dir', None)],
    )
    def test_a_completed_run_whose_merge_produced_nothing_names_the_merge(
        self, merge_reason, merge_failure
    ):
        runner = self._runner_whose_run(
            self._COMPLETED, merge_reason=merge_reason, merge_failure=merge_failure
        )

        with pytest.raises(CaptureError) as excinfo:
            runner.run_composite()
        assert (excinfo.value.reason, excinfo.value.merge_failure) == (
            merge_reason,
            merge_failure,
        ), (
            'the failure must CARRY its machine-readable cause, so a caller '
            'can tell an aborted run from a failed merge from a timeout '
            'without pattern-matching the prose'
        )
        assert merge_reason not in str(excinfo.value), (
            'the words are a sentence; the code is reason'
        )

    @pytest.mark.parametrize(
        ('status', 'reason'),
        [('aborted', 'stopped'), ('failed', 'position_lost'), ('failed', 'disk_space_critical')],
    )
    def test_a_run_that_never_completed_names_its_own_ending(self, status, reason):
        # There was no merge to blame: the run died first, so merge_reason
        # is empty and the code the caller gets is why the RUN stopped.
        # Collapsing both into one field is what made 'aborted' and
        # 'merge_wrote_no_file' indistinguishable to anyone deciding what to retry.
        # A lost position names its axes; neither other ending names any.
        lost = {'Z': 'unknown'} if reason == 'position_lost' else None
        runner = self._runner_whose_run(
            RunEnding(status, reason, 'The run did not finish.', axes_without_position=lost)
        )

        with pytest.raises(CaptureError) as excinfo:
            runner.run_composite()
        assert excinfo.value.reason == 'run_not_completed'
        assert excinfo.value.run_ending == reason, (
            f'a run that ended {status!r} for {reason!r} reported '
            f'{excinfo.value.run_ending!r} to its caller'
        )

    def test_an_outcome_that_never_settles_raises_rather_than_hanging(self):
        """The caller's own timeout_s ran out: a TimeoutError, quiet, as every
        run's waiting form raises, holding the run that is still going."""
        runner = self._runner_whose_run(self._COMPLETED, settle=False)

        with pytest.raises(TimeoutError) as excinfo:
            runner.run_composite(timeout_s=0.05)
        assert excinfo.value.reason == 'still_running'
        assert not excinfo.value.operation.done()
        assert outcome_of(excinfo.value).kind == OutcomeKind.QUIET

    def test_a_refused_run_reaches_the_caller_as_a_refusal(self):
        # "Started, but with no outcome to wait on" is no longer a state
        # that can occur: start() either commits and hands back this run's
        # own outcome, or refuses. What the caller must never do is wait on
        # a run that does not exist, and that is still pinned here -- the
        # refusal has to arrive as a refusal rather than as a merge failure.
        from _lumascope.modules.exceptions import ProtocolRunRefusedError

        runner = _runner()
        runner._executor.start.side_effect = ProtocolRunRefusedError(
            'already_running', 'Another run is already in progress.'
        )

        with pytest.raises(ProtocolRunRefusedError):
            runner.run_composite()
