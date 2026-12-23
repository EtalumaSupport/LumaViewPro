# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What a composite run does when a capture, or the merge, does not work.

``test_composite_run_e2e`` proves the happy path reaches a readable file.
The failures are the other half of the same contract, and they are the
half a caller actually has to branch on: a run where one channel
produced nothing must not report the same thing as a run where every
channel landed. Three behaviours are pinned here.

A capture fails when the camera delivers no frame at all -- the grab
returns no image within its budget. That is the lever every test in this
file uses, by substituting the driver's own ``grab_new_capture``;
nothing here mocks the engine, the runner, the session, or a driver.

A DARK frame is deliberately not a failure. A frame with no pixel above
the dark floor is delivered, saved, and recorded with ``dark_saved`` on
its evidence row, because pixel content says nothing about whether the
illumination worked and a dark image is a real observation the operator
can see. Anything reading this file for the old behaviour -- a black
test pattern tripping a rejection -- is reading a contract that was
deliberately removed.

A capture that produced nothing leaves NO image file; what a dark
capture leaves is an ordinary image file plus the record of its
darkness.

A rejected capture leaves NO image file: the writer records a
``capture_failed`` row in the run's ``protocol_record.tsv`` and returns
before ``save_image``. So the merge sees a directory with one frame per
SUCCESSFUL channel, and the per-channel detail lives in the record and
the log rather than in the outcome the caller waits on.
"""

import csv
import logging
import pathlib

import pytest

from _lumascope.modules.exceptions import CaptureError
from _lumascope.modules.config_helpers import get_composite_channels
from _lumascope.modules.image_mode import OutputFormat
from _lumascope.modules.run_events import RunEvents
from tests.test_composite_run_e2e import (
    headless_settings,
    open_composite_session,
    single_run_dir,
)
from tests.stock_channels import LED0, LED1, LED2

# The invariant middle of the substitution notice
# config_helpers.get_composite_image_capture_config_from_settings emits --
# the two format names around it are interpolated. Matching the fixed span
# rather than the whole line keeps the pair of tests below symmetrical:
# the same needle proves the line present in one case and absent in the
# other, so a reworded message cannot quietly turn the absence assertion
# into one that passes for the wrong reason.
_COERCION_LOG_FRAGMENT = 'cannot be merged; this run saves'

# The layer whose steps are made to fail. Every run here acquires BF, which
# comes before LED0 in the drawers' order (BF, PC, DF, LED0, LED1, ...), so a
# run that fails only LED0 always has a successful step before it -- which is what
# makes the strike counter's reset, not just its increment, observable.
_FAILING = LED0


def _fail_these_channels(camera, step_colors, failing):
    """Run events that make the camera deliver NO FRAME for *failing*
    channels' steps.

    A black test pattern used to serve as the failure here, but darkness
    is no longer a capture failure -- a dark frame is delivered, saved
    and recorded as dark. What still produces nothing is a grab that
    never returns a frame, so that is what these events induce; the
    contracts the tests assert (the channel is recorded as having
    captured nothing, the merge is skipped, the strike counter trips)
    are unchanged.

    ``step_started`` fires synchronously on the protocol thread before the
    step it names is positioned and lit (headless has no UI dispatcher, so
    the delivery calls straight through), which makes it the one event that
    can arm a per-channel condition ahead of that channel's capture. Every
    step gets it, step 0 included.

    The step index is 0-based; *step_colors* is the run's layer order.
    """

    real_grab = camera.grab_new_capture

    def step_started(started):
        color = step_colors[started.step_index]
        if color in failing:
            camera.grab_new_capture = lambda timeout_s: None
        else:
            camera.grab_new_capture = real_grab

    return RunEvents(step_started=step_started)


def _record_rows(run_dir):
    """The run's execution-record rows, as dicts keyed by column name.

    The record is a TSV behind three preamble lines (a file header, a
    version, and the protocol path); the fourth line is the column row.
    """
    record = pathlib.Path(run_dir) / 'protocol_record.tsv'
    assert record.exists(), f'the run wrote no execution record in {run_dir}'
    with open(record, encoding='utf-8', newline='') as fp:
        rows = list(csv.reader(fp, delimiter='\t'))
    columns = rows[3]
    # strict: a row that does not fit the column header is a malformed
    # record, and silently truncating it would hide exactly the missing
    # failure row these tests read the file to find.
    return [dict(zip(columns, row, strict=True)) for row in rows[4:]]


def _failed_step_names(run_dir):
    """Step names the record marks as having captured nothing."""
    return [
        row['Step Name'] for row in _record_rows(run_dir) if row['Filename'] == 'capture_failed'
    ]


class TestAChannelThatCapturesNothing:
    """One channel comes back black; what the caller is told about it."""

    def test_two_channels_with_one_failure_merge_nothing(self, tmp_path):
        # A composite is built from every channel its run recorded or not at
        # all: the channel that captured nothing fails the merge's one group,
        # which is not mistaken for a one-image group with nothing to merge.
        # The caller gets a resolved, not-merged outcome; the channel that
        # failed is named in the run record and in the merge's failure.
        settings = headless_settings(tmp_path, acquiring=('BF', _FAILING))
        with open_composite_session(settings) as (_session, runner):
            outcome = runner.start_composite(
                parent_dir=str(tmp_path),
                events=_fail_these_channels(
                    _session.scope._camera_driver, ('BF', _FAILING), {_FAILING}
                ),
            )
            settled = outcome.result(timeout=120)

            assert settled is not None, 'the run never settled its outcome'
            assert settled.artifact_path is None, (
                f'a run that captured one of two channels reported a merge: {settled}'
            )
            assert settled.artifact_path is None, (
                f'a failed merge handed back a path: {settled.artifact_path}'
            )

            run_dir = single_run_dir(tmp_path)
            assert any(_FAILING in name for name in _failed_step_names(run_dir)), (
                f'the run record does not name {_FAILING} as the failed '
                f'channel: {_record_rows(run_dir)}'
            )
            # Asserted last so the facts above are checked either way. The
            # merge failed with the post-processor's own outcome:
            # 'post_processing_failed' is a build whose every group failed,
            # and the runner carries it as the failure beside the merge's
            # own 'merge_raised', so the specific code is not lost.
            assert (settled.merge_reason, settled.merge_failure) == (
                'merge_raised',
                'post_processing_failed',
            ), (
                f'the outcome named the failure {settled.merge_failure!r}; the '
                f'code is what a REST or SDK caller maps to a response, so it '
                f'is part of the contract, not prose'
            )
            # The run reached its end but one channel captured nothing, so
            # the RUN says 'incomplete'; the merge's own word stays in
            # merge_reason. Collapsing the two into one field is what made a
            # caller unable to tell this from a run that aborted.
            assert settled.status == 'incomplete', (
                f'a run whose channel captured nothing reported the RUN as {settled.status!r}'
            )

    def test_a_rejected_capture_leaves_no_image_behind(self, tmp_path):
        # A file for a channel that captured nothing would be worse than
        # no file: the merge reads its inputs off disk, so a black frame
        # on disk is a black channel in the composite rather than a
        # refusal the caller can see.
        settings = headless_settings(tmp_path, acquiring=('BF', _FAILING))
        with open_composite_session(settings) as (_session, runner):
            runner.start_composite(
                parent_dir=str(tmp_path),
                events=_fail_these_channels(
                    _session.scope._camera_driver, ('BF', _FAILING), {_FAILING}
                ),
            ).result(timeout=120)

            run_dir = single_run_dir(tmp_path)
            frames = sorted(p.name for p in run_dir.glob('*.tiff'))
            assert not any(_FAILING in name for name in frames), (
                f'the failed channel left a frame on disk: {frames}'
            )
            assert any('BF' in name for name in frames), (
                f'the channel that DID capture left no frame either, so this '
                f'run failed for some other reason: {frames}'
            )

    def test_the_same_failure_reaches_an_l2_caller_as_a_typed_raise(self, tmp_path):
        # run_composite raises for a run that merged nothing rather than
        # hand back a not-merged outcome a caller might read as a result;
        # it would have to guess whether the run aborted, the merge failed,
        # or the wait expired. The typed error carries the machine-readable
        # reason.
        settings = headless_settings(tmp_path, acquiring=('BF', _FAILING))
        with open_composite_session(settings) as (_session, runner):
            with pytest.raises(CaptureError) as excinfo:
                runner.run_composite(
                    parent_dir=str(tmp_path),
                    events=_fail_these_channels(
                        _session.scope._camera_driver, ('BF', _FAILING), {_FAILING}
                    ),
                )

            assert excinfo.value.reason == 'merge_raised'
            assert excinfo.value.merge_failure == 'post_processing_failed', (
                f'the raise carried {excinfo.value.merge_failure!r}, not the '
                f"post-processor's code for a build whose every group failed"
            )

    def test_three_channels_with_one_failure_merge_nothing(self, tmp_path):
        # Two survivors would make an image, but not the composite asked
        # for: a merge of the other two would hand a user a two-channel
        # image they asked three channels for. The group fails, naming the
        # channel, and no composite is written.
        step_colors = ('BF', _FAILING, LED1)
        settings = headless_settings(tmp_path, acquiring=step_colors)
        with open_composite_session(settings) as (_session, runner):
            outcome = runner.start_composite(
                parent_dir=str(tmp_path),
                events=_fail_these_channels(
                    _session.scope._camera_driver, get_composite_channels(settings), {_FAILING}
                ),
            )
            settled = outcome.result(timeout=120)

            assert settled is not None and settled.artifact_path is None, settled
            assert settled.artifact_path is None, settled
            assert (settled.merge_reason, settled.merge_failure) == (
                'merge_raised',
                'post_processing_failed',
            ), settled
            assert settled.status == 'incomplete', settled

            run_dir = single_run_dir(tmp_path)
            assert not list((run_dir / 'Composite').glob('*')), 'a composite was written'
            assert any(_FAILING in name for name in _failed_step_names(run_dir)), (
                f'the record does not say which channel failed: {_record_rows(run_dir)}'
            )


class TestAMergeThatFailsAfterEveryCapture:
    """Every channel captured; the merge made no composite."""

    def test_the_run_ends_composite_failed_in_every_answer(self, tmp_path, caplog):
        """A composite's product is made after its steps, so a run that
        captured every channel and made no composite ends ``failed`` /
        ``composite_failed``, alike in the outcome, ``run_ended`` and the
        run-end log line, its merge's word kept in ``merge_reason``; the
        merge's failure is reported once, by the merge.

        The lever is the run folder itself: a file where the merge writes its
        ``Composite`` folder, put there as the last step starts, so every
        capture lands and the merge alone fails."""
        from _lumascope.modules.notification_center import Severity, notifications

        step_colors = ('BF', _FAILING)
        settings = headless_settings(tmp_path, acquiring=step_colors)
        ended = []
        told = []

        def step_started(started):
            if started.step_index == len(step_colors) - 1:
                (single_run_dir(tmp_path) / 'Composite').write_text('not a folder')

        notifications.add_listener(told.append, min_severity=Severity.DEBUG)
        try:
            with (
                open_composite_session(settings) as (_session, runner),
                caplog.at_level(logging.INFO),
            ):
                settled = runner.start_composite(
                    parent_dir=str(tmp_path),
                    events=RunEvents(step_started=step_started, run_ended=ended.append),
                ).result(timeout=120)
        finally:
            notifications.remove_listener(told.append)

        assert settled.captures.captured == settled.captures.asked == 2, settled.captures
        assert settled.artifact_path is None, settled
        assert (settled.status, settled.reason, settled.title) == (
            'failed',
            'composite_failed',
            'Composite Failed',
        ), settled
        assert settled.merge_reason == 'merge_raised', settled
        ((run_ended,),) = [ended]
        assert (run_ended.outcome.status, run_ended.outcome.reason) == (
            'failed',
            'composite_failed',
        )
        end_lines = [line for line in caplog.messages if 'Run ended: status=' in line]
        assert end_lines == ['[SeqCapExec] Run ended: status=failed reason=composite_failed'], (
            end_lines
        )
        # The merge reports its own failure; the run's ending is not told again.
        failures = [n for n in told if n.severity.level >= Severity.ERROR.level]
        assert len(failures) == 1, [(n.title, n.reason) for n in told]
        assert all(n.reason != 'composite_failed' for n in told), [
            (n.title, n.reason) for n in told
        ]


class TestTheThreeStrikeFatalAbort:
    """Three consecutive failed captures stop the run outright."""

    def test_three_consecutive_failures_abort_before_the_last_channel(self, tmp_path):
        # The cap exists so a scope whose camera has stopped delivering
        # does not grind through every remaining step producing nothing.
        # Four acquiring channels with the camera black for the whole run
        # is the shape that separates "the run stopped" from "the run
        # finished badly": the fourth channel must never be reached.
        step_colors = ('BF', LED0, LED1, LED2)
        settings = headless_settings(tmp_path, acquiring=step_colors)
        with open_composite_session(settings) as (session, runner):
            # No frame at all for the whole run. A black test pattern
            # used to stand in for this, but a dark frame is now
            # delivered and saved, so only a grab that returns nothing
            # still produces the failures this abort counts.
            session.scope._camera_driver.grab_new_capture = lambda timeout_s: None

            outcome = runner.start_composite(parent_dir=str(tmp_path))
            settled = outcome.result(timeout=120)

            assert settled is not None, 'the aborted run never settled its outcome'
            assert outcome.files.result(timeout=120) is not None, 'the run never finished its files'
            assert settled.artifact_path is None, f'an aborted run reported a merge: {settled}'
            # The two vocabularies, separated. status says the RUN failed;
            # reason says what killed it. Before they shared one field the
            # best a caller could read was the word 'failed', which is also
            # what a merge failure said -- so an abort and a bad merge were
            # indistinguishable to anyone deciding what to retry.
            assert settled.status == 'failed', f'the outcome reported the run as {settled.status!r}'
            assert settled.reason == 'steps_failed', (
                f'the outcome named the cause {settled.reason!r}; a caller '
                f'cannot tell a dead camera from a failed merge that way'
            )
            assert settled.merge_reason is None, (
                'the run died before any merge, so there is no merge verdict to report'
            )

            run_dir = single_run_dir(tmp_path)
            assert not list(run_dir.glob('*.tiff')), (
                'a run in which every capture was rejected wrote image files'
            )
            names = [row['Step Name'] for row in _record_rows(run_dir)]
            assert not any(step_colors[-1] in name for name in names), (
                f'the run reached its fourth channel, so it did not stop at '
                f'the third strike: {names}'
            )

    def test_a_fatal_abort_releases_the_run(self, tmp_path):
        # An abort that left the activity claim held would refuse every
        # later run and recording, so the run has to be fully unwound by
        # the time the outcome resolves -- the same settling contract the
        # successful path has.
        settings = headless_settings(tmp_path, acquiring=('BF', LED0, LED1, LED2))
        with open_composite_session(settings) as (session, runner):
            # No frame at all for the whole run. A black test pattern
            # used to stand in for this, but a dark frame is now
            # delivered and saved, so only a grab that returns nothing
            # still produces the failures this abort counts.
            session.scope._camera_driver.grab_new_capture = lambda timeout_s: None

            runner.start_composite(parent_dir=str(tmp_path)).result(timeout=120)

            assert session._activity_claim.run_holder is None, (
                'the aborted run still held the activity claim after settling'
            )

    def test_a_fatal_abort_darkens_every_led_including_one_it_did_not_light(self, tmp_path):
        # A composite hands the illumination back the way it found it
        # (a one-position run's led_end_policy is RETURN_TO_ORIGINAL),
        # so a channel the user had lit before the run normally comes
        # back on at the end. A FATAL abort is the exception: the run died
        # on a fault, and leaving the sample illuminated by a scope nobody
        # is driving is the outcome that policy must not produce.
        settings = headless_settings(tmp_path, acquiring=('BF', LED0, LED1, LED2))
        with open_composite_session(settings) as (session, runner):
            led_board = session.scope._led_driver
            # PC is an LED layer this run does not acquire, so it can only
            # be lit at the end by the return-to-original restore.
            session.scope.illumination.led_on('PC', 30.0)
            assert (
                led_board.read_led_current(session.scope.illumination.led_address_of('PC')).ma > 0
            ), (
                'the pre-run channel never lit, so the restore this test '
                'exists to override was never armed'
            )

            # No frame at all for the whole run. A black test pattern
            # used to stand in for this, but a dark frame is now
            # delivered and saved, so only a grab that returns nothing
            # still produces the failures this abort counts.
            session.scope._camera_driver.grab_new_capture = lambda timeout_s: None
            runner.start_composite(parent_dir=str(tmp_path)).result(timeout=120)

            lit = {
                channel: led_board.read_led_current(channel).ma
                for channel in led_board.available_channels()
                if led_board.read_led_current(channel).ma
            }
            assert not lit, f'a fatal abort left LED channels driven: {lit}'


class TestTheFormatTheCompositeFollows:
    """The composite follows the SEQUENCED preference, or says why not."""

    def test_a_live_jpg_preference_does_not_change_the_composite(self, tmp_path, caplog):
        # The live format is what the retired GUI worker read, and reading
        # it is what made a user's composite silently change format when
        # they picked JPG for the live view. The run kind reads the
        # sequenced preference, so TIFF stays TIFF -- and because nothing
        # was substituted, there is nothing to log: the override line
        # fires only in the coercion branch.
        settings = headless_settings(
            tmp_path,
            sequenced_format=OutputFormat.TIFF,
            live_format=OutputFormat.JPG,
        )
        with open_composite_session(settings) as (_session, runner):
            with caplog.at_level(logging.INFO):
                artifact = pathlib.Path(
                    runner.run_composite(parent_dir=str(tmp_path)).artifact_path
                )

            run_dir = single_run_dir(tmp_path)
            assert not list(run_dir.glob('*.jpg')), (
                f'the composite run saved JPGs from the LIVE preference: '
                f'{sorted(p.name for p in run_dir.iterdir())}'
            )
            assert sorted(p.name for p in run_dir.glob('*.tiff')), (
                'the run saved no TIFF frames at all'
            )
            assert artifact.name.endswith('.tiff') and not artifact.name.endswith('.ome.tiff'), (
                f'a TIFF-preference run produced {artifact.name}'
            )
            assert not [line for line in caplog.messages if _COERCION_LOG_FRAGMENT in line], (
                f'a run whose format was NOT substituted logged an override, '
                f'so the line no longer distinguishes the two cases: {caplog.messages}'
            )

    def test_an_unmergeable_sequenced_preference_coerces_and_says_so(self, tmp_path, caplog):
        # JPG cannot be read back by the merge, so the run has to save
        # something else. Substituting silently leaves a user staring at
        # OME-TIFFs they never asked for with nothing to explain it, so
        # the log line is part of the behaviour, not a debugging aid.
        settings = headless_settings(tmp_path, sequenced_format=OutputFormat.JPG)
        with open_composite_session(settings) as (_session, runner):
            with caplog.at_level(logging.INFO):
                artifact = pathlib.Path(
                    runner.run_composite(parent_dir=str(tmp_path)).artifact_path
                )

            assert artifact.name.endswith('.ome.tiff'), (
                f'an unmergeable preference produced {artifact.name} rather '
                f'than the OME-TIFF the merge can read'
            )
            assert [
                line
                for line in caplog.messages
                if _COERCION_LOG_FRAGMENT in line and OutputFormat.JPG in line
            ], (
                f'the format was substituted with no override naming the rejected preference: {caplog.messages}'
            )
