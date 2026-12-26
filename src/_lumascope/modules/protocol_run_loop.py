# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""Main protocol run loop -- scan timing, hardware checks, completion detection.

Runs on the **protocol-executor** thread.  Extracted from
``sequenced_capture_runner.py`` during the protocol-decomposition refactor.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from _lumascope.drivers import host_clock
from _lumascope.lib.lumascope_error import LumascopeError
from _lumascope.lib.stage_interlock import STOPPED_MID_MOVE
from _lumascope.lvp_logger import logger

from _lumascope.modules.common_utils import recording_write_mb, room_to_write
from _lumascope.modules.lumascope_api.illumination import LedTransition, LedTransitionCtx
from _lumascope.modules.notification_center import notifications
from _lumascope.modules.protocol_state_machine import ProtocolState
from _lumascope.modules.exceptions import (
    INTERLOCK_REASONS,
    INTERNAL_FAULT_SENTENCE,
    HardwareCommandRefusedError,
    MoveStoppedError,
    describe_unknown_positions,
)
from _lumascope.modules.run_events import ScanEnded, ScanStarted, deliver
from _lumascope.modules.run_outcome import RunEnding, RunStatus, lost_parts_ending

if TYPE_CHECKING:
    from _lumascope.modules.sequenced_capture_runner import EngineRun, SequencedCaptureRunner

# --- Hardware health check ---
HW_CHECK_INTERVAL_S = 30  # Seconds between hardware connection checks

# One object, because a normal ending is one fact: the loop reaches its end
# either having run every scan or having been told to stop, and both exits
# report through the same record.
RUN_COMPLETED = RunEnding(RunStatus.COMPLETED, 'completed', 'The run finished normally.')
RUN_STOPPED = RunEnding(RunStatus.ABORTED, 'stopped', 'The run was stopped.')


def ending_of_a_run_fault(p: SequencedCaptureRunner, ex: LumascopeError) -> RunEnding | None:
    """How a fault a run met ends it, or None when it is transient: the one judge of a run's faults.

    Asked by the step runner of a fault inside a step, which a transient
    one does not end (the step is tried again, then fails), and by the run
    loop, which ends the run on the answer; it only reads, so asking it
    twice is the same answer. ``RUN_STOPPED`` is a STOP's, which the run
    loop ends as a person's Stop.

    A part lost, a position lost, the stage's interlock and a STOP each end
    the run, because no attempt again can succeed until someone acts: a
    lid stays open until it is closed, nothing in a run homes an axis
    again, and a STOP was someone's. Anything else with every part
    connected and every axis positioned (one bad LED ack, one frame
    timeout) is transient.
    """
    # Handle-state check only (cached connected flags), NOT a liveness
    # round-trip: a camera whose handle is valid but whose grab has died
    # reads connected=True and so classifies as transient. The step limit
    # bounds that case; a true liveness probe (a hardware round-trip) is
    # deferred -- it needs bench validation before it can change
    # classification.
    ending = lost_parts_ending(p._scope, at_start=False)
    if ending is not None:
        return ending
    # A move the stage's interlock refused, or one it stopped while it
    # moved, is not transient: the lid stays open until someone closes it,
    # so every attempt again is refused the same way, and the step limit
    # would end the run later blaming the step. Nor is a stopped one a
    # person's Stop. Decided by the error's type and reason; the axis keeps
    # its position, so the lost-position check below would not see it.
    if (isinstance(ex, HardwareCommandRefusedError) and ex.reason in INTERLOCK_REASONS) or (
        isinstance(ex, MoveStoppedError) and ex.reason in STOPPED_MID_MOVE.values()
    ):
        return RunEnding(RunStatus.FAILED, 'interlock', f'The run stopped. {ex}')
    # A lost axis position is not transient: nothing in a run re-homes, so
    # every attempt again is refused the same way. Asked of the axis state
    # rather than the exception, because the fault arrives as the move's own
    # error first and as the position refusal only after.
    lost_axes = p._scope.motion.axes_without_position
    if lost_axes:
        return RunEnding(
            RunStatus.FAILED,
            'position_lost',
            f'The run stopped: {describe_unknown_positions(lost_axes)}. '
            'Please home the scope before running the protocol again.',
            axes_without_position=lost_axes,
        )
    # A move of the run that a STOP cut is not transient either: the STOP
    # was someone's, heard by the run or not (a client's stop of its own
    # move, a press whose tell found no run yet), and the run ends as a
    # person's Stop ends it. Decided by the error's type and after the
    # lost-position check: a stall's own STOP ends every other moving axis
    # 'stopped', and that run ended on the lost position.
    if isinstance(ex, MoveStoppedError) and ex.reason == 'stopped':
        return RUN_STOPPED
    return None


class ProtocolRunLoop:
    """Manages scan timing and the outer run loop for protocol execution."""

    def __init__(self, parent: SequencedCaptureRunner):
        self._p = parent

    def run_loop(self, run: EngineRun) -> None:
        """Main entry point -- runs the loop, then unwinds the run once.

        ``run`` is the run this loop was dispatched for. The loop body only
        decides how the run ended and returns that; the one teardown is
        here, in the finally, so it runs on every way out of the body --
        a return, an exception, or anything that skips the except below. A
        run that could not begin is unwound as one whose setup failed is. A
        scan still running is ended first, so its end is told before the
        run's.
        """
        ending = None
        try:
            ending = self._run_loop_inner(run)
        except Exception as ex:
            logger.error(
                f'[PROTOCOL] Run loop aborted by exception; cleanup will run: {ex}',
                exc_info=True,
            )
            # The exception's own text is a programmer's, kept in the log.
            ending = RunEnding(
                RunStatus.FAILED,
                'run_loop_crashed',
                f'The protocol stopped. {INTERNAL_FAULT_SENTENCE}',
            )
            # Through the funnel, as every run-killing fault: a crashed run
            # is shown, and a fault already shown stays the one shown.
            self._p.abort_run_fatal(ending)
        finally:
            try:
                self._end_a_scan_still_running()
            finally:
                if ending is not None and ending.status == RunStatus.FAILED_AT_START:
                    self._p.end_run_not_begun(ending, run)
                else:
                    self._p._cleanup(
                        ending
                        or RunEnding(
                            RunStatus.FAILED,
                            'run_loop_crashed',
                            'The run loop stopped without saying how the run ended.',
                        ),
                        run,
                    )

    def _inter_scan_wait_follows(self) -> bool:
        """Whether the run is about to enter an inter-scan period wait.

        The shared skip condition for the idle-entry actions (LED darkening,
        stage pre-positioning): false after the final scan (no idle follows;
        the run-end transition owns that end state) and on abort (teardown
        owns it). One predicate so the two idle-entry behaviors cannot
        diverge.
        """
        p = self._p
        return p._remaining_scans() > 0 and not p._aborted.is_set()

    def _enter_inter_scan_idle(self):
        """Guarantee the sample is dark before the inter-scan period wait.

        The dark-idle guarantee lives HERE, at the one owner of the idle,
        rather than on the step machinery's success path: any path into the
        wait -- a normal scan end, a final-step write drop that skipped the
        step-boundary decision, or a fault in the move back to the first
        step -- passes through this epilogue, so no new early return or
        exception path in the step flow can leave a channel lit on the
        sample for a full period. The authority's diff makes it a
        no-op on a scan that already went dark (no blink, no extra serial
        traffic).

        A raise from the apply is contained here by design, not propagated:
        one call site is the transient branch, where a propagated raise
        would escalate a single failed off-command into aborting a healthy
        multi-day timelapse -- the opposite of the ride-out-a-blip contract
        that branch implements. The failure is not silent: it is
        logged at error level, the LED driver's own command-failure path
        fires the user-facing sample-safety notification, and the channel
        is re-asserted exclusive by the next scan's step illumination.
        """
        p = self._p
        if not self._inter_scan_wait_follows():
            return
        try:
            p._step_executor.apply_led_transition(LedTransition.SCAN_IDLE, LedTransitionCtx())
        except Exception as ex:
            logger.error(f'[PROTOCOL] Scan-idle LED-off failed entering the idle wait: {ex}')

    def _end_the_scan(self) -> None:
        """Count the scan that ran and tell its end: it is never run again, however it ended."""
        p = self._p
        scan_aborted = p._aborted.is_set()
        # Counted, no longer running, and scan 1's period re-anchored at
        # its first acquisition, in one hold (advance_scan_count).
        new_count = p.advance_scan_count()
        logger.debug(
            f'[{p.LOGGER_NAME}] Scan {new_count}/{p._n_scans} '
            f'{"aborted" if scan_aborted else "completed"}'
        )

        deliver(
            p._events,
            'scan_ended',
            # The scan that ended, by its index: the count has
            # already been advanced past it.
            ScanEnded(new_count - 1, p._remaining_scans(), p._protocol_period_s()),
        )

        p._scan_in_progress.clear()
        p.end_scan()

    def _end_a_scan_still_running(self) -> None:
        """End the scan a fault or a Stop left running, if one is.

        Asked of the runner's own record of the scan, which runs from the
        scan's start, its first move included, until it is counted: so
        every scan told started is told ended, and none twice.
        """
        scanning, _next_due = self._p._scan_schedule()
        if scanning:
            self._end_the_scan()

    def _move_to_the_first_step(self) -> bool:
        """Move to the scan's first step; whether the stage is on its way there.

        A transient fault here is no step's: nothing has been captured. It
        is told, and the first step's attempt moves the stage again
        (``ProtocolStepRunner.scan_loop``). A fault that ends the run is
        raised, for the loop's classification.
        """
        p = self._p
        try:
            p._step_executor.go_to_step(step_index=p._curr_step)
        except LumascopeError as ex:
            if ending_of_a_run_fault(p, ex) is not None:
                raise
            logger.warning(f'[Protocol] The move to the first step failed: {ex}', exc_info=True)
            notifications.report_outcome(ex, solicited=False, category='Protocol')
            return False
        return True

    def _return_to_first_step_between_scans(self):
        """Pre-position the stage at the first step during the inter-scan wait.

        Returning between scans (rather than at the next scan's start) means the
        period wait elapses with the stage already at step 0, so the next scan
        begins on time instead of after a long last-step -> first-step move.
        Pure stage move only -- not go_to_step, which would also power the first
        step's LED during the idle wait. No-op on the final scan, so the stage
        is left where the last scan ended.

        A failure propagates to the run loop's classification: a refusal of
        the command at once, and a failure while it travels (a motor board
        lost, a position lost, a STOP) when the move ends, waited for here,
        not at the next scan. A transient one is told, and the next scan's
        first step moves the stage again. Caught or left unjudged,
        a move that lost its axis position would leave the run waiting out a
        whole period before the next scan found it -- and this move queues
        behind the end-of-scan grease routine on the same lane, so it is also
        where a position the grease lost is first seen. A Stop is heard while
        it travels; the run does not wait for its arrival.
        """
        p = self._p
        if not self._inter_scan_wait_follows():
            return
        first_step = p._protocol.step_row(step_index=0)
        p._step_executor.default_move(px=first_step['X'], py=first_step['Y'], z=first_step['Z'])
        p._step_executor.raise_a_failed_move_or_return_on_abort()

    def _run_loop_inner(self, run: EngineRun) -> RunEnding:
        """The run loop body; returns how the run ended, for run_loop to unwind."""
        p = self._p
        last_connection_check = time.monotonic()

        # The per-step write estimate is a per-run invariant -- the protocol
        # steps and the recording format do not change mid-run -- so compute
        # the required free space once on the first scan that checks and reuse
        # it, instead of re-walking every step on each scan's disk check. Stays
        # None (and unevaluated) until a scan with an output dir actually needs
        # it.
        scan_mb = None
        num_steps = 0

        # When the next scan is due (monotonic seconds), decided once the
        # loop is back at its gate after a scan and held until that scan
        # starts; None between.
        due = None

        # The camera becomes the run's only once the lane has finished what
        # it already held. A Stop during that wait returns with no ending
        # and falls through to the while, which ends the run stopped with
        # nothing to restore; a camera the run could not take is a run that
        # did not begin, unwound by run_loop.
        not_begun = p._take_camera()
        if not_begun is not None:
            return not_begun

        while p._is_run_live() and not p._aborted.is_set():
            try:
                # Periodic hardware connection check (every 30 seconds)
                now = time.monotonic()
                if now - last_connection_check >= HW_CHECK_INTERVAL_S:
                    last_connection_check = now
                    # The probe's handler computes a fact and nothing else: an
                    # abort raised or swallowed in here would leave the run
                    # going with the hardware gone.
                    ending = lost_parts_ending(p._scope, at_start=False)
                    if ending is not None:
                        logger.error(
                            '[PROTOCOL] Hardware disconnected during run -- aborting protocol'
                        )
                        p.end_run_fatally(ending)
                        return ending

                # Check if we've completed all scans
                remaining_scans = p._remaining_scans()
                if remaining_scans <= 0:
                    return RUN_COMPLETED

                # Wait for the next scan to be due; the first scan
                # (scan_count == 0) starts at once.
                started_due = None
                if p._scan_count > 0:
                    # Monotonic pacing (see _start_pacing): the anchor and the
                    # period are both in seconds, immune to wall-clock jumps.
                    # A scan that fit its period makes the next one due a
                    # period after it started; one that overran makes the
                    # next due at once, its period's spacing resuming from
                    # there. Decided when the loop first reaches here after a
                    # scan, before any wait, so a wait that wakes late never
                    # moves the schedule. The schedule's due time is the
                    # engine's one answer, the one the run's progress states.
                    if due is None:
                        _scanning, scheduled = p._scan_schedule()
                        due = max(scheduled, time.monotonic())
                    wait_s = due - time.monotonic()
                    if wait_s > 0:
                        # On the Stop event, so a Stop is seen at once; cut at
                        # the next hardware check, which the loop's top makes.
                        until_check = last_connection_check + HW_CHECK_INTERVAL_S - time.monotonic()
                        p._aborted.wait(max(0.0, min(wait_s, until_check)))
                        continue

                    started_due = due
                    due = None

                # Time for next scan
                deliver(
                    p._events,
                    'scan_started',
                    ScanStarted(p._scan_count, remaining_scans, p._protocol_period_s()),
                )

                # Initialize per-scan state (curr_step, AF pointer).
                p._reset_scan_state()
                # Running from here, the first step's move included; a later
                # scan anchored at its due time.
                p._begin_scan(started_due)

                # Check disk space once per scan, against one scan's estimate,
                # summed on the first check and reused thereafter: prepare()
                # refused a run whose whole size did not fit, and this is the
                # backstop for space something else takes during the run. A
                # run that saves no images is not sized. The estimate is
                # outside the judge: prepare() sized the run, so a failure of
                # it is LumaViewPro's own and ends the run where it happens
                # instead of switching the disk guard off. A scan that records
                # asks for its frames' reserve, as prepare() and its video
                # steps' own checks do.
                no_room = None
                if p._parent_dir is not None and p._frame_sizing is not None:
                    if scan_mb is None:
                        num_steps = p._protocol.num_steps
                        scan_mb = p._protocol.estimate_write_mb(
                            sizing=p._frame_sizing,
                            recording_format=p._recording_format,
                            video_fps=p._video_sizing_fps,
                        )
                        if p._has_video:
                            scan_mb = recording_write_mb(scan_mb)
                    no_room = room_to_write(
                        p._parent_dir, f'a scan of {num_steps:,} steps', scan_mb
                    )
                if no_room is not None:
                    # The funnel sets the abort this site used to set by hand,
                    # so the next iteration still exits and cleanup still runs.
                    p.abort_run_fatal(RunEnding(RunStatus.FAILED, 'disk_space_critical', no_room))
                    break

                # No nuclear leds_off before step 0: each step's capture makes
                # its channel exclusive (turns off every OTHER channel, leaves
                # an already-correct channel untouched). That still kills a
                # stray Live-mode LED so step 0 is not double-illuminated, but
                # WITHOUT clearing the LED-state cache. Clearing the cache here
                # forced the following same-color led_on to re-fire, blinking
                # the LED off->on at the start of every scan.
                at_first_step = self._move_to_the_first_step()
                # A Stop that landed during the step move ends the run here,
                # before the scan starts.
                if p._aborted.is_set():
                    break
                p._scan_in_progress.set()
                p._set_state(ProtocolState.SCANNING)

                start_scan_ns = host_clock.steady_ns()
                p._step_executor.scan_loop(at_first_step=at_first_step)
                scan_duration_s = (host_clock.steady_ns() - start_scan_ns) / 1e9

                scan_aborted = p._aborted.is_set()
                scan_outcome = 'aborted after' if scan_aborted else 'completed in'
                logger.info(
                    f'Protocol scan {p._scan_count + 1} {scan_outcome} {scan_duration_s:.2f} seconds'
                )
                self._end_the_scan()

                # Dark before (and during) the pre-positioning move and the
                # period wait -- one of the two entries into the idle.
                self._enter_inter_scan_idle()
                self._return_to_first_step_between_scans()

            except Exception as ex:
                # Our own defect first: no retry cures it, and asked after the
                # checks below it would read as the lost part or lost position
                # its own failure left behind (a motion door sets the axis
                # UNKNOWN on its way out). It ends the run at once, as a crash.
                # Every outcome the API reports is a LumascopeError, and keeps
                # the classification below.
                if not isinstance(ex, LumascopeError):
                    raise
                # The 30s periodic unconnected_parts check earlier in this
                # loop covers between-scan disconnects; this branch covers
                # the faults a scan or the move between scans raises.
                ending = ending_of_a_run_fault(p, ex)
                if ending is RUN_STOPPED:
                    logger.info(f'[Protocol] A move of the run was stopped: {ex}')
                    p._end_the_live_run_for_stop()
                    return p._ending.get()
                if ending is not None:
                    logger.error(
                        f'[Protocol] The run ended during a scan ({ending.reason}): {ex}',
                        exc_info=True,
                    )
                    p.end_run_fatally(ending)
                    return ending

                # Transient. A step's own fault is the step's
                # (ProtocolStepRunner.scan_loop), so what reaches here is the
                # move back to the first step between scans, after the scan
                # was counted, or a fault the scan's own bookkeeping raised.
                # Either way no step is taken again: a scan it left is
                # counted as it stands, and the next scan's first step moves
                # the stage again. It is told.
                logger.warning(f'[Protocol] A fault outside any step: {ex}', exc_info=True)
                notifications.report_outcome(ex, solicited=False, category='Protocol')
                self._end_a_scan_still_running()

                # The move may have been refused with a channel lit -- the
                # other entry into the idle. Dark before the period wait.
                self._enter_inter_scan_idle()

        # The while condition goes false on an abort (aborted set) or when
        # the run flag cleared; name which one so subscribers see the truth.
        return RUN_STOPPED if p._aborted.is_set() else RUN_COMPLETED
