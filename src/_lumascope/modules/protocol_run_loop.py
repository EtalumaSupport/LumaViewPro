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
from _lumascope.modules.notification_center import cause_in_words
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

# --- Persistent-failure escalation ---
# Transient scan failures (one bad LED ack, one frame timeout) are retried
# on the next period by design -- a periodic protocol should ride out a
# blip. But "transient" failures that recur every period are not transient:
# without a ceiling, a persistently-failing overnight run retries forever,
# producing an empty dataset with only warning-level log lines. After this
# many CONSECUTIVE failed scans (no successful scan between), the run
# aborts loudly instead. Per PERFORMANCE_BUDGETS.md row
# protocol_consecutive_scan_failures.
MAX_CONSECUTIVE_SCAN_FAILURES = 3

# One object, because a normal ending is one fact: the loop reaches its end
# either having run every scan or having been told to stop, and both exits
# report through the same record.
RUN_COMPLETED = RunEnding(RunStatus.COMPLETED, 'completed', 'The run finished normally.')
RUN_STOPPED = RunEnding(RunStatus.ABORTED, 'stopped', 'The run was stopped.')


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
        run that could not begin is unwound as one whose setup failed is.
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
        step-boundary decision, or a mid-scan exception riding the
        transient retry -- passes through this epilogue, so no new early
        return or exception path in the step flow can leave a channel lit
        on the sample for a full period. The authority's diff makes it a
        no-op on a scan that already went dark (no blink, no extra serial
        traffic).

        A raise from the apply is contained here by design, not propagated:
        one call site is the transient-retry branch, where a propagated
        raise would escalate a single failed off-command into aborting a
        healthy multi-day timelapse -- the opposite of the ride-out-a-blip
        contract that branch implements. The failure is not silent: it is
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

    def _return_to_first_step_between_scans(self):
        """Pre-position the stage at the first step during the inter-scan wait.

        Returning between scans (rather than at the next scan's start) means the
        period wait elapses with the stage already at step 0, so the next scan
        begins on time instead of after a long last-step -> first-step move.
        Pure stage move only -- not go_to_step, which would also power the first
        step's LED during the idle wait. No-op on the final scan, so the stage
        is left where the last scan ended.

        A failure propagates to the run loop's classification like any scan
        failure: a refusal of the command at once, and a failure while it
        travels (a motor board lost, a position lost, a STOP) when the move
        ends, waited for here, not at the next scan. Caught or left unjudged,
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

        consecutive_scan_failures = 0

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
                # scan anchored at its due time. After the reset, so a re-run
                # of scan 1 states no capture of the attempt that failed.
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
                p._step_executor.go_to_step(step_index=p._curr_step)
                # A Stop that landed during the step move ends the run here,
                # before the scan starts.
                if p._aborted.is_set():
                    break
                p._scan_in_progress.set()
                p._set_state(ProtocolState.SCANNING)
                # Reset the per-step Auto_Gain arm guard so each scan arms AG
                # once per step (scan_iterate keys the one-shot on curr_step).
                p._auto_gain_armed_step = -1

                start_scan_ns = host_clock.steady_ns()
                p._step_executor.scan_loop()
                scan_duration_s = (host_clock.steady_ns() - start_scan_ns) / 1e9

                scan_aborted = p._aborted.is_set()
                scan_outcome = 'aborted after' if scan_aborted else 'completed in'
                logger.info(
                    f'Protocol scan {p._scan_count + 1} {scan_outcome} {scan_duration_s:.2f} seconds'
                )

                # Counted, no longer running, and scan 1's period re-anchored at
                # its first acquisition, in one hold (advance_scan_count).
                new_count = p.advance_scan_count()
                # A scan that ran clears the strike count here, before the
                # between-scan move below: that move can now fail into the
                # classification, and a scan that captured is not a strike.
                consecutive_scan_failures = 0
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
                # Classify: hardware disconnected = fatal (abort +
                # notify); everything else = transient (silent log,
                # retry on next period). Only loss of one of the
                # connected boards (camera, LED, motor) blocks
                # the protocol from making progress; transient errors
                # (one bad LED ack, one frame timeout, etc.) are
                # exactly what a periodic protocol is supposed to ride
                # out. The 30s periodic unconnected_parts check
                # earlier in this loop covers between-scan
                # disconnects; this branch covers during-scan ones.
                # Handle-state check only (cached connected flags), NOT a
                # liveness round-trip: a camera whose handle is valid but whose
                # grab has died reads connected=True and so classifies as
                # transient. The consecutive-failure cap below bounds that case;
                # a true liveness probe (a hardware round-trip) is deferred --
                # it needs bench validation before it can change classification.
                ending = lost_parts_ending(p._scope, at_start=False)
                if ending is not None:
                    logger.error(
                        f'[Protocol] Hardware disconnect during scan: {ex}',
                        exc_info=True,
                    )
                    p.end_run_fatally(ending)
                    return ending

                # A move the stage's interlock refused, or one it stopped
                # while it moved, is not transient: the lid stays open until
                # someone closes it, so every retry is refused the same way,
                # and the strike ceiling would end the run three periods
                # later blaming the cable. Nor is a stopped one a person's
                # Stop. Decided by the error's type and reason; the axis
                # keeps its position, so the lost-position check below would
                # not see it.
                if (
                    isinstance(ex, HardwareCommandRefusedError) and ex.reason in INTERLOCK_REASONS
                ) or (isinstance(ex, MoveStoppedError) and ex.reason in STOPPED_MID_MOVE.values()):
                    logger.error(f'[Protocol] Stage interlock ended a move during scan: {ex}')
                    ending = RunEnding(
                        RunStatus.FAILED,
                        'interlock',
                        f'The run stopped. {ex}',
                    )
                    p.end_run_fatally(ending)
                    return ending

                # A lost axis position is not transient: nothing in a run
                # re-homes, so every retry is refused the same way, and the
                # strike ceiling would end it three periods later in a
                # disconnect's words. Asked of the axis state rather than the
                # exception, because the fault arrives as the move's own
                # error first and as the position refusal only after.
                lost_axes = p._scope.motion.axes_without_position
                if lost_axes:
                    logger.error(
                        f'[Protocol] Axis position lost during scan: {ex}',
                        exc_info=True,
                    )
                    ending = RunEnding(
                        RunStatus.FAILED,
                        'position_lost',
                        f'The run stopped: {describe_unknown_positions(lost_axes)}. '
                        'Home the scope before running the protocol again.',
                        axes_without_position=lost_axes,
                    )
                    p.end_run_fatally(ending)
                    return ending

                # A move of the run that a STOP cut is not transient either:
                # the STOP was someone's, heard by the run or not (a client's
                # stop of its own move, a press whose tell found no run yet),
                # and the run ends as a person's Stop ends it. Decided by the
                # error's type and after the lost-position check: a stall's
                # own STOP ends every other moving axis 'stopped', and that
                # run ended on the lost position.
                if isinstance(ex, MoveStoppedError) and ex.reason == 'stopped':
                    logger.info(f'[Protocol] A move of the run was stopped: {ex}')
                    p._end_the_live_run_for_stop()
                    return p._ending.get()

                # Transient: log warning, do NOT increment scan_count,
                # do NOT break. The outer while loop's next iteration
                # waits the protocol period and re-runs the scan.
                logger.warning(
                    f'[Protocol] Scan failure with hardware handles still '
                    f'present (handle-state check, not a confirmed liveness '
                    f'probe); retrying on next period: {ex}',
                    exc_info=True,
                )
                p._scan_in_progress.clear()
                p._end_failed_scan()
                p.end_scan()

                consecutive_scan_failures += 1
                if consecutive_scan_failures >= MAX_CONSECUTIVE_SCAN_FAILURES:
                    message = (
                        f'The scan failed {consecutive_scan_failures} times '
                        f'in a row; the last: {cause_in_words(ex).rstrip(".")}. '
                        'Check the cables and power connections, save the '
                        'protocol, then restart LumaViewPro and the protocol.'
                    )
                    ending = RunEnding(RunStatus.FAILED, 'consecutive_scan_failures', message)
                    p.end_run_failed(ending)
                    return ending

                # The failed scan may have died with a channel lit (an
                # exception between the step's illuminate and its boundary
                # decision) -- the other entry into the idle. Dark before
                # the period wait, or the sample stays lit for the full
                # period per retry. After the strike escalation above, so
                # the final strike goes straight to cleanup's run-end
                # decision without an extra darken that the restore-original
                # end state would immediately reverse (an off-then-on blink).
                self._enter_inter_scan_idle()

        # The while condition goes false on an abort (aborted set) or when
        # the run flag cleared; name which one so subscribers see the truth.
        return RUN_STOPPED if p._aborted.is_set() else RUN_COMPLETED
