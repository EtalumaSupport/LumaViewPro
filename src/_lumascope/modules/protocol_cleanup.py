# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""Protocol cleanup / shutdown logic.

Unwinds an in-flight autofocus, restores LED and camera state, and sends
the run's end and its files' completion to its events.
Extracted from ``sequenced_capture_runner.py`` during the
protocol-decomposition refactor.
"""

from __future__ import annotations

import pathlib
import threading
from typing import TYPE_CHECKING

from _lumascope.lvp_logger import logger
from _lumascope.lib import log_helpers

from _lumascope.modules.coord_transformations import PlateLocation
from _lumascope.modules.image_mode import RecordingFormat
from _lumascope.modules.exceptions import (
    FramesLostIn,
    MoveFaultError,
    MoveStoppedError,
    MoveSupersededError,
    RecordingDetailsNotSavedError,
    RecordingSavedLateNotice,
    RunCleanupFailedError,
    SlowFileWritesNotice,
    VideoFramesDroppedError,
)
from _lumascope.modules.video_recording import RECORDING_SAVE_WAIT_NOTICE_S
from _lumascope.modules.lumascope_api.illumination import (
    LedEndPolicy,
    LedReading,
    LedTransition,
    LedTransitionCtx,
    resolve_end_state,
)
from _lumascope.modules.operation import settling
from _lumascope.modules.protocol_image_writer import SLOW_WRITE_BLOCKED_WARN_S, WRITE_STALL_FATAL_S
from _lumascope.modules.protocol_recording import VideoStepEnd
from _lumascope.modules.protocol_state_machine import ProtocolState
from _lumascope.modules.run_events import FilesWritten, RunEnded, RunEvents, deliver
from _lumascope.modules.run_outcome import STOP_REASONS, FilesOutcome, RunEnding, RunStatus
from _lumascope.modules.scope_parts import Board

if TYPE_CHECKING:
    from collections.abc import Callable

    from _lumascope.modules.autofocus_thread import AutofocusThread
    from _lumascope.modules.lumascope_api import Lumascope
    from _lumascope.modules.protocol import Protocol
    from _lumascope.modules.protocol_image_writer import RunWriteBatch
    from _lumascope.modules.sequenced_capture_runner import EngineRun


def send_run_ended(
    events: RunEvents,
    run: EngineRun,
    *,
    protocol: Protocol,
    run_dir: pathlib.Path | None,
    logger_name: str,
) -> None:
    """Send the run's one ``run_ended`` once its outcome settles; settle *run*'s operation after it.

    Called once the run has let go of the scope, on every path, a cleanup
    that raised included, and before the run's files are handed their
    completion. Every run's outcome has settled by then but a composite's
    whose merge is still owed, which is sent from the merge's settle, on
    the merge's thread: before or after its ``files_written``, whichever the
    merge and the last write reach first. The values are captured here, while the run's
    fields are still its own: a successor started after the release
    replaces them. The delivery is the run's operation's settling: inside
    the handler its ``result()`` answers at once, and every other observer
    sees the run done once the handler has returned. A protocol run's
    ``run_start.log`` window ends here, before the delivery; a window a
    successor has opened since is not this run's and stays open. The
    run-end log line is written here too, from the settled outcome, inside
    that window: ``run_ended``, the run-end log and the outcome carry one
    word, a composite's merge's included.
    """

    def _send(outcome) -> None:
        logger.info(f'[{logger_name}] Run ended: status={outcome.status} reason={outcome.reason}')
        log_helpers.end_window(log_helpers.LogWindow.RUN_START, owner=run)
        deliver(
            events,
            'run_ended',
            RunEnded(outcome, run_dir, protocol),
            delivery=settling(run.operation, result=outcome),
        )

    run._pending.when_settled(_send)


def send_files_written(
    events: RunEvents, run: EngineRun, *, run_dir: pathlib.Path | None, outcome: FilesOutcome
) -> None:
    """Send the run's one ``files_written``; one of *run*'s files events once it has run.

    ``outcome`` is the run's write outcome: ``WRITTEN``, or ``INCOMPLETE``
    when some of its images are not on disk.
    """
    deliver(
        events,
        'files_written',
        FilesWritten(run_dir, outcome),
        delivery=run.files_told(),
    )


# How long cleanup waits for an aborted autofocus to unwind -- its restore,
# and the wait for its data write that ends it -- before calling it stuck:
# the house's one "wedged" threshold. A sweep inside a capture is bounded by
# the capture's own 30 s and more, so a shorter bound would call a slow
# exposure stuck. Per PERFORMANCE_BUDGETS.md row
# autofocus_unwind_after_stop_s.
_AF_UNWIND_WAIT_S = WRITE_STALL_FATAL_S

# How long cleanup waits for the stage to read stopped before the run ends:
# the same wedged threshold. A stalled move is already given up by the
# motion monitor's own stall window, so only a wedged monitor reaches it.
# Per PERFORMANCE_BUDGETS.md row run_end_stage_settle_wait_s.
_STAGE_SETTLE_WAIT_S = WRITE_STALL_FATAL_S


def run_cleanup(
    *,
    # State
    get_state_fn: Callable[[], ProtocolState],
    set_state_fn: Callable[[ProtocolState], None],
    scan_in_progress: threading.Event,
    # True when the run died on a fault that force-darkened the sample
    # (stalled writer, dead camera, disk floor) rather than finishing or
    # being stopped by the user. Required, not defaulted: every caller
    # states which kind of end this is. Read once by the caller, so the
    # decision cannot flip mid-cleanup.
    forced_dark: bool,
    # Saved original states
    led_end_policy: LedEndPolicy,
    original_led_states: tuple[LedReading, ...] | None,
    saved_camera_state: dict,
    # Shows the channel shown before the run at its stored settings, once the
    # camera and the LEDs are restored, lighting through the run's LED door it
    # is handed; None when no session composes the run.
    show_pre_run_channel_fn: Callable[[Callable[[LedTransition, LedTransitionCtx], object]], None]
    | None,
    return_to_position: PlateLocation | None,
    # Dependencies
    scope: Lumascope,
    # Executor functions
    apply_led_transition_fn: Callable[[LedTransition, LedTransitionCtx], object],
    default_move_fn: Callable[..., object],
    cancel_scheduled_events_fn: Callable[[], None],
    autofocus_thread: AutofocusThread | None,
    # THIS run's writes: read for the run-end summary. Its completion --
    # the record's, and files_written -- is the batch's, once the last
    # write lands.
    write_batch: RunWriteBatch,
    logger_name: str = 'SequencedCaptureRunner',
    # How the run ended, and why.
    ending: RunEnding,
    # Where the run's outcome takes the names of the steps that failed to
    # put the scope back; called once, with none when every step finished.
    record_cleanup_failures: Callable[[tuple[str, ...]], None],
    # The steps the run took before this was called that did not finish,
    # (name, what happened) each: told in the same summary.
    failed_before: tuple[tuple[str, str], ...],
    # How long the run's end waited for its video steps' saving, when every
    # step finished having written every frame it kept; None otherwise, and
    # when there was nothing to wait for (wait_for_video_drains).
    video_save_wait_s: float | None,
    # How the run saved its videos, for the words of the wait.
    recording_format: RecordingFormat,
    # What the run's video steps left its end to tell, together
    # (ProtocolImageWriter.videos_end): their lost frames and lost details
    # files, each told once here, since each step's own report goes to the log.
    videos_end: VideoStepEnd,
) -> bool:
    """Core cleanup logic -- restores state, ends executors.

    Called from ``SequencedCaptureRunner._cleanup_inner()``. ending is
    required so the cleanup site states the run's true terminal outcome.
    The run's writes are not ended here: they are the run's batch's, which
    the caller closes on every path out, and which writes every image the
    run captured however the run ended. Nor is run_ended sent here: the
    run sends it once it has let go of the scope, so a subscriber can act
    on the scope when told; for the same reason it returns with the stage
    at rest, every move the run left in flight waited out.

    Returns True when the RUN_END LED transition actually applied -- the
    run's LED end-state is decided. False (or a raise anywhere in here)
    means it is NOT decided, and the caller must darken before releasing
    the lease: a lit channel with no owner to turn it off cooks the
    sample, and the lease release itself deliberately leaves LEDs as-is.
    """
    # Transition to COMPLETING (or stay in ERROR if that's how we got here)
    if get_state_fn() not in (ProtocolState.COMPLETING, ProtocolState.ERROR, ProtocolState.IDLE):
        set_state_fn(ProtocolState.COMPLETING)

    # Cleanup runs because abort already fired (or the run is finishing
    # naturally). The abort signal -- now owned by protocol_thread -- is
    # already set if this is an abort; setting it again here would be
    # redundant and was dropped in B3.
    scan_in_progress.clear()

    # Collect cleanup-step failures so a single summary notification at
    # the end tells the user what went wrong. Each except continues to
    # the next step (fault tolerance -- every step must run regardless of
    # any one failing); total silence at the end was the bug. One
    # summary popup, not one per step.
    cleanup_errors: list[tuple[str, str]] = list(failed_before)
    # The parts the run's ending names as gone: a leg that drives one is not
    # sent, since its refusal would tell the person the ending's loss a
    # second time. The outcome still names each such leg as not put back.
    gone = set(ending.unconnected_parts)
    not_sent: list[str] = []

    try:
        cancel_scheduled_events_fn()
    except Exception as ex:
        cleanup_errors.append(('Cancel scheduled events', f'{type(ex).__name__}: {ex}'))

    # --- Unwind any in-flight autofocus BEFORE restoring LEDs ---
    # The AF worker lights its own channel during setup and restores
    # LED / camera / Z state in its finally block. If the LED restore
    # below ran first, a still-unwinding AF run would re-light or
    # re-restore on top of it, and the protocol's intended end state
    # would lose the race -- worst case an AF LED left on overnight.
    # The AF Future resolves only after that finally chain finishes,
    # so waiting on it (bounded, so a wedged AF run cannot block
    # cleanup) guarantees the LED restore below runs last. The chain
    # ends by waiting for the sweep's data write, which an aborted run
    # still makes, so the bound covers that wait on top of the unwind.
    # A run that failed during start() never dispatched anything, so a live
    # AF future here belongs to SOMEONE ELSE -- most likely the very holder
    # whose lease refusal failed this run. Aborting it would steal the
    # operation the refusal deferred to.
    if autofocus_thread is not None and ending.status != RunStatus.FAILED_AT_START:
        _af_future = autofocus_thread.current_future
        if _af_future is not None and not _af_future.done():
            autofocus_thread.abort(stay_put=ending.reason in STOP_REASONS)
            try:
                # Returns the run's exception (normally AutofocusAborted)
                # without raising it; raises TimeoutError on the bound.
                _af_future.exception(timeout=_AF_UNWIND_WAIT_S)
            except TimeoutError:
                # Stuck: a cleanup step that did not finish. The run's own
                # ending stands -- a person who pressed Stop is not told the
                # run failed -- and the stuck sweep is told once, in the
                # cleanup summary below. It can no longer reach the scope:
                # the run's lease and claim go at release, and its work is
                # refused from then on.
                cleanup_errors.append(
                    (
                        'Stop autofocus',
                        f'the autofocus sweep did not stop within '
                        f'{_AF_UNWIND_WAIT_S:.0f} s; autofocus and new runs are '
                        'refused until it does -- please restart LumaViewPro if it does not',
                    )
                )
            except Exception as ex:
                logger.warning(
                    f'[{logger_name}] Cleanup: error waiting for autofocus '
                    f'to unwind: {type(ex).__name__}: {ex}'
                )

    # --- Restore LEDs ---
    # One authority diff sets the run's end-state: off, or back to the
    # channels that were lit before the run. The diff turns off any channel
    # not in the target set, then asserts the target -- so restoring more
    # than one pre-run channel does not flash, where the old per-channel
    # restore loop extinguished each channel as it lit the next. An empty
    # restore target (nothing was lit pre-run) collapses to off by
    # construction. apply(RUN_END) runs on the still-held lease and serializes
    # on the protocol IO queue, so the end-state off cannot race the
    # return-to-position move across the shared serial bus.
    led_end_state_applied = False
    # A run that ended before it took the camera (a Stop, or a stuck lane,
    # during the wait for the lane) changed no LED and holds no snapshot,
    # so there is nothing to return to: the resolver would read the missing
    # snapshot as "nothing was lit" and darken a sample a still may be
    # grabbing under right now.
    if original_led_states is None:
        logger.info(f'[{logger_name}] Cleanup: the run never took the camera; LEDs left as found')
        # Decided, not undecided: "as found" is the end state, and the
        # caller's fallback for an undecided one is to darken.
        led_end_state_applied = True
    elif Board.LED in gone:
        # Undecided: the caller's darken finds the controller gone and logs it.
        not_sent.append('Restore LED states')
    else:
        try:
            # A fatal abort's terminal LED state is DARK regardless of the user's
            # end policy: force_off already darkened the sample at the fault
            # site, and this forced-OFF RUN_END re-asserts dark against any step
            # that raced the abort and re-lit a channel (the OFF diff serializes
            # after such a re-light on the same FIFO protocol queue, so off
            # wins). Asserting OFF -- not skipping the restore -- is the point: a
            # skipped restore would leave a raced re-light on forever. User Stop
            # keeps the configured policy.
            end_policy = LedEndPolicy.OFF if forced_dark else led_end_policy
            snapshot_lit = resolve_end_state(end_policy, original_led_states)
            apply_led_transition_fn(
                LedTransition.RUN_END,
                LedTransitionCtx(end_policy=end_policy, snapshot_lit=snapshot_lit),
            )
            led_end_state_applied = True
            logger.info(
                f'[{logger_name}] Cleanup: LED end state applied ({end_policy.name.lower()})'
            )
        except Exception as ex:
            # The end state stays undecided, so the caller darkens.
            cleanup_errors.append(('Restore LED states', f'{type(ex).__name__}: {ex}'))

    # --- Restore the camera settings ---
    # Before the return moves and the executors' end: live preview after the
    # stop must not briefly run at the run's camera settings. The restore
    # dispatches onto the camera lane; cleanup acts under the run's taking,
    # so it goes through the run's door while the lane is still in protocol
    # mode.
    try:
        if saved_camera_state and Board.CAMERA in gone:
            not_sent.append('Restore camera settings')
        elif saved_camera_state:
            tag = saved_camera_state.get('tag', '?')
            logger.info(f'[{logger_name}] Cleanup: restoring camera state tag={tag}')
            scope.camera.restore_camera_state(saved_camera_state)
    except Exception as ex:
        cleanup_errors.append(('Restore camera settings', f'{type(ex).__name__}: {ex}'))

    # --- Show the channel shown before the run ---
    # The run's steps moved the shown channel to the last step's channel while
    # the restore put the camera back to the pre-run state: a still after the
    # run would be named for one and taken at the other.
    try:
        if show_pre_run_channel_fn is not None:
            show_pre_run_channel_fn(apply_led_transition_fn)
    except Exception as ex:
        cleanup_errors.append(
            ('Show the channel shown before the run', f'{type(ex).__name__}: {ex}')
        )

    # --- Return to position ---
    try:
        if return_to_position is not None and Board.MOTOR in gone:
            not_sent.append('Return to position')
        elif return_to_position is not None:
            logger.info(
                f'[{logger_name}] Cleanup: returning to position '
                f'x={return_to_position.x_mm}, y={return_to_position.y_mm}, '
                f'z={return_to_position.z_um}'
            )
            default_move_fn(
                px=return_to_position.x_mm,
                py=return_to_position.y_mm,
                z=return_to_position.z_um,
            )
            logger.info(f'[{logger_name}] Cleanup: return-to-position move issued')
    except Exception as ex:
        cleanup_errors.append(('Return to position', f'{type(ex).__name__}: {ex}'))

    # --- Wait for the stage to stop ---
    # The run's end is the stage at rest, so a caller told the run is over
    # can start the next at once. Every move the run left in flight is
    # waited out here: the halt's STOP, which an axis reads as moving until
    # the motion monitor next finds it at rest; a return-to-position, which
    # is started, not waited. After the autofocus unwind above, so no sweep
    # move follows the wait. Only a run that took the camera, which its loop
    # does before its first move: a move in flight for any other is
    # someone else's.
    if original_led_states is not None:
        try:
            scope.motion.wait_until_finished_moving(timeout_s=_STAGE_SETTLE_WAIT_S)
        except (MoveFaultError, MoveStoppedError, MoveSupersededError) as ex:
            # Stopped with no known position: told where the motion monitor
            # found it, and the next run's position check refuses on it.
            logger.info(f'[{logger_name}] Cleanup: the stage stopped, position unknown ({ex})')
        except Exception as ex:
            # A stage still moving at the bound, or a wait refused (a
            # shutdown unwinding the run on the UI thread): told in the
            # summary, and the steps below still run, as for every step.
            cleanup_errors.append(('Wait for the stage to stop', f'{type(ex).__name__}: {ex}'))

    # --- End executors ---
    scan_in_progress.clear()

    io_executor = scope.io_lane()
    motion_executor = scope.motion_lane()
    camera_executor = scope.camera_lane()
    io_executor.protocol_end()
    motion_executor.protocol_end()
    # Wait for any task that was in-flight when protocol_end fired to
    # finish before we mutate scope / camera / settings state below --
    # an in-flight task on the LED or motion lane's worker may be reading
    # the same state. Bounded so a wedged task can't block cleanup
    # indefinitely; if the timeout fires we log and proceed.
    for lane in (io_executor, motion_executor):
        if not lane.wait_for_idle(timeout=2.0):
            logger.warning(
                f'[{logger_name}] Cleanup: the {lane.executor_name} lane still mid-task '
                'after 2.0 s wait; proceeding to teardown anyway'
            )
    if autofocus_thread is not None:
        # Signal any lingering AF run to unwind. abort() is a no-op when
        # the thread is idle, so this is always safe to call.
        autofocus_thread.abort()
    camera_executor.protocol_end()
    logger.info(f'[{logger_name}] Cleanup: protocol_end called on all executors')

    io_executor.clear_protocol_pending()
    motion_executor.clear_protocol_pending()
    camera_executor.clear_protocol_pending()
    # The run is NOT ended here. The phase returns to IDLE in the caller's
    # finally, after the activity claim is released -- one writer, on a
    # path that runs even when a step in here raises. Ending the run from
    # inside this function is what used to admit the next run while the
    # teardown was still handing resources back.

    # Surface a single summary if any cleanup step failed. Fault
    # tolerance ran each step regardless; the user needs to know LED
    # state, camera settings, or stage position may not be what they
    # expect.
    # The run's outcome names the steps, so a caller waiting on the run
    # learns the scope was not put back; the person is told once, here.
    record_cleanup_failures(tuple(step for step, _ in cleanup_errors) + tuple(not_sent))
    if cleanup_errors:
        from _lumascope.modules.notification_center import notifications

        notifications.report_outcome(
            RunCleanupFailedError(cleanup_errors),
            solicited=False,
            category='Protocol',
            once_per_run=True,
        )

    # Sustained-slow-write warning, demand-relative: the time this run's
    # capture loop spent blocked waiting for a write slot. An absolute MB/s
    # floor false-fires on healthy machines (PERFORMANCE_BUDGETS.md
    # protocol_write_backpressure_wait_s), so the trigger is the run's own
    # unmet demand. Surfaced at run end because mid-run non-fatal popups are
    # suppressed; the first crossing already logged from the run's write batch.
    blocked_s = write_batch.blocked_s
    if blocked_s >= SLOW_WRITE_BLOCKED_WARN_S:
        from _lumascope.modules.notification_center import notifications

        notifications.report_outcome(
            SlowFileWritesNotice(), solicited=False, category='Protocol', once_per_run=True
        )

    # The frames the run's video steps lost, and the details files they
    # could not write, each told once at the run's end, attended or not: a
    # person who left the run reads it when they come back, and a run of
    # many steps is not a popup a step.
    video_losses = videos_end.frame_losses
    if video_losses:
        from _lumascope.modules.notification_center import notifications

        notifications.report_outcome(
            VideoFramesDroppedError(
                video_losses.failed_writes,
                video_losses.frames_selected,
                frames_unstamped=video_losses.frames_unstamped,
                frames_skipped=video_losses.frames_skipped,
                frames_lost_at_camera=video_losses.frames_lost_at_camera,
                lost_in=FramesLostIn.RUN,
            ),
            solicited=False,
            category='Protocol',
            once_per_run=True,
        )
    if videos_end.details_not_saved:
        from _lumascope.modules.notification_center import notifications

        first_failure = videos_end.details_not_saved[0][1]
        unsaved = RecordingDetailsNotSavedError(
            first_failure, in_run=[name for name, _failure in videos_end.details_not_saved]
        )
        unsaved.__cause__ = first_failure
        notifications.report_outcome(
            unsaved, solicited=False, category='Protocol', once_per_run=True
        )

    # Saving that ran on long after the run's recordings ended, told once at
    # the run's end beside the slow-writes notice; a person who left the run
    # unattended reads it when they come back.
    if video_save_wait_s is not None and video_save_wait_s > RECORDING_SAVE_WAIT_NOTICE_S:
        from _lumascope.modules.notification_center import notifications

        notifications.report_outcome(
            RecordingSavedLateNotice(
                save_wait_s=video_save_wait_s,
                as_frames=recording_format.writes_frames,
                protocol_run=True,
            ),
            solicited=False,
            category='Protocol',
            once_per_run=True,
        )

    # run_ended and files_written are the run's to send, once it has let go
    # of the scope; the run-end line is written as run_ended is sent.
    logger.info(f'[{logger_name}] Cleanup: pending_writes={write_batch.pending}')

    # Map the footprint right after a protocol run. No-op unless the memory
    # profiler is enabled.
    from _lumascope.lib import memory_profile

    memory_profile.snapshot('post_protocol')

    return led_end_state_applied
