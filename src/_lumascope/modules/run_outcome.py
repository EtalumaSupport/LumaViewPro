# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""The terminal, caller-observable result of a run.

A caller that starts a run learns how the RUN ended and why, and -- for
a composite -- whether the MERGE succeeded and where the artifact
landed. One object carries both, because "the run aborted" and "the run
completed but merged nothing" are different answers a caller must be
able to tell apart. That answer has to survive a lifecycle with three
awkward properties:

  - Run cleanup is asked THREE times on a normal run. The loop calls it
    with 'completed', calls it again after its scan loop, then the outer
    safety net calls it with 'failed'. The later passes find the run no
    longer live and return early, but each carries a status that
    contradicts the first.
  - On the 'completed' pass the merge has not run yet, so that pass can
    only ARM the outcome; it cannot say how the merge went.
  - Teardown paths (session shutdown, a discard of the run's unwritten
    inputs) must be able to settle an outcome the merge thread already
    owns, or a caller waits forever on a merge that can no longer finish.

Hence three states rather than two. A two-state form -- resolve straight
from cleanup -- reports 'failed' over the real merge result on every
normal run, because the second cleanup pass wins.

  PENDING --arm()--> ARMED(token) --resolve(token)--> RESOLVED
     |                    |
     +--resolve_if_pending/force_resolve--> RESOLVED

Ownership is what keeps the second cleanup pass harmless: once ARMED,
only the holder of the arming token can say how the merge went. Cleanup's
own resolver is first-wins over PENDING alone. Teardown force-resolves
from either state, because nothing will finish the merge afterward.

Every resolver returns a bool and never raises: they run inside cleanup's
finally, ahead of the activity-claim release, and a raise there would
leak the claim and refuse every future run.

This module also holds the run's ENDING: the status a run finished in,
and the reason, title and message for it, recorded by whatever ended the
run at the site that knows why. The ending is first-wins -- a run dies
once, and the first thing that killed it is the cause; everything after
it is consequence. Cleanup closes the record once, after the lanes it
waits on have drained, so a fault that lands during the drain is still
the ending rather than a word chosen before the last fact arrived, and a
fault that lands after it is not told as the run's ending.
"""

from __future__ import annotations

import dataclasses
import enum
import pathlib
import threading
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING

from _lumascope.drivers.exceptions import CameraReadFailedError
from _lumascope.modules.api_surface import api_fields
from _lumascope.modules.axes import Axis, AxisState, axis_states
from _lumascope.modules.scope_parts import Board

if TYPE_CHECKING:
    from _lumascope.modules.lumascope_api._lumascope import Lumascope


class RunStatus(enum.StrEnum):
    """How a run ended, in five words.

    ``INCOMPLETE`` is a run that reached its end without every capture it
    was asked for; ``ABORTED`` is an ending someone asked for (a Stop, or
    the application tearing the run down); ``FAILED`` is one the
    instrument imposed, including the strike ceiling for scans that kept
    failing; ``FAILED_AT_START`` is a run that could not begin after it
    committed.
    """

    COMPLETED = 'completed'
    INCOMPLETE = 'incomplete'
    ABORTED = 'aborted'
    FAILED = 'failed'
    FAILED_AT_START = 'failed_at_start'


class FilesOutcome(enum.StrEnum):
    """What became of a run's images once its writes are done.

    ``WRITTEN`` when every image the run captured is on disk;
    ``INCOMPLETE`` when some are not -- a write that failed, or writes
    given up on by a writer recovery or a shutdown.
    """

    WRITTEN = 'written'
    INCOMPLETE = 'incomplete'


class MergeReason(enum.StrEnum):
    """Why a run's merge produced no file: ``CompositeFailedError``'s reasons, each meaning its own.

    Each carries its words, the ones ``CompositeFailedError`` and a
    ``'composite_failed'`` ending both state, so the two say one thing.
    For ``MERGE_RAISED`` the reason of what the merge failed with, when that
    had one, is the outcome's ``merge_failure``.
    """

    words: str

    def __new__(cls, value: str, words: str) -> MergeReason:
        member = str.__new__(cls, value)
        member._value_ = value
        member.words = words
        return member

    NO_RUN_DIR = ('no_run_dir', 'the run has no folder to merge from')
    NO_COMPOSITE_CONFIG = ('no_composite_config', 'the run carries no composite thresholds')
    MERGE_WROTE_NO_FILE = ('merge_wrote_no_file', 'the merge finished without writing a file')
    MERGE_RAISED = ('merge_raised', 'the merge failed')
    SETTLING_RAISED = (
        'settling_raised',
        "the run's ending could not be settled, so no merge was waited for",
    )


def no_composite_made(words: str) -> str:
    """The sentence a composite that made no file is told in, from why it made none."""
    return f"No composite was made: {words}. The run's own images stand."


class EndingKind(enum.StrEnum):
    """Whether a run that ended completed, was stopped, or failed."""

    COMPLETION = 'completion'
    STOP = 'stop'
    FAILURE = 'failure'


class RunEndReason(enum.StrEnum):
    """Why a run ended: every reason a run can end with.

    The one place an ending is named, titled and classed, so the popup, the
    run's outcome and the failure raised to a caller title one ending one
    way wherever it was recorded, and the run's faults carry the failures
    and nothing else.
    """

    _heading: str
    _kind: EndingKind
    meaning: str

    def __new__(cls, value: str, heading: str, kind: EndingKind, meaning: str) -> RunEndReason:
        member = str.__new__(cls, value)
        member._value_ = value
        member._heading = heading
        member._kind = kind
        member.meaning = meaning
        return member

    COMPLETED = (
        'completed',
        'Run Complete',
        EndingKind.COMPLETION,
        'the run reached its end with every capture it was asked for',
    )
    STOPPED = (
        'stopped',
        'Stopped',
        EndingKind.STOP,
        "the run's own stop ended it: its ``Operation.stop()``, whoever called it",
    )
    STAGE_STOPPED = (
        'stage_stopped',
        'Stopped',
        EndingKind.STOP,
        'a STOP was sent while the run was live, or a stop cut a move the run made',
    )
    SHUTDOWN = (
        'shutdown',
        'Run Stopped',
        EndingKind.STOP,
        'the session closed while the run was live',
    )
    CAPTURES_FAILED = (
        'captures_failed',
        'Run Incomplete',
        EndingKind.FAILURE,
        'the run reached its end without every capture it was asked for',
    )
    COMPOSITE_FAILED = (
        'composite_failed',
        'Composite Failed',
        EndingKind.FAILURE,
        'a composite run that reached its end made no composite; merge_reason says why',
    )
    START_FAILED = (
        'start_failed',
        'Run Failed to Start',
        EndingKind.FAILURE,
        "the run's setup raised a fault of no other reason after the run was committed",
    )
    DISPATCH_REFUSED = (
        'dispatch_refused',
        'Run Failed to Start',
        EndingKind.FAILURE,
        'the run loop was refused when it was dispatched, so it never ran',
    )
    CAPTURE_LOCATION_FAILED = (
        'capture_location_failed',
        'Run Failed to Start',
        EndingKind.FAILURE,
        "the run's folder could not be made at the capture location",
    )
    RUN_DIR_INIT_FAILED = (
        'run_dir_init_failed',
        'Run Failed to Start',
        EndingKind.FAILURE,
        "the run's folder was made and could not be initialized",
    )
    CAMERA_LANE_STALLED = (
        'camera_lane_stalled',
        'Camera Busy',
        EndingKind.FAILURE,
        'a camera command did not finish, so the run could not take the camera',
    )
    SAVE_STALLED = (
        'save_stalled',
        'Save Stalled',
        EndingKind.FAILURE,
        "a still's save to the capture folder did not finish, so the run could not start behind it",
    )
    CAMERA_READ_FAILED = (
        'camera_read_failed',
        CameraReadFailedError.title,
        EndingKind.FAILURE,
        "the camera's settings could not be read when the run took its snapshot of them",
    )
    RUN_LOOP_CRASHED = (
        'run_loop_crashed',
        'Run Crashed',
        EndingKind.FAILURE,
        'the run loop raised, or stopped without saying how the run ended',
    )
    HARDWARE_DISCONNECTED = (
        'hardware_disconnected',
        'Run Failed',
        EndingKind.FAILURE,
        'a part the run needs other than the camera, or several, was found disconnected',
    )
    CAMERA_DISCONNECTED = (
        'camera_disconnected',
        'Camera Disconnected',
        EndingKind.FAILURE,
        "the camera was found disconnected, as a recording's is",
    )
    INTERLOCK = (
        'interlock',
        'Run Failed -- Stage Interlock',
        EndingKind.FAILURE,
        "the stage's interlock refused a move during a scan",
    )
    POSITION_LOST = (
        'position_lost',
        'Run Failed -- Position Lost',
        EndingKind.FAILURE,
        'an axis lost its position during a scan, and nothing in a run homes it again',
    )
    DISK_SPACE_CRITICAL = (
        'disk_space_critical',
        'Disk Space Critical',
        EndingKind.FAILURE,
        'free disk at the save location fell below what the run needs, so the run stopped to save what it has',
    )
    WRITE_FAILED = (
        'write_failed',
        'Recording Stopped',
        EndingKind.FAILURE,
        'the save location refused two frames in a row of a video step, so the run stopped, since its later steps write there too',
    )
    FILE_WRITER_STALLED = (
        'file_writer_stalled',
        'File Writer Stalled',
        EndingKind.FAILURE,
        'saving stopped making progress, so the run stopped before it lost more captures',
    )
    VIDEO_WRITER_DIED = (
        'video_writer_died',
        'Recording Failed',
        EndingKind.FAILURE,
        'the writer of a video step failed',
    )
    STEPS_FAILED = (
        'steps_failed',
        'Run Failed',
        EndingKind.FAILURE,
        'steps failed too many times in a row, whatever failed in them',
    )
    AUTOFOCUS_FAILED = (
        'autofocus_failed',
        'Autofocus Failed',
        EndingKind.FAILURE,
        "a single-autofocus run's autofocus did not find focus",
    )
    AUTOFOCUS_NOT_STARTED = (
        'autofocus_not_started',
        'Autofocus Not Started',
        EndingKind.FAILURE,
        "a single-autofocus run's autofocus was refused before the stage moved, its first window reaching past Z's travel",
    )


ENDING_TITLES: dict[str, str] = {reason: reason._heading for reason in RunEndReason}
ENDING_KINDS: dict[str, EndingKind] = {reason: reason._kind for reason in RunEndReason}
# The endings a run's faults carry, in the set's order.
FAILURE_REASONS: tuple[str, ...] = tuple(
    reason for reason, kind in ENDING_KINDS.items() if kind == EndingKind.FAILURE
)
# The failures a run that never took a step ends with (``FAILED_AT_START``),
# in the set's order. A camera found gone ends a run at its start and
# mid-run alike; every other one is met only before the first step.
START_FAILURE_REASONS: tuple[str, ...] = tuple(
    reason
    for reason in FAILURE_REASONS
    if reason
    in {
        RunEndReason.START_FAILED,
        RunEndReason.DISPATCH_REFUSED,
        RunEndReason.CAPTURE_LOCATION_FAILED,
        RunEndReason.RUN_DIR_INIT_FAILED,
        RunEndReason.CAMERA_LANE_STALLED,
        RunEndReason.SAVE_STALLED,
        RunEndReason.CAMERA_READ_FAILED,
        RunEndReason.CAMERA_DISCONNECTED,
    }
)
# The failures a run that took a step ends with (``FAILED``) while it runs:
# every failure but those only a start meets, and ``COMPOSITE_FAILED``, the
# one decided after the run's steps, from what its merge made.
RUNNING_FAILURE_REASONS: tuple[str, ...] = tuple(
    reason
    for reason in FAILURE_REASONS
    if (reason not in START_FAILURE_REASONS or reason == RunEndReason.CAMERA_DISCONNECTED)
    and reason != RunEndReason.COMPOSITE_FAILED
)


# The endings a person's stop makes: the run's own Stop, and STOP pressed
# while it ran. A stop leaves the stage where it stopped it.
STOP_REASONS = frozenset({RunEndReason.STOPPED, RunEndReason.STAGE_STOPPED})


@dataclasses.dataclass(frozen=True)
class RunEnding:
    """How a run ended, and why, in the shape a refusal already uses.

    Attributes:
        status: How the run ended; a plain string of the set is taken as
            its member, and any other word fails where the ending is made.
        reason: Why the run ended; a plain string of the set is taken as
            its member, and any other word fails where the ending is made,
            as does a ``FAILED_AT_START`` ending's reason outside
            ``START_FAILURE_REASONS``.
        title: A short heading for ``message``: the reason's heading.
        message: The sentence a user reads. Never a raw exception
            string -- those go to the log, not into a field a remote
            caller serializes.
        unconnected_parts: The boards found disconnected, for a
            ``'camera_disconnected'`` ending, the camera alone, and a
            ``'hardware_disconnected'`` ending, any other board or several;
            empty for every other ending.
        axes_without_position: The axes found without a position, each
            mapped to its ``AxisState``, for a ``'position_lost'`` ending,
            which always names at least one; empty for every other ending.
    """

    status: RunStatus
    reason: RunEndReason
    message: str
    unconnected_parts: tuple[Board, ...] = ()
    axes_without_position: dict[Axis, AxisState] = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        # Judged where the ending is made: the outcome built from it is
        # built inside cleanup's resolvers, which never raise.
        object.__setattr__(self, 'status', RunStatus(self.status))
        if self.reason not in ENDING_TITLES:
            raise TypeError(f'a run cannot end with the reason {self.reason!r}: it has no title')
        object.__setattr__(self, 'reason', RunEndReason(self.reason))
        if self.status == RunStatus.FAILED_AT_START and self.reason not in START_FAILURE_REASONS:
            raise TypeError(
                f'a run cannot fail at its start with the reason {self.reason!r}: a run '
                f'that never took a step fails only with one of {START_FAILURE_REASONS!r}'
            )
        object.__setattr__(
            self, 'unconnected_parts', tuple(Board(part) for part in self.unconnected_parts)
        )
        parts = self.unconnected_parts
        if self.reason == 'camera_disconnected':
            named = parts == (Board.CAMERA,)
        elif self.reason == 'hardware_disconnected':
            named = bool(parts) and parts != (Board.CAMERA,)
        else:
            named = not parts
        if not named:
            raise TypeError(
                f'a {self.reason!r} ending was given the boards {parts!r}: a '
                "'camera_disconnected' ending names the camera alone, a "
                "'hardware_disconnected' ending any other board or several, and no other "
                'ending names any'
            )
        object.__setattr__(self, 'axes_without_position', axis_states(self.axes_without_position))
        if bool(self.axes_without_position) != (self.reason == 'position_lost'):
            raise TypeError(
                f'a {self.reason!r} ending was given the axes {self.axes_without_position!r}: '
                "a 'position_lost' ending names the axes without a position, and no other "
                'ending names any'
            )

    @property
    def title(self) -> str:
        """The reason's heading."""
        return self.reason._heading


def disconnected_ending(parts: tuple[Board, ...], *, at_start: bool) -> RunEnding:
    """The ending of a run whose hardware left it, in one set of words.

    Whichever site finds it -- the run loop's connection check, a step
    whose camera was removed, or the start -- the run ends in these words,
    naming each part gone by its noun: ``'camera_disconnected'`` when the
    camera alone is gone, ``'hardware_disconnected'`` otherwise.

    Args:
        parts: The boards found disconnected, at least one.
        at_start: True for a run that never took a step, ended
            ``FAILED_AT_START``; False for one that did, ended ``FAILED``.
    """
    gone = ' and '.join(part.noun for part in parts)
    if at_start:
        message = (
            f'The {gone} disconnected, so the run did not start. Check the cables and '
            'power connections, then restart LumaViewPro and the protocol.'
        )
    else:
        message = (
            f'The {gone} disconnected during the run. Check the cables and power '
            'connections, save the protocol, then restart LumaViewPro and the protocol.'
        )
    status = RunStatus.FAILED_AT_START if at_start else RunStatus.FAILED
    # Each reason a literal at its site: the run-ending census reads them so.
    if parts == (Board.CAMERA,):
        return RunEnding(status, 'camera_disconnected', message, unconnected_parts=parts)
    return RunEnding(status, 'hardware_disconnected', message, unconnected_parts=parts)


def lost_parts_ending(scope: Lumascope, *, at_start: bool) -> RunEnding | None:
    """The ending of a run whose hardware has left it, or None while every part is there.

    The one question a run asks about its parts: asked of the scope's
    presence record, never of the failure in hand, so a loss that arrives
    worded as a focus that failed, a feed not started or a frame not
    delivered ends the run as the loss it is. Each part's presence is its
    driver's own flags, read with no exchange, so a run may ask on every
    tick.

    Args:
        scope: The run's scope.
        at_start: As for ``disconnected_ending``.

    Raises:
        Nothing.
    """
    gone = scope.unconnected_parts
    if not gone:
        return None
    return disconnected_ending(gone, at_start=at_start)


# Endings whose own popup already told the person the run's files were not
# all written: the disk floor, a save location that refused a video step's
# frames, a stuck file writer, a video writer that died. The images not
# saved and the record rows missing after one of them are that same cause,
# so they are logged and not shown again.
FILES_LOST_ENDINGS = frozenset(
    {
        RunEndReason.DISK_SPACE_CRITICAL,
        RunEndReason.WRITE_FAILED,
        RunEndReason.FILE_WRITER_STALLED,
        RunEndReason.VIDEO_WRITER_DIED,
    }
)


class FatalTold(enum.Enum):
    """What the fatal funnel does with a fault, as the run's latch answers it."""

    # The first fatal fact of a run still running: shown.
    SHOW = 'show'
    # Another fatal fact behind the one shown: logged once.
    LOG = 'log'
    # A fact already told, met again (a floor met by each queued write).
    TOLD = 'told'
    # The run settled before this fact: its files report tells it.
    SETTLED = 'settled'


class EndingLatch:
    """One run's ending, recorded once by whoever got there first.

    Sixteen sites can end a run and several of them fire in sequence as
    one failure cascades: a motion timeout stops the loop, which trips
    the step runner, which trips cleanup. Last-write-wins would report
    the consequence and lose the cause, so the first record sticks and
    every later one is dropped.

    Cleanup closes the latch when it reads it: from then the ending is
    final, and a fault met later -- a still-image write meeting the disk
    floor after the run let go of the scope -- is not the run's ending.

    It also records which fatal faults the person has been told of, under
    the same lock as the ending, so two faults racing each other are told
    once each: the first shown, a different one logged, the same one
    again neither.

    Held per run, never per runner: a drained writer from a previous run
    that fires late lands on a latch nothing reads any more.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ending: RunEnding | None = None
        self._closed = False
        self._told: set[str] = set()
        self._shown: str | None = None

    def set_if_unset(self, ending: RunEnding) -> bool:
        """Record the ending; True when this caller's ending is the one kept."""
        with self._lock:
            if self._ending is not None:
                return False
            self._ending = ending
            return True

    def get(self) -> RunEnding | None:
        """The recorded ending, or None when nothing has ended the run yet."""
        with self._lock:
            return self._ending

    def close(self, ending: RunEnding) -> RunEnding:
        """Keep ``ending`` if nothing has ended the run, close the latch, return the ending kept.

        Cleanup's one read: the ending it returns is the run's, and nothing
        recorded after it is. Asking again returns the same ending.
        """
        with self._lock:
            if self._ending is None:
                self._ending = ending
            self._closed = True
            return self._ending

    def record_fatal(self, ending: RunEnding) -> FatalTold:
        """Record a fatal fault, and say what the person is told of it.

        Kept as the run's ending when nothing has ended the run. Shown when
        it is the run's first fatal fault, whether it ended the run or came
        after a Stop or a shutdown; logged when another fatal fault was
        shown first; neither when this fault was told already or the run
        had settled.
        """
        with self._lock:
            if self._closed:
                return FatalTold.SETTLED
            if ending.reason in self._told:
                return FatalTold.TOLD
            if self._ending is None:
                self._ending = ending
            first = not self._told
            self._told.add(ending.reason)
            if first:
                self._shown = ending.reason
                return FatalTold.SHOW
            return FatalTold.LOG

    @property
    def shown_fatal(self) -> str | None:
        """The reason of the fatal fault the person was shown, or None."""
        with self._lock:
            return self._shown


@api_fields('scan_index', 'step_index', 'step_name', 'message')
@dataclasses.dataclass(frozen=True)
class FailedCapture:
    """One capture a run was asked for that produced no image.

    Attributes:
        scan_index: The scan it belonged to, counting from 0.
        step_index: The step's row in the protocol, counting from 0.
        step_name: The step's name, as the protocol has it.
        message: Why no image came, in the words the log records.
    """

    scan_index: int
    step_index: int
    step_name: str
    message: str


@api_fields('step_index', 'step_name', 'count', 'first_scan_index')
@dataclasses.dataclass(frozen=True)
class StepFrames:
    """One step's captures of one kind in a run: its blown frames, or its dark ones.

    Attributes:
        step_index: The step's row in the protocol, counting from 0.
        step_name: The step's name, as the protocol has it.
        count: How many of the step's captures were of the kind, one a scan
            at most.
        first_scan_index: The first scan with one, counting from 0.
    """

    step_index: int
    step_name: str
    count: int
    first_scan_index: int


@api_fields('step_index', 'step_name', 'count', 'first_scan_index', 'message')
@dataclasses.dataclass(frozen=True)
class FocusFailure:
    """One step whose autofocus did not focus; the run went on at its fallback Z.

    Attributes:
        step_index: The step's row in the protocol, counting from 0.
        step_name: The step's name, as the protocol has it.
        count: In how many scans it did not focus.
        first_scan_index: The first scan it did not focus in, counting from 0.
        message: Why it did not focus in that scan, in the autofocus failure's
            words.
    """

    step_index: int
    step_name: str
    count: int
    first_scan_index: int
    message: str


@api_fields('asked', 'captured', 'failed', 'saturated', 'dark')
@dataclasses.dataclass(frozen=True)
class CaptureTally:
    """The captures a run was asked for, and what became of each.

    Counted once per (scan, step): a step is taken at most once in a scan,
    a step that met a fault being tried once more before it is counted
    failed. A blown or a dark
    frame is captured -- the camera delivered it -- and is counted again,
    by its step, among ``saturated`` or ``dark``.

    Attributes:
        asked: Captures the run was asked for: scans times steps for a run
            that saves images, 0 for one that saves none (an autofocus
            scan, a standalone autofocus).
        captured: Captures that produced an image.
        failed: Captures that produced none, in the order they failed.
            ``asked - captured - len(failed)`` were never reached.
        saturated: Each step with a blown frame and how many, in the order
            of the scan they were first in, then of the step.
        dark: Each step with a dark frame and how many, in the order of
            the scan they were first in, then of the step.
    """

    asked: int
    captured: int
    failed: tuple[FailedCapture, ...]
    saturated: tuple[StepFrames, ...]
    dark: tuple[StepFrames, ...]

    @property
    def missing(self) -> int:
        """Captures asked for that produced no image, failed or never reached.

        Raises:
            Nothing.
        """
        return self.asked - self.captured


@api_fields(
    'artifact_path',
    'autofocus_data_path',
    'autofocus_z_um',
    'axes_without_position',
    'captures',
    'cleanup_failures',
    'focus_failures',
    'focus_written',
    'merge_failure',
    'merge_reason',
    'message',
    'reason',
    'status',
    'title',
    'unconnected_parts',
    'video_save_wait_s',
)
@dataclasses.dataclass(frozen=True)
class RunOutcome:
    """How a run ended, and what it produced.

    ``status``, ``reason``, ``title`` and ``message`` say how it ended;
    ``unconnected_parts`` and ``axes_without_position`` say what a
    disconnect or a lost position left. A composite's merge is
    ``artifact_path``, ``merge_reason`` and ``merge_failure``; an
    autofocus's result is ``autofocus_z_um``, ``autofocus_data_path`` and
    ``focus_written``. Every run kind has every field, None or empty where
    it does not apply, so a caller reads one shape.

    Attributes:
        status: How the run ended.
        reason: Why the run ended.
        title: A short heading for ``message``.
        message: The sentence a user reads.
        unconnected_parts: The boards found disconnected when the run
            ended ``'camera_disconnected'`` or ``'hardware_disconnected'``,
            each by its ``Board``; empty for every other reason.
        axes_without_position: The axes found without a position when the
            run ended ``'position_lost'``, each mapped to its ``AxisState``;
            empty for every other reason.
        artifact_path: The file the merge produced, where it landed; None
            when it produced none, and on every run that has no merge.
        merge_reason: Why the merge produced no file. None on success and
            on every run that has no merge, so a caller can branch on
            artifact_path and still log one field.
        merge_failure: The reason of the outcome the merge failed with
            (``'write_batch_timeout'``, ...), its own class's word, for
            ``MERGE_RAISED`` when it had one; None otherwise.
        autofocus_data_path: The autofocus characterization file, set
            only when its data was WRITTEN. None covers every run that
            asked for none, and every run that asked and got none -- a
            sweep that collected nothing, or one whose queued save an abort
            discarded. Never the folder: that is allocated before the sweep
            runs and exists even when nothing was written, which is the
            answer a caller must not be given.
        autofocus_z_um: The Z a standalone autofocus run chose as focus,
            where it left the stage; None when it chose none (a degenerate
            curve, an abort, an error), in which case the stage is back
            where the run found it. A standalone autofocus run that chose
            none ends 'failed' ('autofocus_failed', or
            'autofocus_not_started' when its first window reached past Z's
            travel), unless its restore lost Z ('position_lost'); a Stop
            is a stop. Set only by a standalone autofocus run: a run
            that autofocuses at several steps has no one focus to report,
            and reads None.
        captures: What the run captured of what it was asked for. None
            only for a run settled before its cleanup counted -- a run
            torn down by a shutdown before it ended.
        cleanup_failures: The steps putting the scope back after the run
            that did not finish ('Restore LED states', 'Return to
            position', ...); empty when every one did, so the camera
            settings and stage are as the run found them, and so are the
            LEDs after a Z-stack, composite or autofocus. A run over the
            plate (a scan, an autofocus scan, a protocol) leaves every LED
            off by design, since it may end with nobody there to turn them
            off. None
            only for a run settled before its cleanup ran. A host's own
            display work at the run's end is its ``run_ended`` handler's,
            never a step here.
        focus_written: Whether the focus the run found was saved where it
            was asked to save it: an autofocus scan's into the protocol the
            caller named, a standalone autofocus's as the focus of the
            channel it focused. None for a run asked to save no focus,
            which includes a standalone autofocus lent a diagnostic's claim.
            False when it was asked and saved none, and the protocol or the
            channel's focus is unchanged: the scan focused no step, or the
            protocol's steps changed during it (reported once, as 'Focus
            Not Saved'); the standalone autofocus chose no Z, or its save
            was refused (reported once, as the refusal).
        focus_failures: Each step whose autofocus did not focus (no usable
            focus score, a window past Z's travel, a sweep that raised), once
            however many scans it did not focus in, in
            the order of the scan it first did not, then of the step: a
            capture protocol captured it at its fallback focus, an autofocus
            scan left its focus as it was. A step tried again that focuses
            clears that scan's failure. Empty when every autofocus
            focused, and for a run with none.
        video_save_wait_s: Seconds the run's end waited for its video steps
            to finish saving, when every step finished having written every
            frame it kept; None when nothing was waited for, or when a step
            did not finish, was discarded or lost a frame.
    """

    status: RunStatus
    reason: RunEndReason
    title: str
    message: str
    unconnected_parts: tuple[Board, ...]
    axes_without_position: dict[Axis, AxisState]
    artifact_path: pathlib.Path | None
    merge_reason: MergeReason | None
    merge_failure: str | None
    autofocus_data_path: pathlib.Path | None
    autofocus_z_um: float | None
    captures: CaptureTally | None
    cleanup_failures: tuple[str, ...] | None
    focus_written: bool | None
    focus_failures: tuple[FocusFailure, ...]
    video_save_wait_s: float | None


PENDING = 'pending'
ARMED = 'armed'
RESOLVED = 'resolved'


class PendingRunOutcome:
    """One run's outcome, resolved exactly once."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = PENDING
        self._token: str | None = None
        self._ending: RunEnding | None = None
        self._outcome: RunOutcome | None = None
        self._autofocus_data_path: pathlib.Path | None = None
        self._autofocus_z_um: float | None = None
        self._captures: CaptureTally | None = None
        self._cleanup_failures: tuple[str, ...] | None = None
        self._focus_written: bool | None = None
        self._focus_failures: tuple[FocusFailure, ...] = ()
        self._video_save_wait_s: float | None = None
        self._settled = threading.Event()
        # Told once the outcome settles, on the thread that settles it.
        self._on_settled: list[Callable[[RunOutcome], None]] = []

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    def record_autofocus_data(self, path: pathlib.Path | None) -> None:
        """Record the characterization file this run wrote, if any.

        Held here rather than passed to a resolver because a run can
        settle down any of three paths -- cleanup's first-wins resolve,
        the merge thread's, or a teardown force-resolve -- and the data
        landed (or did not) regardless of which one gets there. Recording
        it once, on the object every path composes from, is what keeps
        the three answers from diverging.

        Recorded before the outcome settles, which is the same moment for
        every run kind: the run's cleanup knows what its autofocus wrote
        by the time it settles, because the write is queued ahead of
        cleanup's own blocking record write on the same sequential lane.
        A run that saved nothing records None and reads as such.
        """
        with self._lock:
            self._autofocus_data_path = path

    def record_autofocus_focus(self, z_um: float | None) -> None:
        """Record the focus a standalone autofocus run chose, if any.

        Held here for the reason the data file is: every settle path
        composes from this object, so all three report the same focus.
        None records "chose none".
        """
        with self._lock:
            self._autofocus_z_um = z_um

    def record_captures(self, tally: CaptureTally) -> None:
        """Record what the run captured of what it was asked for.

        Held here for the reason the autofocus data is: every settle path
        composes from this object, so all of them report the same count.
        Recorded where cleanup decides the ending, which precedes every
        settle but a shutdown's.
        """
        with self._lock:
            self._captures = tally

    def record_cleanup_failures(self, steps: tuple[str, ...]) -> None:
        """Record which steps putting the scope back did not finish.

        Held here for the reason the captures are; recorded by cleanup
        before the outcome settles, empty when every step finished.
        """
        with self._lock:
            self._cleanup_failures = steps

    def record_video_save_wait(self, waited_s: float | None) -> None:
        """Record how long the run's end waited for its videos to save.

        Held here for the reason the captures are; recorded by cleanup
        before the outcome settles, None when there is no wait to state
        (``RunOutcome.video_save_wait_s``).
        """
        with self._lock:
            self._video_save_wait_s = waited_s

    def record_focus_written(self, written: bool) -> None:
        """Record whether a scan's focus was written into the caller's protocol.

        Held here for the reason the captures are. A run asked to write one
        records False when it starts and True once cleanup has written it,
        so every settle path, a shutdown's included, reports which.
        """
        with self._lock:
            self._focus_written = written

    def record_focus_failures(self, failures: tuple[FocusFailure, ...]) -> None:
        """Record which steps' autofocus did not focus.

        Held here for the reason the captures are, and recorded beside them
        where cleanup decides the ending.
        """
        with self._lock:
            self._focus_failures = failures

    def arm(self, ending: RunEnding) -> str | None:
        """Claim the right to say how the merge went.

        Takes the run's ending because arming is the moment cleanup has
        it in hand: the merge thread that resolves later says only what
        the merge produced, and composes the rest from what is stored
        here. Returns the arming token, or None when the outcome is no
        longer PENDING -- which is the caller's signal not to start a
        merge at all, because something already settled this run.
        """
        with self._lock:
            if self._state != PENDING:
                return None
            self._ending = ending
            self._token = uuid.uuid4().hex
            self._state = ARMED
            return self._token

    def resolve_if_pending(self, ending: RunEnding) -> bool:
        """Settle a run that owes no merge. PENDING only.

        Cleanup's resolver. Deliberately powerless over an ARMED outcome:
        the second cleanup pass of a normal run arrives carrying a
        'failed' ending and must not overwrite a merge that is running
        or already done.
        """
        with self._lock:
            if self._state != PENDING:
                return False
            outcome, told = self._settle(ending, artifact_path=None, merge_reason=None)
        for tell in told:
            tell(outcome)
        return True

    def force_resolve(self, *, fallback: RunEnding) -> bool:
        """Settle from PENDING or ARMED, because nothing will finish it.

        For a run's cleanup that failed while settling its outcome: nothing
        is coming to finish it, so the outcome settles here rather than
        leaving a caller blocked on a result that is never coming.

        From ARMED the run recorded its ending at ``arm()``, so that ending
        stands, settled as a merge that made no file (``SETTLING_RAISED``);
        from PENDING the run recorded no ending of its own before its
        cleanup failed, so ``fallback`` -- the ending the caller is
        imposing -- becomes it, with no merge reason, since no merge was
        owed. Choosing between them inside the lock is what keeps a
        concurrent arm() from stamping the fallback over a real ending.
        """
        with self._lock:
            if self._state == RESOLVED:
                return False
            if self._state == ARMED:
                assert self._ending is not None, 'ARMED without the ending arm() stores'
                ending, merge_reason = self._ending, MergeReason.SETTLING_RAISED
            else:
                ending, merge_reason = fallback, None
            outcome, told = self._settle(ending, artifact_path=None, merge_reason=merge_reason)
        for tell in told:
            tell(outcome)
        return True

    def resolve(
        self,
        token: str,
        *,
        artifact_path: pathlib.Path | None,
        merge_reason: MergeReason | None,
        merge_failure: str | None = None,
    ) -> bool:
        """Record what the merge produced. Only the arming token holder may.

        States no run status: the ending stored at arm() is the run's, and
        what the merge made is the one fact the merge thread adds, from
        which ``_settle`` composes a run that completed and made no
        composite as ``'composite_failed'``. Returns False
        when the token does not match -- a stale merge thread reporting
        into a run that teardown already settled, which is a no-op
        rather than an error.
        """
        with self._lock:
            if self._state != ARMED or token != self._token:
                return False
            assert self._ending is not None, 'ARMED without the ending arm() stores'
            outcome, told = self._settle(
                self._ending,
                artifact_path=artifact_path,
                merge_reason=merge_reason,
                merge_failure=merge_failure,
            )
        for tell in told:
            tell(outcome)
        return True

    def _settle(
        self,
        ending: RunEnding,
        *,
        artifact_path: pathlib.Path | None,
        merge_reason: MergeReason | None,
        merge_failure: str | None = None,
    ) -> tuple[RunOutcome, list[Callable[[RunOutcome], None]]]:
        """Compose the outcome, mark it settled, and hand back who to tell.

        The one routine every settle path calls, with the lock held, so
        each fact the run recorded is named once, here, and no path can
        report one as its "nothing recorded" value while another reports
        what was recorded. The listeners are returned, to be told outside
        the lock.

        The run's status and reason are the ending's, never restated at a
        settle site, so the word a caller reads is always the one the thing
        that ended the run recorded, but one: a composite whose merge was
        owed (settled from ARMED) over a ``'completed'`` ending that made no
        file ends ``'failed'``, ``'composite_failed'``, in its merge
        reason's words, since its product is made after its steps. An
        ``'incomplete'`` one keeps its ending, its shortfall the cause.

        Composed before the state is marked: a raise while composing leaves
        the outcome unsettled, where ``force_resolve`` can still settle it
        and a ``wait`` is not blocked for ever.
        """
        if merge_reason is not None:
            merge_reason = MergeReason(merge_reason)
        if self._state == ARMED:
            if (artifact_path is None) == (merge_reason is None):
                raise TypeError(
                    f'a merge that was owed settles with a file or a reason it made none, '
                    f'never {artifact_path!r} and {merge_reason!r}'
                )
            if artifact_path is None and ending.status == RunStatus.COMPLETED:
                ending = RunEnding(
                    RunStatus.FAILED, 'composite_failed', no_composite_made(merge_reason.words)
                )
        outcome = RunOutcome(
            status=ending.status,
            reason=ending.reason,
            title=ending.title,
            message=ending.message,
            unconnected_parts=ending.unconnected_parts,
            axes_without_position=ending.axes_without_position,
            artifact_path=artifact_path,
            merge_reason=merge_reason,
            merge_failure=merge_failure,
            autofocus_data_path=self._autofocus_data_path,
            autofocus_z_um=self._autofocus_z_um,
            captures=self._captures,
            cleanup_failures=self._cleanup_failures,
            focus_written=self._focus_written,
            focus_failures=self._focus_failures,
            video_save_wait_s=self._video_save_wait_s,
        )
        self._state = RESOLVED
        self._outcome = outcome
        self._settled.set()
        told, self._on_settled = self._on_settled, []
        return outcome, told

    def when_settled(self, tell: Callable[[RunOutcome], None]) -> None:
        """Call ``tell(outcome)`` once the outcome settles: now, when it has.

        On the thread that settles it -- the run's end for every run, the
        merge's for a composite whose merge was still owed, a teardown's for
        one nothing will finish -- or on this one when it already has. Called
        outside the lock, after the outcome has settled, so a raise from
        ``tell`` reaches that thread's own handling and never unsettles it.
        """
        with self._lock:
            if self._state != RESOLVED:
                self._on_settled.append(tell)
                return
            outcome = self._outcome
        tell(outcome)

    def wait(self, timeout_s: float | None) -> RunOutcome | None:
        """Block until the outcome settles; None when the bound expires.

        None means the run never reported -- distinct from a resolved
        outcome carrying no artifact_path, which is a run that DID report
        that no artifact was produced. timeout_s=None blocks until the
        run settles, the wait a caller with nothing else to do makes.
        """
        if not self._settled.wait(timeout=timeout_s):
            return None
        with self._lock:
            return self._outcome
