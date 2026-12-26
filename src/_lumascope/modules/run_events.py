# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""What a run tells its caller as it goes, and the one delivery that tells it.

A caller of a run member passes ``events=RunEvents(...)`` with a handler for
each event it wants; the rest stay None. Every event carries its values by
value, so a handler never reads the run's own state, which a next run may
already own. The engine names no host and no widget: what a GUI does with an
event -- draw the step, hold a frame on screen, restore the shader at the
end -- is the GUI's handler, and a REST server or a script subscribes to the
same events.
"""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from _lumascope.modules.api_surface import api_fields, event_metadata
from _lumascope.modules.ui_queue import schedule_ui
from _lumascope.modules.run_outcome import FilesOutcome

if TYPE_CHECKING:
    from _lumascope.modules.protocol import Protocol
    from _lumascope.modules.run_outcome import RunOutcome


class VideoPhase(enum.StrEnum):
    """Which part of a video step a ``VideoProgress`` reports."""

    RECORDING = 'recording'
    WRITING = 'writing'
    ENDED = 'ended'


@api_fields('phase', 'elapsed_s', 'total_s', 'progress_pct')
@dataclasses.dataclass(frozen=True)
class VideoProgress:
    """Where a video step is, as its ``video_progress`` event says.

    A step that ends before it records sends no phase and no ``ENDED``.

    Attributes:
        phase: ``RECORDING``, ``WRITING`` or ``ENDED``. ``ENDED`` is sent
            once, after the last ``RECORDING`` or ``WRITING`` event, however
            the step ends.
        elapsed_s: Seconds recorded so far, never past ``total_s``; None
            outside ``RECORDING``.
        total_s: The step's recording duration in seconds; None outside
            ``RECORDING``.
        progress_pct: The percentage of the recorded frames written so far;
            None outside ``WRITING``.
    """

    phase: VideoPhase
    elapsed_s: float | None = None
    total_s: float | None = None
    progress_pct: float | None = None


@api_fields('scan_index', 'scans_remaining', 'period_s')
@dataclasses.dataclass(frozen=True)
class ScanStarted:
    """A ``scan_started`` event, sent as a scan begins.

    Attributes:
        scan_index: The scan's index, from 0.
        scans_remaining: How many scans remain, this one included.
        period_s: How often the run scans, in seconds; None for a run of
            one scan, whatever its protocol's schedule.
    """

    scan_index: int
    scans_remaining: int
    period_s: float | None


@api_fields('scan_index', 'scans_remaining', 'period_s')
@dataclasses.dataclass(frozen=True)
class ScanEnded:
    """A ``scan_ended`` event, sent as a scan ends, however it ended: finished, stopped or cut by a fault.

    Attributes:
        scan_index: The index of the scan that ended, from 0.
        scans_remaining: How many scans remain after it.
        period_s: How often the run scans, in seconds; None for a run of
            one scan, whatever its protocol's schedule.
    """

    scan_index: int
    scans_remaining: int
    period_s: float | None


@api_fields('step_index')
@dataclasses.dataclass(frozen=True)
class StepStarted:
    """A ``step_started`` event, sent as each step begins, step 0 included.

    Attributes:
        step_index: The index of the step beginning, from 0.
    """

    step_index: int


@api_fields('image', 'frames_summed', 'frame_significant_bits', 'frame_white_bits', 'channel')
@dataclasses.dataclass(frozen=True)
class FrameCaptured:
    """A ``frame_captured`` event, sent for each frame whose write the run's writer has taken.

    Attributes:
        image: The frame as its file gets it, a sum when summing; read-only.
        frames_summed: How many frames are summed into ``image``; 1 for a
            single frame.
        frame_significant_bits: The depth each summed frame was delivered
            at; with ``frames_summed`` it gives the sum's depth and full scale.
        frame_white_bits: The depth whose full scale the image is shown
            white at, a sum's included.
        channel: The key name of the channel the frame was taken for, the
            step's.
    """

    image: np.ndarray
    frames_summed: int
    frame_significant_bits: int
    frame_white_bits: int
    channel: str


@api_fields('outcome', 'run_dir', 'protocol')
@dataclasses.dataclass(frozen=True)
class RunEnded:
    """A ``run_ended`` event, sent once the run has let go of the scope and its outcome has settled.

    Attributes:
        outcome: How the run ended.
        run_dir: The run's folder; None for a run that saved nothing.
        protocol: The copy of the protocol the run executed, a live object;
            the event stream leaves it out.
    """

    outcome: RunOutcome
    run_dir: pathlib.Path | None
    protocol: Protocol


@api_fields('run_dir', 'status')
@dataclasses.dataclass(frozen=True)
class FilesWritten:
    """A ``files_written`` event, sent once the run's last image write has landed.

    Attributes:
        run_dir: The run's folder; None for a run that saved nothing.
        status: ``WRITTEN``, or ``INCOMPLETE`` when some of the run's images
            are not on disk: the run's files' status, as ``RunFiles.status``
            names it.
    """

    run_dir: pathlib.Path | None
    status: FilesOutcome


@api_fields(
    'scan_started',
    'scan_ended',
    'step_started',
    'frame_captured',
    'video_progress',
    'run_ended',
    'files_written',
    'on_ui_thread',
)
@dataclasses.dataclass(frozen=True, kw_only=True)
class RunEvents:
    """The handlers a run calls as it goes, each optional; a misspelled one raises ``TypeError`` here.

    Every event but ``frame_captured`` arrives on the thread that sends it,
    unless ``on_ui_thread`` is set: then through the process's UI dispatcher
    (``ScopeSession.set_ui_dispatcher``), on a GUI host on its UI thread, and
    with none set on the thread that sends it. The run carries the choice,
    so a GUI's handlers run on its UI thread while a REST client's or a
    script's run in the same process never waits on that thread. A handler's own
    exception is reported once, as the exception it is, under the event's
    name: a refusal stays a refusal and a fault a fault. During an unattended
    run a ``step_started`` or ``frame_captured`` failure is logged, muted by
    the run's scope, and a ``run_ended`` or ``files_written`` failure is
    shown. No handler needs to guard itself.

    Each handler is called with one argument, its event's record, so a
    field the record gains later reaches every handler unchanged.

    Attributes:
        scan_started: Handed a ``ScanStarted`` as a scan begins.
        scan_ended: Handed a ``ScanEnded`` as a scan ends, however it
            ended: one for every ``scan_started``, before ``run_ended``.
        step_started: Handed a ``StepStarted`` as each step begins, step 0
            included.
        frame_captured: Handed a ``FrameCaptured`` for each captured frame
            whose write was handed to the run's writer, once it was.
            Delivered on the run's own thread, which waits for it, so it
            must not block; a GUI renders and shows it.
        video_progress: Handed a ``VideoProgress`` as a video step records
            and writes.
        run_ended: Handed a ``RunEnded`` once the run has let go of the
            scope and its outcome has settled: for every run at the
            release, for a composite once its merge settles, which may be
            before or after its ``files_written``.
        files_written: Handed a ``FilesWritten`` once the run's last image
            write has landed.
        on_ui_thread: Whether every handler but ``frame_captured`` runs
            on the UI dispatcher's thread. A GUI sets it for handlers
            that draw; the default runs each on the sending thread.

    Each handler field declares its event's record (``ScanStarted``, ...),
    the one argument its handler is handed; a host that carries the event
    elsewhere sends that record.
    """

    scan_started: Callable[[ScanStarted], object] | None = dataclasses.field(
        default=None, metadata=event_metadata(ScanStarted)
    )
    scan_ended: Callable[[ScanEnded], object] | None = dataclasses.field(
        default=None, metadata=event_metadata(ScanEnded)
    )
    step_started: Callable[[StepStarted], object] | None = dataclasses.field(
        default=None, metadata=event_metadata(StepStarted)
    )
    frame_captured: Callable[[FrameCaptured], object] | None = dataclasses.field(
        default=None, metadata=event_metadata(FrameCaptured)
    )
    video_progress: Callable[[VideoProgress], object] | None = dataclasses.field(
        default=None, metadata=event_metadata(VideoProgress)
    )
    run_ended: Callable[[RunEnded], object] | None = dataclasses.field(
        default=None, metadata=event_metadata(RunEnded)
    )
    files_written: Callable[[FilesWritten], object] | None = dataclasses.field(
        default=None, metadata=event_metadata(FilesWritten)
    )
    on_ui_thread: bool = False


def _handle(handler: Callable[[object], object], event: str, record: object) -> None:
    """Call ``handler(record)``; a raise is reported under the event's name."""
    from _lumascope.modules.notification_center import notifications

    notifications.reported(lambda: handler(record), category=event)


def deliver(
    events: RunEvents,
    event: str,
    record: object,
    *,
    delivery: contextlib.AbstractContextManager = contextlib.nullcontext(),
) -> None:
    """Hand *events*' ``event`` handler its ``record`` where the run asked; report its exception once.

    On the sending thread, or through the UI dispatcher when *events* says
    ``on_ui_thread``. The one reporter of a handler's failure, whatever the
    host: the catch is inside the function that runs the handler, so it
    holds on a GUI host too, where the handler runs on a later tick, after
    this call has returned. ``delivery`` is entered around the handler and
    its report on the thread that runs them: a run's ``run_ended`` and
    ``files_written`` are delivered inside their handle's delivery, which
    marks the run told once both are done. With no handler, or when the
    dispatcher cannot take it, the delivery is entered and left at once, so
    a run's waits never wait on a delivery that will not come.
    """
    handler = getattr(events, event)
    if handler is None:
        with delivery:
            return

    def _deliver(dt: float) -> None:
        with delivery:
            _handle(handler, event, record)

    if not events.on_ui_thread:
        _deliver(0)
        return
    try:
        schedule_ui(_deliver)
    except BaseException:
        with delivery:
            pass
        raise


def deliver_here(handler: Callable[[object], object] | None, event: str, record: object) -> None:
    """Hand ``handler`` its ``record`` on this thread; report its exception once."""
    if handler is None:
        return
    _handle(handler, event, record)
