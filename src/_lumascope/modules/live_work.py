# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""What a session is still doing, as one published record.

A session's work runs in several places: a run, a home, a recording or a
diagnostic holds the scope; a recording's file and a run's video steps
finish after they let it go; a finished run's images land on the file
lane and its post-run builds on threads of their own; post-processing
builds run on their own lane; a support report or a logs zip runs on its
caller's thread, and a plugin's run on its own; a still saves on the
camera lane. Each of those owners answers for its own work;
``ScopeSession.live_work`` asks every one and returns their answers
together, so a closing host -- the GUI, a script, the REST server -- reads
one list, and the close waits on exactly it.
"""

from __future__ import annotations

import dataclasses
import enum

from _lumascope.modules.api_surface import api, api_fields


class WorkKind(enum.StrEnum):
    """The kinds of work a session reports, one per place work runs.

    A run, a recording, a home and a diagnostic are the claim's own kinds,
    so a holder's kind is its item's kind.
    """

    meaning: str

    def __new__(cls, value: str, meaning: str) -> WorkKind:
        member = str.__new__(cls, value)
        member._value_ = value
        member.meaning = meaning
        return member

    PROTOCOL = 'protocol', 'a run, which holds the scope'
    RECORDING = 'recording', 'a recording, which holds the scope'
    HOME = 'home', 'a home, which holds the scope'
    DIAGNOSTIC = 'diagnostic', 'a diagnostic, which holds the scope'
    RECORDING_FINISH = (
        'recording_finish',
        'a recording that has stopped taking frames, still writing them or closing its file',
    )
    RUN_VIDEO_FINISH = (
        'run_video_finish',
        "a run's video, still writing its frames or closing its file after its recording ended",
    )
    RUN_FILES = 'run_files', "a run's images, still being written after the run ended"
    POST_PROCESSING = 'post_processing', 'a build running on the post-processing lane'
    POST_PROCESSING_QUEUED = (
        'post_processing_queued',
        'builds waiting to start on the post-processing lane, ``left`` of them',
    )
    SUPPORT_REPORT = 'support_report', 'a support report being written'
    LOGS_ZIP = 'logs_zip', 'a logs zip being written'
    PLUGIN_RUN = 'plugin_run', "a plugin's run, from its start to its end"
    STARTUP = (
        'startup',
        "the startup's end when it moves nothing (a skipped startup motion): the host reading",
    )
    STILL = (
        'still',
        'a still being captured or saved; a summed still counts its frames still to take in '
        '``left``',
    )


# The kinds that hold the scope: a holder's item, or a run acting under a
# holder's lent claim or starting or ending with none.
SCOPE_HOLDERS = frozenset(
    {WorkKind.PROTOCOL, WorkKind.RECORDING, WorkKind.HOME, WorkKind.DIAGNOSTIC}
)


class SessionLifecycle(enum.StrEnum):
    """Where a session stands in its close.

    ``OPEN`` until the close begins, and again after a close that raised
    part-way, which can be called again; ``CLOSING`` while it runs, when
    nothing new takes the scope; ``CLOSED`` once it finished, for good.
    """

    OPEN = 'open'
    CLOSING = 'closing'
    CLOSED = 'closed'


@api_fields(
    'kind', 'name', 'left', 'progress_pct', 'elapsed_s', 'total_s', 'discardable', 'stuck_write'
)
@dataclasses.dataclass(frozen=True)
class WorkItem:
    """One piece of work the session is still doing.

    Attributes:
        kind: Where the work runs.
        name: What it is, in words a person reads.
        left: How many frames, images or builds it still has to finish,
            when it counts them; None when it does not.
        progress_pct: How far a build has got, as its own progress last said;
            None before it has said, or for work that reports none.
        elapsed_s: Seconds a recording has recorded so far, a manual one's or
            a run's video step's; None for all other work.
        total_s: How long that recording records, when it has a length (a
            run's video step); None otherwise.
        discardable: True when ``ScopeSession.discard_pending_video`` drops
            what this work has left; a host offers that discard only while
            some item says so.
        stuck_write: The write in flight, named for a person, once it is
            stuck rather than slow: from the moment a new run would be
            refused ``'files_writing_stalled'`` for it, never before. Only a run's
            images (``RUN_FILES``) are ever stuck; None while their writes
            make progress, and for all other work.
    """

    kind: WorkKind
    name: str
    left: int | None = None
    progress_pct: float | None = None
    elapsed_s: float | None = None
    total_s: float | None = None
    discardable: bool = False
    stuck_write: str | None = None

    @api
    @property
    def text(self) -> str:
        """The work in words a person reads: its name, then its seconds, percent or count left.

        ``Recording (12.3s)``, or ``(12.3s of 30s)`` when it has a length;
        else ``(40%)`` from its progress; else ``(12 left)``; else the name
        alone. Its figures are unpadded, so a count changing moves only
        what comes after it. Read, never stored; it crosses the wire as a
        field of its own, so every window, a REST client's too, shows the
        same words.

        Raises:
            Nothing.
        """
        if self.elapsed_s is not None:
            elapsed = f'{self.elapsed_s:.1f}'
            if self.total_s is not None:
                return f'{self.name} ({elapsed}s of {self.total_s:.0f}s)'
            return f'{self.name} ({elapsed}s)'
        if self.progress_pct is not None:
            return f'{self.name} ({self.progress_pct:.0f}%)'
        if self.left is not None:
            return f'{self.name} ({self.left} left)'
        return self.name


@api_fields('work', 'lifecycle')
@dataclasses.dataclass(frozen=True)
class LiveWork:
    """Everything a session is still doing, read once.

    Each item is read from its owner as that owner answers, one after
    another rather than under one lock, so two items can describe
    slightly different moments; the close waits until a read finds none.

    Attributes:
        work: The work still under way, in the order the session asked:
            what holds the scope first, then what finishes after.
        lifecycle: Where the session stands: ``OPEN`` while it takes
            work; ``CLOSING`` once its close has begun, when nothing new
            takes the scope and the close waits for this work; ``CLOSED``
            once it has shut down.
    """

    work: tuple[WorkItem, ...]
    lifecycle: SessionLifecycle

    @api(in_process=True)
    def has(self, kind: WorkKind) -> bool:
        """Whether any item of the work is of ``kind``.

        Args:
            kind: The kind of work asked about, such as ``WorkKind.HOME``.

        Returns:
            bool: True when an item of ``work`` is of ``kind``.

        Raises:
            Nothing.
        """
        return any(item.kind == kind for item in self.work)
