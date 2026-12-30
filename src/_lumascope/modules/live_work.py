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


class AtClose(enum.StrEnum):
    """What the session's close (``ScopeSession.shutdown``) does to a piece of work.

    Each member's ``words`` say it to a person asked whether to exit, a
    sentence of their own after the work's ``text``.
    """

    meaning: str
    words: str

    def __new__(cls, value: str, meaning: str, words: str) -> AtClose:
        member = str.__new__(cls, value)
        member._value_ = value
        member.meaning = meaning
        member.words = words
        return member

    STOPPED_KEPT = (
        'stopped_kept',
        'it is stopped, and what it captured is kept',
        'Exiting stops it and keeps what it captured.',
    )
    STOPPED = 'stopped', 'it is stopped', 'Exiting stops it.'
    FINISHES = (
        'finishes',
        'the close waits until it ends by itself',
        'It finishes before LumaViewPro closes.',
    )
    GIVEN_UP = (
        'given_up',
        'its images not yet saved are given up on, their save drive having stopped answering',
        'Exiting gives up on the images not yet saved.',
    )
    SKIPPED = 'skipped', 'it is never begun', 'Exiting skips it.'


class WorkKind(enum.StrEnum):
    """The kinds of work a session reports, one per place work runs.

    A run, a recording, a home and a diagnostic are the claim's own kinds,
    so a holder's kind is its item's kind. Each kind carries what the close
    does to work of it, which an item's own facts refine
    (``WorkItem.at_close``).
    """

    meaning: str
    at_close: AtClose

    def __new__(cls, value: str, meaning: str, at_close: AtClose) -> WorkKind:
        member = str.__new__(cls, value)
        member._value_ = value
        member.meaning = meaning
        member.at_close = at_close
        return member

    PROTOCOL = 'protocol', 'a run, which holds the scope', AtClose.STOPPED
    RECORDING = 'recording', 'a recording, which holds the scope', AtClose.STOPPED
    HOME = 'home', 'a home, which holds the scope', AtClose.FINISHES
    DIAGNOSTIC = 'diagnostic', 'a diagnostic, which holds the scope', AtClose.FINISHES
    RECORDING_FINISH = (
        'recording_finish',
        'a recording that has stopped taking frames, still writing them or closing its file',
        AtClose.FINISHES,
    )
    RUN_VIDEO_FINISH = (
        'run_video_finish',
        "a run's video, still writing its frames or closing its file after its recording ended",
        AtClose.FINISHES,
    )
    RUN_FILES = (
        'run_files',
        "a run's images, still being written after the run ended",
        AtClose.FINISHES,
    )
    POST_PROCESSING = (
        'post_processing',
        'a build running on the post-processing lane',
        AtClose.FINISHES,
    )
    POST_PROCESSING_QUEUED = (
        'post_processing_queued',
        'builds waiting to start on the post-processing lane, ``left`` of them',
        AtClose.FINISHES,
    )
    PLUGIN_PROCESSING = (
        'plugin_processing',
        "plugins' processing of a finished protocol, not yet begun, ``left`` protocols of it; "
        "once begun it is ``'post_processing'``",
        AtClose.SKIPPED,
    )
    SUPPORT_REPORT = 'support_report', 'a support report being written', AtClose.FINISHES
    LOGS_ZIP = 'logs_zip', 'a logs zip being written', AtClose.FINISHES
    PLUGIN_RUN = 'plugin_run', "a plugin's run, from its start to its end", AtClose.STOPPED
    STARTUP = (
        'startup',
        "the startup's end when it moves nothing (a skipped startup motion): the host reading",
        AtClose.FINISHES,
    )
    STILL = (
        'still',
        'a still being captured or saved; a summed still counts its frames still to take in '
        '``left``',
        AtClose.FINISHES,
    )


# The kinds that hold the scope: a holder's item, or a run acting under a
# holder's lent claim or starting or ending with none.
SCOPE_HOLDERS = frozenset(
    {WorkKind.PROTOCOL, WorkKind.RECORDING, WorkKind.HOME, WorkKind.DIAGNOSTIC}
)


# What each kind of work is part of when that is under way as well, so a
# person is told of one piece of work once. A recording and its own finish
# are together only while its frames are written after its stop.
_PART_OF = {
    WorkKind.DIAGNOSTIC: frozenset({WorkKind.PLUGIN_RUN, WorkKind.SUPPORT_REPORT}),
    WorkKind.RECORDING: frozenset({WorkKind.RECORDING_FINISH}),
    WorkKind.RUN_VIDEO_FINISH: frozenset({WorkKind.PROTOCOL}),
}


def _is_part_of_another(kind: WorkKind, under_way: frozenset[WorkKind]) -> bool:
    """Whether work of ``kind`` is part of other work ``under_way``."""
    # A run beside a diagnostic acts under the claim it was lent, so it is
    # part of whatever the diagnostic is.
    lent = kind == WorkKind.PROTOCOL and WorkKind.DIAGNOSTIC in under_way
    wholes = _PART_OF.get(WorkKind.DIAGNOSTIC if lent else kind, frozenset())
    return not wholes.isdisjoint(under_way)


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
    'kind',
    'name',
    'left',
    'total_count',
    'progress_pct',
    'elapsed_s',
    'total_s',
    'discardable',
    'stuck_write',
    'keeps_captures',
)
@dataclasses.dataclass(frozen=True)
class WorkItem:
    """One piece of work the session is still doing.

    Attributes:
        kind: Where the work runs.
        name: What it is, in words a person reads.
        left: How many frames, images or builds it still has to finish,
            when it counts them; None when it does not.
        total_count: How many frames a summed still takes in all, while they are
            taken; None for all other work. ``left`` is None with
            ``total_count`` set once every frame is in.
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
        keeps_captures: True for a run or a recording that leaves what it
            captured on disk when it is stopped; False for a run that saves
            no images (an autofocus, a run started with image saving off)
            and for all other work.
    """

    kind: WorkKind
    name: str
    left: int | None = None
    progress_pct: float | None = None
    elapsed_s: float | None = None
    total_s: float | None = None
    discardable: bool = False
    stuck_write: str | None = None
    keeps_captures: bool = False
    total_count: int | None = None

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

    @api
    @property
    def at_close(self) -> AtClose:
        """What the session's close does to this work, as it stands now.

        What the close does to work of its kind, but for a run's images
        whose write is stuck, which are given up on, and for a run or
        recording that keeps what it captured. A drive that has only just
        stopped answering still reads as ``FINISHES``, until its write
        counts as stuck. Read, never stored; it crosses the wire as
        ``text`` does.

        Raises:
            Nothing.
        """
        if self.stuck_write is not None:
            return AtClose.GIVEN_UP
        if self.keeps_captures and self.kind.at_close == AtClose.STOPPED:
            return AtClose.STOPPED_KEPT
        return self.kind.at_close


@api_fields('work', 'lifecycle')
@dataclasses.dataclass(frozen=True)
class LiveWork:
    """Everything a session is still doing, read once.

    Each item is read from its owner as that owner answers, one after
    another rather than under one lock, so two items can describe
    slightly different moments; the close waits until a read finds none.

    Attributes:
        work: The work still under way, in the order the session asked:
            what holds the scope first, then what finishes after. One
            piece of work can be several items here, one from each owner;
            ``listed`` has it once.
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

    @api
    @property
    def listed(self) -> tuple[WorkItem, ...]:
        """The work as a person counts it: ``work`` without each item that is part of another one there.

        A plugin's run or a support report stands for the diagnostic it
        holds the scope with and the run it lent that claim to; a recording
        stopped and still writing its frames is its finish alone; a run's
        video still being written is the run's. What a window
        shows; what waits for the work, or asks whether any of it can be
        discarded, reads ``work``. Empty only when ``work`` is. Read, never
        stored; it crosses the wire as a field of its own.

        A diagnostic of a script's own, held while a plugin's run holds
        nothing, is not listed until that run ends.

        Raises:
            Nothing.
        """
        under_way = frozenset(item.kind for item in self.work)
        return tuple(item for item in self.work if not _is_part_of_another(item.kind, under_way))

    @api(in_process=True)
    @property
    def exit_warning(self) -> str:
        """What a person asked whether to exit is told: each piece of work and what exiting does to it.

        A heading, then one line for each of ``listed``, its ``text`` and its
        ``at_close`` in words; empty when nothing is under way, so a window
        with nothing else to ask closes without a question.

        Raises:
            Nothing.
        """
        if not self.work:
            return ''
        lines = [f'- {item.text}. {item.at_close.words}' for item in self.listed]
        return '\n'.join(['Still in progress:', *lines])
