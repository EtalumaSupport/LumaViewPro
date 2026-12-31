# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""Centralized user-facing notification system.

Any thread can post a notification; UI subscribes and shows popups on the
main thread.  Replaces scattered ``show_notification_popup()`` calls with
a single bus that handles thread safety, deduplication, and severity
filtering.

Usage::

    from _lumascope.modules.notification_center import notifications

    # Producer (any thread):
    notifications.error("Motor", "Connection Lost", "Serial timeout on HOME")

    # Consumer (UI init, once):
    notifications.add_listener(my_callback, min_severity=Severity.WARNING)
"""

from __future__ import annotations

import functools
import itertools
import logging
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import CancelledError
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

from av.error import FFmpegError

from _lumascope.lib import profile_trace
from _lumascope.lvp_logger import OUTCOME_ID_MARK, OUTCOME_LOGGED_MARK
from _lumascope.lib.lumascope_error import LumascopeError, NoticeLevel
from _lumascope.modules.exceptions import (
    INTERNAL_FAULT_SENTENCE,
    InputFramesUnusableError,
    Notice,
    PostProcessingRefusedError,
    Quiet,
    Refusal,
    RefusalCause,
    Remedy,
)
from _lumascope.lib.lumascope_error import system_words
from _lumascope.modules import wall_time
from _lumascope.modules.api_surface import api, api_fields

logger = logging.getLogger('LVP.notifications')
# The reporter's own record -- what happened, with the traceback when it is
# a fault: a fault's one line, shown or not, and the line of any outcome no
# one is shown. A shown refusal's or notice's one line is its display line,
# on the notifications logger, so an outcome is never read as two events.
_outcome_logger = logging.getLogger('LVP.outcomes')

# The heading of a fault whose type declares none, where no catch names one.
UNTYPED_FAULT_TITLE = 'Operation failed'

# Set on an exception object once each half of its report is done, so the
# same object reported again -- by the lane that raised it and then by the
# caller that waited on it -- is logged once and shown at most once. The
# logged mark and the outcome id an object's every delivery carries (set on
# its first report) are the crash hooks' too, which name a raise already
# logged instead of logging it again.
_LOGGED_MARK = OUTCOME_LOGGED_MARK
_SHOWN_MARK = '_lvp_outcome_shown'
_ID_MARK = OUTCOME_ID_MARK


def _outcome_words(exception: BaseException) -> str:
    """The exception's own words, or a sentence saying they could not be written.

    An exception's ``__str__`` is its author's code and can itself raise.
    The reporter is where every outcome ends its flight, so a raise here
    would escape into whatever was reporting it -- a lane, a listener, a
    run's cleanup -- instead of being reported.
    """
    try:
        return str(exception)
    except Exception as failure:
        return (
            f'{type(exception).__name__} (its message could not be written: '
            f'{type(failure).__name__})'
        )


class Severity(StrEnum):
    """Notification severity, by its name; its logging level is ``level``.

    NOTICE sits between INFO and WARNING: user-facing status (start/done
    of a long unattended operation) that says so without misdeclaring
    itself as a fault. WARNING stays "something didn't work". The level
    says how a post is logged, not whether it is shown: ``shown`` on the
    notification says that.

    Two severities are ordered by their levels, never by their names:
    ``<``, ``<=``, ``>`` and ``>=`` raise, so an order read from the
    strings cannot be written.
    """

    DEBUG = 'DEBUG'
    INFO = 'INFO'
    NOTICE = 'NOTICE'
    WARNING = 'WARNING'
    ERROR = 'ERROR'
    CRITICAL = 'CRITICAL'

    @property
    def level(self) -> int:
        """The Python logging level a post of this severity is logged at."""
        return _LOGGING_LEVELS[self]

    def _unordered(self, other: object) -> bool:
        raise TypeError('a Severity is not ordered by its name; compare the two .level values')

    __lt__ = __le__ = __gt__ = __ge__ = _unordered


_LOGGING_LEVELS = {
    Severity.DEBUG: logging.DEBUG,
    Severity.INFO: logging.INFO,
    Severity.NOTICE: 25,
    Severity.WARNING: logging.WARNING,
    Severity.ERROR: logging.ERROR,
    Severity.CRITICAL: logging.CRITICAL,
}

# Name the custom level so log lines read 'NOTICE', not 'Level 25'.
logging.addLevelName(Severity.NOTICE.level, 'NOTICE')


class OutcomeKind(StrEnum):
    """What an outcome is, read from its type by the reporter.

    A string enum, so the value crosses a wire as itself. ``UNCLASSIFIED``
    is a post made straight to the center rather than through the
    reporter: its kind was never declared, so the record says so rather
    than guessing from its severity. ``QUIET`` is never delivered to a
    listener, since a quiet outcome is never shown; it is the kind a caller
    that receives one as its answer reads.
    """

    REFUSAL = 'refusal'
    FAULT = 'fault'
    NOTICE = 'notice'
    QUIET = 'quiet'
    UNCLASSIFIED = 'unclassified'


@api_fields(
    'kind',
    'title',
    'words',
    'for_person',
    'shown_words',
    'reason',
    'remedy',
    'fatal',
    'cause',
    'notice_level',
)
@dataclass(frozen=True)
class Outcome:
    """What an exception's type says it is, read once for every host that answers it.

    Attributes:
        kind: A refusal, a notice, a quiet outcome or a fault.
        title: The heading its type declares; None for a fault whose type
            declares none, which each host names in its own way.
        words: Its own words, or a sentence saying they could not be written.
        for_person: Whether ``words`` are written for the person: a
            refusal's, a notice's, a quiet outcome's, and a fault's whose type
            writes them so. Any other fault's are a developer's.
        shown_words: What a person reads, the words a REST problem's
            ``detail`` carries: ``words`` when written for one; else its
            type's one sentence of what failed and what to do; else, for an
            exception whose type says neither, LumaViewPro's own fault: that
            it hit an internal fault, and a request for a support report.
        reason: Its machine-readable code; empty when its type declares none.
        remedy: The one action that answers it, when it has one.
        fatal: A fault that ends what was running.
        cause: Whether the same request could succeed later, as a refusal's,
            a quiet outcome's or a raised notice's type declares
            (``RefusalCause``); None for a fault, a notice that is only
            reported, and a by-contract cancel, which declares none.
        notice_level: How much a notice matters, as its type declares
            (``NoticeLevel``); None for every other kind.
    """

    kind: OutcomeKind
    title: str | None
    words: str
    for_person: bool
    shown_words: str
    reason: str
    remedy: Remedy | None
    fatal: bool
    cause: RefusalCause | None = None
    notice_level: NoticeLevel | None = None


@api(in_process=True)
def outcome_of(exception: BaseException) -> Outcome:
    """The ``Outcome`` the API reports for ``exception``: its kind, title, words and remedy.

    Args:
        exception: The exception to read, raised or not: any exception, a
            cancellation and one the API does not declare included.

    Raises:
        Nothing.
    """
    # Quiet first: a quiet outcome is never shown, whatever else its type is.
    if isinstance(exception, (Quiet, CancelledError)):
        kind = OutcomeKind.QUIET
    elif isinstance(exception, Refusal):
        kind = OutcomeKind.REFUSAL
    elif isinstance(exception, Notice):
        kind = OutcomeKind.NOTICE
    else:
        kind = OutcomeKind.FAULT
    words = _outcome_words(exception)
    fault = kind == OutcomeKind.FAULT
    # A fault's words are a developer's -- a Python class name, a repr --
    # unless its type says it writes them for the person; otherwise the
    # person reads its type's sentence and the log carries the rest.
    for_person = not fault or (getattr(exception, 'words_for_person', False) and bool(words))
    return Outcome(
        kind=kind,
        title=getattr(exception, 'title', None) or None,
        words=words,
        for_person=for_person,
        shown_words=(
            words
            if for_person
            else getattr(type(exception), 'person_words', INTERNAL_FAULT_SENTENCE)
        ),
        reason=getattr(exception, 'reason', None) or '',
        # Every outcome the scope raises declares its remedy; anything
        # else, a Python error or a cancellation, has none.
        remedy=exception.remedy if isinstance(exception, LumascopeError) else None,
        fatal=fault and bool(getattr(exception, 'fatal', False)),
        cause=_cause_of(exception) if not fault else None,
        notice_level=exception.notice_level if kind == OutcomeKind.NOTICE else None,
    )


def cause_in_words(error: BaseException) -> str:
    """Why one item of a build failed, as a person reads it.

    An OSError or an encoder's error is told in the system's words (a full
    disk, a denied write); a refusal that states its detail apart from the
    file it names, by that detail, since the build names the item itself;
    anything else as ``outcome_of`` tells it, so a refusal keeps its own
    words and a defect is told as our own fault.
    """
    if isinstance(error, (OSError, FFmpegError)):
        return system_words(error)
    if isinstance(error, (InputFramesUnusableError, PostProcessingRefusedError)) and error.detail:
        return error.detail
    return outcome_of(error).shown_words


def _cause_of(exception: BaseException) -> RefusalCause | None:
    # A fault's ``cause`` can be something else entirely (the OSError behind
    # an unreadable file), so only a declared RefusalCause is one.
    cause = getattr(exception, 'cause', None)
    return cause if isinstance(cause, RefusalCause) else None


# One id per outcome: an outcome reported muted and later shown is one
# outcome delivered twice, and a subscriber tells the two deliveries apart
# from two outcomes by this number. next() on a count is atomic under the GIL.
_outcome_ids = itertools.count(1)


def _next_outcome_id() -> int:
    return next(_outcome_ids)


@api_fields(
    'category',
    'title',
    'detail',
    'monotonic_s',
    'fatal',
    'solicited',
    'operation_key',
    'remedy',
    'kind',
    'outcome_id',
    'reason',
    'cause',
    'notice_level',
    'shown',
    'wall_time',
)
@dataclass(frozen=True)
class Notification:
    """One outcome or message the program posts to every notification listener.

    Every listener receives every post, shown or not: ``shown`` is the
    program's decision whether this one is for display now (shutdown, an
    unattended run's mute, an attended run that already showed the same post,
    and the dedup window say no), so a listener that
    displays opens only the shown ones and a listener that records keeps
    them all.

    Attributes:
        severity: How the post is logged; ``shown`` says whether it is
            displayed.
        category: The part of the instrument it is about, such as
            ``'Motor'``, ``'Camera'``, ``'FileIO'`` or ``'Protocol'``.
        title: The short heading a person reads.
        detail: The words a person reads, as a REST problem's ``detail``
            carries them.
        monotonic_s: When it was posted, on this process's monotonic clock,
            in seconds: the order of two notifications within one process.
        source: The module or function that posted it; empty when none was
            named.
        fatal: True for a fault that ended its operation: it reaches a person
            even while an unattended run mutes the others.
        solicited: True when it answers a request just made, a refused press
            or call, so neither the unattended mute nor the repeat window
            holds it back.
        operation_key: The piece of work it is one of a sequence about, a
            starting notice and the notice that answers it, so a display can
            replace the earlier one; empty for a notification on its own.
        remedy: The action that answers the outcome, offered to a person;
            None when it has none.
        kind: What the outcome is, read from its type; ``UNCLASSIFIED`` for a
            post made with no outcome behind it.
        outcome_id: The outcome's number: the same for both deliveries of one
            outcome (muted, then shown when a person asks for it), different
            for every other.
        reason: The outcome's machine-readable code, read from its type;
            empty for a post that declares none.
        cause: Whether the same request could succeed later: the outcome
            type's cause for its reason, None where its type declares none (a fault
            among them), and None for a post made with no outcome behind it.
        notice_level: How much a notice matters, as its type declares
            (``NoticeLevel``); None for every other kind and for a post made
            with no outcome behind it; ``heading`` puts it before the title.
        shown: Whether it is for display now; False when shutdown, an
            unattended run's mute, a run that already showed it, or the
            repeat window holds it back. The window never holds back a
            post a run tells once, such as its ending.
        wall_time: When it was posted, the host's local time with its
            offset, for a client in another process.
    """

    severity: Severity
    category: str  # e.g. "Motor", "Camera", "FileIO", "Protocol"
    title: str  # short summary shown in popup title
    detail: str  # shown in popup body
    monotonic_s: float = field(default_factory=time.monotonic)
    source: str = ''  # optional originating module/function
    fatal: bool = False  # reaches listeners even while a protocol suppresses popups
    # True when this notification ANSWERS a request that just arrived --
    # a refusal of a button press or an API call. Both suppression rules
    # below rest on a premise it falsifies: the unattended mute assumes
    # nobody is watching, and dedup assumes "already shown recently",
    # but someone asked, and asking twice is asking twice. Distinct from
    # fatal, which is about the fault's severity: a fault that ends the
    # operation must reach a watching user, yet one fault repeating is
    # still one fault and must still dedup.
    solicited: bool = False
    # Names the operation this notification is about, when it is one of a
    # sequence describing the same piece of work -- a "starting" notice and
    # the "finished" or "failed" notice that answers it. A UI listener can
    # then replace the earlier message instead of stacking a second one on
    # top of it. Empty for the ordinary standalone notification.
    operation_key: str = ''
    # The action that answers an outcome, when it has one: a UI listener shows
    # the notification as an offer to take it rather than as a plain warning.
    remedy: Remedy | None = None
    kind: OutcomeKind = OutcomeKind.UNCLASSIFIED
    # The same for both deliveries of one outcome (muted, then shown when a
    # person asks for it); different for every other outcome.
    outcome_id: int = field(default_factory=_next_outcome_id)
    # The outcome's machine-readable code, read from its type; empty for a
    # post that declares none.
    reason: str = ''
    cause: RefusalCause | None = None
    notice_level: NoticeLevel | None = None
    shown: bool = True
    # The wall clock, for a client in another process; ``monotonic_s``
    # orders two notifications within this one.
    wall_time: datetime = field(default_factory=wall_time.now)

    @api
    @property
    def heading(self) -> str:
        """What a display heads it with: ``Warning: <title>`` or ``Caution: <title>`` for a notice at that level, else the title.

        Read, never stored: ``title`` stays the type's, so the repeat
        window, an operation's key and every record that names a title
        read the same string whatever the level. It crosses the wire as a
        field of its own, so a client never composes it.

        Raises:
            Nothing.
        """
        if self.notice_level in (NoticeLevel.WARNING, NoticeLevel.CAUTION):
            return f'{self.notice_level.value.capitalize()}: {self.title}'
        return self.title

    @api
    @property
    def interrupts(self) -> bool:
        """Whether a display holds the window until the person has read it.

        True for a fault, a refusal (of the press just made or of work
        nobody pressed for), a notice at ``NoticeLevel.WARNING``, a
        notification that offers a ``remedy`` (an offer is a question
        waiting on its answer), and an ``UNCLASSIFIED`` post, which is at
        WARNING or above. False for a notice at CAUTION or no level, asked
        for or not. Whether someone asked decides nothing; ``shown`` still
        says whether to display it at all.

        Read, never stored, from ``kind``, ``notice_level`` and ``remedy``;
        it crosses the wire as a field of its own, so a client never
        composes it.

        Raises:
            Nothing.
        """
        if self.kind == OutcomeKind.NOTICE:
            return self.notice_level == NoticeLevel.WARNING or self.remedy is not None
        return True


@dataclass
class _RunScope:
    """A live run, as the center judges the posts made during it."""

    attended: bool
    # (category, title, message) of every post shown during the run: an
    # attended run shows an identical non-fatal post once. The message is in
    # the key because different refusals share a title -- a refused gain and
    # a refused exposure are both 'Camera Setting Not Applied'.
    shown: set[tuple[str, str, str]] = field(default_factory=set)


def _log_display_line(
    severity: Severity, category: str, title: str, message: str, reason: str
) -> None:
    """The line a displayed post leaves: ``[category] title (reason): message``.

    Collapsed to one physical line: message prose may span paragraphs, and
    raw continuation lines carry no level or timestamp prefix.
    """
    from _lumascope.modules import gui_logger

    because = f' ({reason})' if reason else ''
    logger.log(
        severity.level,
        f'[{category}] {gui_logger.one_line(title)}{because}: {gui_logger.one_line(message)}',
    )


class NotificationCenter:
    """Thread-safe notification bus.

    Producers call ``notify()`` (or convenience methods ``error()``, etc.)
    from any thread.  The call always logs via ``lvp_logger`` so file
    logging is never lost.  Registered listeners are invoked inline on the
    producer's thread -- UI listeners must hand their work to
    the UI thread (``ScopeSession.post_to_ui``).

    Deduplication: a notification with the same ``(category, title)`` as
    one shown within ``dedup_window_s`` is not shown. Every listener still
    receives it, with ``shown`` False, and the full message still goes to
    the log file. What a run tells once -- its ending, its hyperstacks'
    answer, its lost images -- is not held back by the window: two
    same-titled ones are two runs.
    """

    def __init__(self, dedup_window_s: float = 10.0):
        self._lock = threading.Lock()
        self._listeners: list[tuple[Severity, callable]] = []
        self._dedup: dict[tuple[str, str], float] = {}
        self._dedup_window_s = dedup_window_s
        # Shutdown suppression flag. When True, notifications still
        # get LOGGED (so post-mortem diagnostics survive) and reach every
        # listener, but none is shown -- prevents the 30+ error-notification
        # flood during close that fires when queued IO tasks fail en
        # masse after the motor/camera disconnects. Issue #622.
        self._shutting_down = False
        # The live run, while one is in flight; None otherwise. During a run
        # nobody is watching, non-fatal notifications still LOG but raise no
        # popup -- a modal could stall the run, and transient faults would
        # pile up in front of an empty chair. During a run someone is
        # standing at, a fault that repeats every step is shown once rather
        # than once per dedup window. Fatal notifications (lost connection, a
        # run-aborting fault) reach listeners either way.
        #
        # ATTENDEDNESS, not "a run is in flight": the capture runner drives
        # short interactive operations too, and one of those suppressing its
        # own failure popup is exactly the bug this split prevents. The
        # runner decides which kind it is and says so; the scope only obeys.
        self._run_scope: _RunScope | None = None

    def set_shutting_down(self, value: bool = True) -> None:
        """Toggle whether posts are shown; listeners hear every post either way, ``shown`` saying which.

        A session's close (``ScopeSession.shutdown``) sets it for as long as
        it runs, so the teardown's task failures do not spam popups on
        their way out. Logs still capture everything.
        """
        with self._lock:
            self._shutting_down = bool(value)

    def open_run_scope(self, *, attended: bool) -> None:
        """Judge the posts that follow as a live run's, until close_run_scope().

        An unattended run mutes NON-FATAL, unsolicited posts; an attended run
        shows each identical one once. Fatal and solicited posts are judged as
        outside a run; logs always capture everything.

        The caller passes attendedness, not "am I busy": an interactive
        operation that routes through the same runner must pass True, or it
        silences its own failure popup. Opening replaces any scope left open,
        so a missed close is healed by the next run rather than muting every
        later one.
        """
        with self._lock:
            self._run_scope = _RunScope(attended=attended)

    def close_run_scope(self) -> None:
        """End the live run's judgement. Idempotent: pair it with every
        cleanup path, so the scope cannot stick on after the run ends."""
        with self._lock:
            self._run_scope = None

    # ------------------------------------------------------------------
    # Producer API (any thread)
    # ------------------------------------------------------------------

    def notify(
        self,
        severity: Severity,
        category: str,
        title: str,
        message: str,
        source: str = '',
        fatal: bool = False,
        operation_key: str = '',
        solicited: bool = False,
        reason: str = '',
        remedy: Remedy | None = None,
        kind: OutcomeKind | None = None,
        outcome_id: int | None = None,
    ) -> bool:
        """Post a notification and log its display line.  Thread-safe.

        Returns whether it was shown: False when shutdown, an unattended run's
        mute, an attended run that already showed the same post, or the dedup
        window suppressed it. Every listener receives it either way, with
        ``shown`` saying which.

        ``fatal`` notifications are shown even while a run suppresses
        non-fatal popups (its scope, ``open_run_scope``).

        ``solicited`` notifications answer a request that just arrived, so
        neither suppression rule applies to them: the caller is present by
        construction, and a repeated request is a repeated question. Set it
        at the funnel that knows the notification is an answer, never at an
        emitter that cannot tell who asked.

        ``operation_key`` marks this as one of a sequence about a single piece
        of work, so a UI listener can replace the earlier message rather than
        stack on it.

        ``reason`` is the outcome's machine-readable code, written into the
        log line and carried on the notification: two outcomes can share a
        title, and a support bundle has to tell them apart from the one line
        a shown outcome leaves, as a client has to from the record.

        ``remedy`` is the action an outcome names as its answer, carried to the
        listeners on the notification.

        ``kind`` and ``outcome_id`` are the reporter's: what the outcome is,
        read from its type, and the id its every delivery shares. A post made
        here directly declares no kind; it is a notice at NOTICE and below and
        unclassified above, and gets an id of its own.
        """
        _log_display_line(severity, category, title, message, reason)
        return self._deliver(
            severity,
            category,
            title,
            message,
            source=source,
            fatal=fatal,
            operation_key=operation_key,
            solicited=solicited,
            reason=reason,
            remedy=remedy,
            kind=kind,
            outcome_id=outcome_id,
        )

    def _deliver(
        self,
        severity: Severity,
        category: str,
        title: str,
        message: str,
        *,
        source: str = '',
        fatal: bool = False,
        operation_key: str = '',
        solicited: bool = False,
        once_per_run: bool = False,
        reason: str = '',
        cause: RefusalCause | None = None,
        notice_level: NoticeLevel | None = None,
        remedy: Remedy | None = None,
        kind: OutcomeKind | None = None,
        outcome_id: int | None = None,
    ) -> bool:
        """Deliver a post, writing no display line: its interaction record,
        whether it is shown, and every listener. Returns whether it was shown.

        ``notify()`` writes the display line first; ``report_outcome`` writes
        each outcome's one line itself, so an outcome is never logged twice.
        ``once_per_run`` is ``report_outcome``'s, and is described there.
        """
        from _lumascope.modules import gui_logger

        # Forensics: every notification (independent of any UI popup
        # bridge that may suppress it post-shutdown) lands in
        # gui_interactions.log so post-mortem can see what messages
        # the user was looking at. Best-effort -- gui_logger import or
        # logging stack failures don't disrupt the notify path.
        # Failure surfaces at warning level in the main log so a
        # silently-broken forensic-log subsystem is visible during
        # post-mortem; stderr-print is intentionally NOT used because
        # frozen pyinstaller builds suppress stderr from L1 users.
        try:
            from _lumascope.modules import gui_logger

            gui_logger.notification(
                severity,
                f'{category}/{title}',
                message,
                source=source or '',
            )
        except Exception as e:
            logger.warning(f'notification forensic write failed: {type(e).__name__}: {e}')

        # Dedup check + shutdown suppression: they decide whether the post is
        # shown, never whether a listener hears it.
        key = (category, title)
        now = time.monotonic()
        suppressed_reason = None
        with self._lock:
            listeners = list(self._listeners)
            scope = self._run_scope
            judged_by_run = scope is not None and not fatal and not solicited
            if self._shutting_down:
                suppressed_reason = 'shutdown'  # logged above; suppressed during close
            elif judged_by_run and not scope.attended:
                # logged above; non-fatal popups suppressed on an unattended run
                suppressed_reason = 'unattended_run'
            elif judged_by_run and (category, title, message) in scope.shown:
                suppressed_reason = 'shown_this_run'
            else:
                last = self._dedup.get(key, 0.0)
                # The window still advances for a solicited notification or
                # what a run tells once, so a later ordinary repeat of the same
                # (category, title) is measured from the one the user saw.
                # Neither repeats: a request asked twice is asked twice, and
                # a second same-titled once-per-run post is another run's.
                held_back_by_window = not solicited and not once_per_run
                if held_back_by_window and (now - last) < self._dedup_window_s:
                    suppressed_reason = 'dedup'  # already shown recently
                else:
                    self._dedup[key] = now
            if suppressed_reason is None and scope is not None:
                scope.shown.add((category, title, message))
        shown = suppressed_reason is None
        if not shown:
            # The forensic write above happens BEFORE this decision, so on its
            # own it says "posted", never "seen". Without this line a support
            # bundle cannot answer whether the user was ever shown a failure --
            # the popup is the only carrier, so a suppressed one would leave no
            # record anywhere that it happened. Unconditional, not behind the
            # profile-trace flag, because the question is asked of customer
            # logs captured long after the fact.
            logger.info(
                f'[{category}] {gui_logger.one_line(title)}: '
                f'not shown to the user (suppressed: {suppressed_reason})'
            )
            # Emitted outside the lock: the tracer takes its own module-wide
            # lock, and nesting the two would order a pair of locks for the
            # sake of a diagnostic. What the user never saw IS the
            # measurement here -- the popup is currently the only carrier for
            # these failures, so a suppressed one otherwise leaves no record
            # anywhere that it happened.
            if profile_trace.ENABLE_PROFILE_TRACE:
                profile_trace.trace(
                    'notification_suppressed_trace.csv',
                    'ts_ms,reason,severity,category,title,fatal',
                    [
                        f'{time.time() * 1000.0:.3f}',
                        suppressed_reason,
                        severity,
                        category,
                        title,
                        int(bool(fatal)),
                    ],
                    recording_id=profile_trace.NO_RECORDING,
                )

        if kind is None:
            kind = (
                OutcomeKind.NOTICE
                if severity.level <= Severity.NOTICE.level
                else OutcomeKind.UNCLASSIFIED
            )
        n = Notification(
            severity=severity,
            category=category,
            title=title,
            detail=message,
            monotonic_s=now,
            source=source,
            fatal=fatal,
            operation_key=operation_key,
            solicited=solicited,
            remedy=remedy,
            kind=kind,
            outcome_id=_next_outcome_id() if outcome_id is None else outcome_id,
            reason=reason,
            cause=cause,
            notice_level=notice_level,
            shown=shown,
        )
        for min_sev, cb in listeners:
            if severity.level >= min_sev.level:
                try:
                    cb(n)
                except Exception:
                    # Logged, not reported: a report is itself a post, and it
                    # would go straight back to the listener that just raised.
                    logger.exception(
                        f'[{category}] a notification listener raised on '
                        f'{gui_logger.one_line(title)!r}; the others were still told'
                    )
        return shown

    def tell_listeners(
        self, listeners: Iterable[Callable[..., object]], *args: object, category: str
    ) -> None:
        """Call each listener with ``args``; report a listener's raise and tell the rest.

        The one fan-out of a change to its listeners. No caller waits on a
        listener, so a listener's fault ends its flight here, reported once
        (``report_outcome``), and the listeners after it are still told.
        """
        for listener in listeners:
            self.reported(functools.partial(listener, *args), category=category)

    def reported(self, fn: Callable[[], object], *, category: str, solicited: bool = False) -> bool:
        """Run ``fn``; report what it raises, under ``category``. True when it returned.

        The one routine for a call whose raise is reported where it
        happened: a listener, a callback, a handler or a person's request
        whose flight ends here. ``solicited`` says whether someone asked for
        the call, as ``report_outcome`` takes it. The answer tells the caller
        whether the call got through, so a step that must follow either way
        runs without deciding what the outcome meant.
        """
        try:
            fn()
        except Exception as ex:
            self.report_outcome(ex, solicited=solicited, category=category)
            return False
        return True

    def report_outcome(
        self,
        exception: BaseException,
        *,
        solicited: bool,
        category: str,
        log_only: bool = False,
        untyped_title: str = UNTYPED_FAULT_TITLE,
        operation_key: str = '',
        once_per_run: bool = False,
    ) -> None:
        """Log an outcome once and show it at most once, as its type says.

        The one place an outcome becomes a log record and a notification: an
        exception that ended its flight, or a notice, most of which are
        reported and never raised. What it is -- a refusal (``Refusal``), a notice
        (``Notice``), a quiet outcome (``Quiet``, or a by-contract cancel) or
        a fault (anything else) -- and the words, title and level all come
        from the exception's type; the caller says only whether a person just
        asked (``solicited``), which ``category`` it belongs to, and, with
        ``log_only``, that no one is to be shown it.

        An outcome is one log line, and this is where each is written. A
        fault's, shown or not: ERROR, naming its type, its reason code and its
        own words, with its traceback, so the record says what failed even
        when the person is shown the generic sentence; its display writes no
        line. A shown refusal's or notice's is its display line, the one
        ``notify()`` writes for a direct post, naming the type's reason code
        when it has one: one WARNING line for a refusal, one NOTICE line for
        a notice. One no one is shown: a quiet outcome at INFO, a refusal at
        WARNING and a notice at NOTICE, with no traceback. A refusal is
        shown as a warning and a notice as a notice, each under its
        ``title``; a fault as an error, or as critical when its type says
        ``fatal``, in its own words when its type writes them for a person
        and in a generic sentence when it does not, under its ``title``. An
        exception from outside the root -- Python's own, a library's -- has
        no type of ours to carry a title, so it is shown under
        ``untyped_title``, which the catch that knows where it happened
        names. A quiet outcome is never shown. An outcome's
        ``remedy`` travels with it whatever its kind, and a fault whose type
        says ``fatal`` is shown even during an unattended run.

        ``operation_key`` names the operation this outcome answers when an
        earlier notice announced it, so the outcome replaces that notice
        instead of opening beside it. A refusal given none replaces the last
        refusal shown.

        ``once_per_run`` says a run (a protocol run, a recording) tells this
        outcome once -- how it ended, its hyperstacks' answer, what its files
        lost -- which only the report site knows: one type can be a step's
        failure in a scan and the whole ending of another run. So the repeat
        window does not hold it back, and a second run's same-titled one
        inside the window is still shown; shutdown, an unattended run's mute
        and an attended run's shown-once judge it as any other post.

        Each half happens once per exception object, whoever reports it and
        from whichever thread. Shown once means delivered once: a post that
        shutdown, an unattended run's mute or the dedup window suppressed
        leaves the object unshown, for a later report to show. The listeners
        hear both deliveries, under the one ``outcome_id`` the object keeps.
        """
        outcome = outcome_of(exception)
        refusal = outcome.kind == OutcomeKind.REFUSAL
        notice = outcome.kind == OutcomeKind.NOTICE
        quiet = outcome.kind == OutcomeKind.QUIET
        # Check-and-mark only: notify() takes this same lock, so logging and
        # notifying happen after it is released.
        with self._lock:
            do_log = not getattr(exception, _LOGGED_MARK, False)
            do_show = not log_only and not quiet and not getattr(exception, _SHOWN_MARK, False)
            if do_log:
                setattr(exception, _LOGGED_MARK, True)
            if do_show:
                setattr(exception, _SHOWN_MARK, True)
            outcome_id = getattr(exception, _ID_MARK, None)
            if outcome_id is None:
                outcome_id = _next_outcome_id()
                setattr(exception, _ID_MARK, outcome_id)

        type_name = type(exception).__name__
        words = outcome.words
        reason = outcome.reason
        if do_log:
            if quiet:
                _outcome_logger.info(f'[{category}] {type_name}: {words}')
            elif refusal:
                if not do_show:
                    because = f', {reason}' if reason else ''
                    _outcome_logger.warning(f'[{category}] refused ({type_name}{because}): {words}')
            elif notice:
                if not do_show:
                    _outcome_logger.log(Severity.NOTICE.level, f'[{category}] {type_name}: {words}')
            else:
                because = f' ({reason})' if reason else ''
                _outcome_logger.error(
                    f'[{category}] raised {type_name}{because}: {words}', exc_info=exception
                )
        if not do_show:
            return
        remedy = outcome.remedy
        if refusal:
            _log_display_line(Severity.WARNING, category, exception.title, words, reason)
            delivered = self._deliver(
                Severity.WARNING,
                category,
                exception.title,
                words,
                solicited=solicited,
                once_per_run=once_per_run,
                operation_key=operation_key or REFUSAL_OPERATION_KEY,
                reason=reason,
                cause=outcome.cause,
                remedy=remedy,
                kind=OutcomeKind.REFUSAL,
                outcome_id=outcome_id,
            )
        elif notice:
            _log_display_line(Severity.NOTICE, category, exception.title, words, reason)
            delivered = self._deliver(
                Severity.NOTICE,
                category,
                exception.title,
                words,
                solicited=solicited,
                once_per_run=once_per_run,
                operation_key=operation_key,
                reason=reason,
                cause=outcome.cause,
                notice_level=outcome.notice_level,
                remedy=remedy,
                kind=OutcomeKind.NOTICE,
                outcome_id=outcome_id,
            )
        else:
            body = outcome.shown_words
            title = outcome.title or untyped_title
            fatal = outcome.fatal
            # The fault's one line is the reporter's, written above.
            delivered = self._deliver(
                Severity.CRITICAL if fatal else Severity.ERROR,
                category,
                title,
                body,
                solicited=solicited,
                once_per_run=once_per_run,
                operation_key=operation_key,
                fatal=fatal,
                reason=reason,
                cause=outcome.cause,
                remedy=remedy,
                kind=OutcomeKind.FAULT,
                outcome_id=outcome_id,
            )
        if not delivered:
            # A suppressed post was never seen, so it has not spent the one
            # show: the person's own later request for this outcome shows it.
            with self._lock:
                setattr(exception, _SHOWN_MARK, False)

    # Convenience methods
    def debug(self, category: str, title: str, message: str, **kw) -> bool:
        return self.notify(Severity.DEBUG, category, title, message, **kw)

    def info(self, category: str, title: str, message: str, **kw) -> bool:
        return self.notify(Severity.INFO, category, title, message, **kw)

    def notice(self, category: str, title: str, message: str, **kw) -> bool:
        return self.notify(Severity.NOTICE, category, title, message, **kw)

    def warning(self, category: str, title: str, message: str, **kw) -> bool:
        return self.notify(Severity.WARNING, category, title, message, **kw)

    def error(self, category: str, title: str, message: str, **kw) -> bool:
        return self.notify(Severity.ERROR, category, title, message, **kw)

    def critical(self, category: str, title: str, message: str, **kw) -> bool:
        # App-level failures are fatal: they reach listeners even while a
        # protocol suppresses non-fatal popups, unless a caller overrides.
        kw.setdefault('fatal', True)
        return self.notify(Severity.CRITICAL, category, title, message, **kw)

    # ------------------------------------------------------------------
    # Consumer API
    # ------------------------------------------------------------------

    def add_listener(
        self, callback: Callable[[Notification], None], min_severity: Severity = Severity.WARNING
    ) -> None:
        """Register a listener.  Called on the producer's thread, for every
        post at or above ``min_severity``, shown or not."""
        with self._lock:
            self._listeners.append((min_severity, callback))

    def remove_listener(self, callback: Callable[[Notification], None]) -> None:
        """Unregister a listener.

        Matched by equality, not identity: a bound method is a new object on
        every attribute access, so ``remove_listener(obj.method)`` must find
        the one ``add_listener(obj.method)`` registered.
        """
        with self._lock:
            self._listeners = [(s, cb) for s, cb in self._listeners if cb != callback]

    # ------------------------------------------------------------------
    # Testing / introspection
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Reset all state (for testing)."""
        with self._lock:
            self._listeners.clear()
            self._dedup.clear()


# The operation this key names is "the answer to the user's last refused
# request". One key for every refusal, deliberately: the newest refusal is
# the true answer, so the bridge's supersession replaces the dialog on a
# second press instead of stacking one per press -- which is what bounds the
# dialogs now that a solicited notification no longer dedups.
REFUSAL_OPERATION_KEY = 'run_refusal'


# Module-level singleton -- import this in producers and consumers.
notifications = NotificationCenter()
