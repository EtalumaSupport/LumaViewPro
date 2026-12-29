# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Atomic compare-and-claim for the session's one exclusive activity."""

import contextlib
import datetime
import functools
import threading
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar
from _lumascope.drivers import host_clock
from _lumascope.lvp_logger import logger
from _lumascope.modules import wall_time
from _lumascope.modules.api_surface import api, api_fields
from _lumascope.modules.caller import Caller, current_caller
from _lumascope.modules.live_work import SCOPE_HOLDERS, SessionLifecycle, WorkKind
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    ControlSessionRefusedError,
    HardwareCommandRefusedError,
    RecordingRefusedError,
    Refusal,
    RefusalCause,
    SessionClosingError,
    sentence_start,
    the_activity_named,
)

if TYPE_CHECKING:
    from _lumascope.modules.operation import Operation
    from _lumascope.modules.protocol_state_machine import SequencedCaptureRunMode

# How long a control session may go with nothing of its own -- no request
# naming it, no call in it, nothing it started still running -- before the
# next caller it would refuse ends it instead. Three times the longest job
# poll a client can make (the REST server's ``WAIT_CAP_S``), so a client
# polling back to back is never silent on the boundary; short enough that a
# client which died holding control leaves the scope held for minutes, not
# until someone at the scope takes it back.
CONTROL_SILENCE_S = 180.0

# The longest control session name. The name is a client's own words, shown
# to the person at the scope on one line beside the one button that takes the
# scope back, and in every refused write's sentence; with no bound a client's
# name could run to any length, and a line break or control character breaks
# the one line it is shown in.
CONTROL_NAME_MAX_CHARS = 80


def refuse_unless_control_name(name: str) -> None:
    """Refuse a control session name no banner can show beside its button.

    Raises:
        ArgumentRefusedError: ``'control_name_invalid'``, a name that is
            blank, longer than ``CONTROL_NAME_MAX_CHARS`` or holds a
            character ``str.isprintable`` refuses (a line break, a tab, a
            control or formatting character).
    """
    if name.strip() and len(name) <= CONTROL_NAME_MAX_CHARS and name.isprintable():
        return
    raise ArgumentRefusedError(
        'control_name_invalid',
        argument='name',
        value=name,
        takes=f'one line of 1 to {CONTROL_NAME_MAX_CHARS} printable characters, not all spaces',
    )


# The activity kinds that hold the WHOLE scope: a run and a diagnostic both
# drive every axis, the LEDs and the camera, and a home leaves every axis
# unknown until it ends, so while one holds the claim a lane runs only work
# made under its taking, the controls lock and the objective cannot change
# under it. A recording is not here -- focusing, moving, an LED off, a lit
# LED's current, gain and exposure stay open to anyone during one.
SCOPE_HOLDING_KINDS = frozenset({WorkKind.PROTOCOL, WorkKind.DIAGNOSTIC, WorkKind.HOME})

_acting = threading.local()


class FalsifyingChangeInFlightError(Refusal, Exception):
    """A recording was asked for while a write that would falsify it runs.

    Raised by ``try_claim(WorkKind.RECORDING)``. A recording writes nothing to a
    lane, so unlike a run it does not queue behind a turret or frame change
    already under way: started then, its first frames would record the
    change and its file would claim the settings it read before it. The
    change ends, and the same start may then succeed.

    Attributes:
        reason: ``'falsifying_change_in_flight'``.
    """

    title = RecordingRefusedError.titles['falsifying_change_in_flight']
    causes: ClassVar[dict[str, RefusalCause | None]] = {
        'falsifying_change_in_flight': RefusalCause.STATE
    }
    same_fact_as = (RecordingRefusedError,)

    def __init__(self):
        super().__init__(
            'The microscope is changing the objective or the camera frame; '
            'a recording started now would record the change.'
        )


@api_fields('name', 'taken_by', 'taken_at')
@dataclass(frozen=True)
class ControlSession:
    """The one client controlling the scope: what it was taken as, and by whom.

    Carries no id: the id ``take_control`` answers (``ControlTaken``) is the
    only proof of holding, and only the taker has it, so no reader of this
    record -- a wire client, a plugin, the GUI -- can act as the holder.

    Attributes:
        name: The name the client took it with, for the person at the scope.
        taken_by: The host the take came through.
        taken_at: When it was taken, the host's local time with its offset.
    """

    name: str
    taken_by: Caller
    taken_at: datetime.datetime


@api_fields('control_session_id', 'control_session')
@dataclass(frozen=True)
class ControlTaken:
    """What ``take_control`` answers its taker: the session's id, and the session taken.

    Told to the taker alone, as the answer to its take; nothing else
    publishes the id, so no reader of ``ControlSession`` can act as the holder.

    Attributes:
        control_session_id: What a call in the session names, and what ends
            it: ``acting_in_control``, ``end_control``, ``renew_control``,
            and the ``Control-Session`` header over REST.
        control_session: The session taken, as ``control`` reads it.
    """

    control_session_id: str
    control_session: ControlSession


def control_refused(session: ControlSession) -> ControlSessionRefusedError:
    """The refusal of anything asked for, while ``session`` is held, by someone other than its holder.

    The one place a held control session becomes its refusal, so every door
    that asks -- a lane, a guarded write, the start of a run, a recording, a
    diagnostic or a home -- refuses it as one class and names it the same way.
    """
    return ControlSessionRefusedError(
        'control_session_held',
        holder_trigger=session.taken_by,
        control_session_name=session.name,
    )


def current_taking() -> 'Taking | ControllerTaking | None':
    """The taking this thread is acting under, or None."""
    return getattr(_acting, 'taking', None)


def activity_taking(taking: 'Taking | ControllerTaking | None') -> 'Taking | None':
    """``taking`` when it is an activity's -- a held claim or a borrowing of one -- else None.

    The controller's taking is no activity's: it never ends as an activity
    does, so a reader asking whether an activity has let go reads it as no
    taking at all.
    """
    return taking if isinstance(taking, (HeldClaim, _Borrowing)) else None


def acts_for_the_holder(claim: 'ActivityClaim | None') -> bool:
    """Whether this thread acts under the activity holding ``claim``.

    True under its held claim or a live borrowing of it. False with no
    taking, under the controller's (no activity's), under an activity that
    has let go or holds another claim, and for a scope no session composes
    (``claim`` None). The one test of a member only the holder may call: a
    stop or an off that skips what every other caller of its kind is told.
    """
    activity = activity_taking(current_taking())
    return claim is not None and activity is not None and activity.holds and activity.claim is claim


@contextlib.contextmanager
def acting(taking: 'Taking | ControllerTaking | None') -> Iterator[None]:
    """Act under ``taking`` on this thread for the length of a ``with`` block.

    A lane stamps each task with the taking its submitter acts under, and
    while the scope is held it runs only the holder's; so every thread that
    does a holder's work enters its taking here. None acts under nothing,
    which lets a caller hand on whatever taking it was given without a
    branch. Nests: the previous taking is restored on exit.
    """
    previous = current_taking()
    _acting.taking = taking
    try:
        yield
    finally:
        _acting.taking = previous


@dataclass(frozen=True)
class RunIdentity:
    """Which run: who started it, what kind of run it is, and whether it saves images.

    ``started_by`` is provenance -- the caller the starter's host stamped on
    its thread (``_lumascope.modules.caller``), handed to callers as a refusal's
    ``holder_trigger``. ``mode`` is the run's kind, which a refusal names by
    its ``words`` and the session's work by its ``doing``. ``keeps_captures``
    is whether it leaves images on disk when it is stopped. One object, so
    none of them can come from different runs.
    """

    started_by: Caller
    mode: 'SequencedCaptureRunMode'
    keeps_captures: bool

    @property
    def words(self) -> str:
        """The run's kind as a sentence names it ('Z-stack')."""
        return self.mode.words


def the_run_named(run: RunIdentity | None) -> str:
    """Name a run for a refusal sentence: 'the Z-stack run', or 'a run'.

    One phrasing, one home. 'a run' only where no run is known -- a holder
    that released between a failed take and the read of who held it.
    """
    return f'the {run.words} run' if run is not None else 'a run'


@dataclass(frozen=True)
class ActivityHolder:
    """Who holds the session's one exclusive activity.

    The kind of activity and, when that activity is a run, which run --
    one immutable object published by a single attribute store, so a
    reader that sees the holder sees the run behind it and cannot pair
    a live claim with a name read an instant earlier or later. An
    activity that is not a run carries no run: a recording's kind IS the
    whole answer. A run holder without its run cannot be built.
    """

    kind: WorkKind
    run: RunIdentity | None = None

    def __post_init__(self) -> None:
        # A plain string of the set is taken as its member; any other word
        # is no activity, and fails here, before anything is taken.
        object.__setattr__(self, 'kind', WorkKind(self.kind))
        if self.kind not in SCOPE_HOLDERS:
            raise ValueError(
                f'{str(self.kind)!r} is work the session does, not one that holds the scope: '
                f'a holder is one of {", ".join(sorted(SCOPE_HOLDERS))}'
            )
        if (self.kind == WorkKind.PROTOCOL) != (self.run is not None):
            raise ValueError(
                f'a {str(self.kind)!r} holder with run={self.run!r}: a run names its run, '
                'and nothing else does'
            )

    @property
    def run_started_by(self) -> Caller | None:
        """Who started the holding run; None for an activity that is not a run."""
        return self.run.started_by if self.run is not None else None


def the_holder_named(holder: ActivityHolder | None) -> str:
    """Name what holds the scope, to open a refusal sentence.

    A run by its kind ('The Z-stack run'), another activity by its kind ('A
    diagnostic', 'A home') -- an activity the user cannot name is one they
    cannot go and stop. 'Another activity' only when the holder released
    between the failed take and this read.
    """
    if holder is not None and holder.run is not None:
        return sentence_start(the_run_named(holder.run))
    return the_activity_named(holder.kind if holder is not None else None)


class HeldClaim:
    """The claim ``ScopeSession.diagnostic_claim`` yields, released when its ``with`` block ends.

    Pass it as ``claim=`` to a run started inside the block
    (``ProtocolRunner.start_autofocus``). A fresh object per taking: the
    next one is a different object even when its holder description is
    equal. A refusal's ``holder`` describes the holder; it does not return
    this.
    """

    __slots__ = ('_claim', '_control', '_in_block')

    def __init__(self, claim: 'ActivityClaim', control: ControlSession | None = None) -> None:
        self._claim = claim
        self._control = control
        # True while the taking is yielded into its taker's ``with`` block
        # (``in_block``): the block's own code holds it then, and only the
        # block's exit releases it.
        self._in_block = False

    @property
    def claim(self) -> 'ActivityClaim':
        """The claim this taking was taken from."""
        return self._claim

    @property
    def control(self) -> ControlSession | None:
        """The control session this activity was taken for; None when none was held."""
        return self._control

    @api
    @property
    def holds(self) -> bool:
        """Whether this taking still holds the claim.

        False once it is released, and stays False: a later taking of the
        same claim is a different object.

        Raises:
            Nothing.
        """
        return self._claim._is_held_by(self)

    def release(self) -> None:
        """Release the claim this taking holds.

        Not published: whoever took the claim releases it on its own exit
        path (a diagnostic's block, a run's cleanup), so a caller handed the
        taking never owns its release.

        Raises:
            RuntimeError: this taking no longer holds the claim -- a
                release path that runs twice or late fails loudly rather
                than freeing a claim a newer activity took; or the block it
                was yielded into is still open (``in_block``), which would
                free the scope while that block still drives it. Nothing
                was released.
        """
        if self._in_block:
            raise RuntimeError(
                'HeldClaim: a release inside the block it was yielded to; the block releases it as it exits'
            )
        self._claim._release(self)

    @contextlib.contextmanager
    def in_block(self) -> Iterator['HeldClaim']:
        """Yield this taking into a caller's ``with`` block, refusing its release until the block exits."""
        self._in_block = True
        try:
            yield self
        finally:
            self._in_block = False

    def lend(self) -> 'BorrowedClaim':
        """Lend this taking to work that runs inside its activity."""
        return BorrowedClaim(self)


class _Borrowing:
    """What a borrower holds: it acts under the lender's claim, and its
    release leaves that claim held -- the lender releases at its own end.

    It answers the rest of a held claim's questions the same way, so work
    that runs under it (a run inside a diagnostic, and a recording inside
    that run) needs no branch on whether it borrowed. It holds until it is
    released or its lender stops holding, and it lends itself: what it lent
    ends when it does, so a recording inside a borrowed run cannot outlive
    the run, and a lane stops taking an ended run's work while the lender
    still holds the scope.
    """

    __slots__ = ('_ended', '_lender')

    def __init__(self, lender: 'Taking') -> None:
        self._lender = lender
        self._ended = False

    @property
    def claim(self) -> 'ActivityClaim':
        """The claim the lender took, at the root of the lending chain."""
        return self._lender.claim

    @property
    def control(self) -> ControlSession | None:
        """The control session the lender was taken for; None when none was held."""
        return self._lender.control

    @property
    def holds(self) -> bool:
        """Whether this borrowing has not ended and its lender still holds."""
        return not self._ended and self._lender.holds

    def release(self) -> None:
        """End this borrowing and everything lent from it; the lender keeps its claim."""
        self._ended = True
        self.claim._returned(self)

    def lend(self) -> 'BorrowedClaim':
        """Lend this borrowing to work nested inside it."""
        return BorrowedClaim(self)


class BorrowedClaim:
    """A held claim lent to work inside the holder's activity.

    A recording inside a run acts under the run's claim: its start is
    granted while the run still holds the claim, and its end cannot free
    it. The same shape as ActivityClaim to that work, so the work does
    not know whether it runs alone or inside another activity.
    """

    __slots__ = ('_lender',)

    def __init__(self, lender: 'HeldClaim | _Borrowing') -> None:
        self._lender = lender

    @property
    def holder(self) -> 'ActivityHolder | None':
        """The claim's current holder, as ActivityClaim.holder answers it."""
        return self._lender.claim.holder

    @property
    def blocking_holder(self) -> 'ActivityHolder | None':
        """The holder that would refuse a taking through this borrow.

        None while the lender holds: the lender is the activity this work
        runs inside, not one in its way. Once the lender has released, the
        claim's current holder, whoever took it since.
        """
        if self._lender.holds:
            return None
        return self.holder

    def refusing_control(
        self, taking: 'Taking | ControllerTaking | None'
    ) -> 'ControlSession | None':
        """The control session that refuses work made under ``taking``, as ActivityClaim answers it."""
        return self._lender.claim.refusing_control(taking)

    def try_claim(self, owner: WorkKind, run: RunIdentity | None = None) -> _Borrowing | None:
        """Act under the lender's taking; None once the lender no longer holds.

        A run that borrows is recorded on the claim as the run holding the
        scope, with its identity; the holder stays the lender.
        """
        return self._lender.claim._lend(self._lender, owner, run)

    def announce(self) -> None:
        """Tell the claim's listener of a change the work made, as ActivityClaim.announce.

        Work that outlives its own borrowing -- a video step's finish runs
        after its recording returned what it borrowed -- still announces
        through the claim it was lent.
        """
        self._lender.claim.announce()

    def telling_after(self) -> contextlib.AbstractContextManager[None]:
        """Put this thread's tells off until the block ends, as ActivityClaim.telling_after."""
        return self._lender.claim.telling_after()


# What a taker holds: its own taking, or a borrowing of someone else's.
# Both answer ``holds``, ``release`` and ``lend`` the same way, so the work
# they cover is written once for either.
Taking = HeldClaim | _Borrowing


class ControllerTaking:
    """What the holder of a control session acts under.

    Not an activity: it takes no slot, so it has nothing to release or
    lend, and it does not end as an activity does. Work made under it is
    the controller's for as long as its session is the claim's live one;
    once the session is ended it is no one's in particular, and is admitted
    or refused as any caller's is. The lanes carry it as they carry every
    taking, so the controller's lane work is known for its own.

    It also carries what says whether the session has gone silent
    (``CONTROL_SILENCE_S``): when it was last renewed, the calls in it now,
    and the operations started under it. They are the claim's to read and
    write, under its lock, and they end with the session they belong to.
    """

    __slots__ = ('_calls', '_claim', '_id', '_renewed_ns', '_session', '_started')

    def __init__(
        self, claim: 'ActivityClaim', session: ControlSession, control_session_id: str
    ) -> None:
        self._claim = claim
        self._session = session
        self._id = control_session_id
        self._renewed_ns = host_clock.steady_ns()
        self._calls = 0
        self._started: list[Operation] = []

    @property
    def claim(self) -> 'ActivityClaim':
        """The claim the session was taken from."""
        return self._claim

    @property
    def session(self) -> ControlSession:
        """The control session this taking acts for."""
        return self._session

    @property
    def id(self) -> str:
        """What a request names to act in the session, and what ends it.

        A fresh one per take, so an ended session's id never names a later
        one. Held here alone: the taker is told it, and no record publishes it.
        """
        return self._id


def started_in_control(operation: 'Operation') -> None:
    """Count ``operation`` as its control session's until it is done, when this thread acts in one.

    Called by every operation as it is made. One made under the
    controller's taking -- on the holder's own call, or on a lane running
    the holder's work -- keeps the session from going silent while it runs;
    one made under anything else is no session's.
    """
    taking = current_taking()
    if isinstance(taking, ControllerTaking):
        taking.claim._started_in(taking, operation)


def command_refused(
    refusing: 'ActivityHolder | ControlSession | None', member: str
) -> HardwareCommandRefusedError | ControlSessionRefusedError:
    """The refusal of a hardware command for what the claim says refuses it.

    The one place a claim's answer becomes the command's refusal, at every
    door that asks: a lane, a write that would falsify a recording, a change
    of the shown channel. A control session is refused as a guarded write is
    (``control_refused``).

    Args:
        refusing: The control session, or the activity holding the scope;
            None when the holder released before it could be read.
        member: The member or task refused, for the log.
    """
    if isinstance(refusing, ControlSession):
        return control_refused(refusing)
    return HardwareCommandRefusedError(
        'scope_held',
        member,
        refusing.kind if refusing is not None else None,
        holder_trigger=refusing.run_started_by if refusing is not None else None,
    )


@contextlib.contextmanager
def a_guarded_write(claim: 'ActivityClaim | None') -> Iterator[None]:
    """Run the ``with`` block as a guarded write, admitted and counted by ``claim``.

    Refused before the block runs while a control session is held by
    someone other than this thread's caller, and counted while it runs, so
    no take lands mid-write. A scope no session composes has no claim, and
    the block runs as it is.

    Raises:
        SessionClosingError: ``'session_closing'``, the session has closed.
            The block did not run.
        ControlSessionRefusedError: ``'control_session_held'``. The block
            did not run.
    """
    if claim is None:
        yield
        return
    claim.enter_guarded_write(current_taking())
    try:
        yield
    finally:
        claim.leave_guarded_write()


def guarded_write[**P, R](
    claim_of: 'Callable[[Any], ActivityClaim | None]',
) -> 'Callable[[Callable[P, R]], Callable[P, R]]':
    """Make a member that writes settings or files a guarded write, read from its owner's claim.

    The member is admitted at its entry, before its first write, and
    counted until it returns or raises (``a_guarded_write``). A member that
    calls another guarded one is counted again for it, on the same thread,
    so a take never lands between its parts.

    Args:
        claim_of: The claim the member's owner answers to, from the owner.
    """

    def decorate(member: 'Callable[P, R]') -> 'Callable[P, R]':
        @functools.wraps(member)
        def admitted(*args: P.args, **kwargs: P.kwargs) -> R:
            with a_guarded_write(claim_of(args[0])):
                return member(*args, **kwargs)

        return admitted

    return decorate


def _root(taking: 'Taking | ControllerTaking | None') -> 'HeldClaim | ControllerTaking | None':
    """The taking a borrowing was lent from, through every lender; any other taking itself."""
    while isinstance(taking, _Borrowing):
        taking = taking._lender
    return taking


class _TellsPutOff(threading.local):
    """One thread's place in ``ActivityClaim.telling_after``: whether it is in a block, and owes a tell."""

    in_block = False
    owed = False


class ActivityClaim:
    """Arbitrates the session's one exclusive activity.

    Exactly one exclusive activity (a protocol run XOR a video
    recording) may hold the claim at a time. ``try_claim`` is atomic:
    of two concurrent claimants exactly one wins. The claim is not
    reentrant -- a second ``try_claim`` fails even for the same owner,
    so a claimant that lost track of its own state cannot silently
    stack claims. Ownership is the HeldClaim the winner receives, never
    a name: anyone can spell a kind, only the taker holds the object.
    """

    def __init__(
        self,
        on_transition=None,
        on_change: Callable[[], None] | None = None,
        on_control_ended: Callable[[ControlSession], None] | None = None,
    ) -> None:
        """Args:
        on_transition: Optional zero-argument callable invoked after
            every successful claim or release, on every ``announce`` by
            the activity holding it, and on every ``tell_work_ended``. It
            fires on the transitioning thread with no lock held, this
            claim's or the caller's (``telling_after``), so it may call
            back into whatever made the change. It re-reads state: two
            threads may be told at once, and changes made in one hold are
            told once.
        on_change: Optional zero-argument callable invoked by every
            ``announce``, a claim's and a release's included, before the
            listener is told, and never by ``tell_work_ended``: the scope
            was taken, let go or changed by its holder. It runs at once on
            the announcing thread, under whatever lock that thread holds,
            so it only stores.
        on_control_ended: Optional callable given the control session
            ``end_control`` or ``end_live_control`` just ended, which stops
            the run or recording taken for it. It runs outside this claim's
            lock, after the end is announced, on the ender's thread; a
            raise reaches the ender. The close's end (``begin_closing``)
            and a silent session's end do not call it: the close stops all
            work itself, in its own order, and a silent session has nothing
            of its own running.
        """
        self._lock = threading.Lock()
        self._holder: ActivityHolder | None = None
        self._held: HeldClaim | None = None
        self._on_transition = on_transition
        self._on_change = on_change
        self._on_control_ended = on_control_ended
        self._put_off = _TellsPutOff()
        # The tells being made now, and whether two have been made at once
        # since one was last made alone (``_tell``); under this lock.
        self._telling = 0
        self._told_at_once = False
        # A run acting under a lent claim -- a run inside a diagnostic -- and
        # the borrowing it holds. The holder stays the lender, which is what
        # a refusal names; this is what says a run is in progress, and which.
        self._lent_run: tuple[_Borrowing, ActivityHolder] | None = None
        # The writes that would falsify a recording, running now. Counted
        # where each one runs -- a lane's worker, or inline inside another
        # task on it -- and under this lock, so a recording and such a
        # write can never both be admitted.
        self._falsifying = 0
        # Where the session stands in its close, written under this lock.
        # While CLOSING every new taking is refused, while work lent by an
        # activity already under way is still admitted. CLOSED is the
        # end, since the session's shutdown() begins no close once it reads
        # it: a start that passed its own checks while the scope was still
        # connected takes the claim last, so the claim is what refuses it
        # once the session has let go of the scope.
        self._lifecycle = SessionLifecycle.OPEN
        # The control session and its holder's taking, above the activity
        # slot: while set, only the holder's work is admitted, and the slot
        # keeps meaning what is running.
        self._control: tuple[ControlSession, ControllerTaking] | None = None
        # The guarded writes -- a setting, a file -- running now. A take
        # landing mid-write would leave its hardware and its store split, so
        # a take is refused while any runs; counted under this lock.
        self._guarded = 0

    @property
    def lifecycle(self) -> SessionLifecycle:
        """Where the session stands in its close.

        One attribute read of an immutable value, so every read stays
        lock-free.
        """
        return self._lifecycle

    def begin_closing(self) -> None:
        """Refuse every new taking for the session's close: until ``end_closing``,
        and for good if it finished.

        A held control session ends with it, in the same lock, or it would
        refuse the close's own writes; what it started is not stopped here,
        since the close stops every run and recording itself, after the
        plugins unload. A taking already held keeps its claim and ends
        through its owner; a borrowing lent from it is still granted,
        because it is that activity's own work. Announced, so a listener
        hears the close begin.
        """
        with self._lock:
            self._lifecycle = SessionLifecycle.CLOSING
            self._control = None
        self.announce()

    def end_closing(self, *, closed: bool) -> None:
        """The session's close has ended.

        Args:
            closed: True when it finished, so every new taking stays
                refused for good; False when it raised part-way, so
                ``begin_closing``'s refusal ends with it until the close is
                called again.

        Announced, so a listener hears the close end.
        """
        with self._lock:
            self._lifecycle = SessionLifecycle.CLOSED if closed else SessionLifecycle.OPEN
        self.announce()

    @property
    def holder(self) -> ActivityHolder | None:
        """The current holder, or None when unheld.

        One attribute read of an immutable object, so every read stays
        lock-free and a reader cannot see a half-written holder.
        """
        return self._holder

    @property
    def blocking_holder(self) -> ActivityHolder | None:
        """The holder that would refuse a taking: the current holder.

        The same question BorrowedClaim answers, so a caller that may hold
        either asks it once without knowing which it holds.
        """
        return self._holder

    @property
    def owner(self) -> WorkKind | None:
        """The current holder's kind, or None when unheld."""
        holder = self._holder
        return holder.kind if holder is not None else None

    @property
    def run_holder(self) -> ActivityHolder | None:
        """The run holding the scope, or None when no run does.

        The holder when it is a run; otherwise a run acting under the
        holder's lent claim, for as long as that borrowing holds.
        """
        holder = self._holder
        if holder is not None and holder.kind == WorkKind.PROTOCOL:
            return holder
        lent = self._lent_run
        if lent is None:
            return None
        borrowing, run = lent
        return run if borrowing.holds else None

    @property
    def control(self) -> ControlSession | None:
        """The control session held now, or None."""
        control = self._control
        return control[0] if control is not None else None

    def take_control(
        self, name: str, *, finishing: Callable[[], 'ControlSessionRefusedError | None']
    ) -> ControllerTaking:
        """Take the one control session, for the caller this thread acts for.

        Taken only while nothing of anyone else's is under way: no other
        session, no activity in the slot -- a run, recording, home or
        diagnostic, the operator's or a session's still unwinding -- no
        guarded write still running, and no work finishing after it let the
        slot go, so nothing is ever put under a client's control half done.
        A session held but gone silent (``CONTROL_SILENCE_S``) is ended
        first, and the take goes on. Announced.

        Args:
            name: What the person at the scope is told holds it.
            finishing: The refusal for work that has let the slot go and is
                still finishing -- a run ending, a run's images or video, a
                recording's file, a build -- or None. Asked under this
                claim's lock, after the slot is read free: such work is
                begun before its activity releases the slot, which takes
                the same lock, so no release falls between the two reads.
                It must not take this claim's lock.

        Returns:
            The taking the holder's calls act under (``acting``).

        Raises:
            ArgumentRefusedError: ``'control_name_invalid'``, judged before
                anything else, so a refused name ends no silent session.
            SessionClosingError: the session's close is running or has
                finished.
            ControlSessionRefusedError: ``'control_session_held'``,
                ``'scope_held'`` or ``'write_in_flight'``, or
                what *finishing* answers. Nothing was taken.
        """
        refuse_unless_control_name(name)
        caller = current_caller()
        self._end_if_silent(current_taking())
        with self._lock:
            if self._lifecycle != SessionLifecycle.OPEN:
                raise SessionClosingError('control')
            if self._control is not None:
                raise control_refused(self._control[0])
            if self._holder is not None:
                raise ControlSessionRefusedError(
                    'scope_held',
                    holder=self._holder.kind,
                    holder_trigger=self._holder.run_started_by,
                )
            if self._guarded:
                raise ControlSessionRefusedError('write_in_flight')
            finishing_refused = finishing()
            if finishing_refused is not None:
                raise finishing_refused
            session = ControlSession(name=name, taken_by=caller, taken_at=wall_time.now())
            controller = ControllerTaking(self, session, uuid.uuid4().hex)
            self._control = (session, controller)
        self.announce()
        return controller

    @contextlib.contextmanager
    def calling_in(self, control_session_id: str) -> Iterator[ControllerTaking]:
        """A call in the live control session, named by its id, for the length of a ``with`` block.

        Yields the taking the call acts under. The session is renewed as the
        call enters and as it leaves, and cannot go silent while it runs.

        Raises:
            ControlSessionRefusedError: ``'control_session_ended'`` -- no
                session is held, or the live one has another id. The block
                did not run.
        """
        with self._lock:
            control = self._control
            if control is None or control[1].id != control_session_id:
                raise ControlSessionRefusedError('control_session_ended')
            controller = control[1]
            controller._calls += 1
            controller._renewed_ns = host_clock.steady_ns()
        try:
            yield controller
        finally:
            with self._lock:
                controller._calls -= 1
                controller._renewed_ns = host_clock.steady_ns()

    def renew_control(self, control_session_id: str) -> bool:
        """Renew the live control session when ``control_session_id`` names it: a request in it was made.

        A request that acts in the session renews it through ``calling_in``;
        this is for one that only names it -- a job poll -- and for the
        holder's own keep-alive. Whether an id naming no live session is
        refused is the caller's: the keep-alive is (``ScopeSession.renew_control``),
        and a request that only names it is not, since one that acts is
        refused where it enters the session and one that only reads is
        anyone's.

        Returns:
            Whether ``control_session_id`` named the live session, now renewed.

        Raises:
            Nothing.
        """
        with self._lock:
            control = self._control
            if control is None or control[1].id != control_session_id:
                return False
            control[1]._renewed_ns = host_clock.steady_ns()
            return True

    def end_control(self, control_session_id: str) -> ControlSession:
        """End the live control session, named by its id: its taker, or the GUI. Announced.

        Then the run or recording taken for it is stopped
        (``on_control_ended``); it holds the slot until it has unwound, so
        nothing is taken in between.

        Returns:
            The session ended.

        Raises:
            ControlSessionRefusedError: ``'control_session_ended'`` -- no
                session is held, or the live one has another id.
        """
        with self._lock:
            control = self._control
            if control is None or control[1].id != control_session_id:
                raise ControlSessionRefusedError('control_session_ended')
            self._control = None
        return self._ended(control[0])

    def end_live_control(self) -> ControlSession | None:
        """End whatever control session is held, as ``end_control``: the person at the scope taking it back.

        Returns:
            The session ended, or None when none was held.
        """
        with self._lock:
            control = self._control
            self._control = None
        if control is None:
            return None
        return self._ended(control[0])

    def _ended(self, session: ControlSession) -> ControlSession:
        """Announce ``session``'s end, then stop the work taken for it."""
        self.announce()
        if self._on_control_ended is not None:
            self._on_control_ended(session)
        return session

    def enter_guarded_write(self, taking: 'Taking | ControllerTaking | None') -> None:
        """Admit a guarded write -- a setting, a file -- and count it while it runs.

        Admitted by the control rule alone: while a session is held, only
        work for its holder. An activity in the slot refuses nothing here;
        the write's own member says what a run, a diagnostic or a home
        allows. Every admission is paired with ``leave_guarded_write`` when
        the write returns or raises, and no take lands while one runs.
        Once the session's close has finished, nothing is written: a
        setting would be read back and never saved, a file left to no one.
        A write the close itself makes, while it runs, is admitted.

        Raises:
            SessionClosingError: ``'session_closing'``, the session has
                closed. Nothing was counted.
            ControlSessionRefusedError: ``'control_session_held'``. Nothing
                was counted.
        """
        self._end_if_silent(taking)
        with self._lock:
            if self._lifecycle == SessionLifecycle.CLOSED:
                raise SessionClosingError(None, work='a setting or file write')
            session = self._control_refusing(taking)
            if session is not None:
                raise control_refused(session)
            self._guarded += 1

    def refusing_control(self, taking: 'Taking | ControllerTaking | None') -> ControlSession | None:
        """The control session that refuses work made under ``taking``, or None.

        The control rule alone, read without counting anything: a caller
        that only asks -- a run's ``prepare`` -- reads what a take of the
        slot or a lane would answer.
        """
        self._end_if_silent(taking)
        with self._lock:
            return self._control_refusing(taking)

    def leave_guarded_write(self) -> None:
        """A write admitted by ``enter_guarded_write`` has returned or raised."""
        with self._lock:
            self._guarded -= 1

    def try_claim(self, owner: WorkKind, run: RunIdentity | None = None) -> HeldClaim | None:
        """Atomically claim for ``owner``; None when already held.

        While a control session is held, only its holder takes the slot --
        acting under the controller's taking or under an activity taken for
        the session -- and the activity it takes is recorded as the
        session's.

        Args:
            owner: the kind of activity claiming -- a description for
                display and refusal text, not a credential.
            run: which run is claiming. Required when ``owner`` is
                ``PROTOCOL`` and refused otherwise: the holder cannot be
                built any other way.

        Returns:
            The HeldClaim that alone can release this taking, or None
            when another activity holds the claim.

        Raises:
            SessionClosingError: the session's close is running
                (``begin_closing``) or has finished. Nothing was taken.
            ControlSessionRefusedError: ``'control_session_held'``, a
                control session is held and this thread does not act for
                its holder. Nothing was taken.
            FalsifyingChangeInFlightError: ``owner`` is ``RECORDING`` and a
                write that would falsify it is running.
            ValueError: ``owner`` is no ``WorkKind``, or one that does not
                hold the scope (``live_work.SCOPE_HOLDERS``); a run claimed
                without its identity, or another activity claimed with one.
        """
        holder = ActivityHolder(kind=owner, run=run)
        taking = current_taking()
        self._end_if_silent(taking)
        with self._lock:
            if self._lifecycle != SessionLifecycle.OPEN:
                raise SessionClosingError(owner)
            session = self._control_refusing(taking)
            if session is not None:
                raise control_refused(session)
            if holder.kind == WorkKind.RECORDING and self._falsifying:
                raise FalsifyingChangeInFlightError()
            if self._holder is not None:
                return None
            held = HeldClaim(self, self._control[0] if self._control is not None else None)
            self._held = held
            self._holder = holder
        self.announce()
        return held

    def refusing_holder(
        self, taking: 'Taking | ControllerTaking | None', *, falsifies_recording: bool = False
    ) -> ActivityHolder | ControlSession | None:
        """What refuses work made under ``taking`` -- the control session, or the activity -- or None.

        While a control session is held, only its holder's work is admitted:
        work under the controller's taking, or under an activity taken for
        the session; anything else is refused, and the session is named.

        Then, while a run, a diagnostic or a home holds the scope, only work
        under its taking -- the HeldClaim, or a borrowing of it that has not
        ended -- is the holder's. Anything else is refused, the controller's
        own plain work included, and the holder is named so the refusal can
        say who has the scope.

        A recording refuses only work that would falsify the file it is
        writing (``falsifies_recording``: the frame geometry, the pixel
        format, the turret, a light of an LED not lit above 0 mA), whoever
        makes it -- the recording
        itself never does. Everything else stays open to anyone during one.
        """
        self._end_if_silent(taking)
        return self._refusing(self._holder, taking, falsifies_recording)

    def enter_falsifying_change(
        self, taking: 'Taking | ControllerTaking | None'
    ) -> ActivityHolder | ControlSession | None:
        """Admit a write that would falsify a recording, counted while it runs.

        The refusal ``refusing_holder`` gives it, decided under the lock that
        a recording's taking holds, so a recording is either refused because
        this write runs or holds before it and refuses the write. Every
        admission is paired with ``leave_falsifying_change`` when the write
        returns.

        Returns:
            What refuses the write -- the control session, or the activity
            holding the scope -- or None when it is admitted and counted.
        """
        self._end_if_silent(taking)
        with self._lock:
            holder = self._refusing(self._holder, taking, True)
            if holder is None:
                self._falsifying += 1
            return holder

    def leave_falsifying_change(self) -> None:
        """A write admitted by ``enter_falsifying_change`` has returned."""
        with self._lock:
            self._falsifying -= 1

    def _refusing(
        self,
        holder: ActivityHolder | None,
        taking: 'Taking | ControllerTaking | None',
        falsifies_recording: bool,
    ) -> ActivityHolder | ControlSession | None:
        session = self._control_refusing(taking)
        if session is not None:
            return session
        if holder is None:
            return None
        if holder.kind == WorkKind.RECORDING:
            return holder if falsifies_recording else None
        if holder.kind not in SCOPE_HOLDING_KINDS:
            return None
        activity = activity_taking(taking)
        if activity is not None and activity.holds and _root(activity) is self._held:
            return None
        return holder

    def _control_refusing(
        self, taking: 'Taking | ControllerTaking | None'
    ) -> ControlSession | None:
        """The control session that refuses work made under ``taking``, or None.

        Its holder's work is the controller's taking, or an activity taken
        for the session that still holds, through every borrowing of it.
        """
        control = self._control
        if control is None:
            return None
        session, controller = control
        root = _root(taking)
        if root is controller:
            return None
        if isinstance(root, HeldClaim) and root.control is session and root.holds:
            return None
        return session

    def _end_if_silent(self, taking: 'Taking | ControllerTaking | None') -> None:
        """End the control session when it would refuse ``taking`` and has gone silent. Announced.

        Asked at every door that refuses for the session, before it decides,
        so a session whose holder went away is ended by the next caller it
        would have refused, and by nothing else: no timer, and never on its
        holder's own call. A session that goes silent between this and the
        door's decision refuses that one caller, and the next ends it.
        """
        control = self._control
        if control is None or self._control_refusing(taking) is None:
            return
        with self._lock:
            if self._control is not control or not self._silent(control):
                return
            self._control = None
        session = control[0]
        logger.info(
            f'[Session  ] Control session {session.name!r} ({session.taken_by}) ended: '
            f'nothing in it for {CONTROL_SILENCE_S:.0f} s'
        )
        self.announce()

    def _silent(self, control: tuple[ControlSession, ControllerTaking]) -> bool:
        """Whether ``control`` has gone silent; asked under this claim's lock.

        Silent: nothing renewed it for ``CONTROL_SILENCE_S``, no call is in
        it, no operation started under it is still running, and no activity
        taken for it holds the slot -- so ending it stops nothing of its own.
        """
        session, controller = control
        if host_clock.steady_ns() - controller._renewed_ns < CONTROL_SILENCE_S * 1e9:
            return False
        if controller._calls:
            return False
        if self._held is not None and self._held.control is session:
            return False
        controller._started = [op for op in controller._started if not op.done()]
        return not controller._started

    def _started_in(self, controller: ControllerTaking, operation: 'Operation') -> None:
        """Count ``operation`` as ``controller``'s session's while it runs (``started_in_control``)."""
        with self._lock:
            control = self._control
            if control is None or control[1] is not controller:
                return
            controller._started = [op for op in controller._started if not op.done()]
            controller._started.append(operation)

    def _is_held_by(self, held: HeldClaim) -> bool:
        return self._held is held

    def _lend(self, lender: Taking, owner: WorkKind, run: RunIdentity | None) -> _Borrowing | None:
        """A borrowing of *lender*'s taking; a run's is recorded and announced.

        Decided under the lock a release takes, so a run is never recorded
        against a lender that has already released.
        """
        holder = ActivityHolder(kind=owner, run=run)
        with self._lock:
            if not lender.holds:
                return None
            borrowing = _Borrowing(lender)
            is_run = holder.kind == WorkKind.PROTOCOL
            if is_run:
                self._lent_run = (borrowing, holder)
        if is_run:
            self.announce()
        return borrowing

    def _returned(self, borrowing: _Borrowing) -> None:
        """A borrowing ended; if it was the lent run, the run is over and announced."""
        with self._lock:
            lent = self._lent_run
            was_the_run = lent is not None and lent[0] is borrowing
            if was_the_run:
                self._lent_run = None
        if was_the_run:
            self.announce()

    def _release(self, held: HeldClaim) -> None:
        with self._lock:
            if self._held is not held:
                held_by = str(self._holder.kind) if self._holder is not None else None
                raise RuntimeError(
                    f'ActivityClaim: a release by a taking that does not hold the claim '
                    f'(held by {held_by!r})'
                )
            self._held = None
            self._holder = None
        self.announce()

    def announce(self) -> None:
        """Tell the listener the Session's run state changed; a raise stays here.

        The claim calls it for its own grant and release. An activity holding
        the claim calls it for a change of its own the holder does not show --
        a recording going live after its grant, its selection closing while it
        still holds, its finish ending after its release -- so a listener hears
        every edge from one place, and none is inferred by polling.

        The claim is already settled when this runs. A listener's raise
        carried out to the taker would leave the scope held by a taking the
        taker never received, which nothing can release; carried out to a
        releaser, it would skip what the releaser does next -- a run's return
        to IDLE, a recording's drained signal. So it is reported here, where
        it happened, and the transition completes.
        """
        if self._on_change is not None:
            self._on_change()
        self._tell()

    def tell_work_ended(self) -> None:
        """Tell the listener that work which did not hold the scope has ended; a raise stays here.

        For the owner of work the session's status lists and no holder
        shows -- a still, a post-processing task, a support report -- called
        once that work is no longer listed, so the last status a listener
        reads does not name it. Nothing took or changed the scope, so
        ``on_change`` is not called.
        """
        self._tell()

    def _tell(self) -> None:
        """Tell the listener now, or once this thread's ``telling_after`` block ends.

        Two threads may tell at once, and the one that read the state first
        may store it last, which would leave a listener that keeps what it
        read wrong for good. So when tells have overlapped, the last to end
        tells once more, alone.
        """
        if self._on_transition is None:
            return
        if self._put_off.in_block:
            self._put_off.owed = True
            return
        from _lumascope.modules.notification_center import notifications

        again = True
        while again:
            with self._lock:
                self._told_at_once = self._told_at_once or self._telling > 0
                self._telling += 1
            try:
                notifications.reported(self._on_transition, category='Run State')
            finally:
                with self._lock:
                    self._telling -= 1
                    again = self._told_at_once and self._telling == 0
                    if again:
                        self._told_at_once = False

    @contextlib.contextmanager
    def telling_after(self) -> Iterator[None]:
        """Put this thread's tells off until the block ends, then tell once, with the state it left.

        For whoever changes the claim, or announces, while holding a lock of
        its own: a listener may call back in and take that lock, so it is
        told once the lock is let go. Written ahead of the lock,
        ``with claim.telling_after(), self._lock:``, so the lock goes first.
        A block inside another leaves the tell to the outer one.
        """
        if self._put_off.in_block:
            yield
            return
        self._put_off.in_block, self._put_off.owed = True, False
        try:
            yield
        finally:
            self._put_off.in_block = False
            if self._put_off.owed:
                self._tell()
