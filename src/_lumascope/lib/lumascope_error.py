# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The root every exception the scope raises descends from, the fault kind,
the umbrella mixin, and the causes an outcome declares.

Here, not in ``src/_lumascope/modules/exceptions.py``, because drivers raise faults and
name a subject (``HardwareError``), and may not import ``src/_lumascope/modules/``; the
other three kinds (``Refusal``, ``Notice``, ``Quiet``) live in
``src/_lumascope/modules/exceptions.py`` and subclass the root, since no driver raises
them. Standard library only, so every layer may import it.

None of these classes is an ``Exception``: each is mixed into a concrete
class that keeps the built-in base it has (``Exception``, ``ValueError``,
...), so joining the root changes what no ``except`` catches.
"""

import weakref
from collections.abc import Mapping
from enum import StrEnum
from typing import ClassVar, Protocol


def system_words(error: BaseException) -> str:
    """The system's words for *error*, never Python's rendering of the errno and path.

    An error raised with a message alone states no ``strerror``, and an error
    that is not the system's (a file that does not parse) has none; its
    message is its words.
    """
    return getattr(error, 'strerror', None) or str(error)


class RemedyLike(Protocol):
    """An outcome's remedy as the root declares it: what ``Remedy`` is.

    A protocol because ``Remedy`` is defined in ``modules/exceptions.py``,
    which this module, imported by drivers, may not import; ``Remedy`` is
    the one class that satisfies it.
    """

    @property
    def member(self) -> str: ...

    @property
    def confirm_text(self) -> str: ...

    @property
    def cancel_text(self) -> str: ...


class RefusalCause(StrEnum):
    """Whether a refused request could succeed later, and what must change for it to.

    Declared on the refusal's type, per reason where one type mixes them, so
    a server answers from the declaration (REST: 409 for ``STATE``, 422 for
    ``REQUEST``, 503 for ``RESTART``) and never from the exception's base: a
    ``ValueError`` can be refused for the scope's state, as a live folder on
    an unplugged drive is. A string enum, so the value crosses a wire as
    itself: a REST problem carries it as ``cause``. A refusal the REST
    server gives itself, before any member runs, is sent with a status of
    its own, not its cause's: ``'overloaded'`` is a 503 with
    ``Retry-After`` and cause ``STATE``. Decide a retry by ``cause`` and
    ``Retry-After``, never by the status alone.

    Attributes:
        STATE: The scope's state refused it -- a run is live, an axis is not
            homed, a drive is unplugged -- and the same request may succeed
            later.
        REQUEST: As sent, the request cannot succeed on this scope: a bad
            argument, a value outside a fixed rule or this hardware's range,
            hardware this scope does not have, a handle or a control session
            that no longer names anything live, a file already at the name.
            The caller changes the request.
        RESTART: Nothing the caller changes makes it succeed while this
            process runs -- the scope is disconnected, the motion monitor
            has ended, the session or the server is closing. Do not retry:
            the application must be restarted.
    """

    STATE = 'state'
    REQUEST = 'request'
    RESTART = 'restart'


class NoticeLevel(StrEnum):
    """How much a notice matters, read before its words: declared on the notice's type.

    Declared per reason where one type's reasons differ, as a title is, so
    every client ranks a notice alike: a display heads it ``Warning:`` or
    ``Caution:``, and a REST problem or event carries the value. A string
    enum, so the value crosses a wire as itself.

    Attributes:
        WARNING: Its case can lose a run or its data, or leaves the scope
            unable to do what it is asked until the person acts.
        CAUTION: Its case may slow or degrade the work, or leaves something
            the person may want to change.
        NONE: It only reports what happened.
    """

    WARNING = 'warning'
    CAUTION = 'caution'
    NONE = 'none'


class _Reason:
    """An outcome's reason: set where it is raised, or the one its class declares.

    A data descriptor, so every write passes the class's ``causes``: a
    reason the class does not declare fails where the outcome is built,
    whichever class builds it. Read off the class itself, a class with one
    reason answers it.
    """

    def __get__(self, instance, owner):
        if instance is not None and 'reason' in instance.__dict__:
            return instance.__dict__['reason']
        causes = getattr(owner, 'causes', None)
        if causes is not None and len(causes) == 1:
            return next(iter(causes))
        raise AttributeError(
            f'{owner.__name__} carries one of several reasons, set where it is raised'
        )

    def __set__(self, instance, value):
        if value not in getattr(type(instance), 'causes', ()):
            raise TypeError(f'{type(instance).__name__} declares no reason {value!r}')
        instance.__dict__['reason'] = value


class _Cause:
    """An outcome's cause: its reason's row in its class's ``causes``, never set apart from it."""

    def __get__(self, instance, owner):
        return owner.causes[(owner if instance is None else instance).reason]

    def __set__(self, instance, value):
        raise AttributeError("an outcome's cause is its reason's, declared in its class's causes")


class _Declared:
    """A fact of an outcome's type: its reason's row in its class's table, never set at the raise.

    A class whose reasons share the fact states it in its body under the
    fact's name (``title``), which stands in front of this; one whose
    reasons differ declares the table (``titles``), keyed by reason. A
    reason with no row raises ``KeyError``, never ``AttributeError``, so a
    reader's ``getattr(outcome, 'title', None)`` cannot read a missing row
    as an outcome with no title.
    """

    def __init__(self, single: str, plural: str):
        self.single = single
        self.plural = plural

    def __get__(self, instance, owner):
        rows = getattr(owner, self.plural, None)
        if rows is None:
            raise AttributeError(f'{owner.__name__} declares no {self.single}')
        return rows[(owner if instance is None else instance).reason]

    def __set__(self, instance, value):
        raise AttributeError(
            f"an outcome's {self.single} is its type's: declare {self.single} or "
            f'{self.plural} in the class'
        )


# Each fact an outcome's type declares, by its name and its table's.
_DECLARED_FACTS = (('title', 'titles'), ('notice_level', 'notice_levels'))


# Each reason, mapped to the outcome classes whose own ``causes`` carry it,
# in the order their checks passed: each class's definition reads one entry
# per reason, never a walk of every class. Weak: a collected class reads None
# and is no carrier.
_CARRIERS: dict[str, list[weakref.ref[type['LumascopeError']]]] = {}


class LumascopeError(BaseException):
    """The root of every exception the scope raises: catch it to catch them all.

    Its kind -- a refusal, a notice, a quiet outcome or a fault -- is the
    concrete class's, stated by one kind mixin among its bases; the
    reporter reads it from there (``notification_center.outcome_of``).

    Every outcome class -- each class below exactly one kind -- declares
    its reasons as ``causes``, checked where the class is defined
    (``__init_subclass__``) against every outcome class Python holds: a
    string has one kind, one cause, one title and one level wherever it is
    carried, a class stating no title aside, and a class that carries a string
    another class carries names that class in ``same_fact_as``. A subclass
    carries its parent's reasons as the same fact, restated or not, and
    never with another cause or title. A class on the
    root is a kind or the umbrella mixin, and a subject below the umbrella
    with no kind carries no reasons. Each reason's carriers are indexed
    as their checks pass (``_CARRIERS``), held weakly, so a class nothing
    holds is gone once collected, and one refused where it is defined is
    never counted.

    Attributes:
        reason: The machine-readable code a client branches on: one of the
            reasons its class lists under Outcomes, set where the outcome is
            raised, or the class's one reason.
        cause: Whether the same request could succeed later: its reason's
            cause in its class's list; None for a fault and a notice that
            is only reported.
        causes: Each reason the class carries, mapped to its
            ``RefusalCause``, or to None where the kind has no cause.
        same_fact_as: The classes whose reasons this class carries as the
            same fact.
        title: The heading a person reads: its class's one title, or its
            reason's.
        titles: Each reason's title, on a class whose title differs by
            reason; it may hold more reasons than the class carries, where
            it is a store several classes share.
        notice_level: How much a notice matters (``NoticeLevel``): its
            class's one level, or its reason's where its reasons differ.
            A notice's alone: every notice's type declares it, and on any
            other kind reading it raises ``AttributeError``; ``outcome_of``
            answers None for those, and a REST problem ``null``.
        remedy: The ``Remedy`` that answers this outcome, when one exists;
            the reporter then shows it as an offer to take it. Set per
            instance: one reason of a type can have a remedy that its others
            do not. None for every outcome that has none, whatever its kind.
    """

    reason: str = _Reason()
    cause: RefusalCause | None = _Cause()
    title: str = _Declared('title', 'titles')
    notice_level: NoticeLevel = _Declared('notice_level', 'notice_levels')
    remedy: RemedyLike | None = None
    causes: ClassVar[Mapping[str, RefusalCause | None]]
    titles: ClassVar[Mapping[str, str]]
    notice_levels: ClassVar[Mapping[str, NoticeLevel]]
    same_fact_as: ClassVar[tuple[type['LumascopeError'], ...]] = ()
    # Whether a kind's reasons map to a cause: True for every reason, False
    # for none, None for either; read from the outcome's kind mixin.
    _needs_cause: ClassVar[bool | None]
    # True on the kind whose outcomes each declare a level; unset reads as
    # False, so no other kind may state one.
    _needs_level: ClassVar[bool]
    # Set in a class's own body once its check has passed, never inherited:
    # a class refused where it is defined lives until it is collected, and
    # unmarked it is no carrier and no outcome class meanwhile.
    _defined: ClassVar[bool]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Fault and the umbrella mixin, defined beside the check, are the root's own.
        if cls.__module__ != __name__:
            _check_the_declaration(cls)
        cls._defined = True
        own = vars(cls).get('causes')
        if isinstance(own, Mapping):
            carried = weakref.ref(cls)
            for reason in own:
                _CARRIERS.setdefault(reason, []).append(carried)


def _kinds_of(cls: type) -> list[type]:
    """The kinds ``cls`` is, itself included: the root's children that say whether a reason takes a cause."""
    return [k for k in cls.__mro__ if LumascopeError in k.__bases__ and '_needs_cause' in vars(k)]


def _check_the_declaration(cls: type[LumascopeError]) -> None:
    """Refuse, where it is defined, an outcome class whose reasons do not mean one thing.

    A kind itself is not an outcome, and a subject below the umbrella that
    has no kind names what its children are about.

    Raises:
        TypeError: the class has no kind, or two; is a subject that declares
            ``causes``; states ``reason`` or ``cause`` in its body; declares
            no ``causes``; maps a reason to a cause its kind does not take;
            restates a parent's reason with another cause; carries a
            string another outcome class carries with another kind or cause,
            or without naming one of its carriers in ``same_fact_as``; states
            another title or level for a reason than its parent or another
            carrier states (``_check_the_same``); or, as a subject, states a
            title or a level; declares ``titles`` that miss a reason or
            stand behind another title, or the same of levels
            (``_check_the_rows``); is a notice that declares no level, or
            states one that is not a ``NoticeLevel``; or is another kind
            and states one (``_check_the_level``).
    """
    kinds = _kinds_of(cls)
    if kinds == [cls]:
        return
    if not kinds:
        if not issubclass(cls, _Umbrella):
            raise TypeError(f'{cls.__name__} has no kind: mix in Refusal, Notice, Quiet or Fault')
        facts = ('causes', *(name for pair in _DECLARED_FACTS for name in pair))
        stated = [name for name in facts if name in vars(cls)]
        if stated:
            raise TypeError(
                f'{cls.__name__} is a subject and is never raised, yet states '
                f'{" and ".join(stated)}: its children declare the reasons, titles and levels, '
                'each under its kind'
            )
        return
    if len(kinds) > 1:
        raise TypeError(
            f'{cls.__name__} is of two kinds, {" and ".join(k.__name__ for k in kinds)}: '
            'an outcome is one of them'
        )
    kind = kinds[0]
    stated = [name for name in ('reason', 'cause') if name in vars(cls)]
    if stated:
        raise TypeError(
            f'{cls.__name__} states {" and ".join(stated)} in its body: declare its reasons '
            'as causes, each mapped to its cause, and set the reason where it is raised'
        )
    causes = getattr(cls, 'causes', None)
    if not isinstance(causes, Mapping) or not causes:
        raise TypeError(
            f'{cls.__name__} declares no reasons: state causes, each reason mapped to its '
            'RefusalCause, or to None where its kind has none'
        )
    needed = kind._needs_cause
    for reason, cause in causes.items():
        takes = (
            isinstance(cause, RefusalCause)
            if needed
            else cause is None
            if needed is False
            else cause is None or isinstance(cause, RefusalCause)
        )
        if not isinstance(reason, str) or not takes:
            raise TypeError(
                f'{cls.__name__} maps {reason!r} to {cause!r}, which a {kind.__name__} '
                'does not take'
            )
    for single, plural in _DECLARED_FACTS:
        _check_the_rows(cls, causes, single, plural)
    _check_the_level(cls, causes, kind)
    own = vars(cls).get('causes', {})
    for reason in causes:
        parent = next((a for a in cls.__mro__[1:] if reason in vars(a).get('causes', {})), None)
        if parent is not None:
            # The parent's row was checked where the parent was defined; an
            # inherited reason has the parent's cause by inheritance.
            if reason in own and vars(parent)['causes'][reason] != own[reason]:
                raise TypeError(
                    f'{cls.__name__} carries {reason!r} as {own[reason]}, and its parent '
                    f'{parent.__name__} as {vars(parent)["causes"][reason]}: a subclass carries '
                    "its parent's reasons as they are -- name the fact apart"
                )
            _check_the_same(cls, reason, parent)
            continue
        carriers = _carriers(reason, cls)
        for other in carriers:
            other_kind = _kinds_of(other)[0]
            if other_kind is not kind or other.causes[reason] != own[reason]:
                raise TypeError(
                    f'{cls.__name__} carries {reason!r} as a {kind.__name__} '
                    f'({own[reason]}), and {other.__name__} as a {other_kind.__name__} '
                    f'({other.causes[reason]}): one string, one meaning -- name each fact apart'
                )
        if carriers and not any(reason in getattr(c, 'causes', ()) for c in cls.same_fact_as):
            raise TypeError(
                f'{cls.__name__} carries {reason!r}, which '
                f'{", ".join(sorted(c.__name__ for c in carriers))} carries: name one in '
                'same_fact_as if it is the same fact, or name the fact apart'
            )
        for other in carriers:
            _check_the_same(cls, reason, other)


def _check_the_rows(
    cls: type[LumascopeError], causes: Mapping[str, object], single: str, plural: str
) -> None:
    """Refuse a class whose fact is a property, or whose table lacks a reason or stands behind the fact.

    ``single`` names the fact (``title``) and ``plural`` its table keyed by
    reason (``titles``).

    Raises:
        TypeError: the class's fact is a property, read from the instance;
            a reason in ``causes`` has no row in the table; or the fact
            stated in the class or inherited from a parent stands in front
            of the root's read of the table.
    """
    owner = next(a for a in cls.__mro__ if single in vars(a))
    if isinstance(vars(owner)[single], property):
        raise TypeError(
            f"{cls.__name__} states its {single} as a property: a {single} is the type's -- "
            f'state {single}, or {plural} keyed by reason'
        )
    rows = getattr(cls, plural, None)
    if rows is None:
        return
    missing = sorted(reason for reason in causes if reason not in rows)
    if missing:
        raise TypeError(f'{cls.__name__} declares {plural} with no row for {", ".join(missing)}')
    if owner is not LumascopeError:
        raise TypeError(
            f'{cls.__name__} declares {plural}, but its {single} is {owner.__name__}.{single}: '
            f'a class with {plural} states no {single}, and inherits none'
        )


def _check_the_level(cls: type[LumascopeError], causes: Mapping[str, object], kind: type) -> None:
    """Refuse a notice that declares no level or one that is no ``NoticeLevel``, and a level on any other kind.

    Raises:
        TypeError: ``cls`` is a notice whose reasons do not each have a
            ``NoticeLevel``; or it is of another kind and states
            ``notice_level`` or ``notice_levels``.
    """
    if not getattr(kind, '_needs_level', False):
        stated = [
            name
            for name in ('notice_level', 'notice_levels')
            if any(name in vars(a) for a in cls.__mro__ if a is not LumascopeError)
        ]
        if stated:
            raise TypeError(
                f'{cls.__name__} is a {kind.__name__} and states {" and ".join(stated)}: '
                'only a notice has a level'
            )
        return
    unlevelled = sorted(
        reason
        for reason in causes
        if not isinstance(_stated(cls, reason, 'notice_level', 'notice_levels'), NoticeLevel)
    )
    if unlevelled:
        raise TypeError(
            f'{cls.__name__} is a notice with no NoticeLevel for {", ".join(unlevelled)}: '
            'state notice_level, or notice_levels keyed by reason'
        )


def _stated(cls: type, reason: str, single: str, plural: str) -> object | None:
    """What ``cls`` states of a fact for ``reason``: its one value, else its reason's row, else None."""
    stated = vars(next(a for a in cls.__mro__ if single in vars(a)))[single]
    if not isinstance(stated, _Declared):
        return stated
    return (getattr(cls, plural, None) or {}).get(reason)


def _check_the_same(cls: type, reason: str, other: type) -> None:
    """Refuse ``cls`` stating another title or level than ``other`` for a reason both carry.

    A class that states no value of a fact is not compared on it: it has
    none to disagree with.

    Raises:
        TypeError: both state a title, or a level, for ``reason``, and they
            differ.
    """
    for single, plural in _DECLARED_FACTS:
        mine, theirs = _stated(cls, reason, single, plural), _stated(other, reason, single, plural)
        if mine is not None and theirs is not None and mine != theirs:
            raise TypeError(
                f'{cls.__name__} states {single} {mine!r} for {reason!r}, and {other.__name__} '
                f'{theirs!r}: a reason carried as one fact has one {single} -- read '
                f"{other.__name__}'s"
            )


def defined_classes() -> list[type[LumascopeError]]:
    """Every class below the root that Python holds and whose definition passed its check."""
    found, seen, pending = [], set(), [LumascopeError]
    while pending:
        for sub in pending.pop().__subclasses__():
            if sub in seen or not vars(sub).get('_defined'):
                continue
            seen.add(sub)
            pending.append(sub)
            found.append(sub)
    return found


def _carriers(reason: str, cls: type) -> list[type]:
    """Every other defined outcome class whose own ``causes`` holds ``reason``, ``cls``'s ancestors aside."""
    return [
        sub
        for carried in _CARRIERS.get(reason, ())
        if (sub := carried()) is not None and sub not in cls.__mro__
    ]


# A failure that is LumaViewPro's own, never the scope's or the person's: the
# log holds its cause for us, and a support report carries the log to us. It
# names no menu, since a REST or headless caller reads the same words.
INTERNAL_FAULT_SENTENCE = (
    'LumaViewPro hit an internal fault. Please send a support report so it can be fixed.'
)


class Fault(LumascopeError):  # noqa: N818 -- a kind of outcome, not an error
    """Something was attempted and failed.

    A fault's words are a developer's unless its type says they are written
    for the person: the reporter then shows them, and otherwise shows its
    type's one sentence of what failed and what to do, and keeps the words
    in the log. Its reasons map to no cause: a fault answers 500 whatever
    was asked.
    """

    # True when the class writes its message for the person who will read
    # it. Declared, never defaulted here: a default on this mixin would sit
    # ahead of a value a fault inherits from its subject's class, and hide
    # it. Unset reads as False.
    words_for_person: ClassVar[bool]
    # What a person reads for a fault whose message is a developer's: what
    # failed and what they can do, the same for every raise of the type.
    # Declared, never defaulted, for the same reason; a production fault
    # declares one or the other (tests/guards/test_every_fault_has_words_for_a_person.py).
    person_words: ClassVar[str]
    _needs_cause = False


class _Umbrella(LumascopeError):  # noqa: N818 -- a mixin on the root, not an error
    """A subject several outcomes share, caught by name and never raised itself.

    ``except ConfigError`` catches every configuration outcome, whatever its
    kind; a raise of the subject alone would have no kind, reason or title
    to answer with, so constructing an umbrella itself is refused. Its
    children -- each a refusal, a notice, a quiet outcome or a fault -- are
    constructed as before.

    Refused in ``__init__``, not ``__new__``: a ``__new__`` here would hand a
    ``TimeoutError`` child's arguments to ``OSError``, which reads two of
    them as an errno and its words in place of the child's message.
    """

    def __init__(self, *args, **kwargs):
        self._refuse_if_bare()
        super().__init__(*args, **kwargs)

    def _refuse_if_bare(self) -> None:
        """Refuse the umbrella itself; asked first by an umbrella whose words read a child's table."""
        if _Umbrella in type(self).__bases__:
            raise TypeError(
                f'{type(self).__name__} names a subject and is never raised: raise the child '
                'that says what happened'
            )
