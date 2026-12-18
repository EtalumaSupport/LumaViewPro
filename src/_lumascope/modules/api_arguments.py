# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The ``@api`` door: an argument is refused unless it is of the type its member declares.

``api_surface.api`` wraps every marked member that takes an argument, and
the wrapper asks this module, at the member's first call, for the member's
door: its annotations resolved over every class and ``type`` alias under
``src/_lumascope/modules/``, each turned into one check. A value of the declared type
passes; a number is taken by what it means, so an ``int`` passes where a
``float`` is declared and a numpy scalar passes as the Python number it
holds, and either reaches the body converted. A ``bool`` is never a
number. Anything else is ``ArgumentTypeRefusedError``, before the body runs.

A closed set, a ``StrEnum``, is judged by membership as well
(``closed_sets``): a member or its plain string passes and reaches the body
as the member, a container of one reaches it holding members, and any
other string is ``ArgumentRefusedError`` ``'not_offered'``, offering the
set's values. A value that is no string at all is the wrong type.

Beyond that the door judges the type and nothing more: NaN is a float, so
finiteness stays ``finite_number``'s; a name's membership in an open set,
a subset a member takes, and a dictionary's contents stay the member's own.

A record a caller builds and hands to a member asks the same checks of
its own fields as it is built (``refuse_fields_of_another_type``), so a
field of another type is refused in the words an argument is. The door
does not descend into a record argument itself: it would hand the member
a copy where the record's identity matters.

Imported by the wrapper at a member's first call, not at import: resolving
an annotation needs every class under ``src/_lumascope/modules/`` loaded.
"""

from __future__ import annotations

import dataclasses
import enum
import inspect
import os
import types
import typing
from collections.abc import Callable, Iterable, Mapping

import numpy as np

from _lumascope.lib.real_numbers import is_integer_number, is_real_number
from _lumascope.modules import closed_sets, wire_encoding
from _lumascope.modules.exceptions import ArgumentTypeRefusedError

# What a check answers for a value its type does not admit. A value of its
# own, since None is one an argument can be.
_REFUSED = object()


@dataclasses.dataclass(frozen=True)
class _NotOffered:
    """What a closed set's check answers for a string outside the set: refused by membership, not type.

    ``at`` is the item's index in a container, as ``'[1]'``; '' for the
    argument itself. ``within`` is the part of the set a ``Literal`` of its
    members takes; None for the whole set.
    """

    cls: type[enum.StrEnum]
    value: object
    at: str = ''
    within: tuple[enum.StrEnum, ...] | None = None


type _Check = Callable[[object], object]
type _Door = Callable[[tuple, dict], tuple[tuple, dict]]

_namespace: dict[str, object] | None = None
# Each record class's field checks, built at its first judged build.
_field_checks: dict[type, tuple[tuple[str, _Check, str], ...]] = {}


def _names() -> dict[str, object]:
    """The names an annotation may use: every project class the API names, and every alias."""
    global _namespace
    if _namespace is None:
        _namespace = {
            **wire_encoding.project_classes(),
            **wire_encoding.project_type_aliases(),
        }
    return _namespace


def _float(value: object) -> object:
    if is_real_number(value):
        return float(value)
    return _REFUSED


def _int(value: object) -> object:
    if is_integer_number(value):
        return int(value)
    return _REFUSED


def _bool(value: object) -> object:
    if type(value) is bool:
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    return _REFUSED


def _str(value: object) -> object:
    if type(value) is str:
        return value
    if isinstance(value, str):
        return str(value)
    return _REFUSED


def _none(value: object) -> object:
    return value if value is None else _REFUSED


def _callable(value: object) -> object:
    return value if callable(value) else _REFUSED


def _instance_of(cls: type) -> _Check:
    def check(value: object) -> object:
        return value if isinstance(value, cls) else _REFUSED

    return check


def _member_of(cls: type[enum.StrEnum], within: tuple[enum.StrEnum, ...] | None = None) -> _Check:
    def check(value: object) -> object:
        if not isinstance(value, str):
            return _REFUSED
        member = closed_sets.member_of(cls, value)
        if member is None or (within is not None and member not in within):
            return _NotOffered(cls, value, within=within)
        return member

    return check


def _members_of(kind: type, cls: type[enum.StrEnum], made: type) -> _Check:
    # A string is iterable, but is one value, never a container of letters.
    def check(value: object) -> object:
        if isinstance(value, str) or not isinstance(value, kind):
            return _REFUSED
        members = []
        for index, item in enumerate(value):
            if not isinstance(item, str):
                return _REFUSED
            member = closed_sets.member_of(cls, item)
            if member is None:
                return _NotOffered(cls, item, f'[{index}]')
            members.append(member)
        return made(members)

    return check


def _any_of(arms: list[_Check]) -> _Check:
    # The first arm that admits the value converts it, so the arms keep the
    # annotation's order: in ``int | float`` an int stays an int. A string
    # outside a closed set is refused for its membership, unless another arm
    # takes it: in ``Axis | None`` 'Q' is not offered, where 3 is no type.
    def check(value: object) -> object:
        refused = _REFUSED
        for arm in arms:
            admitted = arm(value)
            if isinstance(admitted, _NotOffered):
                refused = admitted
            elif admitted is not _REFUSED:
                return admitted
        return refused

    return check


_SCALARS: dict[object, _Check] = {
    float: _float,
    int: _int,
    bool: _bool,
    str: _str,
    type(None): _none,
}
# A container is admitted by its kind; what it holds is its member's, but
# for a closed set's members, each judged and handed over in the kind the
# annotation names (an iterable as a tuple).
_ITEM_KINDS: dict[object, tuple[type, type]] = {
    tuple: (tuple, tuple),
    list: (list, list),
    frozenset: (frozenset, frozenset),
    Iterable: (Iterable, tuple),
}
_KINDS: dict[object, type] = {
    dict: Mapping,
    Mapping: Mapping,
    list: list,
    tuple: tuple,
    Iterable: Iterable,
    os.PathLike: os.PathLike,
}


def _check(hint: object) -> _Check:
    """The check for one resolved annotation.

    Raises:
        TypeError: the annotation is a form no check is written for. The
            guard over every member's door makes this a build failure, never
            a call's.
    """
    if isinstance(hint, typing.TypeAliasType):
        return _check(hint.__value__)
    if hint in _SCALARS:
        return _SCALARS[hint]
    origin = typing.get_origin(hint)
    if origin in (types.UnionType, typing.Union):
        return _any_of([_check(arm) for arm in typing.get_args(hint)])
    if hint is Callable or origin is Callable:
        return _callable
    if origin is None and _is_closed_set(hint):
        return _member_of(hint)
    if origin is typing.Literal:
        return _member_of(*_part_of_a_set(hint))
    items = typing.get_args(hint)
    if origin in _ITEM_KINDS and items and _is_closed_set(items[0]):
        kind, made = _ITEM_KINDS[origin]
        return _members_of(kind, items[0], made)
    kind = _KINDS.get(origin if origin is not None else hint)
    if kind is not None:
        return _instance_of(kind)
    if origin is None and isinstance(hint, type):
        return _instance_of(hint)
    raise TypeError(f'the @api door has no check for the annotation {hint!r}')


def _is_closed_set(hint: object) -> bool:
    return isinstance(hint, type) and issubclass(hint, enum.StrEnum)


def _part_of_a_set(hint: object) -> tuple[type[enum.StrEnum], tuple[enum.StrEnum, ...]]:
    """The set a ``Literal`` of its members is part of, and the members it takes.

    Raises:
        TypeError: the ``Literal`` holds anything but members of one closed
            set; a literal of plain values would be a closed set no class
            names, judged by no one set's refusal.
    """
    members = typing.get_args(hint)
    classes = {type(m) for m in members}
    if len(classes) != 1 or not _is_closed_set(next(iter(classes))):
        raise TypeError(f"the @api door takes a Literal only of one closed set's members: {hint!r}")
    return next(iter(classes)), members


def _declared(hint: object) -> str:
    """The annotation as a caller reads it: an alias by its name."""
    if isinstance(hint, typing.TypeAliasType):
        return hint.__name__
    if typing.get_origin(hint) in (types.UnionType, typing.Union):
        return ' | '.join(_declared(arm) for arm in typing.get_args(hint))
    if hint is type(None):
        return 'None'
    if typing.get_origin(hint) is typing.Literal:
        return wire_encoding.annotation_text(hint)
    if isinstance(hint, type) and typing.get_origin(hint) is None:
        return hint.__name__
    return repr(hint).replace('typing.', '').replace('collections.abc.', '')


def door_for(function: Callable, *, bound: bool) -> _Door:
    """The door of one member: what admits, converts or refuses each argument of a call.

    ``bound`` says the first parameter is ``self`` or ``cls``, which is not
    checked.

    Raises:
        TypeError: an annotation is a form no check is written for.
        NameError: an annotation names something no module under
            ``src/_lumascope/modules/`` defines.
    """
    hints = typing.get_type_hints(function, localns=_names())
    member = function.__qualname__
    parameters = list(inspect.signature(function).parameters.values())
    positional: list[tuple[str, _Check, str] | None] = []
    by_name: dict[str, tuple[str, _Check, str]] = {}
    for index, parameter in enumerate(parameters):
        if bound and index == 0:
            positional.append(None)
            continue
        hint = hints[parameter.name]
        entry = (parameter.name, _check(hint), _declared(hint))
        by_name[parameter.name] = entry
        if parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD:
            positional.append(entry)

    def admitted(entry: tuple[str, _Check, str], value: object) -> object:
        name, check, declared = entry
        converted = check(value)
        if isinstance(converted, _NotOffered):
            closed_sets.refuse_unless_offered(
                converted.cls, converted.value, f'{name}{converted.at}', within=converted.within
            )
        if converted is _REFUSED:
            raise ArgumentTypeRefusedError(
                member=member, argument=name, declared=declared, value=value
            )
        return converted

    def admit(args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        # More positional arguments than parameters, or a keyword the
        # member lacks, is left for the call itself to refuse as Python does.
        if len(args) > (1 if bound else 0):
            args = tuple(
                admitted(positional[i], value)
                if i < len(positional) and positional[i] is not None
                else value
                for i, value in enumerate(args)
            )
        for name, value in kwargs.items():
            entry = by_name.get(name)
            if entry is not None:
                kwargs[name] = admitted(entry, value)
        return args, kwargs

    return admit


def refuse_fields_of_another_type(record: object) -> None:
    """Refuse a dataclass record whose field holds a value of another type than it declares.

    Each field is judged by the check the door gives an argument of the
    same annotation, so a string where a bool goes is refused, not taken
    as true. Asked from the record's ``__post_init__``, before its own
    range checks compare the fields. It judges and never converts: the
    record keeps the value it was given. A closed-set field has already
    been judged by membership (``api_surface.api_fields``).

    Raises:
        ArgumentTypeRefusedError: ``'wrong_argument_type'``, its ``member``
            the record's class and its ``argument`` the field.
    """
    cls = type(record)
    checks = _field_checks.get(cls)
    if checks is None:
        hints = typing.get_type_hints(cls, localns=_names())
        checks = tuple(
            (field.name, _check(hints[field.name]), _declared(hints[field.name]))
            for field in dataclasses.fields(cls)
        )
        _field_checks[cls] = checks
    for name, check, declared in checks:
        value = getattr(record, name)
        if check(value) is _REFUSED:
            raise ArgumentTypeRefusedError(
                member=cls.__name__, argument=name, declared=declared, value=value
            )
