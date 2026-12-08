# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""The reads of a client's dictionary argument, refused as the request's when they fail.

A member that takes a dictionary reads its keys; a key the client left out,
or a value of the wrong kind, used to fail wherever the value was first
used -- a ``KeyError`` from a subscript, a ``TypeError`` from ``round()`` --
often after something was built or commanded. Each read here refuses with
``ArgumentRefusedError`` naming the key's path as the client wrote it
(``input_config['channel_configs']['BF']['gain_db']``), before the member acts.
A number is asked ``refuse_unless_finite_number``. A key the member does not
read is refused only where the member names the keys it reads
(``refuse_unread_keys``): a member whose callers pass settings blocks that
carry more does not.

A leaf, like ``finite_number``: it imports nothing of the project but the
refusal and that predicate.
"""

from collections.abc import Mapping

import numpy as np

from _lumascope.lib.real_numbers import is_count
from _lumascope.modules.exceptions import ArgumentRefusedError
from _lumascope.modules.finite_number import refuse_unless_finite_number

_KINDS = {
    'bool': ('True or False', lambda v: isinstance(v, (bool, np.bool_))),
    'str': ('text', lambda v: isinstance(v, str)),
    'dict': ('a dictionary', lambda v: isinstance(v, Mapping)),
    'list': ('a list', lambda v: isinstance(v, (list, tuple))),
    # The settings store's count rule: 2.0 is a whole number, 2.5 is not.
    'whole': ('a whole number', is_count),
}


def key_path(argument: str, key: object) -> str:
    """The path of ``key`` inside ``argument``, as the client wrote it."""
    return f'{argument}[{key!r}]'


def required(mapping: Mapping, key: str, argument: str) -> object:
    """The value of ``key`` in ``mapping``, the dictionary named ``argument``.

    Raises:
        ArgumentRefusedError: ``'missing_key'``, naming the key's path.
    """
    if key not in mapping:
        raise ArgumentRefusedError('missing_key', argument=key_path(argument, key), value=None)
    return mapping[key]


def refuse_unless_kind(value: object, kind: str, argument: str, *, nullable: bool = False) -> None:
    """Refuse ``value`` unless it is of ``kind``: one of ``'number'``,
    ``'whole'``, ``'bool'``, ``'str'``, ``'dict'`` or ``'list'``. A
    ``'number'`` is a finite number; ``nullable`` admits None.

    Raises:
        ArgumentRefusedError: ``'not_a_number'`` for a ``'number'``,
            ``'wrong_kind'`` for the rest, naming ``argument``.
    """
    if value is None and nullable:
        return
    if kind == 'number':
        refuse_unless_finite_number(value, argument)
        return
    words, test = _KINDS[kind]
    if not test(value):
        raise ArgumentRefusedError('wrong_kind', argument=argument, value=value, takes=words)


def refuse_unread_keys(mapping: Mapping, reads: tuple[str, ...], argument: str) -> None:
    """Refuse a key of ``mapping``, the dictionary named ``argument``, that is not one of ``reads``.

    A key the member does not read -- a typo, or a name a release retired --
    would otherwise be built without, and the caller never told.

    Raises:
        ArgumentRefusedError: ``'not_read'``, naming the key's path, its
            ``takes`` the keys the dictionary is read for.
    """
    for key, value in mapping.items():
        if key not in reads:
            raise ArgumentRefusedError(
                'not_read',
                argument=key_path(argument, key),
                value=value,
                takes='as one of ' + ', '.join(map(repr, reads)),
            )
