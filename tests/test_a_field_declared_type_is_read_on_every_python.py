# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A record's field is read as declared on every supported Python, 3.14 included.

``wire_encoding.field_text`` is how the wire learns a record's field types:
REST's routes, its answer schemas and the API reference all read through it.
On Python 3.14 a class's annotations are no longer in its namespace when its
module lacks ``from __future__ import annotations``, nor for a
``NamedTuple``, and a read from the namespace found every such field
undeclared: REST did not import. This module has no future import on
purpose, so its classes are the case that broke.
"""

import typing

from _lumascope.modules import wire_encoding


class _Base:
    inherited: int


class _Record(_Base):
    own: str


class _Pair(typing.NamedTuple):
    left: float


def test_a_field_is_read_as_declared_on_its_class_its_base_and_a_named_tuple():
    assert [
        wire_encoding.field_text(_Record, 'own'),
        wire_encoding.field_text(_Record, 'inherited'),
        wire_encoding.field_text(_Pair, 'left'),
        wire_encoding.field_text(_Record, 'undeclared'),
    ] == ['str', 'int', 'float', None]
