# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The API's class and alias tables are built once a process, and each caller gets its own copy.

A REST server's build asks for the tables dozens of times, and each build
walked every module under ``_lumascope.modules`` and the closure of their
annotations again: seconds of the window's hold at a REST start on the
bench PC. Every module is imported by the first build and none is added
after it, so the tables are built once; a class put on a module after
that is not walked in, which is how a later build shows it was not made.
"""

from __future__ import annotations

from _lumascope.modules import wire_encoding


class _AddedAfterTheBuild:
    pass


def test_the_tables_are_built_once_and_each_caller_gets_its_own_copy(monkeypatch):
    classes = wire_encoding.project_classes()
    aliases = wire_encoding.project_aliases()
    type_aliases = wire_encoding.project_type_aliases()

    _AddedAfterTheBuild.__module__ = wire_encoding.__name__
    monkeypatch.setattr(wire_encoding, '_AddedAfterTheBuild', _AddedAfterTheBuild, raising=False)
    classes['ChangedByOneCaller'] = object
    aliases['ChangedByOneCaller'] = 'object'
    type_aliases.clear()

    again = wire_encoding.project_classes()
    assert '_AddedAfterTheBuild' not in again
    assert 'ChangedByOneCaller' not in again
    assert {name: cls for name, cls in classes.items() if name != 'ChangedByOneCaller'} == again
    assert 'ChangedByOneCaller' not in wire_encoding.project_aliases()
    assert wire_encoding.project_type_aliases(), 'a caller emptied the shared alias table'
