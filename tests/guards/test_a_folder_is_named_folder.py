# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A published name for a folder says folder, not dir or root.

One folder was spelled three ways: ``BuildResult.output_root`` beside
``EnhanceResult.output_folder`` for the same thing, ``Protocol.capture_root``
beside the live folder, so a caller reading one could not guess the other.
This guard reads every name the reference publishes -- a class's members and
fields, a module's functions, and every argument of each -- and fails on one
ending ``_dir`` or ``_root``, or named ``root``. Three words froze as they
shipped, each on hundreds of sites that mislead nobody: ``output_dir``,
``run_dir`` and ``parent_dir``. What it reads is the suffix, so a folder
named ``_path`` (a ``FilePath`` that may be a folder) is beyond it.
"""

from __future__ import annotations

import inspect

import pytest

from _lumascope.modules import wire_encoding
from tests.api_reference import declared, member_function
from tests.ast_seams import Words
from tests.marked_set import Marked, declared_classes, marked_set

# Frozen at the API freeze cleanup's D7: hundreds of sites each, read by no
# one as anything but a folder.
FROZEN = Words({'output_dir', 'run_dir', 'parent_dir'})

# Names whose absence would mean the walk lost its way: a member, a field
# and an argument, each a folder.
NOT_VACUOUS = {
    'ScopeSession.make_logs_zip(output_dir)',
    'EnhanceResult.output_folder',
    'ScopeSession.live_folder_path',
}


def misnamed(name: str) -> bool:
    """Whether *name* names a folder ``dir`` or ``root`` and is not one of the frozen three."""
    bare = name.strip('_')
    return bare not in FROZEN and (
        bare.endswith('_dir') or bare.endswith('_root') or bare == 'root'
    )


@pytest.fixture(scope='module')
def published_items() -> list[Marked]:
    universe = declared_classes()
    sections = declared(marked_set(universe), universe, wire_encoding.project_aliases())
    owners = sections.classes + sections.modules + list(sections.outcome_owners.values())
    return [item for owner in owners for item in owner.items]


def _names(item: Marked) -> list[tuple[str, str]]:
    """``(where, name)`` for the item's own name and each argument it takes."""
    where = f'{item.owner_name}.{item.member}'
    names = [(where, item.member)]
    function = None if item.field else member_function(item.value)
    if function is not None:
        names += [
            (f'{where}({p})', p) for p in inspect.signature(function).parameters if p != 'self'
        ]
    return names


def test_the_rule_reads_the_suffix():
    assert misnamed('output_root')
    assert misnamed('capture_root')
    assert misnamed('root')
    assert misnamed('recording_dir')
    assert not misnamed('output_dir')
    assert not misnamed('run_dir')
    assert not misnamed('parent_dir')
    assert not misnamed('output_folder')
    assert not misnamed('installation_path')
    assert not misnamed('directory_count')


def test_every_published_folder_is_named_folder(published_items):
    names = [pair for item in published_items for pair in _names(item)]
    wheres = {where for where, _ in names}
    assert not NOT_VACUOUS - wheres, NOT_VACUOUS - wheres
    offenders = sorted(where for where, name in names if misnamed(name))
    assert not offenders, (
        'A published name for a folder says folder (output_folder, not output_root); '
        f'{len(offenders)} do not:\n  ' + '\n  '.join(offenders)
    )
