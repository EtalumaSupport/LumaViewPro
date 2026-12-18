# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A published name holding ``max`` or ``min`` as a word has it first.

One limit was spelled two ways: ``max_exposure_ms`` on the auto-gain arm and
the scope model, ``exposure_max_ms`` on the camera's limit records, both
crossing the wire, so a caller reading one could not guess the other. Each
drift was found by reading, after it shipped (``safe_max_z_um`` was added
after two audits had named the rule). This guard reads every name the
reference publishes -- a class's members and fields, a module's functions,
and every argument of each -- and fails on one whose ``max`` or ``min`` word
is not its first. A setting path is not a name it reads: the paths froze
with their shipped spellings.
"""

from __future__ import annotations

import inspect

import pytest

from _lumascope.modules import wire_encoding
from tests.api_reference import declared, member_function
from tests.ast_seams import Words
from tests.marked_set import Marked, declared_classes, marked_set

LIMIT_WORDS = Words({'max', 'min'})

# Names whose absence would mean the walk lost its way: a member, a field
# leading with its limit word, and an argument.
NOT_VACUOUS = {'MotionAPI.axis_limits', 'AxisLimits.max_um', 'MotionAPI.move_z(z_um)'}


def misplaced(name: str) -> bool:
    """Whether *name* holds ``max`` or ``min`` as a word anywhere but first."""
    words = name.strip('_').split('_')
    return any(word in LIMIT_WORDS for word in words[1:])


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


def test_the_rule_reads_words_not_letters():
    assert misplaced('exposure_max_ms')
    assert misplaced('safe_max_z_um')
    assert misplaced('ceiling_min')
    assert not misplaced('max_exposure_ms')
    assert not misplaced('min')
    assert not misplaced('minimum_brightness')
    assert not misplaced('admin_timeout_s')


def test_every_published_limit_leads_with_its_word(published_items):
    names = [pair for item in published_items for pair in _names(item)]
    wheres = {where for where, _ in names}
    assert not NOT_VACUOUS - wheres, NOT_VACUOUS - wheres
    offenders = sorted(where for where, name in names if misplaced(name))
    assert not offenders, (
        'A published name holding max or min as a word has it first '
        f'(max_exposure_ms, not exposure_max_ms); {len(offenders)} do not:\n  '
        + '\n  '.join(offenders)
    )
