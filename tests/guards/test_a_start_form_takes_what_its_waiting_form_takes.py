# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A start form takes what its waiting form takes, with the same defaults.

"x waits, start_x returns an Operation": a caller moving from one form to
the other changes the name and the wait, never the arguments. A start form
whose parameters drifted from its waiting form's (one added to one form
only, a default changed on one) reads as the same call and is not. A
protocol runner's ``run_x`` also takes ``timeout_s``, its own wait's bound,
which a start form has no use for.

A static read of the marks: no session.
"""

from __future__ import annotations

import inspect

from _lumascope.modules.wire_encoding import project_classes
from tests.api_reference import member_function
from tests.marked_set import Marked, marked_set

# What only a run_x takes: the bound of its own wait.
_THE_WAITS_OWN = 'timeout_s'


def _pairs(marked: dict[str, Marked]) -> list[tuple[str, str]]:
    """``(waiting form, start form)`` for every marked ``start_x`` with a marked ``x`` or ``run_x``."""
    pairs = []
    for name, entry in sorted(marked.items()):
        owner, _, member = name.rpartition('.')
        if entry.field or not member.startswith('start_'):
            continue
        action = member.removeprefix('start_')
        pairs.extend(
            (waiting, name)
            for waiting in (f'{owner}.{action}', f'{owner}.run_{action}')
            if waiting in marked and not marked[waiting].field
        )
    return pairs


def _parameters(entry: Marked, *, drop: str | None = None) -> list[tuple[str, object, object]]:
    function = member_function(entry.value)
    return [
        (p.name, p.kind, p.default)
        for p in inspect.signature(function).parameters.values()
        if p.name != drop
    ]


def test_every_start_form_takes_its_waiting_forms_parameters():
    marked = marked_set(project_classes())
    pairs = _pairs(marked)
    # The walk finds the pairs it is about, so an empty answer is the
    # signatures', not an empty walk's.
    assert ('MotionAPI.move_z', 'MotionAPI.start_move_z') in pairs
    assert ('ProtocolRunner.run_protocol', 'ProtocolRunner.start_protocol') in pairs
    differ = []
    for waiting, start in pairs:
        drop = _THE_WAITS_OWN if waiting.rpartition('.')[2].startswith('run_') else None
        takes = _parameters(marked[waiting], drop=drop)
        starts = _parameters(marked[start])
        if takes != starts:
            differ.append(f'{start} takes {starts}\n  {waiting} takes {takes}')
    assert differ == [], 'give the two forms one signature:\n' + '\n'.join(differ)
