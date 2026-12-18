# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A published ``run_`` member is a protocol runner's run, waited for.

A member's name says how it returns: ``start_x`` starts the work and
returns its operation, a bare ``x`` is the same work waited for, and
``run_x`` is a ``ProtocolRunner`` run waited for. The waiting-form guard
(``test_a_long_action_has_one_form_on_the_wire.py``) reads the first two;
this guard reads the third, so a waiting form named ``run_`` anywhere else
(the session's ``run_startup_motion`` was one) fails the build instead of
being found by reading. A property or a field whose name starts ``run_``
(``ControlsLock.run_lockout``, ``RunEvents.run_ended``) is a word about a
run, not a call, and is not read. Engineering members are not published
(``tests.api_reference.declared`` leaves them out), so their names are not
judged here.
"""

from __future__ import annotations

import inspect

import pytest

from _lumascope.modules import wire_encoding
from tests.api_reference import declared, member_function
from tests.marked_set import Marked, declared_classes, marked_set

RUN = 'run_'
RUNNER = 'ProtocolRunner'

# A run this guard must find, so its empty answer is the names', not an empty walk's.
NOT_VACUOUS = {'ProtocolRunner.run_protocol'}


@pytest.fixture(scope='module')
def published_calls() -> list[Marked]:
    """Every published member that is called: not a field, not a property."""
    universe = declared_classes()
    sections = declared(marked_set(universe), universe, wire_encoding.project_aliases())
    owners = sections.classes + sections.modules + list(sections.outcome_owners.values())
    return [
        item
        for owner in owners
        for item in owner.items
        if not item.field
        and not isinstance(item.value, property)
        and member_function(item.value) is not None
    ]


def misnamed(item: Marked) -> bool:
    """Whether *item* is named ``run_`` without being a protocol runner's member."""
    return item.member.startswith(RUN) and item.owner_name != RUNNER


def test_every_published_run_member_is_a_protocol_run(published_calls):
    found = {f'{item.owner_name}.{item.member}' for item in published_calls}
    assert not NOT_VACUOUS - found, NOT_VACUOUS - found
    offenders = sorted(
        f'{item.owner_name}.{item.member}' for item in published_calls if misnamed(item)
    )
    assert not offenders, (
        'A published run_ member is a ProtocolRunner run; a waiting form elsewhere '
        f'is a bare verb (startup_motion, not run_startup_motion). {len(offenders)} are not:\n  '
        + '\n  '.join(offenders)
    )


def test_the_walk_leaves_out_a_property_named_for_a_run(published_calls):
    # The property the rule would wrongly read is published, and the walk
    # does not hand it over.
    lockout = vars(wire_encoding.project_classes()['ControlsLock'])['run_lockout']
    assert isinstance(lockout, property) and inspect.isfunction(lockout.fget)
    assert 'ControlsLock.run_lockout' not in {
        f'{item.owner_name}.{item.member}' for item in published_calls
    }
