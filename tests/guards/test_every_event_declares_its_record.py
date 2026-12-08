# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every event declares its published record, and its callback is handed that record.

A listener's payload was named only in its docstring -- ``(axis, position,
state)``, ``(scan_index, scans_remaining, period_s)`` -- so a host that
carries an event elsewhere (the REST server's stream) had to keep its own
table of each signature, a second store that drifts. Each event now
declares a published record where it is delivered (``_lumascope.modules.api_surface``):
a listener member as ``@api(event=Record)``, a ``RunEvents`` field as
``event_metadata(Record)``. This guard holds every marked ``add_*_listener`` member
and every ``RunEvents`` field to a declaration, and each callback to one
parameter, that record: a callback handed its arguments spread could not
be handed a field the record gains later. The one callback handed nothing
is the status edge (``ZERO_ARGUMENT_EDGES``): the edge is told on the
thread making the transition, which must not wait for the camera's answer
that a ``Status`` holds, so the listener reads ``status`` itself. Its
subject is a class's members: a listener is added to the object whose
events it hears, never to a module.

Annotations are compared as source text, normalized, as
``test_the_api_is_declared`` reads them: no session, no ``get_type_hints``.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect

import pytest

from _lumascope.modules import wire_encoding
from _lumascope.modules.api_surface import event_of, field_event, fields_of, mark_of
from tests.ast_seams import MemberNames

# Declarations whose absence would mean the walk lost its way.
NOT_VACUOUS = {'MotionAPI.add_position_listener', 'RunEvents.scan_started'}

# The callbacks handed no record, each with why. The status edge is told on
# the thread making the transition, and a Status holds the camera's answer,
# which a grab stop can hold for as long as the camera takes to stop.
ZERO_ARGUMENT_EDGES = {'ScopeSession.add_status_listener'}

# The fields of RunEvents that say how its handlers are delivered, not an event.
NOT_HANDLERS = MemberNames('src/_lumascope/modules/run_events.py', {'on_ui_thread'})


@pytest.fixture(scope='module')
def universe() -> dict[str, type]:
    return wire_encoding.project_classes()


def _norm(text: str) -> str:
    """An annotation's text, with string forward references unwrapped."""
    node = ast.parse(text, mode='eval').body
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return _norm(node.value)
    return ast.unparse(node)


def _callback_arguments(text: str) -> list[str] | None:
    """The argument types of the ``Callable`` an annotation holds, ``X | None`` allowed."""
    node = ast.parse(_norm(text), mode='eval').body
    if isinstance(node, ast.BinOp):
        sides = [node.left, node.right]
        node = next(s for s in sides if not (isinstance(s, ast.Constant) and s.value is None))
    if not (isinstance(node, ast.Subscript) and ast.unparse(node.value).endswith('Callable')):
        return None
    arguments = node.slice.elts[0]
    return [_norm(ast.unparse(a)) for a in arguments.elts]


def _events(universe):
    """``(where, declared record, callback annotation text)`` for every event."""
    events = []
    for cname, cls in sorted(universe.items()):
        for member, value in vars(cls).items():
            if not (member.startswith('add_') and member.endswith('_listener')):
                continue
            if mark_of(value) is None:
                continue
            function = getattr(value, '__func__', value)
            parameters = [
                p for p in inspect.signature(function).parameters.values() if p.name != 'self'
            ]
            annotation = function.__annotations__.get(parameters[0].name)
            text = (
                annotation if isinstance(annotation, str) else inspect.formatannotation(annotation)
            )
            events.append((f'{cname}.{member}', event_of(value), text))
    from _lumascope.modules.run_events import RunEvents

    for field in dataclasses.fields(RunEvents):
        if field.name in NOT_HANDLERS:
            continue
        text = field.type if isinstance(field.type, str) else inspect.formatannotation(field.type)
        events.append((f'RunEvents.{field.name}', field_event(RunEvents, field.name), text))
    return events


def test_every_run_events_field_but_the_delivery_is_a_handler():
    from _lumascope.modules.run_events import RunEvents

    not_callables = {
        field.name
        for field in dataclasses.fields(RunEvents)
        if _callback_arguments(
            field.type if isinstance(field.type, str) else inspect.formatannotation(field.type)
        )
        is None
    }
    assert not_callables == NOT_HANDLERS


def test_every_event_declares_a_published_record(universe):
    events = _events(universe)
    assert {where for where, _, _ in events} >= NOT_VACUOUS
    undeclared = [where for where, record, _ in events if record is None]
    unpublished = [
        f'{where}: {record.__name__}'
        for where, record, _ in events
        if record is not None and not fields_of(record)
    ]
    assert not (undeclared or unpublished), (
        'Every event declares the published record of its payload, where it is delivered:\n'
        f'  no record declared: {undeclared}\n'
        f'  record without @api_fields: {unpublished}'
    )


def test_each_callback_is_handed_its_record(universe):
    events = _events(universe)
    assert {where for where, _, _ in events} >= ZERO_ARGUMENT_EDGES
    mismatched = []
    for where, record, text in events:
        if record is None:
            continue
        arguments = _callback_arguments(text)
        assert arguments is not None, f'{where}: {text} is not a callback'
        expected = [] if where in ZERO_ARGUMENT_EDGES else [record.__name__]
        # An evaluated annotation is formatted with its module's path.
        if [a.rsplit('.', 1)[-1] for a in arguments] != expected:
            mismatched.append(f'{where}: callback {arguments}, declared {record.__name__}')
    assert not mismatched, (
        "An event's callback takes one parameter, the record its mark declares:\n  "
        + '\n  '.join(mismatched)
    )
