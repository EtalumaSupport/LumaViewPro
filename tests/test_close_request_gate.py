# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's close: the GUI asks and shows; the Session closes.

The window's X asks, naming what ``session.live_work`` lists, and then runs
the session's shutdown as its own request. The GUI does not stop a run or a
recording, wait for one, or decide what is still draining: the Session's
close does each, the same for every host. Two invariants hold the Qt
window's close there (``qt/host.py`` ``QtHost``): the server refuses calls
before control is taken back, and nothing in the close stops or waits for a
run or a recording. Both are structural, so the structure is what gets
parsed.
"""

import ast

import pytest

from tests.ast_seams import parse_module


def _qt_host():
    for node in parse_module('qt/host.py').body:
        if isinstance(node, ast.ClassDef) and node.name == 'QtHost':
            return node
    pytest.fail('QtHost not found in qt/host.py (precondition)')


def _method(class_node, name):
    for node in class_node.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    pytest.fail(f'{class_node.name}.{name} not found (precondition)')


def _attrs(node):
    return {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}


def _called(method_node) -> list[str]:
    """Each call's callee, in source order."""
    calls = sorted(
        (node for node in ast.walk(method_node) if isinstance(node, ast.Call)),
        key=lambda node: (node.lineno, node.col_offset),
    )
    return [ast.unparse(node.func) for node in calls]


def test_the_close_refuses_rest_calls_before_it_takes_control_back():
    """A client's take_control landing after the take-back would hold the scope
    against the close, and refuse the close popup's Discard; the server stops
    admitting calls first."""
    calls = _called(_method(_qt_host(), '_prepare_the_close'))

    assert 'self.rest.refuse_calls' in calls, calls
    assert calls.index('self.rest.refuse_calls') < calls.index('gui_request.run_unasked'), calls


def test_the_gui_neither_ends_nor_waits_for_a_run_or_recording_at_close():
    """The Session's close stops and waits; a second copy here drifts from it."""
    decided_here = {
        'force_reset',
        'cancel_all_protocols',
        'wait_for_run_idle',
        'is_recording',
        'is_busy',
        'video_drain_busy',
        'sequenced_capture_runner',
        '_sequenced_capture_runner',
    }
    for class_node, names in (
        (
            _qt_host(),
            (
                'request_close',
                '_close',
                '_prepare_the_close',
                '_run_the_close',
                'close_what_no_close_closed',
            ),
        ),
    ):
        for name in names:
            found = _attrs(_method(class_node, name)) & decided_here
            assert not found, (
                f'{class_node.name}.{name} still decides the close itself: {sorted(found)}'
            )
        stops = [
            node.lineno
            for node in ast.walk(class_node)
            if isinstance(node, ast.Attribute)
            and node.attr == 'stop'
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == 'manual_recording'
        ]
        assert not stops, (
            f"{class_node.name} stops the recording itself; the Session's close does: {stops}"
        )
