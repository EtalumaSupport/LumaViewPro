# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The status listeners are told by the claim alone.

Two threads can tell at once, and a listener that keeps the status it read
may be left with the older one; ``ActivityClaim.announce`` counts its tells
and makes one more when two have overlapped. A tell made straight through
``ScopeSession.notify_run_state`` is not counted, so nothing puts right what
it leaves behind.
"""

import ast

from tests.ast_seams import parse_module, tracked_files


def _is_the_tell(node):
    return isinstance(node, ast.Attribute) and node.attr == 'notify_run_state'


def test_the_session_hands_its_tell_to_the_claim_and_nothing_else_makes_it():
    uses = [
        (path, ast.unparse(node))
        for path in tracked_files(['src/_lumascope'])
        for node in ast.walk(parse_module(path))
        if (isinstance(node, ast.keyword) and _is_the_tell(node.value))
        or (isinstance(node, ast.Call) and _is_the_tell(node.func))
    ]
    assert [what for _path, what in uses] == ['on_transition=self.notify_run_state'], (
        f'announce through the claim instead of telling the listeners directly: {uses}'
    )
