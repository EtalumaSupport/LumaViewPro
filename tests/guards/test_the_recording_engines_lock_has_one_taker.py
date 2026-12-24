# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The recording engine takes its lock in one place, which tells no listener under it.

A listener told of a recording's edge may stop that recording, which takes
the engine's lock. ``VideoRecordingEngine._holding`` pairs the lock with the
claim's ``telling_after``, so what a hold announces is told once the lock is
let go; a hold that took the lock by itself would tell under it, and the
start or stop that announced would never return.
"""

import ast

from tests.ast_seams import parse_module

_ENGINE = 'src/_lumascope/modules/video_recording.py'
_MADE_IN = '__init__'
_TAKEN_IN = '_holding'


def test_the_engines_lock_is_taken_only_by_its_holding_method():
    [engine] = [
        node
        for node in parse_module(_ENGINE).body
        if isinstance(node, ast.ClassDef) and node.name == 'VideoRecordingEngine'
    ]
    uses = {
        method.name: [
            node.lineno
            for node in ast.walk(method)
            if isinstance(node, ast.Attribute) and node.attr == '_lock'
        ]
        for method in engine.body
        if isinstance(method, ast.FunctionDef)
    }
    taken = {name: lines for name, lines in uses.items() if lines and name != _MADE_IN}
    assert list(taken) == [_TAKEN_IN], (
        f"the engine's lock is taken only in {_TAKEN_IN}, which tells no listener under it; "
        f'method and lines: {taken}'
    )
