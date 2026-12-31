# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The main loop's handler reports LVP's own raise only once the start has finished.

Its ``started`` (``LoopExceptionHandler``'s) is the one switch between the two policies:
before it, a raise no call caught is a start that failed and ends the app;
after it, the raise is reported and the app stays up. It is set once, as
the last step of the window's start (``QtHost._startup_motion_settled``, where only the telling that the start
has finished follows it), so a raise in any step
of the start still ends the app, and nothing turns it off again. A write
anywhere else, or one moved up the start, fails here.

Scanned rather than executed: a start runs a window over a scope, which
this suite does not build.
"""

from __future__ import annotations

import ast

from tests.ast_seams import find_def, gui_modules


def _writes_of_started(tree: ast.AST) -> list[ast.Assign]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Attribute) and target.attr == 'started'
            for target in node.targets
        )
    ]


def test_started_is_set_once_as_the_last_step_of_the_start():
    writes = [(rel, write) for rel, tree in gui_modules() for write in _writes_of_started(tree)]

    # The handler's own beginning, and the start's end.
    assert [(rel, ast.unparse(write)) for rel, write in writes] == [
        ('qt/dispatch.py', 'self.started = False'),
        ('qt/host.py', 'self.loop_handler.started = True'),
    ]
    start_end = find_def('qt/host.py', '_startup_motion_settled', class_name='QtHost')
    lines = [statement.lineno for statement in start_end.body]
    end = writes[-1][1].lineno
    assert end in lines, 'started is set in a branch or outside _startup_motion_settled'
    after = [
        ast.unparse(statement.value.func)
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
        else ast.unparse(statement)
        for statement in start_end.body[lines.index(end) + 1 :]
    ]
    assert set(after) <= {'self.started.set_result', 'logger.info'}, (
        'the loop handler must start reporting only after every step of the start; '
        f'these run after it: {after}'
    )
