# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The reasons a run is refused with, read from the source that raises them.

One reader for both of its censuses: the module-wide one that holds
``ProtocolRunRefusedError``'s table to every raise
(``tests/test_run_refusal_contract.py``), and the one that holds a run
start's published reasons to what ``prepare`` reaches
(``tests/guards/test_a_run_start_names_what_prepare_refuses.py``).

A reason is the ``reason`` keyword of a ``_refuse*`` funnel, a ``_refusal*``
builder, or a ``ProtocolRunRefusedError`` or ``RunCheckFailedError`` built
directly. A literal is read as it is. A funnel handing on its own parameter
is skipped: its callers' literals are read instead. A judge's answer handed
on (``reason=no_room.reason``) is the reasons the judge's record admits, and
an interlock's entry in ``REFUSED_BEFORE_MOTION`` the table's values.
Anything else is unread, and fails the census that meets it.
"""

from __future__ import annotations

import ast
import typing


def _judges() -> dict[str, set[str]]:
    """Each judge whose answer a refusal hands on, to the reasons its record admits."""
    from _lumascope.modules.common_utils import NoRoomToStart
    from _lumascope.modules.sequenced_capture_runner import FilesStillWriting

    return {
        judge: set(typing.get_args(typing.get_type_hints(record)['reason']))
        for judge, record in (
            ('room_to_start', NoRoomToStart),
            ('files_still_writing', FilesStillWriting),
        )
    }


class RunRefusalReasons(ast.NodeVisitor):
    """The run refusal reasons built under the node it visits, into ``raised``; each it cannot read, into ``unread``."""

    def __init__(self, rel_path: str, raised: set[str], unread: list[str]):
        from _lumascope.lib.stage_interlock import REFUSED_BEFORE_MOTION

        self.rel_path = rel_path
        self.raised = raised
        self.unread = unread
        self.judges = _judges()
        self.before_motion = set(REFUSED_BEFORE_MOTION.values())
        self.params: list[set[str]] = [set()]
        self.answers: list[dict[str, set[str]]] = [{}]

    def _visit_def(self, node):
        args = node.args
        self.params.append({a.arg for a in args.posonlyargs + args.args + args.kwonlyargs})
        # The names this function binds to a judge's answer.
        answers = {}
        for sub in ast.walk(node):
            if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call):
                func = sub.value.func
                judge = getattr(func, 'attr', None) or getattr(func, 'id', None)
                if judge in self.judges:
                    for target in sub.targets:
                        if isinstance(target, ast.Name):
                            answers[target.id] = self.judges[judge]
        self.answers.append(answers)
        self.generic_visit(node)
        self.answers.pop()
        self.params.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = _visit_def

    def visit_Call(self, node):
        callee = getattr(node.func, 'attr', None) or getattr(node.func, 'id', None)
        # Any _refuse* funnel or _refusal* builder, not one exact spelling: a
        # second refusal site naming its funnel for what it refuses would
        # otherwise be invisible to the census, which is the drift it stops.
        is_funnel = callee is not None and callee.startswith('_refus')
        if is_funnel or callee in ('ProtocolRunRefusedError', 'RunCheckFailedError'):
            for kw in node.keywords:
                if kw.arg == 'reason':
                    self._read(node, kw.value)
        self.generic_visit(node)

    def _read(self, node, value):
        handed_on = (
            isinstance(value, ast.Attribute)
            and value.attr == 'reason'
            and isinstance(value.value, ast.Name)
            and value.value.id in self.answers[-1]
        )
        by_interlock = (
            isinstance(value, ast.Subscript)
            and isinstance(value.value, ast.Name)
            and value.value.id == 'REFUSED_BEFORE_MOTION'
        )
        if isinstance(value, ast.Constant):
            self.raised.add(value.value)
        elif by_interlock:
            self.raised.update(self.before_motion)
        elif handed_on:
            self.raised.update(self.answers[-1][value.value.id])
        elif not (isinstance(value, ast.Name) and value.id in self.params[-1]):
            self.unread.append(f'{self.rel_path}:{node.lineno} reason={ast.unparse(value)}')


def reasons_in(rel_path: str, node: ast.AST) -> tuple[set[str], list[str]]:
    """The run refusal reasons built under ``node``, and each it builds that cannot be read."""
    raised: set[str] = set()
    unread: list[str] = []
    RunRefusalReasons(rel_path, raised, unread).visit(node)
    return raised, unread
