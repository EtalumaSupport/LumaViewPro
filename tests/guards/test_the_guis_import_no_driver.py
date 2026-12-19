# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Neither GUI imports a driver to run: each reaches the hardware through the session and the scope.

A GUI sits above the session (CLAUDE.md, Layer Architecture), so a call into
``_lumascope.drivers`` skips the session, the API and the modules beneath
it. The walk reads every import in the Kivy window (``ui/``,
``lumaviewpro.py``) and the Qt window (``qt/`` outside its checks,
``lumaviewpro_qt.py``) at any depth; an import under ``if TYPE_CHECKING:``
names a type for an annotation, never runs, and passes.
"""

from __future__ import annotations

import ast

from tests.ast_seams import REPO_ROOT, imported_names, tracked_files

_DRIVERS = '_lumascope.drivers'


def _gui_files() -> list[str]:
    return [
        path
        for path in [*tracked_files(['ui', 'qt']), 'lumaviewpro.py', 'lumaviewpro_qt.py']
        if not path.startswith('qt/tests/')
    ]


def _type_only_lines(tree: ast.Module) -> set[int]:
    """The lines inside an ``if TYPE_CHECKING:`` block."""
    lines: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        name = test.attr if isinstance(test, ast.Attribute) else getattr(test, 'id', None)
        if name == 'TYPE_CHECKING':
            for inner in node.body:
                lines.update(range(inner.lineno, (inner.end_lineno or inner.lineno) + 1))
    return lines


def _driver_imports(path: str) -> list[str]:
    tree = ast.parse((REPO_ROOT / path).read_text(encoding='utf-8'), filename=path)
    type_only = _type_only_lines(tree)
    found = [
        f'{path}:{line} imports {name}'
        for line, name in imported_names(tree)
        if (name == _DRIVERS or name.startswith(_DRIVERS + '.')) and line not in type_only
    ]
    found += [
        f'{path}:{node.lineno} imports {_DRIVERS}'
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.level == 0
        and node.module == '_lumascope'
        and any(alias.name == 'drivers' for alias in node.names)
        and node.lineno not in type_only
    ]
    return found


def test_neither_gui_imports_a_driver_to_run():
    offenders = [found for path in _gui_files() for found in _driver_imports(path)]
    assert offenders == [], (
        'a GUI reaches the hardware through the session (session.scope.<api>), '
        'never a driver:\n' + '\n'.join(offenders)
    )
