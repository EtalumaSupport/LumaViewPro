# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""LumaViewPro installs its crash hooks before it runs.

Importing ``lvp_logger`` installs none (a script crashes as Python does); the
GUI takes them with ``start_program_logging()``. Without that call before
the application is built and run, a core defect leaving the run -- which the
main loop's handler lets end the app during the start, for its post-mortem --
would leave no crash record in the log.
"""

from __future__ import annotations

import ast

from tests.ast_seams import parse_module


# Each window's entry script, and the application it builds and runs.
_ENTRIES = {'lumaviewpro.py': 'LumaViewProApp', 'lumaviewpro_qt.py': 'QtHost'}


def _calls(tree: ast.AST, name: str) -> list[int]:
    """The lines calling ``name(...)`` or ``<something>.name(...)``."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            called = func.attr if isinstance(func, ast.Attribute) else getattr(func, 'id', None)
            if called == name:
                found.append(node.lineno)
    return found


def test_the_gui_installs_its_crash_hooks_before_it_runs():
    for entry, application in _ENTRIES.items():
        tree = parse_module(entry)

        # The app is built before it runs, whether ``run()`` is called on the
        # construction or on a name it is bound to, so the hooks come before
        # the construction.
        installs = _calls(tree, 'start_program_logging')
        builds = _calls(tree, application)

        assert installs, f'{entry} never calls start_program_logging()'
        assert builds, f'{entry} never builds {application}'
        assert min(installs) < min(builds), f'{entry} builds {application} before its crash hooks'
