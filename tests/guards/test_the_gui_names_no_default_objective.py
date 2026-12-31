# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""No objective is named in the GUI's code: the question's proposal is the Session's.

The proposal's chain is slot, stored objective, first catalogue entry, and
the Session owns it. An objective named in GUI code is a fourth, invisible
source of the same fact, so no string constant there may carry one, nor in
the Session. (``runtime_state.py``'s docstring examples name one, and are
not read here.)
"""

import ast

from tests.ast_seams import gui_modules, parse_module


def test_no_code_names_a_default_objective():
    modules = list(gui_modules())
    modules.append(
        (
            'src/_lumascope/modules/scope_session.py',
            parse_module('src/_lumascope/modules/scope_session.py'),
        )
    )
    offenders = [
        rel_path
        for rel_path, module in modules
        for node in ast.walk(module)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and '20x Oly' in node.value
    ]
    assert offenders == []
