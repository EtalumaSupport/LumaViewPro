# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window's objective question: the Session's event, shown by one asker.

The in-process checks are ``objective_question_in_process``, run by
``test_in_process_checks``. The guard walks the window's code outside
``qt/tests/``: no module reads ``objective_question``, since a read is the
window working out the moment to ask, the decision the Session's event makes.
"""

import ast
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]


def test_no_window_module_reads_objective_question():
    """The question reaches the window as the event's record, never as a read.

    The Assign Objective request reads ``current_slot_objective_question``, a
    person's question asked on purpose, which is another member.
    """
    import lumaviewpro_qt

    tests = REPO / 'qt' / 'tests'
    paths = [pathlib.Path(lumaviewpro_qt.__file__).resolve()] + [
        path for path in sorted((REPO / 'qt').rglob('*.py')) if tests not in path.parents
    ]
    offenders = [
        f'{path.relative_to(REPO)}:{node.lineno}'
        for path in paths
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'), filename=str(path)))
        if isinstance(node, ast.Attribute) and node.attr == 'objective_question'
    ]
    assert offenders == []
