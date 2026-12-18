# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window's objective question: the Session's event, shown by one asker.

The in-process checks (``objective_question_in_process``) run in a pytest
process of their own: that module enters an installation of its own before
the API's first import, and collected beside a test that has already
imported the API from the checkout, the entry would be refused.

The guard walks the window's code outside ``qt/tests/``: no module reads
``objective_question``, since a read is the window working out the moment to
ask, the decision the Session's event makes.
"""

import ast
import os
import pathlib
import subprocess
import sys

import pytest

IN_PROCESS = pathlib.Path(__file__).with_name('objective_question_in_process.py')
REPO = pathlib.Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.slow


def test_the_objective_question_is_the_sessions_event_in_a_process_of_its_own():
    environment = dict(os.environ)
    environment.pop('PYTHONPATH', None)
    done = subprocess.run(
        [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', str(IN_PROCESS)],
        cwd=REPO,
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stdout[-6000:] + done.stderr[-2000:]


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
