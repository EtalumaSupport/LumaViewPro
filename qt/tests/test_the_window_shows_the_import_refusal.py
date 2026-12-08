# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window's launch shows the API import's refusal and exits 1, as Kivy's does.

The API's first import refuses a Python older than its floor
(``PythonBelowFloorError``); the Qt entry hands it to the shared startup
window (``ui.startup_window.refuse_an_import_refusal``), which prints the
words and exits 1, never a traceback.

A stand-in by design: the child sets ``sys.version_info`` below the floor
before the entry runs, since the suite runs on a Python at or above it, and
makes tkinter unimportable, as on a Python built without it, so no window
opens on the host running the suite. The floor is named through its constant.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

from _lumascope.lib.python_floor import PYTHON_FLOOR

ENTRY = pathlib.Path(__file__).resolve().parents[2] / 'lumaviewpro_qt.py'
BELOW_THE_FLOOR = (PYTHON_FLOOR[0], PYTHON_FLOOR[1] - 1, 4, 'final', 0)


def test_a_python_below_the_floor_is_shown_its_refusal_and_exits_1(tmp_path):
    code = (
        'import runpy, sys\n'
        f'sys.version_info = {BELOW_THE_FLOOR!r}\n'
        "sys.modules['tkinter'] = None\n"
        f"sys.argv = [{str(ENTRY)!r}, '--background']\n"
        f'runpy.run_path({str(ENTRY)!r}, run_name="__main__")\n'
    )
    env = {key: value for key, value in os.environ.items() if key != 'PYTHONPATH'}
    done = subprocess.run(
        [sys.executable, '-c', code],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env=env,
        timeout=60,
    )

    assert done.returncode == 1
    assert done.stderr.startswith('ERROR: LumaViewPro requires Python'), done.stderr
    assert f'You are running Python {PYTHON_FLOOR[0]}.{PYTHON_FLOOR[1] - 1}.4.' in done.stderr
    assert 'Traceback' not in done.stderr
