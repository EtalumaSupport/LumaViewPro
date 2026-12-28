# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A second copy is refused in the startup window, in the one set of words, from either entry, before its GUI starts, and exits 1.

The installation's lock is held, as by a first copy running; Kivy's entry
(``lumaviewpro.py``) or Qt's (``lumaviewpro_qt.py``) then runs in a process
of its own from the installation, which holds no ``ui/``. The person is told only that another copy
runs and this one closes (``lvp_lock.ALREADY_RUNNING``): what holds the port
is the log's. A stand-in by design: the child replaces
``startup_window.show_refusal`` with one that prints what it was asked to
show and whether Kivy is loaded or a Qt application exists, so no window
opens on the host running the suite; the window it stands for is Tk's, and
on macOS Tk aborts the process when the application object is Qt's.
"""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys

import pytest

from _lumascope.modules.lvp_lock import LvpLock
from qt.testing import REPO, make_installation

# What a refused launch shows, as the person reads it.
REFUSAL = (
    'LumaViewPro: already running',
    'Another copy of LumaViewPro is already running.\n\n'
    'This copy will now close. Please switch to the existing window,\n'
    'or close the other instance first before launching again.',
)

# parametrize-justified: each entry is a host of its own, run in a process of its own.
ENTRIES = pytest.mark.parametrize('entry_name', ['lumaviewpro.py', 'lumaviewpro_qt.py'])


@pytest.mark.slow
@ENTRIES
def test_a_second_copy_is_shown_the_one_refusal_before_its_gui_starts_and_exits_1(entry_name):
    installation = make_installation(prefix='lvp_second_copy_')
    first_copy = LvpLock(lock_port=installation.lock_port)
    try:
        first_copy.lock()
        if entry_name == 'lumaviewpro.py':
            shutil.copy2(REPO / entry_name, installation.root / entry_name)
        entry = installation.root / entry_name
        code = (
            'import runpy, sys\n'
            'import startup_window\n'
            'def shown(title, words, **_fix):\n'
            "    qt = sys.modules.get('PySide6.QtWidgets')\n"
            '    running = qt is not None and qt.QApplication.instance() is not None\n'
            "    print('SHOWN', repr((title, words, 'kivy' in sys.modules, running)),"
            ' file=sys.stderr, flush=True)\n'
            'startup_window.show_refusal = shown\n'
            f"sys.argv = [{str(entry)!r}, '--simulate', '--background']\n"
            f'runpy.run_path({str(entry)!r}, run_name="__main__")\n'
        )
        env = {key: value for key, value in os.environ.items() if key != 'PYTHONPATH'}
        done = subprocess.run(
            [sys.executable, '-c', code],
            capture_output=True,
            text=True,
            cwd=str(installation.root),
            env=env,
            timeout=60,
        )
    finally:
        first_copy.close()
        installation.remove()

    shown = [
        ast.literal_eval(line.removeprefix('SHOWN '))
        for line in done.stderr.splitlines()
        if line.startswith('SHOWN ')
    ]
    assert done.returncode == 1, done.stderr
    # Shown once, in the one set of words, with neither GUI started.
    assert shown == [(*REFUSAL, False, False)], done.stderr
