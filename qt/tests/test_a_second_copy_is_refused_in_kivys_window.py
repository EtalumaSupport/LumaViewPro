# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A second copy of the Qt window is refused in Kivy's startup window, in Kivy's words, and exits 1.

The installation's lock is held, as by a first copy running; the Qt entry
then runs in a process of its own from the installation. A stand-in by
design: the child replaces ``ui.startup_window.show_refusal`` with one that
prints what it was asked to show, so no window opens on the host running
the suite; the refusal reaching that routine with Kivy's words is the
claim, and the window it draws is Kivy's own, shared.
"""

from __future__ import annotations

import os
import subprocess
import sys

from _lumascope.modules.lvp_lock import LvpLock
from qt.testing import make_installation

# Kivy's refusal, as ``lumaviewpro.py`` shows it.
KIVYS_REFUSAL = (
    'LumaViewPro: already running',
    'Another copy of LumaViewPro is already running.\n\n'
    'This copy will now close. Switch to the existing window,\n'
    'or close the other instance first before launching again.',
)


def test_a_second_copy_is_refused_in_kivys_window_and_words_and_exits_1():
    installation = make_installation(prefix='lvp_qt_second_copy_')
    first_copy = LvpLock(lock_port=installation.lock_port)
    try:
        assert first_copy.lock()
        entry = installation.root / 'lumaviewpro_qt.py'
        code = (
            'import runpy, sys\n'
            'import ui.startup_window\n'
            'ui.startup_window.show_refusal = (\n'
            '    lambda title, words, **_fix: print(repr((title, words)), file=sys.stderr)\n'
            ')\n'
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

    assert done.returncode == 1, done.stderr
    assert repr(KIVYS_REFUSAL) in done.stderr.splitlines(), done.stderr
