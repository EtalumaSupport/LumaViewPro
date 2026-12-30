# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A GUI launch that cannot load its settings stops by an exception, never a quiet exit.

The packaged build is windowed with no console. Its bootloader shows a dialog
with the message of any exception that escapes the application, and nothing
for a ``SystemExit``, which it takes for a deliberate stop. The settings load
used to log CRITICAL and call ``sys.exit(1)``, so a researcher whose settings
or installation files could not be used saw the app vanish. The refusal now
escapes: the crash hook logs it once, as CRASH, and the bootloader shows it.

The bootloader's dialog itself is PyInstaller's and is checked on Windows.
What is checked here is that the launch ends by an escaping exception, which
is what the dialog is shown for.
"""

from __future__ import annotations

import subprocess
import sys

from tests.bench_results import launched_from, linked_checkout


def test_a_settings_file_that_cannot_be_used_escapes_and_is_logged_once_as_a_crash(tmp_path):
    folder = linked_checkout(tmp_path)
    (folder / 'data' / 'settings.json').write_text('{ not json')

    ended = subprocess.run(
        [sys.executable, 'lumaviewpro.py', '--simulate', '--no-engineering'],
        cwd=str(folder),
        env=launched_from(folder),
        capture_output=True,
        text=True,
        timeout=120,
    )

    log = (folder / 'logs' / 'LVP_Log' / 'lumaviewpro.log').read_text()
    assert ended.returncode != 0
    assert log.count('CRASH - Uncaught Exception') == 1, log[-3000:]
    assert 'InstallationFileError: settings.json in ' in log
    assert 'cannot continue' not in log


def test_the_developer_window_without_kivy_names_the_one_to_start(tmp_path):
    folder = linked_checkout(tmp_path)

    ended = subprocess.run(
        [
            sys.executable,
            '-c',
            "import runpy, sys; sys.modules['kivy'] = None; sys.argv = ['lumaviewpro.py']; "
            "runpy.run_path('lumaviewpro.py', run_name='__main__')",
        ],
        cwd=str(folder),
        env=launched_from(folder),
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert ended.returncode == 1
    told = ended.stderr.strip().splitlines()
    assert len(told) == 1, ended.stderr
    assert 'lumaviewpro_qt.py' in told[0] and 'requirements-dev.txt' in told[0]
