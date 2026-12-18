# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The settings panel's check (``settings_panel_in_process``), run in a pytest process of its own.

That module enters an installation of its own before the API's first
import; collected in this process beside a test that has already imported
the API from the checkout, the entry would be refused. In a process of its
own it imports the API from the installation, as every other panel's
drive does.
"""

import os
import pathlib
import subprocess
import sys

import pytest

pytestmark = pytest.mark.slow

IN_PROCESS = pathlib.Path(__file__).with_name('settings_panel_in_process.py')
REPO = pathlib.Path(__file__).resolve().parents[2]


def test_the_settings_panel_check_passes_in_a_process_of_its_own():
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
