# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The input count's check (``input_count_in_process``), on the native platform and offscreen, each in a process of its own.

A platform is the process's, and the module enters an installation of its
own before the API's first import: each run is its own pytest process.
"""

import os
import pathlib
import subprocess
import sys

import pytest

IN_PROCESS = pathlib.Path(__file__).with_name('input_count_in_process.py')
REPO = pathlib.Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.slow


@pytest.mark.parametrize(
    'platform', [pytest.param('native', marks=pytest.mark.native_windows), 'offscreen']
)
def test_one_press_is_one_input_and_commits_the_field_it_leaves(platform):
    # parametrize-justified: each platform is its own process, its own window system.
    environment = dict(os.environ)
    environment.pop('PYTHONPATH', None)
    environment.pop('QT_QPA_PLATFORM', None)
    if platform != 'native':
        environment['QT_QPA_PLATFORM'] = platform
    done = subprocess.run(
        [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', str(IN_PROCESS)],
        cwd=REPO,
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stdout[-6000:] + done.stderr[-2000:]
