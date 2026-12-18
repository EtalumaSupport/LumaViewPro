# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The live view's listener check (``live_view_listener_in_process``), run in a pytest process of its own.

That module enters an installation of its own before the API's first
import; collected beside a test that has already imported the API from the
checkout, the entry would be refused.
"""

import os
import pathlib
import subprocess
import sys

import pytest

IN_PROCESS = pathlib.Path(__file__).with_name('live_view_listener_in_process.py')
REPO = pathlib.Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.slow


def test_the_live_view_listens_again_after_the_api_removed_it_in_a_process_of_its_own():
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
