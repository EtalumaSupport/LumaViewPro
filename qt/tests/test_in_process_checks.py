# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every in-process check module (``*_in_process.py``), each run in a pytest process of its own.

Such a module enters an installation of its own at import, before the API's
first import (``qt.testing.enter``); collected in this process beside a test
that has already imported the API from the checkout, the entry would be
refused. So each runs as a pytest process of its own from the checkout, and a
module added beside them is run without a line here. The input count is run
again on the native platform, the window system whose input it counts: as a
``native_windows`` test, its process gets no ``QT_QPA_PLATFORM`` (``conftest``).
"""

import os
import pathlib
import subprocess
import sys

import pytest

QT_TESTS = pathlib.Path(__file__).resolve().parent
REPO = QT_TESTS.parents[1]

pytestmark = pytest.mark.slow

_CHECKS = sorted(path.name for path in QT_TESTS.glob('*_in_process.py'))


# parametrize-justified: each module is its own process, its own installation and its own API import.
@pytest.mark.parametrize(
    'module',
    [pytest.param(name, id=name.removesuffix('_in_process.py')) for name in _CHECKS]
    + [
        pytest.param(
            'input_count_in_process.py',
            id='input_count-native',
            marks=pytest.mark.native_windows,
        )
    ],
)
def test_the_check_passes_in_a_process_of_its_own(module):
    environment = dict(os.environ)
    environment.pop('PYTHONPATH', None)
    done = subprocess.run(
        [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', str(QT_TESTS / module)],
        cwd=REPO,
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stdout[-6000:] + done.stderr[-2000:]
