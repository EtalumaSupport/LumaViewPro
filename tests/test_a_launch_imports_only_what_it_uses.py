# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A launch imports nothing it does not use: the REST server's packages, and a package one function needs.

A window imports ``ServedBeside`` from ``_lumascope.rest.served``, which
imports no third-party package; uvicorn and FastAPI load when the server
starts serving. scipy is imported inside the one function that fits a
curve with it (``autofocus_runner.focus_of_the_final_pass``), so the API's
class table, which imports every module under ``src/_lumascope/modules/``
at a session's bring-up, does not load it.

Run in a fresh interpreter: ``sys.modules`` in the test process holds
whatever earlier tests imported.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from tests.bench_results import launched_from, linked_checkout

# Packages a window's launch with REST off does not use.
_UNUSED_AT_LAUNCH = ('uvicorn', 'fastapi', 'scipy')

# The Qt host's import, then a simulated session brought up and closed:
# what is loaded after each.
_CHILD = """
import json, os, sys, tempfile
sys.path.insert(0, os.getcwd())
watched = json.loads(sys.argv[1])
import qt.host
at_import = [name for name in watched if name in sys.modules]
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings
session = ScopeSession.create(complete_settings(live_folder=tempfile.mkdtemp()), simulate=True)
try:
    up = [name for name in watched if name in sys.modules]
finally:
    session.shutdown()
print(json.dumps({'import': at_import, 'up': up}))
"""


@pytest.mark.slow
def test_a_window_launch_with_rest_off_loads_neither_the_server_nor_scipy(tmp_path):
    # Loaded on any launch: the user of scipy and the window's REST holder,
    # so an empty answer for the rest is the instrument's, not a failed run's.
    present = ('_lumascope.modules.autofocus_runner', '_lumascope.rest.served')
    folder = linked_checkout(tmp_path)
    child = subprocess.run(
        [sys.executable, '-c', _CHILD, json.dumps([*_UNUSED_AT_LAUNCH, *present])],
        cwd=str(folder),
        env=launched_from(folder, QT_QPA_PLATFORM='offscreen'),
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    loaded = json.loads(child.stdout.splitlines()[-1])

    assert [name for name in loaded['import'] if name in _UNUSED_AT_LAUNCH] == []
    assert loaded['up'] == list(present)
