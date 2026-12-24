# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every host writes api.log and autofocus.log from the first call of bring-up.

The two files were attached by the GUI alone, after its session was built and
its plugins mounted, and only in engineering mode or a beta: a launch's
bring-up never reached api.log, and the REST server and a script wrote
neither file at all. They are attached when the process starts its log
files, as camera.log is, which a session's first call does, so a host has
nothing to call and no point after which they start. Being always on, autofocus.log rotates into one file, so it cannot
pile up.

The check runs in a child Python: the suite replaces ``lvp_logger`` with a
stand-in (``tests/conftest.py``), so only a fresh interpreter imports the
real one. The child makes a script's first session call, and nothing else.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from tests.bench_results import launched_from, linked_checkout

_CHILD = """
import json, logging
from _lumascope.modules.scope_session import ScopeSession
import _lumascope.lvp_logger
ScopeSession.load_user_settings('.')

def files(name):
    return sorted(
        h.baseFilename for h in logging.getLogger(name).handlers
        if isinstance(h, logging.FileHandler)
    )

print(json.dumps({
    'api': files('LVP.api'),
    'autofocus': files('LVP.autofocus'),
    'autofocus_rotations': [
        h.backupCount for h in logging.getLogger('LVP.autofocus').handlers
        if getattr(h, 'baseFilename', None) == _lumascope.lvp_logger.AUTOFOCUS_LOG_FILE
    ],
    'api_log': _lumascope.lvp_logger.API_LOG_FILE,
    'autofocus_log': _lumascope.lvp_logger.AUTOFOCUS_LOG_FILE,
}))
"""


@pytest.mark.slow
def test_a_sessions_first_call_attaches_api_log_and_autofocus_log(tmp_path):
    folder = linked_checkout(tmp_path)
    result = subprocess.run(
        [sys.executable, '-c', _CHILD],
        cwd=str(folder),
        env=launched_from(folder),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    seen = json.loads(result.stdout.splitlines()[-1])

    assert seen['api_log'] in seen['api']
    assert seen['autofocus_log'] in seen['autofocus']
    # Always on, so it rotates into one file and no more (Eric, 2026-10-26).
    assert seen['autofocus_rotations'] == [1]
