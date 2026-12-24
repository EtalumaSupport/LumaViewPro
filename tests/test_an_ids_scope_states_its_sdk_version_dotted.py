# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An IDS scope states its IDS peak SDK version as the dotted version.

``ScopeCapabilities.camera_sdk_version`` is the camera driver's
``get_sdk_info()['version']``, which the capabilities publish over REST and
each characterization run's manifest carries. ``str(Library.Version())`` is
the SWIG proxy's repr, not a version, and ``Library.Version()`` raises
``NotInitializedException`` until ``Library.Initialize()``, which the
environment banner, run on every host with the binding installed, never
calls. The one reader, ``ids_peak_version``, reads the installed
``ids_peak`` distribution, whose wheel carries the SDK library
(``ids_peak.dll``) of the same version; after an initialize, the SDK's own
``Library.Version()`` states it too. The environment banner and the support
report state the same version.

Run against the real ids_peak in a child process: the claim is what the SDK
answers, which the test process's stub (``tests/ids_peak_stub.py``) cannot
show. No camera is opened: the driver is built without its connect.
Skipped where ids_peak is not installed (macOS has no wheel).
"""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys

import pytest

_CHILD = """
import json, sys
sys.path.insert(0, 'src')
try:
    from ids_peak import ids_peak
except ImportError:
    print(json.dumps({'sdk': False})); sys.exit(0)
from _lumascope.drivers.idscamera import IDSCamera, ids_peak_version
from _lumascope.modules.app_environment import camera_sdk_probe
from _lumascope.modules.tech_support_report import _collect_system_info
before = ids_peak_version()
ids_peak.Library.Initialize()
try:
    v = ids_peak.Library.Version()
    sdk = [v.Major(), v.Minor(), v.Subminor()]
finally:
    ids_peak.Library.Close()
driver = IDSCamera.__new__(IDSCamera)  # no connect: no attached camera is opened
print(json.dumps({'sdk': True, 'before': before, 'library': sdk, 'info': driver.get_sdk_info(),
                  'banner': [l for l in camera_sdk_probe() if l.startswith('ids_peak')],
                  'report': _collect_system_info().get('ids_peak_version')}))
"""


@pytest.mark.slow
def test_the_sdk_version_an_ids_camera_publishes_is_dotted():
    repo = pathlib.Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, '-c', _CHILD],
        cwd=str(repo),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    said = json.loads(done.stdout.strip().splitlines()[-1])
    if not said['sdk']:
        pytest.skip('ids_peak is not installed')

    version = said['before']  # read before any initialize, as the banner reads it
    assert re.fullmatch(r'\d+(\.\d+)+', version), f'not the dotted version: {version!r}'
    # The distribution's version is the SDK's own, after an initialize.
    assert version.split('.')[:3] == [str(n) for n in said['library']], (
        f'the ids_peak distribution states {version}, the SDK {said["library"]}'
    )
    assert said['info'] == {'name': 'IDS peak', 'version': version}
    assert said['banner'] == [f'ids_peak: {version}'], f'the banner states {said["banner"]!r}'
    assert said['report'] == version, f'the support report states {said["report"]!r}'
