# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``scripts/install_mac.sh`` clears the quarantine a browser's ZIP download
put on the simulator's MicroPython runtimes, so macOS runs them.

A browser marks every file of a ZIP it downloaded ``com.apple.quarantine``,
and macOS kills a quarantined program Apple has not notarized at its launch:
the runtimes a simulated scope runs. The step is cut from the script and run
in bash on a copy of the runtime folder whose files carry the mark, as a ZIP
download leaves them; afterwards no file carries it. The mark is asserted
rather than the runtime launched, so a failing run kills nothing and opens no
macOS dialog.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != 'darwin', reason='macOS quarantine')

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / 'scripts' / 'install_mac.sh'
RUNTIMES = Path('src') / '_lumascope' / 'drivers' / 'sim_wire' / 'runtime' / 'darwin'
QUARANTINE = 'com.apple.quarantine'
# What Safari writes on a file it downloaded.
SAFARI_MARK = '0083;67a00000;Safari;'


def _quarantined(path: Path) -> bool:
    return (
        subprocess.run(['xattr', '-p', QUARANTINE, str(path)], capture_output=True).returncode == 0
    )


def test_the_install_clears_a_downloads_quarantine_on_the_simulator_runtimes(tmp_path):
    runtimes = tmp_path / RUNTIMES
    shutil.copytree(REPO / RUNTIMES, runtimes)
    files = sorted(p for p in runtimes.iterdir() if p.is_file())
    for path in files:
        subprocess.run(['xattr', '-w', QUARANTINE, SAFARI_MARK, str(path)], check=True)
    assert all(_quarantined(p) for p in files)

    step = subprocess.run(
        # eval, not `source <(...)`: macOS's bash 3.2 sources nothing from a
        # process substitution.
        [
            'bash',
            '-c',
            'set -e; eval "$(sed -n \'/^trust_sim_runtimes()/,/^}/p\' "$SCRIPT")"; '
            'trust_sim_runtimes',
        ],
        env={**os.environ, 'SCRIPT': str(SCRIPT), 'PROJECT_DIR': str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert step.returncode == 0, step.stderr
    assert [p.name for p in files if _quarantined(p)] == []
