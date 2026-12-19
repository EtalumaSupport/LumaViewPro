# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A launch's environment keeps matplotlib's font manager to matplotlib's own fonts.

matplotlib builds its font manager the first time a figure is made, and
without a cache it scans every font the system has installed. An installed
build's cache folder is deleted at exit, so every launch scanned them all;
LumaViewPro chooses no font, so every figure draws in matplotlib's own
DejaVu Sans whatever the system holds. ``init_environment`` sets the switch
that keeps the search to matplotlib's own fonts.

The font manager is built in a child process with an empty cache folder, as
an installed launch builds it, so the test process's matplotlib is not
changed.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

_CHILD = """
import json, os, sys
sys.path.insert(0, os.path.join(sys.argv[1], 'src'))
from _lumascope.modules.app_environment import init_environment
init_environment()
import matplotlib
from matplotlib import font_manager
print(json.dumps({
    'own': matplotlib.get_data_path(),
    'fonts': sorted(font.fname for font in font_manager.fontManager.ttflist),
}))
"""

_REPO = pathlib.Path(__file__).resolve().parents[1]


def test_a_launch_builds_its_font_manager_from_matplotlibs_own_fonts_alone(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != 'MPL_IGNORE_SYSTEM_FONTS'}
    env['MPLCONFIGDIR'] = str(tmp_path)
    ran = subprocess.run(
        [sys.executable, '-c', _CHILD, str(_REPO)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    built = json.loads(ran.stdout.strip().splitlines()[-1])

    own = pathlib.Path(built['own']).resolve()
    assert built['fonts'], 'the font manager holds no font at all'
    outside = [f for f in built['fonts'] if not pathlib.Path(f).resolve().is_relative_to(own)]
    assert outside == [], f'{len(outside)} system fonts scanned, among them {outside[:3]}'
