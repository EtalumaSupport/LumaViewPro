# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Live contrast stretching stretches the Qt live view's frames, as Kivy's does, and not while a run holds the scope.

Kivy's Live Image Contrast Stretching passes each live frame, at 8 bits,
through one ``ContrastStretcher`` before it is drawn, and turns the
stretch off while a run, a home or a diagnostic holds the scope
(``ui_helpers.live_histo_off``), so a run's frames are shown as they are
saved. Pinned on the paint's upload: off, the frame's own pixels; on, 8-bit
pixels spread wider than the frame's own; during a home, the frame's own
again; after it, stretched. Driven by ``live_view_stretch_drive`` in a
process of its own, from an installation of its own, in a native window:
the GL live view does not paint offscreen.
"""

import json
import os
import subprocess
import sys

import pytest

from qt.testing import make_installation

pytestmark = [pytest.mark.slow, pytest.mark.native_windows]

REPORT_MARK = 'LIVE_VIEW_STRETCH_REPORT '


@pytest.fixture(scope='module')
def report() -> dict:
    installation = make_installation(prefix='lvp_qt_live_stretch_')
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.live_view_stretch_drive', str(installation.root)],
            cwd=installation.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert done.returncode == 0, done.stderr[-4000:]
        line = next(line for line in done.stdout.splitlines() if line.startswith(REPORT_MARK))
        return json.loads(line[len(REPORT_MARK) :])
    finally:
        installation.remove()


def test_the_stretch_is_on_live_frames_while_ticked_and_off_while_a_run_holds_the_scope(report):
    for unstretched in ('off', 'on_while_homing', 'off_again'):
        assert report[unstretched]['own_pixels'], unstretched
    for stretched in ('on', 'on_after_home'):
        drawn = report[stretched]
        assert drawn['dtype'] == 'uint8'
        assert not drawn['own_pixels']
        assert drawn['uploaded_spread'] > drawn['own_spread_8bit'], stretched
    assert report['outcomes'] == []


def test_the_bullseye_map_is_drawn_in_place_of_live_frames_while_on(report):
    """Enable Bullseye Mode draws the API's map of each live frame, RGB, as Kivy's; off, the frame's own pixels."""
    assert report['bullseye']['is_the_map']
    assert report['bullseye']['shape'][2:] == [3]
    assert report['bullseye_off']['own_pixels']
