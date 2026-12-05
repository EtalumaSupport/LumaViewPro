# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The live image's motion gestures are Kivy's: Ctrl+wheel focuses, a right click centres, neither while locked.

Driven by ``live_view_gestures_drive`` in a process of its own, from an
installation of its own, in a native window: the GL live view does not draw
offscreen.
"""

import json
import os
import subprocess
import sys

import pytest

from qt.testing import make_installation

pytestmark = [pytest.mark.slow, pytest.mark.native_windows]

REPORT_MARK = 'LIVE_VIEW_GESTURES_REPORT '


def _drive() -> dict:
    installation = make_installation(prefix='lvp_qt_live_gestures_')
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.live_view_gestures_drive', str(installation.root)],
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


def test_ctrl_wheel_focuses_a_right_click_centres_and_neither_moves_while_locked():
    report = _drive()
    free = report['free']
    z0, z_up, z_down = free['z']
    # A notch away jogs Z up, a notch back jogs it down again.
    assert z_up > z0 + 0.05
    assert z_down == pytest.approx(z0, abs=0.05)
    # The plain wheel zooms, and moves nothing.
    zoom_before, zoomed, z_after_zoom = free['zoom']
    assert zoomed > zoom_before
    assert z_after_zoom == pytest.approx(z_down, abs=0.01)
    # A right click right of the centre moves the stage in X, recorded with where it fell on
    # the image, which is fitted whole in the view, centred.
    assert free['xy_after'][0] != pytest.approx(free['xy_before'][0], abs=1)
    (view_w, view_h), (image_w, image_h) = free['view'], free['image']
    shown_w = min(view_w, view_h * image_w / image_h)
    x_fraction = 0.5 + (round(view_w * 0.75) - view_w / 2) / shown_w
    [(name, fractions)] = free['records']
    assert name == 'SCOPE_CLICK_TO_CENTER'
    shown_x, shown_y = (float(part.split('=')[1]) for part in fractions.split())
    assert shown_x == pytest.approx(x_fraction, abs=0.005) and shown_y == pytest.approx(
        0.5, abs=0.005
    )

    locked = report['locked']
    assert locked['z'][1] == pytest.approx(locked['z'][0], abs=0.01)
    assert locked['z'][2] == pytest.approx(locked['z'][0], abs=0.01)
    assert locked['xy_after'] == pytest.approx(locked['xy_before'], abs=0.01)
    assert locked['records'] == [
        ['SCOPE_CLICK_TO_CENTER', 'unavailable: no XY stage or controls locked']
    ]
    assert report['outcomes'] == []
