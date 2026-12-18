# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt live view's crosshairs are Kivy's: two centre lines and four rings that zoom with the image.

Kivy's ``ScopeDisplay._build_crosshair_overlay`` draws, over the shown
image, a full-height and a full-width line through its centre and four
circles about the centre, spaced an eighth of the image's smaller side
apart, white at 0.6; the overlay is on the image's canvas inside the
zooming ``ShaderViewer`` scatter, so the rings grow with the zoom. The
marked copy a still saves (``capture_overlays.add_crosshairs``) has the
same rings. Driven by ``live_view_crosshairs_drive`` in a process of its
own, from an installation of its own, in a native window: the GL live view
does not paint offscreen.
"""

import json
import os
import subprocess
import sys

import pytest

from qt.testing import make_installation

pytestmark = [pytest.mark.slow, pytest.mark.native_windows]

REPORT_MARK = 'LIVE_VIEW_CROSSHAIRS_REPORT '

# The drive's view is 800 x 600 with a 4:3 image, so the image fills it and
# its smaller side is 600 view pixels: the rings are 75 apart.
RING_SPACING_PX = 600 / 8


@pytest.fixture(scope='module')
def report() -> dict:
    installation = make_installation(prefix='lvp_qt_live_crosshairs_')
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.live_view_crosshairs_drive', str(installation.root)],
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


def test_the_crosshairs_are_two_lines_and_four_rings_that_zoom_with_the_image(report):
    assert report['off']['bright_pixels'] == 0
    on = report['on']
    assert on['vertical_line'] and on['horizontal_line']
    assert on['rings_at'] == pytest.approx([RING_SPACING_PX * k for k in (1, 2, 3, 4)], abs=2.0)
    zoom = report['zoom']
    assert zoom > 1.0
    zoomed = report['on_zoomed']
    assert zoomed['vertical_line'] and zoomed['horizontal_line']
    # The ray ends at the view's edge, so the outer ring may lie past it.
    expected = [RING_SPACING_PX * zoom * k for k in (1, 2, 3, 4)]
    assert zoomed['rings_at'] == pytest.approx(expected[: len(zoomed['rings_at'])], abs=2.0)
    assert len(zoomed['rings_at']) >= 3
    assert report['outcomes'] == []


def test_drawing_them_writes_no_record_of_its_own(report):
    """A click on the Crosshairs box is recorded once, by the box
    (``settings_panel_in_process``); the live view drawing them adds none."""
    assert report['toggles'] == []
