# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""With Scale bar ticked the Qt live view shows the bar on live frames, as Kivy's does; unticked, none.

Pins the paint's upload of a live frame: the API's
``imaging.pixels_with_scale_bar`` for that frame, so the uploaded pixels
differ from the frame's own inside the bar's corner and nowhere else while
the setting is on, and equal them while it is off. Driven by
``live_view_scale_bar_drive`` in a process of its own, from an installation
of its own, in a native window: the GL live view does not paint offscreen.
"""

import json
import os
import subprocess
import sys

import pytest

from qt.testing import make_installation

pytestmark = [pytest.mark.slow, pytest.mark.native_windows]

REPORT_MARK = 'LIVE_VIEW_SCALE_BAR_REPORT '


@pytest.fixture(scope='module')
def report() -> dict:
    installation = make_installation(prefix='lvp_qt_live_scale_bar_')
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.live_view_scale_bar_drive', str(installation.root)],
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


def test_the_bar_is_on_live_frames_while_ticked_and_gone_once_unticked(report):
    assert report['off']['differing'] == 0
    on = report['on']
    height, width = on['shape'][:2]
    assert on['differing'] > 0
    # The bar's corner: the right-hand half, and one end of the rows.
    assert on['cols'][0] > width // 2
    assert on['rows'][0] > height // 2 or on['rows'][1] < height // 2
    assert report['off_again']['differing'] == 0
    assert report['outcomes'] == []
