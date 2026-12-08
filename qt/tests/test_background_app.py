# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A background app (``qt.background.make_background_app``) is one with its launch finished, and its lone window draws.

On macOS the routine makes the application a background app (activation
policy Prohibited, so its launch takes nobody's focus) and handles events
until the launch has finished: a window shown before that draws once and is
taken off the screen. On the offscreen platform it does nothing; on any other
platform it refuses.
"""

import json
import os
import subprocess
import sys
import types

import pytest

from qt.testing import make_installation

REPORT_MARK = 'BACKGROUND_APP_REPORT '


@pytest.mark.native_windows
def test_a_background_apps_lone_window_draws_at_the_redraw_rate():
    """Made a background app, the application reads as one, and a window shown alone then draws every redraw it is asked for.

    Without the launch finished first, the window draws once and then not at
    all, exposed no longer. The drive asks for a redraw every 16 ms; 30 in a
    second is half that rate, far above the stalled window's none.
    """
    installation = make_installation(prefix='lvp_qt_background_')
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        environment.pop('QT_QPA_PLATFORM', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.background_app_drive', str(installation.root)],
            cwd=installation.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        installation.remove()
    assert done.returncode == 0, done.stderr[-4000:]
    line = next(line for line in done.stdout.splitlines() if line.startswith(REPORT_MARK))
    report = json.loads(line[len(REPORT_MARK) :])
    assert report['platform'] == 'cocoa', report
    assert report['background'] is True, report
    assert report['exposed'] is True, report
    assert report['paints_in_a_second'] >= 30, report


def test_on_the_offscreen_platform_it_does_nothing_and_on_another_it_refuses():
    """Offscreen there is no window system: the routine returns and the app is no background app; another platform's is refused by name."""
    from PySide6.QtWidgets import QApplication

    from qt.background import is_background_app, make_background_app

    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    assert app.platformName() == 'offscreen'
    make_background_app(app)
    assert is_background_app(app) is False

    # a stand-in by design: no other platform's plugin loads on a Mac, and
    # the routine reads only the platform's name before it refuses.
    elsewhere = types.SimpleNamespace(platformName=lambda: 'windows')
    with pytest.raises(RuntimeError, match="platform is 'windows'"):
        make_background_app(elsewhere)
