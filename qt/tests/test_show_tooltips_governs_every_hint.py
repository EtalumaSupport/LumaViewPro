# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Show tooltips governs every hint in the Qt window, as it governs every one of Kivy's.

The setting is a person's display choice (``show_tooltips``): while it is
on, a control's hint shows when the pointer rests on it; while it is off,
none does, whichever panel the control is in. Driven by ``tooltips_drive``,
which asks every shown control that has a hint, in the real window on the
simulator. On the platform's own window system only: the window needs
OpenGL, which the offscreen platform does not have, so there the start is
refused with a box nobody answers. A plain run checks the gate itself
offscreen (``test_tooltip_gate``).
"""

import json
import os
import subprocess
import sys

import pytest

from qt.testing import make_installation

pytestmark = [pytest.mark.slow, pytest.mark.native_windows]

REPORT_MARK = 'TOOLTIPS_REPORT '


def test_a_hint_shows_only_while_show_tooltips_is_on():
    installation = make_installation(prefix='lvp_qt_tooltips_test_')
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        environment.pop('QT_QPA_PLATFORM', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.tooltips_drive'],
            cwd=installation.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr[-4000:]
        line = next(line for line in done.stdout.splitlines() if line.startswith(REPORT_MARK))
        report = json.loads(line[len(REPORT_MARK) :])
    finally:
        installation.remove()
    assert report['exit'] == 0 and 'raised' not in report, report
    # Hints from more than one panel were asked for: the right panel's and the camera row's.
    assert len(report['hinted']) > 10, report['hinted']
    assert report['shown_when_on'] == report['hinted']
    assert report['shown_when_off'] == []
