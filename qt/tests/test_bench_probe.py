# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The bench's probe measures the Qt window: it learns the session the window brought up.

A window brings its scope up through ``ScopeSession.start_window_bring_up``,
not ``create``; a probe that learned the session only from ``create`` heard
no frame and read no camera rate, and wrote its zeros as figures. Run as the
bench runs a condition, ``qt.bench.run_target`` in a process of its own from
the condition's installation, on the simulator, for one second, in a native
window, a background app on macOS: the GL live view does not paint offscreen.
"""

import json
import os
import subprocess
import sys

import pytest

from qt.bench import bench
from qt.bench.probe import SETTLE_S
from qt.testing import host_flags

pytestmark = [pytest.mark.slow, pytest.mark.native_windows]

SECONDS = 1.0


def test_a_qt_window_run_hears_frames_and_times_them_to_the_screen(tmp_path):
    installation = bench.installation_for('qtsmall')
    out = tmp_path / 'qt.json'
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        done = subprocess.run(
            [
                sys.executable,
                '-m',
                'qt.bench.run_target',
                '--target=qt',
                f'--seconds={SECONDS:g}',
                f'--out={out}',
                '--',
                *host_flags(
                    [
                        '--simulate',
                        '--no-engineering',
                        '--light',
                        f'--quit-after={SETTLE_S + SECONDS + 3:g}',
                    ],
                    background=True,
                ),
            ],
            cwd=installation.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-4000:]
        figures = json.loads(out.read_text(encoding='utf-8'))
    finally:
        installation.remove()
    assert 'incomplete' not in figures, figures['incomplete']
    assert {'session_created', 'first_frame_drawn'} <= figures['marks_s'].keys()
    assert figures['frames_heard'] > 0
    assert figures['frame_to_screen_ms']['n'] > 0
    assert figures['host_camera_fps'] is not None
