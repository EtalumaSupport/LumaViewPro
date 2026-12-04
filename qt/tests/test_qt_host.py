# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt host: it brings a simulated scope up, draws the camera's frames, and closes, in an installation of its own.

Each window runs as its own process from a folder ``qt.testing`` builds, so
its settings, live folder, logs and lock port are its own: the folder is the
isolation under test as much as the window is. The window needs a display
(the native platform); it closes itself (``--quit-after``).
"""

import concurrent.futures
import json

import pytest

from qt.testing import make_installation

pytestmark = [pytest.mark.slow, pytest.mark.native_windows]


def _run_lit_window(installation, seconds: float = 3.0) -> dict:
    """Run the window on ``installation``, its shown channel lit, and return its figures; assert a clean exit."""
    stats_path = installation.root / 'stats.json'
    done = installation.run_host(
        '--simulate',
        '--no-engineering',
        '--light',
        f'--quit-after={seconds}',
        f'--stats={stats_path}',
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(stats_path.read_text())


def test_the_window_draws_every_delivered_frame_and_closes_cleanly():
    """Brought up through the session factory and the startup motion, the live view draws the camera's frames as they arrive.

    The frames drawn are the frames delivered: the display's rate is the
    camera's, within the window's last second, and the last frame is lit.
    The run leaves its logs in its own installation and logs no error.
    """
    installation = make_installation(prefix='lvp_qt_test_')
    try:
        figures = _run_lit_window(installation)
        assert figures['frames_drawn'] > 0
        assert figures['display_fps'] >= 0.8 * figures['camera_fps']
        assert figures['last_frame']['max'] > 0
        assert figures['arrival_to_swap_ms'] is not None
        assert (installation.log_dir / 'lumaviewpro.log').exists()
        errors = [
            line
            for line in installation.errors_log().splitlines()
            if '[ERROR]' in line or '[CRITICAL]' in line
        ]
        assert errors == []
    finally:
        installation.remove()


def test_two_windows_run_at_once_each_in_its_own_installation():
    """Two windows on two installations run together: neither is refused by the other's instance lock, and both draw."""
    installations = [make_installation(prefix=f'lvp_qt_pair{n}_') for n in (1, 2)]
    try:
        assert installations[0].lock_port != installations[1].lock_port
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            figures = list(pool.map(_run_lit_window, installations))
        for each in figures:
            assert each['frames_drawn'] > 0
    finally:
        for installation in installations:
            installation.remove()


def test_a_take_back_that_raises_at_the_close_is_shown_and_the_window_still_closes():
    """A held control session is taken back before the close mutes the notifications: its raise is shown, unasked.

    The take-back is the window's (``CLOSE_TAKE_BACK_CONTROL``), made while it
    still listens, so a refusal reaches the person as Kivy's does; the close
    then goes on and the window exits.
    """
    import os
    import subprocess
    import sys

    installation = make_installation(prefix='lvp_qt_close_test_')
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.close_drive'],
            cwd=installation.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr[-4000:]
        mark = 'CLOSE_DRIVE_REPORT '
        line = next(line for line in done.stdout.splitlines() if line.startswith(mark))
        report = json.loads(line[len(mark) :])
        assert report['exit'] == 0
        (post,) = [p for p in report['posts'] if p['category'] == 'UI:CLOSE_TAKE_BACK_CONTROL']
        assert post['shown'] is True
        assert post['solicited'] is False
    finally:
        installation.remove()


def test_a_close_commits_the_typed_protocol_stops_on_a_refusal_and_names_unsaved_changes():
    """A typed interval is committed before the close asks, and the question names the unsaved protocol.

    A refused interval stops the close and asks nothing; after a press on
    the panel's background, a later input, the close goes ahead, as Kivy's.
    """
    import os
    import subprocess
    import sys

    installation = make_installation(prefix='lvp_qt_close_q_test_')
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.close_question_drive'],
            cwd=installation.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr[-4000:]
        mark = 'CLOSE_QUESTION_REPORT '
        line = next(line for line in done.stdout.splitlines() if line.startswith(mark))
        report = json.loads(line[len(mark) :])
        # The drive's own premise: the interval is the window's focus widget, as a person's typing leaves it.
        assert report['focused'][0] is True

        valid = report['valid']
        assert valid['period_s'] == 240
        (words,) = valid['asked']
        assert 'has changes that are not saved. Exiting discards them.' in words
        assert valid['closing'] is False
        assert report['focused'] == [True, True, True]

        assert report['refused'] == {'asked': [], 'closing': False}

        after = report['after_background']
        assert len(after['asked']) == 1
        assert after['closing'] is True
        assert report['exit'] == 0
    finally:
        installation.remove()
