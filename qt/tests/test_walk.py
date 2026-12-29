# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``lumaviewpro_qt.py --walk`` and ``--quit-after``: a launch nobody watches ends by itself, whatever stops it.

Each launch is a process of its own from an installation of its own; one
that did not end would run into its timeout. What each step does on the
window is ``walk_in_process``'s.
"""

import json

import pytest

from _lumascope.modules.lvp_lock import LvpLock
from qt.testing import drive_report, make_installation

pytestmark = pytest.mark.slow

_TIMEOUT_S = 90


def _said(installation) -> list[str]:
    """The walk's lines in the installation's log."""
    log = (installation.log_dir / 'lumaviewpro.log').read_text()
    return [line for line in log.splitlines() if '[WALK ' in line]


def _run(steps: list[dict], *, held: bool = False):
    """The finished launch, the walk's lines in its log, and the stop's pictures."""
    installation = make_installation(prefix='lvp_qt_walk_launch_')
    first_copy = LvpLock(lock_port=installation.lock_port) if held else None
    try:
        if first_copy is not None:
            first_copy.lock()
        walk = installation.root / 'walk.json'
        walk.write_text(json.dumps(steps))
        done = installation.run_host(
            '--simulate',
            '--skip-startup-motion',
            f'--walk={walk}',
            background=True,
            timeout_s=_TIMEOUT_S,
        )
        return done, _said(installation), [path.name for path in installation.log_dir.glob('*.png')]
    finally:
        if first_copy is not None:
            first_copy.close()
        installation.remove()


@pytest.mark.native_windows
def test_a_stop_ends_the_launch_with_the_exit_question_up():
    """The question holds the window open against any close; the walk ends the program all the same, its picture kept."""
    done, said, pictures = _run([{'do': 'close'}, {'do': 'press', 'path': 'LED'}, {'do': 'quit'}])
    assert done.returncode == 1, done.stderr[-3000:]
    assert "a box is open ('Confirm Exit'); answer it first" in said[-2], said
    assert pictures == ['stopped_at_step_2.png']


@pytest.mark.native_windows
def test_a_walk_that_closes_the_window_is_done_only_once_it_is_closing():
    """Answered, the close ends the program; left with its question up, the walk stops and ends it, exit 1."""
    done, said, _pictures = _run([{'do': 'close'}, {'do': 'answer', 'button': 'Confirm Exit'}])
    assert done.returncode == 0, done.stderr[-3000:]
    assert said[-1].endswith('walk.json: done'), said
    left, said, pictures = _run([{'do': 'close'}])
    assert left.returncode == 1, left.stderr[-3000:]
    assert "a box is open ('Confirm Exit'); answer it first" in said[-2], said
    assert pictures == ['stopped_at_step_1.png']


@pytest.mark.native_windows
def test_a_stop_ends_the_launch_with_a_typed_value_refused():
    """A refused value stops the window's own close; the walk ends the program all the same."""
    done, said, pictures = _run(
        [
            {'do': 'press', 'path': 'SETTINGS_SECTION_PROTOCOL'},
            {'do': 'type', 'path': 'CAPTURE_ROOT', 'text': 'a/b:*?', 'commit': False},
            {'do': 'press', 'path': 'NO_SUCH_CONTROL'},
            {'do': 'quit'},
        ]
    )
    assert done.returncode == 1, done.stderr[-3000:]
    assert any("no controls are named 'NO_SUCH_CONTROL'" in line for line in said), said
    assert pictures == ['stopped_at_step_3.png']


def test_a_launch_with_no_opengl_ends_with_no_box_left_waiting():
    installation = make_installation(prefix='lvp_qt_walk_no_opengl_')
    try:
        walk = installation.root / 'walk.json'
        walk.write_text('[{"do": "quit"}]')
        # The drive's context cannot be created: the offscreen platform alone has OpenGL on Linux.
        done = installation.run_drive(
            'no_opengl_drive',
            f'--walk={walk}',
            timeout_s=_TIMEOUT_S,
            env={'QT_QPA_PLATFORM': 'offscreen'},
        )
        report = drive_report(done, 'NO_OPENGL_REPORT ')
        assert (report['exit'], report['boxes']) == (1, [])
        assert 'not started: OpenGL Not Available' in _said(installation)[-1]
    finally:
        installation.remove()


@pytest.mark.native_windows
def test_a_start_that_fails_with_nobody_watching_ends_with_no_box_left_waiting():
    """A walk that quits, and ``--quit-after``: each launch ends by itself, exit 1, its log saying why."""
    installation = make_installation(prefix='lvp_qt_walk_failed_start_')
    try:
        (installation.root / 'data' / 'objectives.json').write_text('{')
        walk = installation.root / 'walk.json'
        walk.write_text('[{"do": "quit"}]')
        for flag, named in ((f'--walk={walk}', str(walk)), ('--quit-after=0', '--quit-after')):
            done = installation.run_host('--simulate', flag, background=True, timeout_s=_TIMEOUT_S)
            assert done.returncode == 1, (flag, done.stderr[-3000:])
            log = (installation.log_dir / 'lumaviewpro.log').read_text()
            assert f'{named}: the start failed: Installation File Unusable' in log, flag
    finally:
        installation.remove()


def test_a_second_copy_ends_with_no_box_left_waiting():
    done, said, _pictures = _run([{'do': 'quit'}], held=True)
    assert done.returncode == 1, done.stderr[-3000:]
    assert 'not started: another copy is running' in said[-1], said


def test_a_walk_file_that_cannot_be_performed_stops_the_launch_before_it_starts():
    installation = make_installation(prefix='lvp_qt_walk_refused_')
    try:
        walk = installation.root / 'walk.json'
        walk.write_text('[{"do": "dance"}]')
        done = installation.run_host('--simulate', f'--walk={walk}', background=True, timeout_s=60)
        assert done.returncode == 1
        assert "step 1: unknown action 'dance'" in done.stderr, done.stderr[-3000:]
        assert 'Traceback' not in done.stderr
    finally:
        installation.remove()


def test_an_automatic_close_leaves_no_box_waiting_when_the_launch_cannot_start():
    """``--quit-after`` with no OpenGL, and with another copy running: exit 1, no box, the log saying why."""
    installation = make_installation(prefix='lvp_qt_quit_after_no_start_')
    first_copy = LvpLock(lock_port=installation.lock_port)
    try:
        done = installation.run_drive(
            'no_opengl_drive',
            '--quit-after=0',
            timeout_s=_TIMEOUT_S,
            env={'QT_QPA_PLATFORM': 'offscreen'},
        )
        report = drive_report(done, 'NO_OPENGL_REPORT ')
        assert (report['exit'], report['boxes']) == (1, [])
        first_copy.lock()
        done = installation.run_host(
            '--simulate', '--quit-after=0', background=True, timeout_s=_TIMEOUT_S
        )
        assert done.returncode == 1, done.stderr[-3000:]
        log = (installation.log_dir / 'lumaviewpro.log').read_text()
        assert '--quit-after: not started: OpenGL Not Available' in log
        assert '--quit-after: not started: another copy is running' in log
    finally:
        first_copy.close()
        installation.remove()
