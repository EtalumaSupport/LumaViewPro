# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``lumaviewpro_qt.py --walk``: a launch nobody watches ends by itself, whatever stops it.

Each launch is a process of its own from an installation of its own; one
that did not end would run into its timeout. What each step does on the
window is ``walk_in_process``'s.
"""

import json

import pytest

from _lumascope.modules.lvp_lock import LvpLock
from qt.testing import make_installation

pytestmark = pytest.mark.slow

_TIMEOUT_S = 90


def _run(steps: list[dict], *, held: bool = False, env: dict | None = None):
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
            env=env,
        )
        log = (installation.log_dir / 'lumaviewpro.log').read_text()
        said = [line for line in log.splitlines() if '[WALK ' in line]
        return done, said, [path.name for path in installation.log_dir.glob('*.png')]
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


def test_a_launch_that_cannot_start_ends_with_no_box_left_waiting():
    """No OpenGL (the offscreen platform gives none) and a second copy: each is logged and exits 1."""
    no_opengl, said, _pictures = _run([{'do': 'quit'}], env={'QT_QPA_PLATFORM': 'offscreen'})
    assert no_opengl.returncode == 1, no_opengl.stderr[-3000:]
    assert 'not started: OpenGL Not Available' in said[-1], said
    second, said, _pictures = _run([{'do': 'quit'}], held=True)
    assert second.returncode == 1, second.stderr[-3000:]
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
