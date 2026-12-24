"""A test that leaves a listener on the notification centre fails, naming it.

The centre is one process-wide object, so a listener a test leaves behind
hears every later test's posts in its worker: a red in whatever test meets
it, never in the one that left it. The conftest's check fails the test that
left it, naming the listener, the test and the line that registered it.
"""

import os
import pathlib
import subprocess
import sys

import pytest

_LVP_ROOT = pathlib.Path(__file__).resolve().parents[1]

_TESTS = (
    'from _lumascope.modules.notification_center import Severity, notifications\n'
    '\n'
    'def heard_by_a_test(notification):\n'
    '    pass\n'
    '\n'
    'def test_leaves_a_listener():\n'
    '    notifications.add_listener(heard_by_a_test, min_severity=Severity.DEBUG)\n'
    '\n'
    'def test_takes_its_listener_off():\n'
    '    notifications.add_listener(heard_by_a_test, min_severity=Severity.DEBUG)\n'
    '    notifications.remove_listener(heard_by_a_test)\n'
)


@pytest.mark.slow
def test_the_test_that_leaves_a_listener_fails_and_the_one_that_takes_it_off_passes(tmp_path):
    (tmp_path / 'pytest.ini').write_text('[pytest]\n', encoding='utf-8')
    (tmp_path / 'conftest.py').write_text(
        'from tests.conftest import _a_test_leaves_no_listener  # noqa: F401\n', encoding='utf-8'
    )
    (tmp_path / 'test_listeners.py').write_text(_TESTS, encoding='utf-8')

    run = subprocess.run(
        [
            sys.executable,
            '-m',
            'pytest',
            '-p',
            'no:cacheprovider',
            '-p',
            'no:xdist',
            '-rA',
            'test_listeners.py',
        ],
        cwd=tmp_path,
        env={**os.environ, 'PYTHONPATH': os.pathsep.join([str(_LVP_ROOT / 'src'), str(_LVP_ROOT)])},
        capture_output=True,
        text=True,
    )

    out = run.stdout + run.stderr
    assert 'ERROR test_listeners.py::test_leaves_a_listener' in out, out
    assert 'PASSED test_listeners.py::test_takes_its_listener_off' in out, out
    assert 'left 1 listener on the notification centre' in out, out
    assert 'heard_by_a_test' in out, out
    assert 'test_listeners.py", line 7, in test_leaves_a_listener' in out, out
