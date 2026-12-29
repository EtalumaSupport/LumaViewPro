"""A failed test leaves its report file whichever conftest takes the hook, on any host.

pytest applies a conftest's hooks to its own folder alone. The Firmware
repo's conftests take ``pytest_runtest_makereport`` from this suite's
conftest by name, without its ``pytest_configure``, and ``qt/tests`` has one
of its own; either must bring everything it needs with it, so a red there is
an ordinary failure with its file written, never an internal error that ends
the run and hides which test failed. A bench host can run a copy of the
tree with no git installed; a red there is the same ordinary failure, its
file saying the commit was unread. A red's file names every listener on the
notification center when it failed and who registered it, so a listener a
test never asked for is traced to the test, thread and call that left it
there.
"""

import os
import pathlib
import subprocess
import sys

import pytest

_LVP_ROOT = pathlib.Path(__file__).resolve().parents[1]


_ONE_RED_TEST = 'def test_red():\n    assert 1 == 2\n'


def _run_one_red_test(tmp_path, tests=_ONE_RED_TEST, conftest='tests.conftest', **env_overrides):
    """``tests``, whose ``test_red`` fails, run on ``conftest``'s report hook alone; its file's text."""
    (tmp_path / 'pytest.ini').write_text('[pytest]\n', encoding='utf-8')
    (tmp_path / 'conftest.py').write_text(
        f'import {conftest}  # noqa: F401\n'
        f'from {conftest} import pytest_runtest_makereport  # noqa: F401\n',
        encoding='utf-8',
    )
    (tmp_path / 'test_red.py').write_text(tests, encoding='utf-8')
    env = {
        **os.environ,
        'PYTHONPATH': os.pathsep.join([str(_LVP_ROOT / 'src'), str(_LVP_ROOT)]),
        **env_overrides,
    }

    run = subprocess.run(
        [sys.executable, '-m', 'pytest', '-p', 'no:cacheprovider', '-p', 'no:xdist', 'test_red.py'],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )

    assert run.returncode == pytest.ExitCode.TESTS_FAILED, run.stdout + run.stderr
    written = list((tmp_path / 'build' / 'test_failures').glob('*/test_red.py_test_red__call.txt'))
    assert len(written) == 1, run.stdout + run.stderr
    text = written[0].read_text(encoding='utf-8')
    assert 'assert 1 == 2' in text
    return text


@pytest.mark.slow
def test_a_run_that_takes_only_the_report_hook_writes_the_failure_file(tmp_path):
    _run_one_red_test(tmp_path)


@pytest.mark.slow
def test_a_red_on_a_host_with_no_git_is_an_ordinary_failure_with_its_file(tmp_path):
    # PATH names only an empty folder, so the hook's git call finds no program,
    # as on a bench PC running a downloaded copy of the tree.
    no_programs = tmp_path / 'no_programs'
    no_programs.mkdir()

    text = _run_one_red_test(tmp_path, PATH=str(no_programs))

    assert 'unread (no git on this host)' in text


_A_LISTENER = (
    'from _lumascope.modules.notification_center import Severity, notifications\n'
    '\n'
    'def heard_by_a_test(notification):\n'
    '    pass\n'
    '\n'
)


@pytest.mark.slow
def test_a_reds_file_names_the_listener_it_registered_and_where(tmp_path):
    text = _run_one_red_test(
        tmp_path,
        _A_LISTENER + 'def test_red():\n'
        '    notifications.add_listener(heard_by_a_test, min_severity=Severity.DEBUG)\n'
        '    assert 1 == 2\n',
    )

    section = text.split('----- notification listeners -----', 1)[1]
    assert 'heard_by_a_test' in section
    assert 'registered in test_red.py::test_red (call)' in section
    assert 'thread MainThread' in section
    assert 'notifications.add_listener(heard_by_a_test' in section


@pytest.mark.slow
def test_a_listener_left_by_an_earlier_test_is_named_with_that_test(tmp_path):
    text = _run_one_red_test(
        tmp_path,
        _A_LISTENER + 'def test_leaves_a_listener():\n'
        '    notifications.add_listener(heard_by_a_test, min_severity=Severity.DEBUG)\n'
        '\n'
        'def test_red():\n'
        '    assert 1 == 2\n',
    )

    section = text.split('----- notification listeners -----', 1)[1]
    assert 'heard_by_a_test' in section
    assert 'registered in test_red.py::test_leaves_a_listener (call)' in section


def test_a_red_in_every_folder_of_tests_leaves_its_file(tmp_path, pytestconfig):
    # tests/ is every test above; each other folder pytest collects from has
    # its own conftest, and its hook must write the file as well.
    for folder in pytestconfig.getini('testpaths'):
        if folder == 'tests':
            continue
        run_in = tmp_path / folder.replace('/', '_')
        run_in.mkdir()
        _run_one_red_test(run_in, conftest=f'{folder.replace("/", ".")}.conftest')
