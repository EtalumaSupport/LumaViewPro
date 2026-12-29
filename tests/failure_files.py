# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every failed test phase leaves one file holding its whole report.

The failure, every log line production wrote during the test (pyproject's
log_level keeps DEBUG), stdout and stderr, whatever --tb or -q the run
printed, so a red that passes on its rerun is read from what it left
instead of chased. One folder per run, named by the controller and handed
to each xdist worker; CI uploads it.

pytest applies a conftest's hooks to its own folder alone, so the conftest
of each folder of tests calls ``write_failure_file`` from its report hook.
Nothing here imports the API: a Qt check's own process takes it from its
installation, which it enters before the API's first import.
"""

import os
import re
import subprocess
import time
from pathlib import Path

import pytest

FAILURE_FILES_BANNER = 'failure files'


_FAILURE_RUN = pytest.StashKey[tuple[Path, str]]()


def failure_run(config) -> tuple[Path, str]:
    """The run's failure folder and the commit it ran, the controller's on a worker.

    Named here, the first time it is asked for, and kept for the run: the
    Firmware repo's conftests take ``pytest_runtest_makereport`` from
    tests/conftest.py by name without its ``pytest_configure``, so what the
    hook needs is made by the hook's own path.
    """
    workerinput = getattr(config, 'workerinput', None)
    if workerinput is not None and 'lvp_failure_dir' in workerinput:
        return Path(workerinput['lvp_failure_dir']), workerinput['lvp_failure_commit']
    if _FAILURE_RUN not in config.stash:
        named = time.strftime('%Y%m%d-%H%M%S')
        config.stash[_FAILURE_RUN] = (
            Path(config.rootpath) / 'build' / 'test_failures' / f'{named}-{os.getpid()}',
            _head_commit(Path(config.rootpath)),
        )
    return config.stash[_FAILURE_RUN]


def write_failure_file(item, report, call) -> None:
    """The whole traceback from the test's own file down, whatever the run's
    --tb, else the report's own words for a failure a conftest made of a
    passing phase."""
    config = item.config
    folder, commit = failure_run(config)
    if call.excinfo is not None:
        excinfo = pytest.ExceptionInfo.from_exception(call.excinfo.value)
        excinfo.traceback = excinfo.traceback.cut(path=item.path)
        failure = str(excinfo.getrepr(style='long'))
    else:
        failure = report.longreprtext
    folder.mkdir(parents=True, exist_ok=True)
    name = re.sub(r'[^A-Za-z0-9_.-]+', '_', report.nodeid)[:180]
    worker = getattr(config, 'workerinput', {}).get('workerid', 'main')
    parts = [
        f'{report.nodeid} failed in {report.when}',
        f'worker {worker}, {report.duration:.3f} s, commit {commit}',
        '',
        failure,
    ]
    parts += [f'\n----- {title} -----\n{content}' for title, content in report.sections]
    (folder / f'{name}__{report.when}.txt').write_text('\n'.join(parts), encoding='utf-8')


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    """The controller hands each xdist worker the run's failure folder.

    An xdist hook: optional, so a run without xdist loads the conftest that takes it.
    """
    folder, commit = failure_run(node.config)
    node.workerinput['lvp_failure_dir'] = str(folder)
    node.workerinput['lvp_failure_commit'] = commit


def _head_commit(root: Path) -> str:
    """The checkout's HEAD, or what kept it unread: the files name the run they came from.

    A bench host can run a copy of the tree with no git installed; that host's
    failure files say so, and its run goes on.
    """
    try:
        answer = subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'], cwd=root, capture_output=True, text=True
        )
    except FileNotFoundError:
        return 'unread (no git on this host)'
    return answer.stdout.strip() if answer.returncode == 0 else f'unread ({answer.stderr.strip()})'
