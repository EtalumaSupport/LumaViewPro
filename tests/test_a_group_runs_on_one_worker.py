# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every test of one ``xdist_group`` runs on one worker under ``--dist loadgroup``, as the suite's addopts ask.

The suite groups a file for one of two reasons: its tests share a fixture
too costly to build on every worker (the firmware replays of
``test_sim_wire_conformance``), or the file must not run beside itself
(``installation_lock``, ``log_settings_restore``). pytest-xdist 3.8.0 marks
the group by rewriting each test's id, which pytest 9.2 no longer reads, so
every grouped test was scheduled alone and nothing failed: the suite only
got slower. This check runs a grouped file of its own on two workers, in a
pytest of its own beside none of the suite's conftests, with the pytest and
pytest-xdist this interpreter holds, and fails on any pair that loses the
group again.
"""

import os
import subprocess
import sys

import pytest

GROUPED = """
import os
import pathlib

import pytest

pytestmark = pytest.mark.xdist_group('one')


@pytest.mark.parametrize('n', range(8))
def test_grouped(n):
    pathlib.Path(f'ran_{n}').write_text(os.environ['PYTEST_XDIST_WORKER'])
"""


@pytest.mark.slow
def test_every_test_of_a_group_runs_on_one_worker(tmp_path):
    (tmp_path / 'pytest.ini').write_text('[pytest]\naddopts = --dist loadgroup\n')
    (tmp_path / 'test_grouped.py').write_text(GROUPED)
    environment = dict(os.environ)
    environment.pop('PYTEST_ADDOPTS', None)
    done = subprocess.run(
        [sys.executable, '-m', 'pytest', '-n', '2', '-p', 'no:cacheprovider', '-q'],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
    workers = {path.name: path.read_text() for path in sorted(tmp_path.glob('ran_*'))}
    assert len(workers) == 8, workers
    assert len(set(workers.values())) == 1, workers
