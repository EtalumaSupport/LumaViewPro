# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A bench run ends its host and removes its installation however the run ends.

``bench.run_one`` runs a condition's host in a process of its own, from an
installation of its own; a run that raises partway (a host past its time, a
sampler that cannot start) still ends the host and removes the folder, so
nothing keeps holding the scope or its files after the bench stops. A run's
errors log is what that run wrote: a ``--real`` run's installation is the
checkout itself, whose errors log holds every earlier session's.
"""

import pathlib
import tempfile

import psutil
import pytest

from qt.bench import bench
from qt.testing import make_installation


def _bare_installations() -> set[pathlib.Path]:
    return set(pathlib.Path(tempfile.gettempdir()).glob('lvp_bench_bare_*'))


def _started_since(earlier: set[int]) -> list[list[str]]:
    """The command lines of this process's descendants started since ``earlier`` was taken, none under one of them.

    A descendant of an earlier child is that child's own: a simulated board
    a worker's earlier test still holds starts a ``sleep`` each second.
    """
    started = []
    for child in psutil.Process().children(recursive=True):
        try:
            if child.pid in earlier or any(parent.pid in earlier for parent in child.parents()):
                continue
            started.append(child.cmdline())
        except psutil.NoSuchProcess:
            # Ended while being read: not left running.
            continue
    return started


@pytest.mark.slow
def test_a_run_whose_sampler_cannot_start_leaves_no_host_and_no_installation(tmp_path):
    # The bare target runs SETTLE_S plus its window, past the sampler's start.
    before = _bare_installations()
    # A worker of a parallel run may hold children of its own from earlier tests.
    children_before = {child.pid for child in psutil.Process().children(recursive=True)}
    with pytest.raises(FileNotFoundError):
        bench.run_one(
            'bare', 'bare_r1', tmp_path, 30.0, real=False, py_spy=str(tmp_path / 'no-py-spy')
        )
    assert _started_since(children_before) == []
    assert _bare_installations() == before


def test_a_runs_errors_log_is_what_was_written_after_its_mark():
    installation = make_installation(prefix='lvp_bench_errors_')
    try:
        log = installation.log_dir / 'lumaviewpro_errors.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text('an earlier session [ERROR]\n', encoding='utf-8')
        mark = installation.errors_log_size()
        with log.open('a', encoding='utf-8') as appended:
            appended.write('this run [ERROR]\n')
        assert installation.errors_log(since=mark) == 'this run [ERROR]\n'
        # Rotated during the run: the new file is all the run's.
        log.write_text('after rotation [ERROR]\n', encoding='utf-8')
        assert installation.errors_log(since=mark + 100) == 'after rotation [ERROR]\n'
    finally:
        installation.remove()
