# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A bench run ends its host and removes its installation however the run ends.

``bench.run_one`` runs a condition's host in a process of its own, from an
installation of its own; a run that raises partway (a host past its time, a
sampler that cannot start) still ends the host and removes the folder, so
nothing keeps holding the scope or its files after the bench stops.
"""

import pathlib
import tempfile

import psutil
import pytest

from qt.bench import bench

pytestmark = pytest.mark.slow


def _bare_installations() -> set[pathlib.Path]:
    return set(pathlib.Path(tempfile.gettempdir()).glob('lvp_bench_bare_*'))


def test_a_run_whose_sampler_cannot_start_leaves_no_host_and_no_installation(tmp_path):
    # The bare target runs SETTLE_S plus its window, past the sampler's start.
    before = _bare_installations()
    with pytest.raises(FileNotFoundError):
        bench.run_one(
            'bare', 'bare_r1', tmp_path, 30.0, real=False, py_spy=str(tmp_path / 'no-py-spy')
        )
    assert psutil.Process().children(recursive=True) == []
    assert _bare_installations() == before
