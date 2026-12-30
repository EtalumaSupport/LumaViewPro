# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Off-bench tests for the profiler ground-truth check (tools/profiling/ground_truth.py)
and the synthetic workload's split partitioning.

The real ground-truth RUN needs the sampler attached to a live process (under
sudo on macOS), but the check LOGIC -- does a recovered split within error PASS,
does a wrong split or a busy idle thread FAIL, does a GIL-free run that lost its
CPU FAIL -- is pure and testable here against synthetic artifacts. A seeded
50/50 artifact must go red where the true split is 70/30.
"""

import subprocess
import sys

import pytest

from tools.profiling import ground_truth
from tools.profiling._synthetic_workload import ITERS_PER_CYCLE, iter_counts
from tools.profiling.ground_truth import (
    check_gil_free,
    check_identity,
    recovered_split,
    write_verdicts,
)


def _artifact(functions, total_cpu_cores=1.0):
    # functions: list of (leaf_name, cpu_cores, err_cores_95)
    return {
        'manifest': {'total_process_cpu_cores': total_cpu_cores, 'sampler': 'austin -c'},
        'functions': [{'function': n, 'cpu_cores': c, 'err_cores_95': e} for n, c, e in functions],
    }


# Leaf strings carry the source location, so the check must substring-match.
_A = '_hot_a (tools/profiling/_synthetic_workload.py:63)'
_B = '_hot_b (tools/profiling/_synthetic_workload.py:71)'
_SLEEP = '_idle_sleeper (tools/profiling/_synthetic_workload.py:79)'


class TestIterCounts:
    def test_partitions_at_split(self):
        a, b = iter_counts(0.7, total=1000)
        assert (a, b) == (700, 300)

    def test_sums_to_total(self):
        for split in (0.0, 0.3, 0.5, 0.7, 1.0):
            a, b = iter_counts(split, total=ITERS_PER_CYCLE)
            assert a + b == ITERS_PER_CYCLE

    def test_rejects_out_of_range(self):
        with pytest.raises(ValueError):
            iter_counts(1.5)


class TestRecoveredSplit:
    def test_normalizes_over_hot_pair_ignoring_overhead(self):
        # 0.70 / 0.30 in the hot pair, plus unrelated overhead leaves that must
        # not shift the ratio.
        art = _artifact(
            [
                (_A, 0.70, 0.02),
                (_B, 0.30, 0.02),
                ('run_workload (...)', 0.05, 0.01),
                ('range (builtin)', 0.03, 0.01),
            ]
        )
        assert recovered_split(art) == pytest.approx(0.70, abs=1e-9)

    def test_zero_when_no_hot_samples(self):
        art = _artifact([('other (...)', 1.0, 0.02)])
        assert recovered_split(art) == 0.0


class TestCheckIdentity:
    def test_pass_when_recovered_matches_known(self):
        art = _artifact([(_A, 0.70, 0.02), (_B, 0.30, 0.02), (_SLEEP, 0.0, 0.0)])
        result = check_identity(art, expected_a_share=0.70)
        assert result.passed
        assert result.recovered_a_share == pytest.approx(0.70, abs=1e-9)

    def test_recovered_a_share_single_sources_recovered_split(self):
        # check_identity must report the SAME ratio as the standalone
        # recovered_split helper -- they share one formula so the ground-truth
        # verdict and the helper cannot silently diverge.
        art = _artifact([(_A, 0.62, 0.02), (_B, 0.38, 0.02), (_SLEEP, 0.0, 0.0)])
        result = check_identity(art, expected_a_share=0.62)
        assert result.recovered_a_share == recovered_split(art)

    def test_fail_when_split_wrong(self):
        # Seeded 50/50 where the truth is 70/30: the profiler would be lying.
        art = _artifact([(_A, 0.50, 0.02), (_B, 0.50, 0.02), (_SLEEP, 0.0, 0.0)])
        result = check_identity(art, expected_a_share=0.70)
        assert not result.passed
        assert 'outside tolerance' in result.report

    def test_fail_when_idle_thread_burns_cpu(self):
        # Correct split, but the sleeper shows real CPU -> idle miscounted.
        art = _artifact([(_A, 0.70, 0.02), (_B, 0.30, 0.02), (_SLEEP, 0.30, 0.02)])
        result = check_identity(art, expected_a_share=0.70)
        assert not result.passed
        assert 'idle thread counted as CPU' in result.report

    def test_fail_when_no_hot_samples(self):
        art = _artifact([('other (...)', 1.0, 0.02)])
        result = check_identity(art, expected_a_share=0.70)
        assert not result.passed

    def test_tolerance_widens_with_sampling_error(self):
        # A recovered 0.66 vs known 0.70 passes only because the reported error
        # is large; the same 0.04 miss with tiny error fails.
        wide = _artifact([(_A, 0.66, 0.10), (_B, 0.34, 0.10), (_SLEEP, 0.0, 0.0)])
        tight = _artifact([(_A, 0.66, 0.005), (_B, 0.34, 0.005), (_SLEEP, 0.0, 0.0)])
        assert check_identity(wide, 0.70).passed
        assert not check_identity(tight, 0.70).passed


_GIL_FREE = '_hot_gil_free (tools/profiling/_synthetic_workload.py:117)'


class TestGilFree:
    def test_a_sampler_that_keeps_gil_free_cpu_passes(self):
        result = check_gil_free(
            _artifact([(_GIL_FREE, 0.97, 0.01), (_SLEEP, 0.004, 0.002)], total_cpu_cores=1.0)
        )
        assert result.passed
        assert result.gil_free_share == pytest.approx(0.97)

    def test_a_sampler_that_counts_only_the_gil_holder_fails(self):
        # The GIL-free worker holds no GIL, so a GIL-only sampler gives it nothing
        # and the process's whole core lands elsewhere.
        result = check_gil_free(
            _artifact([(_GIL_FREE, 0.02, 0.01), ('<no Python frame>', 0.95, 0.01)])
        )
        assert not result.passed
        assert 'GIL released was lost' in result.report

    def test_a_sleeper_counted_as_cpu_fails_even_with_the_work_kept(self):
        result = check_gil_free(
            _artifact([(_GIL_FREE, 0.95, 0.01), (_SLEEP, 0.40, 0.01)], total_cpu_cores=1.0)
        )
        assert not result.passed
        assert 'idle thread counted as CPU' in result.report


def test_the_verdicts_are_saved_beside_the_profiles(tmp_path):
    split = check_identity(_artifact([(_A, 0.70, 0.01), (_B, 0.30, 0.01)]), 0.7)
    gil_free = check_gil_free(_artifact([(_GIL_FREE, 0.97, 0.01)], total_cpu_cores=1.0))

    path = write_verdicts([split, gil_free], tmp_path)

    assert path.parent == tmp_path
    assert path.read_text() == split.report + '\n\n' + gil_free.report + '\n'


def test_the_process_profiled_is_the_one_the_workload_names(tmp_path, monkeypatch):
    # A Windows venv's python.exe is a launcher: the process started is not the
    # one that burns, and the workload's first line names the one that does.
    profiled = []
    artifact = tmp_path / 'artifact.json'
    artifact.write_text('{}', encoding='utf-8')
    start = subprocess.Popen

    # a stand-in by design: a launcher, which this host's Python does not have.
    def launch(command, **kwargs):
        line = 'synthetic_workload pid=4242 split=0.7'
        script = f'import time; print({line!r}, flush=True); time.sleep(60)'
        return start([sys.executable, '-c', script], **kwargs)

    monkeypatch.setattr(ground_truth.subprocess, 'Popen', launch)
    # a stand-in by design: the sampler needs root to attach on macOS.
    monkeypatch.setattr(ground_truth, 'profile', lambda **asked: profiled.append(asked) or artifact)

    ground_truth._profile_workload(['--split', '0.7'], 'probe', 1, 50, tmp_path)

    assert [asked['pid'] for asked in profiled] == [4242]
