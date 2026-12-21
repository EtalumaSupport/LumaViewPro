# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The memory a call holds at its peak, measured in a Python of its own.

``tracemalloc`` counts every thread's allocations, so in a test worker a
simulated camera another test left streaming adds its frames to whatever is
being measured, and a bound on the peak fails on some runs and not others.
A test that bounds a peak therefore measures it in a child, where the call is
the only thing running.
"""

import gc
import json
import pathlib
import subprocess
import sys
import tracemalloc
from collections.abc import Callable
from typing import Any

from tests.bench_results import launched_from, linked_checkout


def peak_of(call: Callable[[], object]) -> int:
    """The bytes ``call`` holds at its peak. For a ``measured_alone`` script, never a test's own process."""
    gc.collect()
    tracemalloc.start()
    try:
        call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def measured_alone(tmp_path: pathlib.Path, script: str, *args: str) -> Any:
    """What ``script`` prints as JSON on its last line, run in a Python of its own.

    The script takes its peaks with ``peak_of`` and finds ``args`` in
    ``sys.argv[1:]``.
    """
    folder = linked_checkout(tmp_path / 'measured_alone')
    child = subprocess.run(
        [sys.executable, '-c', script, *args],
        cwd=str(folder),
        env=launched_from(folder),
        capture_output=True,
        text=True,
    )
    assert child.returncode == 0, child.stderr
    return json.loads(child.stdout.splitlines()[-1])
