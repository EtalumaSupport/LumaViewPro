# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Where a bench run's results go, and where a child run of the suite keeps its own.

A bench run is a capability probe run by hand, on either target, or a
pytest run with a ``--run-*-hardware`` flag. Its console, verdicts, records,
driver log and results file all land in ``bench_results`` in the one log
folder, beside the app's own logs, so the support zip carries them. The
simulator suite's writes stay in temporary folders: a child it starts runs
from a ``linked_checkout`` with ``launched_from``'s environment, so its logs
and settings land there, never in the checkout's (the conftest's guard on
the checkout's ``logs/`` fails the run otherwise).
"""

import os
import pathlib
import shutil

from _lumascope.modules.path_utils import get_log_dir

REPO = pathlib.Path(__file__).resolve().parent.parent

# What a pytest run, a probe, the app or the real logger needs from a checkout.
_LINKED_ITEMS = (
    'src',
    'version.txt',
    'pyproject.toml',
    'tests',
    'ui',
    'startup_window.py',
    'qt',
)


def bench_results_dir() -> pathlib.Path:
    """``<log folder>/bench_results``, made if missing."""
    folder = get_log_dir() / 'bench_results'
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def linked_checkout(parent: pathlib.Path) -> pathlib.Path:
    """A folder of links into this checkout, under ``parent``, for a child run.

    The log folder follows the folder a run is launched from, links not
    followed, so a child run started here writes its logs and results into
    this folder and never into the checkout's own log folder. Start the
    child with this folder as its working directory and ``launched_from``'s
    environment: a process started inside a linked directory is handed the
    clone's path instead, and one importing through the checkout's own
    ``src`` takes the checkout for its folder.

    ``data/`` is a copy of the shipped one, without a ``current.json``: a
    child's session writes its settings there, and an installation as it
    ships carries none. ``lumaviewpro.py`` is a copy too, since Python runs
    a linked script against the clone's folder.
    """
    folder = parent / 'checkout'
    folder.mkdir(parents=True)
    for item in _LINKED_ITEMS:
        (folder / item).symlink_to(REPO / item)
    shutil.copytree(REPO / 'data', folder / 'data', ignore=shutil.ignore_patterns('current.json'))
    shutil.copy(REPO / 'lumaviewpro.py', folder / 'lumaviewpro.py')
    return folder


def launched_from(folder: pathlib.Path, **env: str) -> dict[str, str]:
    """The environment for a child started in ``folder``: it imports the package through the folder's links.

    The suite hands every child ``PYTHONPATH`` naming the checkout's own
    ``src`` (``tests/conftest.py``); this names the folder's in its place.
    ``env`` adds or overrides further variables.
    """
    return {**os.environ, 'PYTHONPATH': str(folder / 'src'), **env}
