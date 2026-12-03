# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Simulated sessions and Qt windows in installations of their own, safe to run several at once.

Everything a LumaViewPro session writes goes under its installation folder
(``data/``, the live folder, ``logs/``), and the only thing it shares with
another process is the instance lock, a TCP port read from the installation's
settings. ``make_installation`` builds a folder of its own in the system's
temporary folder: ``src`` and ``qt`` linked to this checkout, ``data``
copied with no ``current.json``, an empty ``capture`` live folder, and a free
lock port, the recipe the Kivy simulator runs follow. The launch folder is
the folder ``src`` is found in, links not followed, so a process started
there keeps its logs and settings there.

Two ways to use one:

- ``Installation.run_host(...)`` runs the Qt window (``lumaviewpro_qt.py``)
  from the folder, in a process of its own, and returns when it exits; with
  ``--quit-after``, ``--screenshot``, ``--stats`` and ``--show-panel`` it is a
  check with nobody at the screen.
- ``isolated_session(installation)`` brings a simulated session up in this
  process, for a check of what a panel asks the API, with no window. It must
  be the first import of the API in the process (``enter`` says why when it
  is not), so a test module imports ``qt.testing`` before anything else of
  LumaViewPro's.

``remove()`` deletes the folder once its logs have been read.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
from collections.abc import Iterator

REPO = pathlib.Path(__file__).resolve().parents[1]

# What an installation links to the checkout, and what it copies: a copied
# file is one the running program writes, or one whose own folder decides
# where the program finds its data.
_LINKED = ('src', 'qt', 'version.txt', 'README.md', 'pyproject.toml', 'requirements.txt')
_COPIED_FILES = ('lumaviewpro_qt.py',)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


@dataclasses.dataclass(frozen=True)
class Installation:
    """A LumaViewPro installation folder of its own.

    Attributes:
        root: The folder.
        lock_port: The instance lock's port its settings name.
    """

    root: pathlib.Path

    @property
    def lock_port(self) -> int:
        return json.loads((self.root / 'data' / 'settings.json').read_text())['lvp_lock_port']

    @property
    def log_dir(self) -> pathlib.Path:
        return self.root / 'logs' / 'LVP_Log'

    @property
    def live_folder(self) -> pathlib.Path:
        return self.root / 'capture'

    def run_host(
        self, *flags: str, timeout_s: float = 180.0, env: dict | None = None
    ) -> subprocess.CompletedProcess:
        """Run the Qt window from this folder with ``flags``; returns when it exits.

        The interpreter is this one. Its output is captured, as text.
        """
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        if env:
            environment.update(env)
        return subprocess.run(
            [sys.executable, str(self.root / 'lumaviewpro_qt.py'), *flags],
            cwd=self.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )

    def errors_log(self) -> str:
        """The errors log's text, empty when nothing was logged at ERROR."""
        path = self.log_dir / 'lumaviewpro_errors.log'
        return path.read_text(errors='replace') if path.exists() else ''

    def remove(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


def make_installation(*, microscope: str | None = None, prefix: str = 'lvp_qt_') -> Installation:
    """A fresh installation folder in the system's temporary folder.

    Its settings are the shipped template's with a free lock port, the live
    folder inside it, and the objective confirmed for the model's light path
    so bring-up asks no objective question.

    Args:
        microscope: The model to simulate; None keeps the template's.
        prefix: The folder name's start, to tell a run's folder apart.
    """
    root = pathlib.Path(tempfile.mkdtemp(prefix=prefix))
    for name in _LINKED:
        (root / name).symlink_to(REPO / name)
    for name in _COPIED_FILES:
        shutil.copy2(REPO / name, root / name)
    shutil.copytree(REPO / 'data', root / 'data', symlinks=True)
    (root / 'data' / 'current.json').unlink(missing_ok=True)
    (root / 'capture').mkdir()

    settings_path = root / 'data' / 'settings.json'
    settings = json.loads(settings_path.read_text())
    if microscope is not None:
        settings['microscope'] = microscope
    models = json.loads((root / 'data' / 'scopes.json').read_text())['Models']
    settings['objective_confirmed'] = (
        'turret' if models[settings['microscope']]['Turret'] else 'turretless'
    )
    settings['lvp_lock_port'] = _free_port()
    settings['live_folder'] = str(root / 'capture')
    settings_path.write_text(json.dumps(settings, indent=2))
    return Installation(root)


def enter(installation: Installation) -> None:
    """Make this process's API the installation's, so its logs go there; before the API's first import.

    Raises:
        RuntimeError: the API was already imported from another folder, so
            this process's logs would go to that folder's ``logs``.
    """
    loaded = sys.modules.get('_lumascope')
    if loaded is not None:
        from _lumascope.modules.path_utils import launch_root

        if launch_root() != installation.root:
            raise RuntimeError(
                f'the API was imported from {launch_root()} before qt.testing.enter; '
                'import qt.testing first and enter the installation before anything imports _lumascope'
            )
        return
    sys.path.insert(0, str(installation.root / 'src'))
    sys.path.insert(0, str(installation.root))


@contextlib.contextmanager
def isolated_session(installation: Installation, *, run_startup: bool = True) -> Iterator[object]:
    """A simulated session on ``installation``, its startup motion run; shut down on leaving.

    No UI dispatcher is set, so the session's callbacks run on the thread
    that dispatches them.
    """
    enter(installation)
    from _lumascope.modules.scope_session import ScopeSession

    root = str(installation.root)
    session = ScopeSession.create(
        ScopeSession.load_user_settings(root),
        source_path=root,
        simulate=True,
        warn_pre_release=False,
        settings_file=ScopeSession.user_settings_file(root),
    )
    try:
        if run_startup:
            session.run_application_session()
        yield session
    finally:
        session.shutdown()
