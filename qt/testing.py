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
  check that needs nobody at the screen. ``Installation.run_drive(...)`` runs
  a drive (``qt/tests/*_drive.py``) the same way, and ``drive_report`` reads
  the line it reports on.
- ``isolated_session(installation)`` brings a simulated session up in this
  process, for a check of what a panel asks the API, with no window. It must
  be the first import of the API in the process (``enter`` says why when it
  is not), so a test module imports ``qt.testing`` before anything else of
  LumaViewPro's.

``remove()`` deletes the folder once its logs have been read.

Every Qt window a check opens on the screen starts here, and says whether it
runs in front or as macOS's background app (``qt.background``): ``run_host``,
``start_host_here`` (the host in this process, for a drive that works it) and
``window_application`` (a drive's own application) each take ``background``,
with no default. A check run with a person working at the Mac runs in the
background, so it takes nobody's focus; a check of what the active window's
focus does runs in front, since a background app's window is never active;
a person watching a drive runs it in front. Another system has no background
app, so there every window runs in front. A guard
(``test_every_window_a_check_opens_starts_here``) holds every start to here.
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
_LINKED = (
    'src',
    'qt',
    'startup_window.py',
    'version.txt',
    'README.md',
    'pyproject.toml',
    'requirements.txt',
)
_COPIED_FILES = ('lumaviewpro_qt.py',)


def _as_background_app(background: bool) -> bool:
    """Whether a window asked to run in the background can: macOS alone has background apps."""
    return background and sys.platform == 'darwin'


def host_flags(flags: tuple[str, ...] | list[str], *, background: bool) -> list[str]:
    """``flags`` for the Qt window, with ``--background`` where ``background`` asks for it and the system has it."""
    return [*flags, '--background'] if _as_background_app(background) else list(flags)


def start_host_here(flags: list[str], *, background: bool) -> int:
    """Run the Qt window in this process with ``flags`` (``lumaviewpro_qt.main``); its exit code.

    For a drive that works the window from inside: it sets
    ``lumaviewpro_qt._finish_automatically`` to its own drive first.

    Args:
        background: As ``Installation.run_host``.
    """
    import lumaviewpro_qt

    return lumaviewpro_qt.main(host_flags(flags, background=background))


def window_application(name: str, *, background: bool):
    """The ``QApplication`` of a drive that opens its own window, with the window's OpenGL format.

    Its platform is the environment's (``QT_QPA_PLATFORM``), the native one
    when unset; a background app on the offscreen platform is the ordinary
    offscreen application.

    Args:
        name: The application's name, its ``argv[0]``.
        background: As ``Installation.run_host``.
    """
    from PySide6.QtWidgets import QApplication

    from qt.background import make_background_app
    from qt.live_view import request_gl_format

    request_gl_format()
    app = QApplication([name])
    if _as_background_app(background):
        make_background_app(app)
    return app


def _environment(env: dict | None) -> dict:
    """This process's environment with no ``PYTHONPATH``, so a child imports from its own folder; ``env`` set over it."""
    environment = dict(os.environ)
    environment.pop('PYTHONPATH', None)
    environment.update(env or {})
    return environment


def drive_report(done: subprocess.CompletedProcess, mark: str) -> dict:
    """The JSON a drive printed on the line starting ``mark``; fails, with the drive's output, when it did not exit 0 or print one."""
    lines = [line for line in done.stdout.splitlines() if line.startswith(mark)]
    assert done.returncode == 0 and lines, done.stdout[-3000:] + done.stderr[-4000:]
    return json.loads(lines[0][len(mark) :])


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
        self,
        *flags: str,
        background: bool,
        timeout_s: float = 180.0,
        env: dict | None = None,
    ) -> subprocess.CompletedProcess:
        """Run the Qt window from this folder with ``flags``; returns when it exits.

        The interpreter is this one. Its output is captured, as text.

        Args:
            background: Run the window as a background app (``--background``),
                taking nobody's focus, where the system has them (macOS);
                False puts it in front, for a person watching.
        """
        return subprocess.run(
            [
                sys.executable,
                str(self.root / 'lumaviewpro_qt.py'),
                *host_flags(flags, background=background),
            ],
            cwd=self.root,
            env=_environment(env),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )

    def run_drive(
        self,
        drive: str,
        *args: str,
        timeout_s: float = 600.0,
        env: dict | None = None,
    ) -> subprocess.CompletedProcess:
        """Run the drive ``qt.tests.<drive>`` from this folder with ``args``; returns when it exits.

        The interpreter is this one, its path the folder's alone, so the
        drive imports the API from the installation. Its output is captured,
        as text.

        Args:
            env: Variables set over this process's environment.
        """
        return subprocess.run(
            [sys.executable, '-m', f'qt.tests.{drive}', *args],
            cwd=self.root,
            env=_environment(env),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )

    def errors_log_size(self) -> int:
        """The errors log's size in bytes now, 0 when there is none: a mark for ``errors_log(since=)``."""
        path = self.log_dir / 'lumaviewpro_errors.log'
        return path.stat().st_size if path.exists() else 0

    def errors_log(self, since: int = 0) -> str:
        """The errors log's text, empty when nothing was logged at ERROR.

        Args:
            since: A size ``errors_log_size`` gave: only what was written
                after it, for an installation whose log holds earlier
                sessions (the bench's ``--real`` checkout). A log smaller
                than that has rotated since, and its new file, all written
                after the mark, is read whole.
        """
        path = self.log_dir / 'lumaviewpro_errors.log'
        if not path.exists():
            return ''
        with path.open('rb') as log:
            if path.stat().st_size >= since:
                log.seek(since)
            return log.read().decode(errors='replace')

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
    # What an installed scope holds once the objective question is answered:
    # on a turret model the turret's confirmation (``objectives_loader.
    # OBJECTIVE_CONFIRMED_ON_A_TURRET``), else the objective it confirmed.
    # Read from the files, since the API may not be imported before ``enter``.
    models = json.loads((root / 'data' / 'scopes.json').read_text())['Models']
    settings['objective_confirmed'] = (
        'turret' if models[settings['microscope']]['Turret'] else settings['objective_id']
    )
    settings['lvp_lock_port'] = _free_port()
    settings['live_folder'] = str(root / 'capture')
    settings_path.write_text(json.dumps(settings, indent=2))
    return Installation(root)


def install_plugin(root: pathlib.Path, module: str, source: str) -> None:
    """Install ``source`` as the plugin ``module`` in ``root``, as pip installs one: the module and its entry point."""
    (root / f'{module}.py').write_text(source, encoding='utf-8')
    info = root / f'{module}-1.0.0.dist-info'
    info.mkdir()
    (info / 'METADATA').write_text(
        f'Metadata-Version: 2.1\nName: {module.replace("_", "-")}\nVersion: 1.0.0\n',
        encoding='utf-8',
    )
    (info / 'entry_points.txt').write_text(
        f'[lvp.plugins]\n{module} = {module}\n', encoding='utf-8'
    )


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
        installation_path=root,
        simulate=True,
        settings_file=ScopeSession.user_settings_file(root),
    )
    try:
        if run_startup:
            session.startup_motion()
        yield session
    finally:
        session.shutdown()
