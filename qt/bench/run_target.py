# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Start the probe, then run the host it measures in this same process.

Run from the installation's folder, as a module, so the folder is first on
the path and its own ``src`` is the API every target imports:

    python -m qt.bench.run_target --target=qt --seconds=60 --out=run.json -- <the host's flags>

Targets:

- ``kivy``: the installation's ``lumaviewpro.py``, run as ``__main__``.
- ``qt``: the installation's ``lumaviewpro_qt.py``, run as ``__main__``.
- ``headless``: a session with no window (simulated when ``--simulate``
  follows ``--``): created, started, the shown channel lit, metrics on, the
  same as a GUI host but nothing drawn.
- ``bare``: the probe alone, for the OS's own timer slack.

The host's flags follow ``--`` and are the host's own (the Kivy host's walk
lights the channel and quits; the Qt host's ``--light --quit-after``).
"""

from __future__ import annotations

import argparse
import os
import pathlib
import runpy
import sys

ROOT = pathlib.Path(os.getcwd())


def _arguments(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    own, host = (
        (argv[: argv.index('--')], argv[argv.index('--') + 1 :]) if '--' in argv else (argv, [])
    )
    parser = argparse.ArgumentParser(prog='qt.bench.run_target')
    parser.add_argument('--target', required=True, choices=('kivy', 'qt', 'headless', 'bare'))
    parser.add_argument('--seconds', type=float, default=60.0)
    parser.add_argument('--out', required=True)
    parser.add_argument(
        '--maximize', action='store_true', help='maximize the Qt window once started'
    )
    parser.add_argument(
        '--frames-off',
        action='store_true',
        help='a diagnosis: the Qt live view frozen once started, drawing no frame',
    )
    return parser.parse_args(own), host


def _headless(probe, seconds: float, simulate: bool) -> None:
    """A session as a GUI host makes it, with nothing drawn; shut down once the probe has written."""
    from _lumascope.lvp_logger import start_program_logging

    start_program_logging()
    from _lumascope.modules.caller import Caller, calling
    from _lumascope.modules.scope_session import ScopeSession

    root = str(ROOT)
    with calling(Caller.GUI):
        session = ScopeSession.create(
            ScopeSession.load_user_settings(root),
            installation_path=root,
            simulate=simulate,
            settings_file=ScopeSession.user_settings_file(root),
        )
        try:
            # The startup motion's end starts the session's metrics and the
            # probe's window, SETTLE_S on, by when the light is on.
            session.startup_motion()
            session.light_shown_channel(True)
            probe.wait(seconds + 60.0)
        finally:
            session.shutdown()


def main(argv: list[str]) -> None:
    arguments, host_flags = _arguments(argv)
    sys.path.insert(0, str(ROOT / 'src'))

    from qt.bench.probe import Probe

    probe = Probe(
        arguments.target,
        arguments.seconds,
        pathlib.Path(arguments.out).resolve(),
        maximize=arguments.maximize,
        frames_off=arguments.frames_off,
    )
    probe.start()

    if arguments.target == 'bare':
        probe.wait(arguments.seconds + 60.0)
    elif arguments.target == 'headless':
        _headless(probe, arguments.seconds, simulate='--simulate' in host_flags)
    else:
        script = ROOT / ('lumaviewpro.py' if arguments.target == 'kivy' else 'lumaviewpro_qt.py')
        sys.argv = [str(script), *host_flags]
        runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main(sys.argv[1:])
