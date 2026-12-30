# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Start the built REST server once, simulated, and refuse a build where it does not answer.

The server's program sits in a folder of its own and finds its libraries, and
the installation, in the folder above. ``--help`` answers in a build that gets
the second wrong, so the build asks the server for what a client asks.
``build.ps1`` runs this on PyInstaller's own output, never on the installer's
copy of it: a server that is not installed writes its logs into the tree it is in.

It runs on a copy of the shipped ``data`` with two free ports in its settings,
so neither a LumaViewPro open on the build PC nor another program holding the
shipped ports decides the answer.
"""

from __future__ import annotations

import json
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Sequence

# The simulated scope homes before the server answers, about 15 s; the rest is
# a build PC's first start of files its virus scanner has not seen.
ANSWER_WITHIN_S = 180.0


def _free_ports(count: int) -> list[int]:
    """Ports nothing holds now, each different: all are held until the last is found."""
    held = [socket.socket(socket.AF_INET, socket.SOCK_STREAM) for _ in range(count)]
    try:
        for one in held:
            one.bind(('127.0.0.1', 0))
        return [one.getsockname()[1] for one in held]
    finally:
        for one in held:
            one.close()


def _copy_with_free_ports(data: pathlib.Path, installation: pathlib.Path) -> int:
    """Copy the shipped ``data`` into ``installation`` with ports of its own; return the REST port."""
    copied = installation / 'data'
    shutil.copytree(data, copied, ignore=shutil.ignore_patterns('current.json'))
    settings_file = copied / 'settings.json'
    settings = json.loads(settings_file.read_text(encoding='utf-8'))
    rest_port, settings['lvp_lock_port'] = _free_ports(2)
    settings['rest_api']['port'] = rest_port
    settings_file.write_text(json.dumps(settings, indent=4), encoding='utf-8')
    return rest_port


def answered_version(
    server: Sequence[str], data: pathlib.Path, *, within_s: float = ANSWER_WITHIN_S
) -> str:
    """Return the version the server ``server`` starts answers with, and stop it.

    Args:
        server: The command that starts it, without its flags.
        data: The shipped ``data`` folder it runs on a copy of.
        within_s: How long it has to answer.

    Raises:
        SystemExit: it ended, or did not answer in time, with what it printed.
    """
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        installation = pathlib.Path(scratch) / 'installation'
        port = _copy_with_free_ports(data, installation)
        url = f'http://127.0.0.1:{port}/api/v1/app_version'
        printed_file = pathlib.Path(scratch) / 'printed.txt'
        with printed_file.open('wb') as printed:
            running = subprocess.Popen(
                [*server, '--simulate', '--installation', str(installation)],
                stdout=printed,
                stderr=subprocess.STDOUT,
            )
            try:
                give_up_at = time.monotonic() + within_s
                failure = f'did not answer {url} within {within_s:.0f} s'
                while time.monotonic() < give_up_at:
                    if running.poll() is not None:
                        failure = f'ended with exit code {running.returncode} before it answered'
                        break
                    try:
                        with urllib.request.urlopen(url, timeout=5) as answer:
                            return json.load(answer)
                    except urllib.error.HTTPError as refused:
                        failure = f'answered {url} with {refused.code}'
                        break
                    except OSError:
                        # Not listening yet.
                        time.sleep(0.2)
            finally:
                running.kill()
                running.wait()
        said = printed_file.read_text(encoding='utf-8', errors='replace').strip()
        raise SystemExit(f'FATAL: the REST server {failure}. It printed:\n{said or "(nothing)"}')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit("usage: check_rest_server.py <the server's program> <the shipped data>")
    print(f'REST server: answered, {answered_version([sys.argv[1]], pathlib.Path(sys.argv[2]))}')
