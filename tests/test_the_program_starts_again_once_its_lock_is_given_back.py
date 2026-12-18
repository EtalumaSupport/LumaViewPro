# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The program starts again after a firmware update's close, once it has given its lock back.

``_lumascope.modules.app_environment.start_again`` closes the host's take of
the instance lock and then starts the program with the arguments it was
launched with (``restart_command``), so the new process can take the lock
itself; while another take in this process still holds the lock it starts
nothing, since the new process would refuse to start as a second copy. A
frozen build starts its executable with the arguments after its argv[0],
and tells PyInstaller's bootloader the new process is a copy of its own.

The new process here is this interpreter running a check of the lock's
port, launched as the program's argv would launch it.
"""

import json
import socket
import sys

import pytest

from _lumascope.modules.app_environment import start_again
from _lumascope.modules.lvp_lock import take_instance_lock
from tests.settings_fixtures import installation_of_its_own

# Says whether the port it is given is free to bind, and what it was told
# about PyInstaller's environment.
_CHECK = (
    'import os, socket, sys\n'
    's = socket.socket()\n'
    'try:\n'
    "    s.bind(('127.0.0.1', int(sys.argv[1])))\n"
    "    said = 'free'\n"
    'except OSError:\n'
    "    said = 'held'\n"
    "print(said, os.environ.get('PYINSTALLER_RESET_ENVIRONMENT'), flush=True)\n"
)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def _host_take_on_a_port_of_its_own():
    port = _free_port()
    root = installation_of_its_own()
    (root / 'data' / 'current.json').write_text(json.dumps({'lvp_lock_port': port}))
    take = take_instance_lock(root)
    assert take is not None
    return root, port, take


def test_a_source_run_starts_again_with_its_launch_arguments_on_a_lock_given_back(capfd):
    _root, port, take = _host_take_on_a_port_of_its_own()

    started = start_again(take, ['-c', _CHECK, str(port)])

    assert started.wait(timeout=30) == 0
    assert capfd.readouterr().out.split() == ['free', 'None']


def test_a_frozen_build_starts_its_executable_again_as_a_copy_of_its_own(capfd, monkeypatch):
    _root, port, take = _host_take_on_a_port_of_its_own()
    monkeypatch.setattr(sys, 'frozen', True, raising=False)

    # A frozen build's argv[0] is its executable, which sys.executable names.
    started = start_again(take, ['LumaViewPro.exe', '-c', _CHECK, str(port)])

    assert started.wait(timeout=30) == 0
    assert capfd.readouterr().out.split() == ['free', '1']


def test_nothing_starts_while_another_take_in_this_process_holds_the_lock():
    root, _port, take = _host_take_on_a_port_of_its_own()
    scope_take = take_instance_lock(root)
    try:
        with pytest.raises(RuntimeError, match='still holds the instance lock'):
            start_again(take, ['-c', 'raise SystemExit(3)'])
    finally:
        scope_take.close()
