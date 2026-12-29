# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""One process drives an installation's scope, and a process drives one real scope.

``_lumascope.modules.lvp_lock.take_instance_lock`` is a host's take, made before the
GUI or the REST server loads anything that opens the scope: a take the
system refuses is answered None, so ``python -m lumascope.rest``
(``_lumascope.rest.headless``) refuses to start while one is held, saying
``ALREADY_RUNNING`` and nothing more, and the take's log line names the
port, the system's error and the program holding it, wherever a bind on
127.0.0.1 meets it. Every real scope takes the same lock where its hardware
opens (``take_scope_lock``, from ``_init_minimal``), however it is built:
refused with ``ScopeInUseError`` while another process holds it or another
real scope in this process is open, with nothing opened; given back at the
scope's ``disconnect()``, whatever that raised, or when its constructor
raises. A simulated scope takes none. A script's refusal names the other
process (``held_by``).

Each holder is an installation of its own on a free port; another process
is a subprocess holding the port.
"""

import contextlib
import errno
import json
import logging
import os
import pathlib
import socket
import subprocess
import sys
import threading

import psutil
import pytest

import _lumascope
import _lumascope.modules.lumascope_api._lumascope as lumascope_module
from _lumascope.modules.exceptions import (
    DisconnectStep,
    InstallationFileError,
    ScopeDisconnectFailedError,
    ScopeInUseError,
)
from _lumascope.modules.lvp_lock import ALREADY_RUNNING, LvpLock, take_instance_lock
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings, installation_of_its_own
from tests.scope_fakes import construct_scope

# The server's test takes the installation's own lock, so the file runs on
# one worker (`--dist loadgroup`, in the pytest addopts).
pytestmark = pytest.mark.xdist_group('installation_lock')

# Takes the instance lock on the port it is given, as a running LumaViewPro
# does, and holds it until its stdin closes; says 'held', or 'taken' when a
# process outside the test already holds it. Yielded with the holder's
# process id.
_HOLD = (
    'import sys\n'
    'from _lumascope.modules.lvp_lock import LvpLock\n'
    'lock = LvpLock(int(sys.argv[1]))\n'
    'try:\n'
    '    lock.lock()\n'
    "    print('held', flush=True)\n"
    'except OSError:\n'
    "    print('taken', flush=True)\n"
    'sys.stdin.read()\n'
)
# Listens on the address it is given, as a program that is not LumaViewPro
# might, until its stdin closes; says the port, a free one the system picks,
# never the one it is told to leave. It picks by binding the address itself: a
# port free on one address can be held on another. An IPv6 socket is
# dual-stack, as the system's default makes it on macOS and Linux.
_LISTEN = (
    'import socket, sys\n'
    'address = sys.argv[1]\n'
    "family = socket.AF_INET6 if ':' in address else socket.AF_INET\n"
    'while True:\n'
    '    listener = socket.socket(family)\n'
    '    if family == socket.AF_INET6:\n'
    '        listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)\n'
    '    listener.bind((address, 0))\n'
    '    port = listener.getsockname()[1]\n'
    '    if port != int(sys.argv[2]):\n'
    '        break\n'
    '    listener.close()\n'
    'listener.listen(1)\n'
    'print(port, flush=True)\n'
    'sys.stdin.read()\n'
)
# The bind's error for a held address: errno's on macOS and Linux, Winsock's
# on Windows, where a socket's OSError carries the WSA code.
_ADDRESS_IN_USE = {errno.EADDRINUSE} | (
    {errno.WSAEADDRINUSE} if hasattr(errno, 'WSAEADDRINUSE') else set()
)
# Where the holder imports _lumascope from: the folder this test imports it from.
_PACKAGES = str(pathlib.Path(_lumascope.__file__).resolve().parents[1])


def _shipped_port() -> int:
    """The shipped lock port: Linux hands it out as a free one too, and conftest fails a test that takes it."""
    template = pathlib.Path(_PACKAGES).parent / 'data' / 'settings.json'
    return json.loads(template.read_text(encoding='utf-8'))['lvp_lock_port']


def _free_port() -> int:
    """A port free now on 127.0.0.1, never the shipped lock port."""
    shipped = _shipped_port()
    while True:
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        if port != shipped:
            return port


def _installation_on(port: int):
    root = installation_of_its_own()
    (root / 'data' / 'current.json').write_text(json.dumps({'lvp_lock_port': port}))
    return root


@contextlib.contextmanager
def _another_process(script: str, *arguments: str):
    """What the script says once it is up, and its process id; it runs until the block ends."""
    holder = subprocess.Popen(
        [sys.executable, '-c', script, *arguments],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env={**os.environ, 'PYTHONPATH': _PACKAGES},
    )
    try:
        said = holder.stdout.readline().decode().strip()
        assert said, 'the other process ended before it said anything'
        yield said, holder.pid
    finally:
        holder.stdin.close()
        holder.wait(timeout=10)


def _held_by_another_process(port: int):
    return _another_process(_HOLD, str(port))


def _another_process_can_take(port: int) -> bool:
    with _held_by_another_process(port) as (said, _pid):
        return said == 'held'


def _scope_threads() -> set[threading.Thread]:
    """The scope threads running now, as objects: another test's leftover has the same name."""
    return {
        t
        for t in threading.enumerate()
        if t.name in ('IO_WORKER', 'CAMERA_WORKER', 'motion-monitor')
    }


def _refusals_logged(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith('[LVP Lock ]')]


def test_a_second_bind_on_a_held_port_is_refused():
    """Regression for #559: without SO_REUSEADDR, which on Windows allows a
    live double-bind, a second lock on a held port is refused by the system."""
    port = _free_port()
    with LvpLock(lock_port=port) as first:
        first.lock()
        with LvpLock(lock_port=port) as second, pytest.raises(OSError) as refused:
            second.lock()
    assert refused.value.errno in _ADDRESS_IN_USE


def test_a_host_take_is_answered_none_and_logs_the_port_and_its_holder(caplog):
    port = _free_port()
    root = _installation_on(port)
    caplog.set_level(logging.ERROR, logger='LVP.modules.lvp_lock')
    with _held_by_another_process(port) as (said, holder):
        assert said == 'held'
        assert take_instance_lock(root) is None

    [logged] = _refusals_logged(caplog)
    assert logged.startswith(f'[LVP Lock ] Port {port} was refused (')
    assert f'held by process {holder}, ' in logged
    taken = take_instance_lock(root)
    assert taken is not None
    taken.close()


def test_a_stored_port_the_setting_does_not_take_is_answered_by_the_shipped_port_and_told():
    """A hand-edited ``lvp_lock_port`` crashed the launch (TypeError,
    OverflowError) or bound a port it never named; it is judged by the
    setting's one rule where the lock reads it, so the launch takes the
    shipped port, and preparation replaces the stored value and tells it."""

    from _lumascope.modules import settings_init

    answered = {}
    for stored in ('abc', 70000, -1, 43101.5):
        root = installation_of_its_own()
        shipped_port = _free_port()
        template = json.loads((root / 'data' / 'settings.json').read_text())
        template['lvp_lock_port'] = shipped_port
        (root / 'data' / 'settings.json').write_text(json.dumps(template))
        (root / 'data' / 'current.json').write_text(
            json.dumps({**template, 'lvp_lock_port': stored})
        )

        taken = take_instance_lock(root)
        try:
            bound = taken.port
        finally:
            taken.close()
        prepared = settings_init.prepare_settings(
            logging.getLogger(__name__), str(root), fall_back_to_template=False
        )
        told = [
            (old, new == shipped_port)
            for path, old, new in settings_init.take_stored_replacements(prepared)
            if path == 'lvp_lock_port'
        ]
        answered[stored] = (bound == shipped_port, prepared['lvp_lock_port'] == shipped_port, told)

    assert answered == {
        stored: (True, True, [(stored, True)]) for stored in ('abc', 70000, -1, 43101.5)
    }


# Windows lets a same-user program on the wildcard share the port with a
# bind on 127.0.0.1, so there the take succeeds.
@pytest.mark.skipif(sys.platform == 'win32', reason='Windows binds beside a wildcard holder')
def test_a_refused_take_logs_the_program_on_any_address_over_loopback(caplog):
    caplog.set_level(logging.ERROR, logger='LVP.modules.lvp_lock')
    named = {}
    for address in ('127.0.0.1', '0.0.0.0', '::'):
        caplog.clear()
        with _another_process(_LISTEN, address, str(_shipped_port())) as (port, holder):
            answer = take_instance_lock(_installation_on(int(port)))
        [logged] = _refusals_logged(caplog)
        named[address] = (answer, f'held by process {holder}, ' in logged)

    assert named == dict.fromkeys(named, (None, True))


def test_a_holder_whose_command_line_cannot_be_read_is_logged_by_its_program(monkeypatch, caplog):
    port = _free_port()
    root = _installation_on(port)
    caplog.set_level(logging.ERROR, logger='LVP.modules.lvp_lock')

    # A stand-in by design: a process of this account always lets its
    # command line be read; another account's is the case.
    def refused_command_line(process):
        raise psutil.AccessDenied(process.pid)

    monkeypatch.setattr(psutil.Process, 'cmdline', refused_command_line)
    with _held_by_another_process(port) as (said, holder):
        assert said == 'held'
        assert take_instance_lock(root) is None

    [logged] = _refusals_logged(caplog)
    assert f'held by process {holder}, {psutil.Process().name()}.' in logged


def test_every_real_scope_is_refused_naming_the_other_process_that_holds_the_lock(no_hardware):
    port = _free_port()
    root = _installation_on(port)
    builds = {
        'Lumascope()': lambda: construct_scope(installation_path=root),
        'create(simulate=False)': lambda: ScopeSession.create(
            complete_settings(), installation_path=str(root)
        ),
    }
    before = _scope_threads()
    answered = {}
    with _held_by_another_process(port) as (said, holder):
        assert said == 'held'
        for name, build in builds.items():
            try:
                build()
            except ScopeInUseError as refused:
                answered[name] = (
                    refused.reason,
                    refused.held_by and refused.held_by.pid,
                    f'process {holder}, ' in str(refused),
                )
            else:
                answered[name] = 'opened'

    assert answered == dict.fromkeys(builds, ('scope_in_use', holder, True))
    assert _scope_threads() - before == set()


def test_a_process_drives_one_real_scope(no_hardware):
    first = construct_scope(installation_path=installation_of_its_own())
    try:
        with pytest.raises(ScopeInUseError) as refused:
            construct_scope(installation_path=installation_of_its_own())
    finally:
        first.disconnect()
    # This process's own scope holds it: no other process to name.
    assert refused.value.held_by is None

    second = construct_scope(installation_path=installation_of_its_own())
    second.disconnect()


def test_a_real_session_under_a_host_take_opens_and_leaves_the_take_held(no_hardware):
    port = _free_port()
    root = _installation_on(port)
    host = take_instance_lock(root)
    try:
        session = ScopeSession.create(complete_settings(), installation_path=str(root))
        session.shutdown()
        assert not _another_process_can_take(port)
    finally:
        host.close()
    assert _another_process_can_take(port)


def test_a_host_composes_again_after_a_refused_bring_up_whose_teardown_raised(
    no_hardware, monkeypatch
):
    """The GUI's fallback recompose: the first session's bring-up is
    refused and its teardown's raise is reported, not raised; the scope's
    take was given back all the same, so the second session opens."""
    port = _free_port()
    root = _installation_on(port)
    real_disconnect = lumascope_module.Lumascope._disconnect

    # A stand-in by design: no simulated part raises from its teardown.
    def raising_disconnect(scope):
        real_disconnect(scope)
        raise ScopeDisconnectFailedError(
            {(Board.CAMERA, DisconnectStep.DISCONNECT): RuntimeError('did not close')}
        )

    def refused_bring_up(session, replaced):
        raise PermissionError('the bring-up was refused')

    host = take_instance_lock(root)
    try:
        with monkeypatch.context() as patched:
            patched.setattr(lumascope_module.Lumascope, '_disconnect', raising_disconnect)
            patched.setattr(ScopeSession, '_configure_scope', refused_bring_up)
            with pytest.raises(PermissionError):
                ScopeSession.create(complete_settings(), installation_path=str(root))
        again = ScopeSession.create(complete_settings(), installation_path=str(root))
        again.shutdown()
    finally:
        host.close()


def test_a_real_scope_gives_the_lock_back_at_disconnect(no_hardware):
    port = _free_port()
    scope = construct_scope(installation_path=_installation_on(port))
    assert not _another_process_can_take(port)

    scope.disconnect()

    assert _another_process_can_take(port)


def test_a_real_scope_gives_the_lock_back_at_a_disconnect_that_raises(no_hardware, monkeypatch):
    port = _free_port()
    scope = construct_scope(installation_path=_installation_on(port))
    real_disconnect = lumascope_module.Lumascope._disconnect

    # A stand-in by design: no simulated part raises from its teardown.
    def raising_disconnect(scope):
        real_disconnect(scope)
        raise ScopeDisconnectFailedError(
            {(Board.CAMERA, DisconnectStep.DISCONNECT): RuntimeError('did not close')}
        )

    monkeypatch.setattr(lumascope_module.Lumascope, '_disconnect', raising_disconnect)
    with pytest.raises(ScopeDisconnectFailedError):
        scope.disconnect()

    assert _another_process_can_take(port)


def test_a_constructor_that_raises_after_its_take_leaves_nothing_running(no_hardware, monkeypatch):
    def missing_timing(scope):
        raise InstallationFileError(scope.installation_path / 'camera_timing.json', 'is missing')

    port = _free_port()
    root = _installation_on(port)
    before = _scope_threads()
    monkeypatch.setattr(lumascope_module.Lumascope, '_read_camera_timing', missing_timing)

    with pytest.raises(InstallationFileError):
        construct_scope(installation_path=root)

    assert _scope_threads() - before == set()
    assert _another_process_can_take(port)


def test_a_constructor_that_raises_closes_the_parts_it_opened(monkeypatch):
    def missing_timing(scope):
        raise InstallationFileError(scope.installation_path / 'camera_timing.json', 'is missing')

    opened = []

    def keeping(build):
        def kept(*args, **kwargs):
            built = build(*args, **kwargs)
            opened.append(built[0] if isinstance(built, tuple) else built)
            return built

        return kept

    scope_class = lumascope_module.Lumascope
    for builder in ('_build_simulated_motor_board', '_build_simulated_led_board'):
        monkeypatch.setattr(
            scope_class, builder, staticmethod(keeping(getattr(scope_class, builder)))
        )
    monkeypatch.setattr(
        lumascope_module.camera_registry,
        'create',
        keeping(lumascope_module.camera_registry.create),
    )
    monkeypatch.setattr(scope_class, '_read_camera_timing', missing_timing)

    with pytest.raises(InstallationFileError):
        construct_scope(simulate=True)

    assert [(type(part).__name__, part.is_connected()) for part in opened] == [
        ('SimulatedMotorBoard', False),
        ('SimulatedLEDBoard', False),
        ('SimulatedCamera', False),
    ]


def test_a_take_closed_twice_gives_back_one_take():
    port = _free_port()
    root = _installation_on(port)
    first = take_instance_lock(root)
    second = take_instance_lock(root)

    first.close()
    first.close()

    assert not _another_process_can_take(port)
    second.close()
    assert _another_process_can_take(port)


def test_a_simulated_scope_takes_no_lock(no_hardware):
    port = _free_port()
    root = _installation_on(port)
    with _held_by_another_process(port):
        scope = construct_scope(simulate=True, installation_path=root)
        scope.disconnect()


def test_the_server_does_not_start_beside_a_holder_says_only_that_and_logs_the_holder(
    monkeypatch, capsys, caplog, a_host_in_this_process
):
    import _lumascope.modules.path_utils
    from _lumascope.rest.headless import main

    port = _free_port()
    root = _installation_on(port)
    monkeypatch.setattr(_lumascope.modules.path_utils, 'get_source_root', lambda *_args: root)

    caplog.set_level(logging.ERROR, logger='LVP.modules.lvp_lock')
    with _held_by_another_process(port) as (said, holder):
        assert said == 'held'
        assert main(['--simulate']) == 1
    assert capsys.readouterr().err == ALREADY_RUNNING + '\n'
    [logged] = _refusals_logged(caplog)
    assert f'held by process {holder}, ' in logged


def test_the_server_prints_a_corrupt_current_json_exits_1_and_gives_the_lock_back(
    monkeypatch, capsys, a_host_in_this_process
):
    import _lumascope.modules.path_utils
    from _lumascope.rest.headless import main

    port = _free_port()
    root = installation_of_its_own()
    current = root / 'data' / 'current.json'
    current.write_text(json.dumps({'microscope': 'LS850', 'lvp_lock_port': port}))
    monkeypatch.setattr(_lumascope.modules.path_utils, 'get_source_root', lambda *_args: root)

    assert main(['--simulate']) == 1
    said = capsys.readouterr()
    assert said.err.strip().splitlines() == [
        f"{current}: missing required keys: ['frame', 'live_folder']. "
        'App cannot start without these keys.'
    ]
    assert 'REST server:' not in said.out
    assert _another_process_can_take(port)


def test_the_server_prints_a_model_it_does_not_know_exits_1_and_gives_the_lock_back(
    monkeypatch, capsys, a_host_in_this_process
):
    import _lumascope.modules.path_utils
    from _lumascope.rest.headless import main

    port = _free_port()
    root = installation_of_its_own()
    (root / 'data' / 'current.json').write_text(
        json.dumps(complete_settings(microscope='LS999', lvp_lock_port=port))
    )
    monkeypatch.setattr(_lumascope.modules.path_utils, 'get_source_root', lambda *_args: root)

    assert main(['--simulate']) == 1
    said = capsys.readouterr()
    # The refusal's own words, not the crash hook's class-prefixed line.
    [line] = said.err.strip().splitlines()
    # Named by the setting the operator's current.json holds it under.
    assert line.startswith('microscope must be a model in the scope catalog, one of ')
    assert "'LS999' is not one." in line
    assert 'LS850' in line
    assert 'REST server:' not in said.out
    assert _another_process_can_take(port)


def test_the_server_takes_no_host():
    from _lumascope.rest.headless import main

    with pytest.raises(SystemExit) as refused:
        main(['--host', '0.0.0.0'])
    assert refused.value.code == 2
