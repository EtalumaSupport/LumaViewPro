# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""One process drives an installation's scope, and a process drives one real scope.

``_lumascope.modules.lvp_lock.take_instance_lock`` is a host's take, made before the
GUI or the REST server loads anything that opens the scope: another
process's take is answered None, so ``python -m lumascope.rest`` (``_lumascope.rest.headless``)
refuses to start while one is held. Every real scope takes the same lock
where its hardware opens (``take_scope_lock``, from ``_init_minimal``),
however it is built: refused with ``ScopeInUseError`` while another process
holds it or another real scope in this process is open, with nothing
opened; given back at the scope's ``disconnect()``, whatever that raised,
or when its constructor raises. A simulated scope takes none. A refusal for
another process's take names that process (``held_by``, and the hosts'
words, ``already_running``), so the person can find it and close it.

Each holder is an installation of its own on a free port; another process
is a subprocess holding the port.
"""

import contextlib
import json
import os
import pathlib
import socket
import subprocess
import sys
import threading

import pytest

import _lumascope
import _lumascope.modules.lumascope_api._lumascope as lumascope_module
from _lumascope.modules.exceptions import (
    DisconnectStep,
    InstallationFileError,
    ScopeDisconnectFailedError,
    ScopeInUseError,
)
from _lumascope.modules.lvp_lock import take_instance_lock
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
    "print('held' if lock.lock() else 'taken', flush=True)\n"
    'sys.stdin.read()\n'
)
# Where the holder imports _lumascope from: the folder this test imports it from.
_PACKAGES = str(pathlib.Path(_lumascope.__file__).resolve().parents[1])


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def _installation_on(port: int):
    root = installation_of_its_own()
    (root / 'data' / 'current.json').write_text(json.dumps({'lvp_lock_port': port}))
    return root


@contextlib.contextmanager
def _held_by_another_process(port: int):
    holder = subprocess.Popen(
        [sys.executable, '-c', _HOLD, str(port)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env={**os.environ, 'PYTHONPATH': _PACKAGES},
    )
    try:
        said = holder.stdout.readline().decode().strip()
        assert said in ('held', 'taken'), said
        yield said, holder.pid
    finally:
        holder.stdin.close()
        holder.wait(timeout=10)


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


def test_a_host_take_is_answered_none_while_another_process_holds_the_lock():
    port = _free_port()
    root = _installation_on(port)
    with _held_by_another_process(port):
        assert take_instance_lock(root) is None

    taken = take_instance_lock(root)
    assert taken is not None
    taken.close()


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


def test_the_server_does_not_start_beside_a_holder_and_names_it(
    monkeypatch, capsys, a_host_in_this_process
):
    import _lumascope.modules.path_utils
    from _lumascope.rest.headless import main

    port = _free_port()
    root = _installation_on(port)
    monkeypatch.setattr(_lumascope.modules.path_utils, 'get_source_root', lambda *_args: root)

    with _held_by_another_process(port) as (said, holder):
        assert said == 'held'
        assert main(['--simulate']) == 1
    # The holder's command line is its own, newlines and all.
    assert capsys.readouterr().err.startswith(
        'Another LumaViewPro or REST server is already running on this computer: '
        f'process {holder}, '
    )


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
