# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""REST served beside a host that keeps its own main loop -- the GUI (``_lumascope.rest.served.ServedBeside``).

Off unless turned on: only ``rest_api.enabled`` true serves; false serves
nothing and stands ``OFF``, and any other value is refused, so a mistyped
switch is told rather than read as on or off. The port, the session's
``rest_api.port``, is bound on the host's thread, so a port already taken
is one ``RestServerNotStartedError`` raised where the start is, kept for
the window's line, and the host runs on without a server; otherwise the
server is built and serves the host's own session, on ``127.0.0.1``, on a
thread of its own, and the session's close runs inside the server's. A
server never started, off or refused ends the session through the host's
shutdown directly, once. A close waits for a build under way, so no open
port outlives it; a build or a serve that fails is reported once and
leaves nothing started.
"""

from __future__ import annotations

import socket
import threading

import httpx
import pytest

import _lumascope.rest.server
from _lumascope.modules.exceptions import RestServerNotStartedError
from _lumascope.lib.lumascope_error import system_words
from _lumascope.modules.live_work import SessionLifecycle
from _lumascope.modules.notification_center import Severity, notifications
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.served import BesideState, ServedBeside
from tests.settings_fixtures import complete_settings


HOST = '127.0.0.1'


def _free_port() -> int:
    with socket.create_server((HOST, 0)) as sock:
        return sock.getsockname()[1]


def _session_on(tmp_path, port: int, *, enabled: object = True) -> ScopeSession:
    live = tmp_path / 'live'
    live.mkdir(exist_ok=True)
    settings = complete_settings(live_folder=str(live))
    settings['rest_api']['port'] = port
    settings['rest_api']['enabled'] = enabled
    return ScopeSession.create(settings, simulate=True)


def _never_shut_down(session: ScopeSession) -> None:
    raise AssertionError('a server that was not started closed the session')


def test_only_true_serves_false_serves_nothing_and_any_other_value_is_refused(tmp_path):
    """Each ``rest_api.enabled`` and what ``start`` does with it; nothing is bound unless it serves."""
    wrong = []
    for enabled in (False, 'true', 'false', None, 1, 0, ''):
        port = _free_port()
        session = _session_on(tmp_path, port, enabled=enabled)
        threads_before = set(threading.enumerate())
        try:
            beside = ServedBeside(_never_shut_down)
            try:
                beside.start(session)
            except RestServerNotStartedError as e:
                if enabled is False or 'rest_api.enabled' not in str(e):
                    wrong.append((enabled, 'refused', str(e)))
                if (beside.state, beside.refusal) != (BesideState.REFUSED, e):
                    wrong.append((enabled, 'kept', beside.state, beside.refusal))
            else:
                if enabled is not False or (beside.state, beside.line) != (BesideState.OFF, 'Off'):
                    wrong.append((enabled, 'answered', beside.state, beside.line))
            # The port is free: nothing listens on it.
            with socket.create_server((HOST, port)):
                pass
            if not set(threading.enumerate()) <= threads_before:
                wrong.append((enabled, 'a thread started'))
        finally:
            session.shutdown()
    assert wrong == []


@pytest.fixture
def port() -> int:
    return _free_port()


@pytest.fixture
def session(tmp_path, port):
    s = _session_on(tmp_path, port)
    yield s
    s.shutdown()


def test_a_port_already_taken_is_raised_at_the_start_and_nothing_serves(tmp_path):
    shut = []
    beside = ServedBeside(shut.append)
    with socket.create_server((HOST, 0)) as taken:
        port = taken.getsockname()[1]
        session = _session_on(tmp_path, port)
        threads_before = set(threading.enumerate())
        try:
            with pytest.raises(RestServerNotStartedError) as raised:
                beside.start(session)
            threads_after = set(threading.enumerate())
        finally:
            session.shutdown()

    assert raised.value.reason == 'rest_server_not_started'
    assert f'{HOST}:{port}' in str(raised.value)
    assert isinstance(raised.value.__cause__, OSError)
    # The window's label says it in these few words: the system's own reason.
    assert raised.value.brief == system_words(raised.value.__cause__)
    assert beside.line == f'Not started ({raised.value.brief})'
    assert beside.reach is None
    assert threads_after <= threads_before
    assert shut == []


def test_a_server_never_started_ends_the_session_through_the_hosts_shutdown_once(session):
    """A close during bring-up, before the start: nothing serves, and the host's shutdown runs once."""
    shut = []

    def shut_down(closed: ScopeSession) -> None:
        shut.append(closed)
        closed.shutdown()

    beside = ServedBeside(shut_down)
    beside.refuse_calls()
    beside.end_session(session)

    assert (beside.state, beside.line) == (BesideState.NOT_STARTED, 'Not started')
    assert shut == [session]
    assert session.live_work.lifecycle == SessionLifecycle.CLOSED


def test_the_server_serves_the_hosts_session_and_closes_through_its_shutdown(session, port):
    shut = []
    closing = []

    def shut_down(closed: ScopeSession) -> None:
        # Inside the server's close: its listening socket is already shut.
        with socket.create_server((HOST, port)):
            closing.append(True)
        shut.append(closed)
        closed.shutdown()

    beside = ServedBeside(shut_down)
    beside.start(session)
    try:
        # Bound before the call returned, so a client may connect at once;
        # it is answered once the loop is up.
        status = httpx.get(f'http://{HOST}:{port}/api/v1/status', timeout=10)
        line = beside.line
    finally:
        beside.end_session(session)

    assert status.status_code == 200
    assert beside.state is BesideState.SERVING
    assert line == f'Serving {beside.reach}'
    assert (shut, closing) == ([session], [True])
    assert session.live_work.lifecycle == SessionLifecycle.CLOSED


def test_the_servers_own_lines_reach_the_log_at_their_own_level(session, monkeypatch):
    """uvicorn's lines go to LumaViewPro's log as the records they are, not through stderr.

    The GUI captures stderr as warnings, so uvicorn's own stderr handler put
    "Application startup complete." in the errors log on every start.
    """
    import logging

    heard = []

    class _Catcher(logging.Handler):
        def emit(self, record):
            heard.append((record.name, record.levelname, record.getMessage()))

    # uvicorn's loggers as a process that never configured them has them: a
    # server another test built with uvicorn's own configuration left them
    # its handlers, no propagation and a WARNING floor.
    for name in ('uvicorn', 'uvicorn.error'):
        monkeypatch.setattr(logging.getLogger(name), 'handlers', [])
        monkeypatch.setattr(logging.getLogger(name), 'propagate', True)
        monkeypatch.setattr(logging.getLogger(name), 'level', logging.NOTSET)
    catcher = _Catcher(level=logging.DEBUG)
    root = logging.getLogger()
    # As lvp_logger sets the root logger, which the test process stands in for.
    level = root.level
    root.setLevel(logging.DEBUG)
    root.addHandler(catcher)
    beside = ServedBeside(ScopeSession.shutdown)
    beside.start(session)
    try:
        assert httpx.get(f'http://{HOST}:{beside.reach.port}/api/v1/status', timeout=10)
    finally:
        beside.end_session(session)
        root.removeHandler(catcher)
        root.setLevel(level)

    assert ('uvicorn.error', 'INFO', 'Application startup complete.') in heard, heard


class _Held:
    """A call of the server's thread, held where it is made until released; then the real one runs."""

    def __init__(self, monkeypatch, owner: object, name: str) -> None:
        self.reached = threading.Event()
        self.release = threading.Event()
        real = getattr(owner, name)

        def held(*args, **kwargs):
            self.reached.set()
            assert self.release.wait(10), f'{name} was never released'
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, name, held)


@pytest.fixture
def held_build(monkeypatch):
    held = _Held(monkeypatch, _lumascope.rest.server, 'build_app')
    yield held
    held.release.set()


def _port_is_free(port: int) -> bool:
    try:
        with socket.create_server((HOST, port)):
            return True
    except OSError:
        return False


class _HostsClose:
    """The host's close: the session's shutdown, with whether the port was free at each."""

    def __init__(self, port: int) -> None:
        self._port = port
        self.port_free: list[bool] = []

    def __call__(self, session: ScopeSession) -> None:
        self.port_free.append(_port_is_free(self._port))
        session.shutdown()


def test_the_start_returns_during_the_build_and_a_client_that_waited_is_answered(
    session, port, held_build
):
    beside = ServedBeside(ScopeSession.shutdown)
    beside.start(session)
    try:
        assert held_build.reached.wait(30)
        assert beside.state is BesideState.SERVING
        assert beside.line == f'Serving {HOST}:{port}, HTTP, this computer only'
        with socket.create_connection((HOST, port), timeout=30) as client:
            # Connected and asked while nothing serves yet.
            client.sendall(f'GET /api/v1/status HTTP/1.1\r\nHost: {HOST}:{port}\r\n\r\n'.encode())
            held_build.release.set()
            answer = client.recv(64)
    finally:
        held_build.release.set()
        beside.end_session(session)

    assert answer.startswith(b'HTTP/1.1 200')


def test_calls_refused_during_the_build_are_refused_from_the_first_client_on(
    session, port, held_build
):
    beside = ServedBeside(ScopeSession.shutdown)
    beside.start(session)
    try:
        assert held_build.reached.wait(30)
        # Returns with the build still held: the window's thread never waits on it.
        beside.refuse_calls()
        held_build.release.set()
        first = httpx.get(f'http://{HOST}:{port}/api/v1/status', timeout=30)
    finally:
        held_build.release.set()
        beside.end_session(session)

    assert (first.status_code, first.json()['reason']) == (503, 'session_closing')


def test_a_close_during_the_build_waits_for_it_and_leaves_the_port_free(session, port, held_build):
    close = _HostsClose(port)
    beside = ServedBeside(close)
    beside.start(session)
    assert held_build.reached.wait(30)
    closer = threading.Thread(target=beside.end_session, args=(session,))
    closer.start()
    closer.join(0.2)
    waited = closer.is_alive() and close.port_free == []
    held_build.release.set()
    closer.join(30)

    assert waited
    assert not closer.is_alive()
    assert close.port_free == [True]
    assert session.live_work.lifecycle == SessionLifecycle.CLOSED


def test_a_close_between_the_build_and_the_serving_leaves_the_port_free(session, port, monkeypatch):
    held_run = _Held(monkeypatch, _lumascope.rest.server.Server, 'run')
    close = _HostsClose(port)
    beside = ServedBeside(close)
    beside.start(session)
    try:
        assert held_run.reached.wait(30)
        beside.end_session(session)
    finally:
        held_run.release.set()

    assert close.port_free == [True]
    assert session.live_work.lifecycle == SessionLifecycle.CLOSED


@pytest.mark.parametrize('fails', ['the build', 'the serving'])
def test_a_failure_past_the_start_is_reported_once_and_leaves_nothing_started(
    session, port, monkeypatch, fails
):
    def broken(*args, **kwargs):
        raise RuntimeError(f'{fails} failed')

    async def broken_startup(*args, **kwargs):
        broken()

    # A stand-in by design: a fault of the server's own, which no simulated scope produces.
    if fails == 'the build':
        monkeypatch.setattr(_lumascope.rest.server, 'build_app', broken)
    else:
        monkeypatch.setattr(_lumascope.rest.server.Server, 'startup', broken_startup)
    heard = []
    told = threading.Event()

    def listen(notification) -> None:
        if notification.category == 'UI:START_REST_SERVER':
            heard.append(notification)
            told.set()

    close = _HostsClose(port)
    beside = ServedBeside(close)
    notifications.add_listener(listen, min_severity=Severity.DEBUG)
    try:
        beside.start(session)
        assert told.wait(30)
        after = (beside.state, beside.reach, beside.line, _port_is_free(port))
        beside.end_session(session)
    finally:
        notifications.remove_listener(listen)

    assert after == (BesideState.NOT_STARTED, None, 'Not started', True)
    assert len(heard) == 1
    assert close.port_free == [True]
    assert session.live_work.lifecycle == SessionLifecycle.CLOSED
