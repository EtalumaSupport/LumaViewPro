# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""REST served beside a host that keeps its own main loop -- the GUI (``_lumascope.rest.server.ServedBeside``).

Off unless turned on: only ``rest_api.enabled`` true serves; false serves
nothing and stands ``OFF``, and any other value is refused, so a mistyped
switch is told rather than read as on or off. The port, the session's
``rest_api.port``, is bound on the host's thread, so a port already taken
is one ``RestServerNotStartedError`` raised where the start is, kept for
the window's line, and the host runs on without a server; otherwise the
server serves the host's own session, on ``127.0.0.1``, on a thread of its
own, and the session's close runs inside the server's. A server never
started, off or refused ends the session through the host's shutdown
directly, once.
"""

from __future__ import annotations

import socket
import threading

import httpx
import pytest

from _lumascope.modules.exceptions import RestServerNotStartedError
from _lumascope.lib.lumascope_error import system_words
from _lumascope.modules.live_work import SessionLifecycle
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.server import BesideState, ServedBeside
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
