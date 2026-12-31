# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``python -m lumascope.rest`` reports a close that failed once, through the one reporter, with its traceback.

The close's raise ends its flight in the launcher, on every path it closes
by: the server's own close, a server that could not start, one that stopped
before it served, and a start that raised. Before, the first logged only its
repr, so the step that failed was in the log without the traceback that says
where, and the others let the close's raise out of ``main`` to the crash
hook, the last hiding what stopped the start.
"""

from __future__ import annotations

import json
import threading
from unittest.mock import MagicMock

import pytest
import uvicorn

from _lumascope.modules.exceptions import RestServerNotStartedError, ScopeDisconnectFailedError
from tests.settings_fixtures import complete_settings, installation_of_its_own


@pytest.mark.slow
def test_a_close_that_failed_is_reported_once_with_its_traceback(
    monkeypatch, caplog, a_host_in_this_process
):
    import _lumascope.rest.server
    from _lumascope.rest.app import build_app
    from _lumascope.rest.headless import main
    from _lumascope.rest.server import Server

    root = installation_of_its_own()
    (root / 'data' / 'current.json').write_text(json.dumps(complete_settings(lvp_lock_port=0)))
    served = []

    def serve_and_close(session, *, shut_down):
        # The real server, on a port of its own, closed by the host's own
        # close once it serves; one shutdown step of the real scope fails.
        # a stand-in by design: the simulator has no fault that fails a
        # board's own disconnect.
        session.scope._motion_driver.disconnect = MagicMock(
            side_effect=RuntimeError('CLOSE_MARKER')
        )
        app = build_app(session)
        server = Server(
            uvicorn.Config(app, host='127.0.0.1', port=0, log_level='warning'),
            session,
            app.state.closing,
            shut_down=shut_down,
        )

        def close_once_serving():
            while not server.serving:
                threading.Event().wait(0.01)
            try:
                server.close()
            except ScopeDisconnectFailedError:
                pass  # the launcher's to report

        threading.Thread(target=close_once_serving, daemon=True).start()
        served.append(session)
        return server

    monkeypatch.setattr(_lumascope.rest.server, 'build_server', serve_and_close)

    try:
        exited = main(['--simulate', '--installation', str(root)])
    finally:
        for session in served:
            session.shutdown()

    assert exited == 1
    reported = [
        r
        for r in caplog.records
        if r.exc_info and isinstance(r.exc_info[1], ScopeDisconnectFailedError)
    ]
    assert len(reported) == 1
    assert caplog.text.count('RuntimeError: CLOSE_MARKER') == 1


def _a_disconnect_that_fails(session) -> None:
    """One shutdown step of the real scope fails.

    A stand-in by design: the simulator has no fault that fails a board's
    own disconnect.
    """
    session.scope._motion_driver.disconnect = MagicMock(side_effect=RuntimeError('CLOSE_MARKER'))


def _reported_close_failures(caplog) -> list:
    return [
        r
        for r in caplog.records
        if r.exc_info and isinstance(r.exc_info[1], ScopeDisconnectFailedError)
    ]


def test_a_close_that_failed_after_the_server_could_not_start_is_reported_once(
    monkeypatch, caplog, a_host_in_this_process
):
    import _lumascope.rest.server
    from _lumascope.rest.headless import main

    root = installation_of_its_own()
    (root / 'data' / 'current.json').write_text(json.dumps(complete_settings(lvp_lock_port=0)))
    served = []

    def not_started(session, *, shut_down):
        _a_disconnect_that_fails(session)
        served.append(session)
        raise RestServerNotStartedError('127.0.0.1', 8000, OSError(48, 'Address already in use'))

    monkeypatch.setattr(_lumascope.rest.server, 'build_server', not_started)

    try:
        exited = main(['--simulate', '--installation', str(root)])
    finally:
        for session in served:
            session.shutdown()

    assert exited == 1
    assert len(_reported_close_failures(caplog)) == 1
    assert caplog.text.count('RuntimeError: CLOSE_MARKER') == 1


def test_a_close_that_failed_after_the_server_stopped_before_serving_is_reported_once(
    monkeypatch, caplog, a_host_in_this_process
):
    import _lumascope.rest.server
    from _lumascope.rest.headless import main

    root = installation_of_its_own()
    (root / 'data' / 'current.json').write_text(json.dumps(complete_settings(lvp_lock_port=0)))
    served = []

    def stops_before_serving(session, *, shut_down):
        _a_disconnect_that_fails(session)
        served.append(session)
        # A stand-in by design: the subject is the launcher's close, and the
        # server is its interchangeable collaborator, here one whose run
        # returns before any close began.
        return MagicMock(close_begun=False, close_error=None)

    monkeypatch.setattr(_lumascope.rest.server, 'build_server', stops_before_serving)

    try:
        exited = main(['--simulate', '--installation', str(root)])
    finally:
        for session in served:
            session.shutdown()

    assert exited == 1
    assert len(_reported_close_failures(caplog)) == 1
    assert caplog.text.count('RuntimeError: CLOSE_MARKER') == 1


def test_a_close_that_failed_after_a_start_that_raised_is_reported_and_the_start_raises(
    monkeypatch, caplog, a_host_in_this_process
):
    import _lumascope.rest.server
    from _lumascope.rest.app import build_app
    from _lumascope.rest.headless import main
    from _lumascope.rest.server import Server

    root = installation_of_its_own()
    (root / 'data' / 'current.json').write_text(json.dumps(complete_settings(lvp_lock_port=0)))
    served = []

    def built_then_interrupted(session, *, shut_down):
        _a_disconnect_that_fails(session)
        # A stand-in by design: a person's Ctrl-C during the startup motion,
        # which no simulator fault produces.
        session.startup_motion = MagicMock(side_effect=KeyboardInterrupt)
        app = build_app(session)
        served.append(session)
        return Server(
            uvicorn.Config(app, host='127.0.0.1', port=0, log_level='warning'),
            session,
            app.state.closing,
            shut_down=shut_down,
        )

    monkeypatch.setattr(_lumascope.rest.server, 'build_server', built_then_interrupted)

    try:
        with pytest.raises(KeyboardInterrupt):
            main(['--simulate', '--installation', str(root)])
    finally:
        for session in served:
            session.shutdown()

    assert len(_reported_close_failures(caplog)) == 1
    assert caplog.text.count('RuntimeError: CLOSE_MARKER') == 1
