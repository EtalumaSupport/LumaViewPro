# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window serves REST beside itself when ``rest_api.enabled`` is true, and its close ends the server.

Run from an installation's root (``qt.testing.make_installation``) whose
settings turn REST on, with no PYTHONPATH:

    python -m qt.tests.rest_beside_drive

It starts the real host (``lumaviewpro_qt.main``) on the simulator and, once
the start has finished, asks the served API for its status from a client
thread when the window serves, reads Advanced Settings' REST line as a
person sees it, and closes the window as a person would; a step that raises
closes it too. After the window's loop has returned it reads the session's
lifecycle and whether the port still takes a connection. It prints, on one
line after the mark, what it read and what the notification center posted
under the start's label.
"""

from __future__ import annotations

import concurrent.futures
import json
import socket
import sys

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'REST_BESIDE_REPORT '

_report: dict = {'posts': []}
_held: dict = {}


def _drive(host, arguments) -> None:
    from _lumascope.modules.notification_center import Severity, notifications
    from qt.panels.settings import MicroscopeSettingsPanel
    from qt.tests.host_drive import Steps

    def heard(notification) -> None:
        if notification.category == 'UI:START_REST_SERVER':
            _report['posts'].append({'shown': notification.shown})

    notifications.add_listener(heard, min_severity=Severity.DEBUG)
    steps = Steps(host, _report)

    @steps.closing_on_raise
    def read_advanced_settings_and_close() -> None:
        (panel,) = [p for p in host.window.panels if isinstance(p, MicroscopeSettingsPanel)]
        panel.open_advanced_settings()
        _report['advanced_line'] = panel._advanced._rest.text()
        panel._advanced.close()
        host.request_close(confirmed=True)

    @steps.closing_on_raise
    def when_started(session) -> None:
        import httpx

        _held['session'] = session
        port = session.setting('rest_api.port')
        _held['port'] = port
        if host.rest.reach is None:
            read_advanced_settings_and_close()
            return
        # A client's call on a thread of its own: the server answers it on
        # its own thread, and the window's thread is left free to draw.
        asked = concurrent.futures.ThreadPoolExecutor(1).submit(
            lambda: httpx.get(f'http://127.0.0.1:{port}/api/v1/status', timeout=10).status_code
        )

        def answered(met: bool) -> None:
            if met and asked.exception() is None:
                _report['status_code'] = asked.result()
            else:
                _report['status_code'] = None
                _report['client_error'] = repr(asked.exception()) if met else 'no answer'
            read_advanced_settings_and_close()

        steps.wait(asked.done, answered, seconds=20)

    host.run_when_started(when_started)


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    _report['exit'] = start_host_here(['--simulate', '--quit-after=0'], background=True)
    session = _held.get('session')
    _report['lifecycle'] = None if session is None else session.live_work.lifecycle.value
    if 'port' in _held:
        try:
            with socket.create_connection(('127.0.0.1', _held['port']), timeout=2):
                _report['port_after_close'] = 'accepts'
        except OSError:
            _report['port_after_close'] = 'refuses'
    print(REPORT_MARK + json.dumps(_report))
    sys.exit(0)
