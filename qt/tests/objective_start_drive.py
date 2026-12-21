# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window's start with the turret in no known slot: nothing asked, the saved protocol opened once.

Run from an installation's root (``qt.testing.make_installation``) on a
turreted model, with no PYTHONPATH:

    python -m qt.tests.objective_start_drive

It starts the real host (``lumaviewpro_qt.main``) on the simulator with the
startup motion skipped, so the turret's slot is unknown and the Session owes
no question yet. Once the start has finished it prints, on one line after
the mark, how many notices the notification center heard under
``UI:OBJECTIVE_QUESTION``, whether a box is up, and how many times the saved
protocol was opened.
"""

from __future__ import annotations

import json
import sys
import time

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'OBJECTIVE_START_REPORT '

_report: dict = {}


def _drive(host, arguments) -> None:
    from PySide6.QtWidgets import QApplication

    from _lumascope.modules.notification_center import Severity, notifications
    from _lumascope.modules.scope_session import ScopeSession

    heard = []
    notifications.add_listener(heard.append, min_severity=Severity.DEBUG)

    # The open is counted where the panel calls it, and goes through.
    opened = []
    open_remembered = ScopeSession.open_remembered_protocol

    def counted(self):
        opened.append(True)
        return open_remembered(self)

    ScopeSession.open_remembered_protocol = counted

    def pump(seconds: float, until=lambda: False) -> None:
        app = QApplication.instance()
        deadline = time.monotonic() + seconds
        while not until() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)

    def when_started(session) -> None:
        try:
            # The open is sent to the worker pool once the questions settle.
            pump(30, until=lambda: opened)
            _report['slot'] = session.scope.motion.turret_status.slot
            # A second open would be sent at once: a second of the loop shows it.
            pump(1)
            _report['at_start'] = {
                'questions': sum(n.category == 'UI:OBJECTIVE_QUESTION' for n in heard),
                'box': host.window.objective._box is not None,
                'opened': len(opened),
            }
        finally:
            # This drive replaces the automatic finish, so it closes the window itself.
            host.request_close(confirmed=True)

    host.run_when_started(when_started)


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    code = start_host_here(
        ['--simulate', '--skip-startup-motion', '--quit-after=0'], background=True
    )
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
