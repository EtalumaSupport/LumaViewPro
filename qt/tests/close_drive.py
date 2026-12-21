# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window closed while its take-back of a control session raises: the raise is shown, and the close ends.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.close_drive

It starts the real host (``lumaviewpro_qt.main``) on the simulator and, once
the start has finished, makes the session's ``take_back_control`` raise and
closes the window as a person would. It prints, on one line after the mark,
the window's exit code and what the notification center posted under the
take-back's label: whether it was shown (not muted by the close) and asked.
"""

from __future__ import annotations

import json
import sys

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'CLOSE_DRIVE_REPORT '

_posts: list[dict] = []


def _drive(host, arguments) -> None:
    from _lumascope.modules.notification_center import Severity, notifications

    def heard(notification) -> None:
        _posts.append(
            {
                'category': notification.category,
                'shown': notification.shown,
                'solicited': notification.solicited,
            }
        )

    notifications.add_listener(heard, min_severity=Severity.DEBUG)

    def when_started(session) -> None:
        def _refused() -> None:
            raise RuntimeError('the control session could not be ended')

        # A stand-in by design: no simulator fault makes the take-back raise.
        session.take_back_control = _refused
        host.request_close(confirmed=True)

    host.run_when_started(when_started)


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    code = start_host_here(['--simulate', '--quit-after=0'], background=True)
    print(REPORT_MARK + json.dumps({'exit': code, 'posts': _posts}))
    sys.exit(0)
