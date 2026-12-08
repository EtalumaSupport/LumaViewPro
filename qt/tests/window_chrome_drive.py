# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window's chrome is Kivy's: no menu bar, and the control banner over the image's top center.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.window_chrome_drive

It starts the real host (``lumaviewpro_qt.main``) on the simulator and, once
the start has finished, reads the menu bar, takes a control session as a
client would, reads the banner, takes control back and closes. It prints,
on one line after the mark, what it read.
"""

from __future__ import annotations

import json
import sys

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'WINDOW_CHROME_REPORT '

_report: dict = {}


def _drive(host, arguments) -> None:
    from qt.tests.host_drive import Steps

    steps = Steps(host, _report)

    @steps.closing_on_raise
    def when_started(session) -> None:
        window = host.window
        _report['menus'] = [action.text() for action in window.menuBar().actions()]
        banner = window.control_banner
        image = window.live_view
        canvas = window.centralWidget()
        _report['hidden_at_start'] = not banner.isVisible()
        image_size = (image.width(), image.height())

        def held(shown: bool) -> None:
            _report['shown'] = shown
            _report['over_the_image'] = banner.parentWidget() is canvas and canvas.isAncestorOf(
                image
            )
            _report['words'] = banner.words.text()
            _report['top_center'] = (
                banner.y() == 0 and abs(banner.geometry().center().x() - canvas.width() // 2) <= 1
            )
            _report['image_kept_its_size'] = (image.width(), image.height()) == image_size
            session.take_back_control()
            steps.wait(lambda: not banner.isVisible(), ended)

        def ended(hidden: bool) -> None:
            _report['hidden_after'] = hidden
            # This drive replaces the automatic finish, so it closes the window itself.
            host.request_close()

        def taken() -> bool:
            """Take control as a client does: again while a setting or file write refuses it."""
            from _lumascope.modules.exceptions import ControlSessionRefusedError

            try:
                session.take_control('a test client')
            except ControlSessionRefusedError as refused:
                if refused.reason != 'write_in_flight':
                    raise
                return False
            return True

        steps.wait(taken, lambda met: steps.wait(banner.isVisible, held))

    host.run_when_started(when_started)


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    code = start_host_here(['--simulate', '--quit-after=0'], background=True)
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
