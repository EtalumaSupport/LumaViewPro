# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window's chrome is Kivy's: no menu bar, and the control banner over the image's top centre.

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
import time

import lumaviewpro_qt

REPORT_MARK = 'WINDOW_CHROME_REPORT '

_report: dict = {}


def _drive(host, arguments) -> None:
    from PySide6.QtCore import QTimer

    def closing_on_raise(step):
        """A step that raises closes the window, so the run ends instead of waiting out its timeout."""

        def run(*args) -> None:
            try:
                step(*args)
            except BaseException as error:
                _report['raised'] = repr(error)
                host.request_close()
                raise

        return run

    def wait(until, then, seconds: float = 10.0) -> None:
        """Run ``then(met)`` once ``until()`` holds or ``seconds`` pass, from the loop's own timer.

        Never a wait inside the start's callback: LVP's queue hands the
        window one drain at a time, so the banner's redraw, posted from the
        control session's edge, runs only once that callback has returned.
        """
        deadline = time.monotonic() + seconds

        @closing_on_raise
        def check() -> None:
            met = until()
            if met or time.monotonic() > deadline:
                then(met)
            else:
                QTimer.singleShot(20, check)

        QTimer.singleShot(0, check)

    @closing_on_raise
    def when_started(session) -> None:
        window = host.window
        _report['menus'] = [action.text() for action in window.menuBar().actions()]
        banner = window.control_banner
        image = window.live_view
        _report['hidden_at_start'] = not banner.isVisible()
        image_size = (image.width(), image.height())

        def held(shown: bool) -> None:
            _report['shown'] = shown
            _report['over_the_image'] = banner.parentWidget() is image.parentWidget()
            _report['words'] = banner.words.text()
            _report['top_centre'] = (
                banner.y() == 0
                and abs(banner.geometry().center().x() - banner.parentWidget().width() // 2) <= 1
            )
            _report['image_kept_its_size'] = (image.width(), image.height()) == image_size
            session.take_back_control()
            wait(lambda: not banner.isVisible(), ended)

        def ended(hidden: bool) -> None:
            _report['hidden_after'] = hidden
            # This drive replaces the automatic finish, so it closes the window itself.
            host.request_close()

        session.take_control('a test client')
        wait(banner.isVisible, held)

    host.run_when_started(when_started)


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    code = lumaviewpro_qt.main(['--simulate', '--no-engineering', '--quit-after=0'])
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
