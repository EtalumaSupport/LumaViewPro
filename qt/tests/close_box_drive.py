# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window's Closing box holds the window until the close ends, as Kivy's does.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.close_box_drive

It starts the real host (``lumaviewpro_qt.main``) on the simulator and, once
the start has finished and its notice of this PC's resources, when the
host's reading owes one, is closed, holds the session's close open and
closes the window as a person would. While the Closing box shows it reads
the box's modality and whether it is a window of its own, sends it a
close event as the window system's close would, presses Escape, closes every window as a platform
quit does, and
presses a panel button on the main window the way the window system
delivers a press, and records the close's progress lines (``CLOSE_PROGRESS``).
Then it lets the close end. It prints, on one line after
the mark, what it read.
"""

from __future__ import annotations

import json
import sys
import threading

import lumaviewpro_qt
from qt import modality
from qt.testing import start_host_here

REPORT_MARK = 'CLOSE_BOX_REPORT '

_report: dict = {}


def _drive(host, arguments) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QCloseEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QPushButton

    from _lumascope.modules import host_resources
    from qt.host import ClosingBox
    from qt.tests.host_drive import Steps

    steps = Steps(host, _report)
    # The session's close is held open until the box has been read.
    release = threading.Event()

    def start_noticed(session) -> bool:
        """True once the start's notice, when the host reading owes one, is on screen and closed.

        A caution, it is a line in the window's notice strip, closed as a person closes it.
        """
        from qt.notice_strip import NoticeLine

        reading = session.host_reading
        if reading is None:
            return False
        if host_resources.judge(reading) is None:
            return True
        shown = [line for line in host.window.findChildren(NoticeLine) if line.isVisible()]
        for line in shown:
            line.close_button.click()
        return bool(shown)

    def closing_box() -> ClosingBox | None:
        shown = [box for box in host.window.findChildren(ClosingBox) if box.isVisible()]
        return shown[0] if shown else None

    def read_the_box(found: bool) -> None:
        try:
            _report['box_shown'] = found
            if not found:
                return
            app = QApplication.instance()
            box = closing_box()
            _report['holds'] = modality.holds(box)
            # Drawn inside the window, it has no title bar to close it from.
            _report['is_window'] = box.isWindow()
            app.sendEvent(box, QCloseEvent())
            app.processEvents()
            _report['after_window_system_close'] = box.isVisible()
            QTest.keyClick(box, Qt.Key.Key_Escape)
            app.processEvents()
            _report['after_escape'] = box.isVisible()
            app.closeAllWindows()
            app.processEvents()
            _report['after_platform_quit'] = box.isVisible()
            button = next(
                b
                for b in host.window.findChildren(QPushButton)
                if b.isVisible() and b.isEnabled() and b.window() is host.window
            )
            presses: list[str] = []
            button.clicked.connect(lambda checked=False: presses.append(button.text()))
            QTest.mouseClick(
                host.window.windowHandle(),
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
                button.mapTo(host.window, button.rect().center()),
            )
            app.processEvents()
            _report['presses_behind_the_box'] = presses
        finally:
            release.set()

    @steps.closing_on_raise
    def started(session) -> None:
        def then(met: bool) -> None:
            if not met:
                raise RuntimeError("the start's notice was owed and never shown")
            real_shutdown = session.shutdown

            # A stand-in by design: the simulator's close ends before a box
            # can be read, so the drive holds it open until the read is done.
            def held_shutdown(*args, **kwargs):
                release.wait(60)
                return real_shutdown(*args, **kwargs)

            session.shutdown = held_shutdown
            from _lumascope.modules import gui_logger

            real_display = gui_logger.display
            progress: list[str] = []
            _report['close_progress'] = progress

            # A stand-in by design: the record is the subject, as gui_logger's is the product.
            def display(name, value, *args, stage=None, **kwargs):
                if name == 'CLOSE_PROGRESS':
                    progress.append(str(stage))
                return real_display(name, value, *args, stage=stage, **kwargs)

            gui_logger.display = display
            host.request_close()
            steps.wait(lambda: closing_box() is not None, read_the_box, seconds=30)

        steps.wait(lambda: start_noticed(session), then, seconds=30)

    host.run_when_started(started)


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    code = start_host_here(['--simulate', '--quit-after=0'], background=True)
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
