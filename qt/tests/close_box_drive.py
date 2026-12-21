# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window's Closing box holds the window until the close ends, as Kivy's does.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.close_box_drive

It starts the real host (``lumaviewpro_qt.main``) on the simulator and, once
the start has finished and its notice of this PC's resources, when the
host's reading owes one, is closed, opens a notice, holds the session's close open and
closes the window as a person would. While the Closing box shows it reads
whether it is over the notice, the box's modality and whether it is a window of its own, sends it a
close event as the window system's close would, presses Escape, quits as the platform's quit does
(reading that the request is recorded and changes nothing), and
presses a panel button on the main window the way the window system
delivers a press, and records the close's progress lines (``CLOSE_PROGRESS``).
Then it lets the close end. With ``discard``
(``python -m qt.tests.close_box_drive discard``) it presses Record, closes
once the recording owes frames, confirms the close, and presses the Closing
box's Discard once the box offers it. It prints, on one line after
the mark, what it read.
"""

from __future__ import annotations

import json
import sys
import threading
import time

import lumaviewpro_qt
from qt import modality
from qt.testing import start_host_here

REPORT_MARK = 'CLOSE_BOX_REPORT '

_report: dict = {}


def _drive(host, arguments) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QCloseEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton

    from _lumascope.modules import host_resources
    from qt import questions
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
            _report['over_the_notice'] = modality.held_by() is box
            # Drawn inside the window, it has no title bar to close it from.
            _report['is_window'] = box.isWindow()
            app.sendEvent(box, QCloseEvent())
            app.processEvents()
            _report['after_window_system_close'] = box.isVisible()
            QTest.keyClick(box, Qt.Key.Key_Escape)
            app.processEvents()
            _report['after_escape'] = box.isVisible()
            # The quit the operating system sends (Cmd+Q, the Dock's Quit) is
            # the one ``quit()`` sends; the close already running ignores it.
            from _lumascope.modules import gui_logger

            real_window_event = gui_logger.window_event
            asked: list[str] = []

            # A stand-in by design: the record is the subject, as gui_logger's is the product.
            def window_event(event_name, detail=''):
                if event_name == 'close-requested':
                    asked.append(detail)
                return real_window_event(event_name, detail)

            gui_logger.window_event = window_event
            app.quit()
            app.processEvents()
            gui_logger.window_event = real_window_event
            _report['after_platform_quit'] = box.isVisible()
            _report['closes_the_quit_asked'] = len(asked)
            _report['questions_up'] = sum(
                w.isVisible() and w.text() == 'Confirm Exit'
                for w in host.window.findChildren(QMessageBox)
            )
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
            # A stand-in by design: held as the window's notice is, its report not the subject.
            notice = questions.headed(QMessageBox(host.window), 'Notice', 'still up at the close')
            modality.hold(notice, stays_on_top=True)
            notice.show()
            host.request_close(confirmed=True)
            steps.wait(lambda: closing_box() is not None, read_the_box, seconds=30)

        steps.wait(lambda: start_noticed(session), then, seconds=30)

    host.run_when_started(started)


def _drive_discard(host, arguments) -> None:
    """Close while a recording's frames are still owed, confirm, and press the Closing box's Discard."""
    from PySide6.QtWidgets import QApplication, QMessageBox

    from _lumascope.modules import gui_logger
    from qt.host import ClosingBox
    from qt.panels.capture import CapturePanel
    from qt.tests.host_drive import Steps

    steps = Steps(host, _report)
    responses: list[str] = []
    real_response = gui_logger.popup_response

    def popup_response(title, response) -> None:
        responses.append(f'{title}={response}')
        real_response(title, response)

    gui_logger.popup_response = popup_response
    _report['responses'] = responses

    @steps.closing_on_raise
    def started(session) -> None:
        outcomes: list[str] = []
        _report['outcomes'] = outcomes
        session.add_outcome_listener(lambda n: outcomes.append(n.category))
        discards: list[bool] = []
        _report['discards'] = discards
        real_discard = session.discard_pending_video

        # A spy, the real member called: the press is the subject, the
        # frames it drops the API's own check (test_the_close_finishes_the_sessions_work).
        def discard_pending_video() -> None:
            discards.append(True)
            real_discard()

        session.discard_pending_video = discard_pending_video
        recording = session.manual_recording
        write = recording._write_mp4_frame

        # A stand-in by design, a simulator gap: the simulated disk writes
        # a frame as fast as the camera makes one, so no frame is ever owed
        # at the close; a slow disk is what leaves the frames Discard drops.
        def slow_write(*args, **kwargs):
            time.sleep(0.2)
            return write(*args, **kwargs)

        recording._write_mp4_frame = slow_write
        panel = next(p for p in host.window.panels if isinstance(p, CapturePanel))
        panel._record.click()

        def closing_box():
            shown = [box for box in host.window.findChildren(ClosingBox) if box.isVisible()]
            return shown[0] if shown else None

        def press_discard(offered: bool) -> None:
            _report['discard_offered'] = offered
            if offered:
                closing_box()._discard.click()
                QApplication.instance().processEvents()

        def confirm(_met: bool) -> None:
            (question,) = [
                box
                for box in host.window.findChildren(QMessageBox)
                if box.isVisible() and box.text() == 'Confirm Exit'
            ]
            next(b for b in question.buttons() if b.text() == 'Confirm Exit').click()
            steps.wait(
                lambda: closing_box() is not None and closing_box()._discard.isVisible(),
                press_discard,
                seconds=60,
            )

        def close(recorded: bool) -> None:
            _report['recorded'] = recorded
            host.request_close()
            steps.later(lambda: confirm(True))

        # Enough frames owed that the close's drain outlasts the press.
        steps.wait(
            lambda: recording.is_recording and recording.pending_writes >= 10, close, seconds=30
        )

    host.run_when_started(started)


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive_discard if sys.argv[1:] == ['discard'] else _drive
    code = start_host_here(['--simulate', '--quit-after=0'], background=True)
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
