# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window's close commits what was typed in the protocol, stops on a refused edit, and names unsaved changes.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.close_question_drive

It starts the real host (``lumaviewpro_qt.main``) on the simulator and, once
the start has finished and its notice of this PC's resources, when the
host's reading owes one, is answered OK as a person does (an
application-modal box left up holds the drive's every pump), closes three times as the title bar does
(``request_close``), each with the Protocol panel's interval typed and still
focused: a valid interval, answered Cancel; a refused one; and a refused one
followed by a press on the panel's background, answered Exit, which closes.
The close's question is the window's modal box, answered by pressing its
button, its words recorded. It prints, on one
line after the mark, what each close did.
"""

from __future__ import annotations

import json
import sys

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'CLOSE_QUESTION_REPORT '

_report: dict = {}


def _drive(host, arguments) -> None:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox

    from qt.panels.protocol import ProtocolPanel
    from qt.tests.host_drive import Steps

    from _lumascope.modules import gui_logger, host_resources

    asked: list[str] = []
    # The answers as the interactions log records them.
    responses: list[str] = []
    real_response = gui_logger.popup_response

    def popup_response(title, response) -> None:
        responses.append(f'{title}={response}')
        real_response(title, response)

    gui_logger.popup_response = popup_response

    def answer(words: str) -> None:
        """Record the close's question on screen, if any, and press its ``words`` button."""
        # The box is on screen once the close returns, the window's child. No
        # events are pumped while it is up: on macOS an application-modal
        # window's session holds a pump made from inside a callback. A
        # refusal's box may be up beside it, so the question is the one headed
        # with the close's title (its text: macOS keeps no window title on a box).
        shown = [
            box
            for box in host.window.findChildren(QMessageBox)
            if box.isVisible() and box.text() == 'Confirm Exit'
        ]
        if shown:
            (box,) = shown
            asked.append(box.informativeText())
            next(b for b in box.buttons() if b.text() == words).click()

    def when_started(session) -> None:
        app = QApplication.instance()
        panel = next(p for p in host.window.panels if isinstance(p, ProtocolPanel))
        host.window.select_panel(panel.title)
        app.processEvents()

        def type_period(minutes: str) -> None:
            panel.period.setFocus(Qt.FocusReason.MouseFocusReason)
            app.processEvents()
            panel.period.selectAll()
            QTest.keyClicks(panel.period, minutes)
            app.processEvents()
            # The window's focus widget, whether or not the window is in front.
            _report.setdefault('focused', []).append(panel.period is host.window.focusWidget())

        # A valid interval, typed and still focused: committed, then the question names the unsaved protocol.
        type_period('4')
        host.request_close()
        answer('Cancel')
        _report['valid'] = {
            'period_s': panel.protocol.period_s,
            'asked': list(asked),
            'closing': host._closing_begun,
        }

        # A refused interval, typed and still focused: the close stops, and asks nothing.
        asked.clear()
        type_period('-1')
        host.request_close()
        answer('Cancel')
        _report['refused'] = {'asked': list(asked), 'closing': host._closing_begun}

        # A refused interval, a press on the panel's background, then the close: it goes ahead.
        asked.clear()
        type_period('-1')
        window = host.window.windowHandle()
        background = panel.mapTo(host.window, QPoint(2, 2))
        QTest.mouseClick(
            window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, background
        )
        app.processEvents()
        host.request_close()
        answer('Confirm Exit')
        _report['after_background'] = {'asked': list(asked), 'closing': host._closing_begun}
        _report['responses'] = responses

    steps = Steps(host, _report)

    def start_noticed(session) -> bool:
        """True once the start's notice, when the host reading owes one, is on screen and answered OK."""
        reading = session.host_reading
        if reading is None:
            return False
        if host_resources.judge(reading) is None:
            return True
        shown = [box for box in host.window.findChildren(QMessageBox) if box.isVisible()]
        for box in shown:
            box.button(QMessageBox.StandardButton.Ok).click()
        return bool(shown)

    @steps.closing_on_raise
    def started(session) -> None:
        def then(met: bool) -> None:
            if not met:
                raise RuntimeError("the start's notice was owed and never shown")
            when_started(session)

        steps.wait(lambda: start_noticed(session), then, seconds=30)

    host.run_when_started(started)


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    code = start_host_here(['--simulate', '--quit-after=0'], background=True)
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
