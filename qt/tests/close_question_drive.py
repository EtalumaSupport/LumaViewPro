# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window's close commits what was typed in the protocol, stops on a refused edit, and names unsaved changes.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.close_question_drive

It starts the real host (``lumaviewpro_qt.main``) on the simulator and, once
the start has finished, closes three times as the title bar does
(``request_close``), each with the Protocol panel's interval typed and still
focused: a valid interval, answered Cancel; a refused one; and a refused one
followed by a press on the panel's background, answered Exit, which closes.
The close's question is a modal box: a stand-in by design answers it and
records its words, since a modal box waits for a person. It prints, on one
line after the mark, what each close did.
"""

from __future__ import annotations

import json
import sys

import lumaviewpro_qt

REPORT_MARK = 'CLOSE_QUESTION_REPORT '

_report: dict = {}


def _drive(host, arguments) -> None:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox

    from qt.panels.protocol import ProtocolPanel

    asked: list[str] = []
    answers: list[QMessageBox.StandardButton] = []

    def question(parent, title, words, *args, **kwargs):
        asked.append(words)
        return answers.pop(0)

    QMessageBox.question = staticmethod(question)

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
        answers.append(QMessageBox.StandardButton.No)
        host.request_close()
        app.processEvents()
        _report['valid'] = {
            'period_s': panel.protocol.period_s,
            'asked': list(asked),
            'closing': host._closing_begun,
        }

        # A refused interval, typed and still focused: the close stops, and asks nothing.
        asked.clear()
        type_period('-1')
        host.request_close()
        app.processEvents()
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
        answers.append(QMessageBox.StandardButton.Yes)
        host.request_close()
        _report['after_background'] = {'asked': list(asked), 'closing': host._closing_begun}

    host.run_when_started(when_started)


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    code = lumaviewpro_qt.main(['--simulate', '--no-engineering', '--quit-after=0'])
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
