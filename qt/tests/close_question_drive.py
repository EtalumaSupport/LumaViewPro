# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window's close commits what was typed in the protocol, stops on a refused edit, and names unsaved changes.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.close_question_drive

It starts the real host (``lumaviewpro_qt.main``) on the simulator and, once
the start has finished and its notice of this PC's resources, when the
host's reading owes one, is closed as a person closes it (a line in the
window's notice strip), closes as the title bar does (``request_close``):
twice over with nothing running or unsaved, its one question answered
Cancel; then with the Protocol panel's interval typed and still
focused: a valid interval, its question answered Cancel; a refused one,
the quit key's and another shortcut's override sent to its refusal's
notice, and twice over that notice, answered Cancel; and, the
notice read, a refused one followed by a press on the panel's
background. The installation remembers
no protocol, so the panel's has no file: that close is answered Save, and its
Save As cancelled, which stops it; then Don't Save, which closes.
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
    from PySide6.QtCore import QEvent, QPoint, Qt, QTimer
    from PySide6.QtGui import QKeyEvent, QKeySequence
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

    from qt import modality
    from qt.panels.protocol import ProtocolPanel
    from qt.tests.host_drive import Steps

    from _lumascope.modules import gui_logger, host_resources

    # Qt's own file dialog, not macOS's save panel: a cancel ends Qt's
    # dialog, where the panel's modal loop runs on after it is hidden. What
    # the drive checks is the close's answer to a cancelled Save As.
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs)
    asked: list[str] = []
    # The answers as the interactions log records them.
    responses: list[str] = []
    real_response = gui_logger.popup_response

    def popup_response(title, response) -> None:
        responses.append(f'{title}={response}')
        real_response(title, response)

    gui_logger.popup_response = popup_response

    def questions_up() -> int:
        return sum(
            box.isVisible() and box.text() == 'Confirm Exit'
            for box in host.window.findChildren(QMessageBox)
        )

    def answer(words: str) -> None:
        """Record each close's question on screen, if any, and press its ``words`` button."""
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
        for box in shown:
            asked.append(box.informativeText())
            next(b for b in box.buttons() if b.text() == words).click()

    def when_started(session) -> None:
        app = QApplication.instance()
        panel = next(p for p in host.window.panels if isinstance(p, ProtocolPanel))
        host.window.select_panel(panel.title)
        app.processEvents()

        def type_period(typed: str) -> None:
            panel.period[1].setFocus(Qt.FocusReason.MouseFocusReason)
            app.processEvents()
            panel.period[1].selectAll()
            QTest.keyClicks(panel.period[1], typed)
            app.processEvents()
            # The window's focus widget, whether or not the window is in front.
            _report.setdefault('focused', []).append(panel.period[1] is host.window.focusWidget())

        # Nothing running, nothing unsaved, and asked twice.
        host.request_close()
        host.request_close()
        up = questions_up()
        answer('Cancel')
        _report['idle'] = {
            'questions_up': up,
            'asked': list(asked),
            'closing': host._closing_begun,
        }
        asked.clear()

        # A valid interval, typed and still focused: committed, then the question names the unsaved protocol.
        type_period('4')
        host.request_close()
        up = questions_up()
        answer('Cancel')
        _report['valid'] = {
            'period_s': panel.protocol.period_s,
            'questions_up': up,
            'asked': list(asked),
            'closing': host._closing_begun,
        }

        # A refused interval, typed and still focused: the close stops, and asks nothing.
        asked.clear()
        type_period('-1')
        host.request_close()
        answer('Cancel')
        _report['refused'] = {'asked': list(asked), 'closing': host._closing_begun}

        # The refusal's notice, posted to the window's thread, holds the window
        # and has the keyboard: read, as a person does, before typing again.
        app.processEvents()

        def notices() -> list[QMessageBox]:
            return [
                box
                for box in host.window.findChildren(QMessageBox)
                if box.isVisible() and box.text() != 'Confirm Exit'
            ]

        # The quit key over the notice, read here because only the real
        # platform has one: kept, its override is accepted and the menu's Quit never fires.
        def kept_by_the_box(sequence: QKeySequence) -> bool:
            combination = sequence[0]
            event = QKeyEvent(
                QEvent.Type.ShortcutOverride, combination.key(), combination.keyboardModifiers()
            )
            event.ignore()
            app.sendEvent(notices()[0].buttons()[0], event)
            return event.isAccepted()

        _report['quit_keys_kept'] = {
            sequence.toString(): kept_by_the_box(sequence)
            for sequence in QKeySequence.keyBindings(QKeySequence.StandardKey.Quit)
        }
        _report['other_key_kept'] = kept_by_the_box(QKeySequence('Ctrl+K'))

        # A close asked over the notice, twice; the refused interval is out of the box by now.
        asked.clear()
        host.request_close()
        host.request_close()
        up = questions_up()
        on_top = modality.held_by().text()
        answer('Cancel')
        _report['over_the_notice'] = {
            'on_top': on_top,
            'questions_up': up,
            'asked': list(asked),
            'notice_still_up': len(notices()) == 1,
            'closing': host._closing_begun,
        }

        for box in notices():
            box.button(QMessageBox.StandardButton.Ok).click()
        app.processEvents()

        # A valid interval half typed as a notice opens: not sent by the notice, committed by the close.
        asked.clear()
        interval = panel.period[1]
        interval.setFocus(Qt.FocusReason.MouseFocusReason)
        interval.selectAll()
        QTest.keyClicks(interval, '5')
        notice = QMessageBox(host.window)
        modality.hold(notice, stays_on_top=True)
        notice.show()
        app.processEvents()
        under_the_notice = panel.protocol.period_s
        host.request_close()
        answer('Cancel')
        _report['half_typed_under_a_notice'] = {
            'period_s_under_it': under_the_notice,
            'period_s_at_the_close': panel.protocol.period_s,
            'asked': len(asked),
        }
        notice.close()
        app.processEvents()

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
        # The protocol has no file, so Save opens Save As; cancelled, it stops the close.
        save_as: list[str] = []

        def cancel_save_as() -> None:
            for dialog in host.window.findChildren(QFileDialog):
                if dialog.isVisible():
                    save_as.append(dialog.windowTitle())
                    dialog.reject()

        QTimer.singleShot(0, cancel_save_as)
        answer('Save')
        _report['save_cancelled'] = {
            'asked': list(asked),
            'save_as': save_as,
            'closing': host._closing_begun,
        }
        asked.clear()
        host.request_close()
        answer("Don't Save")
        _report['after_background'] = {'asked': list(asked), 'closing': host._closing_begun}
        _report['responses'] = responses

    steps = Steps(host, _report)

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
            _report.setdefault('start_notices_closed', []).append(line.heading())
            line.close_button.click()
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
