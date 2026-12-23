# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every control's hint in the window shows while Show tooltips is on and none while it is off.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.tooltips_drive

It starts the real host (``lumaviewpro_qt.main``) on the simulator and, once
the start has finished, asks each shown control that has a hint for it, as
the platform asks when the pointer rests on it (a tooltip help event, sent
through the application), first with the setting on, then off; then closes.
It prints, on one line after the mark, what it read.
"""

from __future__ import annotations

import json
import sys
import time

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'TOOLTIPS_REPORT '

_report: dict = {}


def _drive(host, arguments) -> None:
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QApplication, QToolTip, QWidget

    from qt.tests.host_drive import Steps

    steps = Steps(host, _report)
    # A platform that fades or rolls a hint in shows it only when the effect
    # ends; without the effects a hint is up as soon as it is asked for.
    QApplication.setEffectEnabled(Qt.UIEffect.UI_FadeTooltip, False)
    QApplication.setEffectEnabled(Qt.UIEffect.UI_AnimateTooltip, False)

    def hinted() -> list[QWidget]:
        return [
            widget
            for widget in host.window.findChildren(QWidget)
            if widget.toolTip() and widget.isVisible()
        ]

    def name(widget: QWidget) -> str:
        return f'{type(widget).__name__}: {widget.toolTip().splitlines()[0]}'

    def hide() -> None:
        # Qt hides a shown hint on a timer of its own; the next ask waits it
        # out, so a hint still fading is not read as the next one's.
        QToolTip.hideText()
        deadline = time.monotonic() + 5.0
        while QToolTip.isVisible():
            if time.monotonic() > deadline:
                raise RuntimeError(f'the hint {QToolTip.text()!r} did not hide')
            QApplication.processEvents()
            time.sleep(0.01)

    def shown_hints() -> list[str]:
        shown = []
        for widget in hinted():
            hide()
            at = widget.rect().center()
            QApplication.sendEvent(
                widget, QHelpEvent(QEvent.Type.ToolTip, at, widget.mapToGlobal(at))
            )
            if QToolTip.isVisible() and QToolTip.text() == widget.toolTip():
                shown.append(name(widget))
        hide()
        return shown

    @steps.closing_on_raise
    def when_started(session) -> None:
        def read() -> None:
            session.set_setting('show_tooltips', True)
            _report['hinted'] = sorted(name(widget) for widget in hinted())
            _report['shown_when_on'] = sorted(shown_hints())
            session.set_setting('show_tooltips', False)
            _report['shown_when_off'] = sorted(shown_hints())
            # This drive replaces the automatic finish, so it closes the window itself.
            host.request_close(confirmed=True)

        steps.later(read)

    host.run_when_started(when_started)


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    code = start_host_here(['--simulate', '--quit-after=0'], background=True)
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
