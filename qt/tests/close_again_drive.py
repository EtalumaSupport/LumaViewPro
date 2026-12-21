# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Closes that end the loop as Kivy's ``on_stop`` does: Quit and repair, and a close that raised part-way.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.close_again_drive --quit-and-repair
    python -m qt.tests.close_again_drive --close-raises

It starts the real host (``lumaviewpro_qt.main``) on the simulator and
records each call of the session's shutdown. With ``--quit-and-repair`` the
installation's settings file is unreadable, so the window asks what to do
with it, and the drive answers Quit and repair; it records whether a
question or the Closing box was shown after that. With ``--close-raises``
the window is closed as a person would, and the session's first shutdown
raises before it has closed anything. It prints, on one line after the
mark, the exit code and what it recorded.
"""

from __future__ import annotations

import json
import pathlib
import sys

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'CLOSE_AGAIN_REPORT '

_report: dict = {'shutdowns': []}


def _drive(host, arguments, mode: str) -> None:
    from PySide6.QtWidgets import QApplication, QMessageBox

    from qt.host import ClosingBox

    def record_the_shutdowns(session) -> None:
        real_shutdown = session.shutdown
        calls = _report['shutdowns']

        def shutdown(*args, **kwargs):
            if mode == '--close-raises' and not calls:
                calls.append('raised')
                # A stand-in by design: no simulator fault makes the close raise part-way.
                raise RuntimeError('the drive made the first shutdown raise')
            calls.append('closed')
            return real_shutdown(*args, **kwargs)

        session.shutdown = shutdown

    def boxes_shown() -> list:
        return [
            w
            for w in QApplication.allWidgets()
            if w.isVisible() and isinstance(w, (QMessageBox, ClosingBox))
        ]

    def when_started(session) -> None:
        record_the_shutdowns(session)
        if mode == '--close-raises':
            host.request_close(confirmed=True)
            return
        asked = [
            button
            for w in QApplication.allWidgets()
            if isinstance(w, QMessageBox) and w.isVisible()
            for button in w.buttons()
            if button.text() == 'Quit and repair'
        ]
        _report['asked'] = len(asked)
        if not asked:
            QApplication.instance().exit(0)
            return
        quit_button = asked[0]
        before = boxes_shown()
        quit_button.click()
        # Read before the loop returns: the boxes the answer put on the screen.
        QApplication.instance().processEvents()
        _report['boxes_after_the_answer'] = [
            box.windowTitle() or box.objectName() or type(box).__name__
            for box in boxes_shown()
            if box not in before
        ]

    host.run_when_started(when_started)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == '--quit-and-repair':
        pathlib.Path('data', 'current.json').write_text('{ this is not json', encoding='utf-8')
    lumaviewpro_qt._finish_automatically = lambda host, arguments: _drive(host, arguments, mode)
    code = start_host_here(['--simulate', '--quit-after=0'], background=True)
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
