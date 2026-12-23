# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A close asked while the scope comes up shows bring-up's step in the Closing box, as Kivy's does.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.close_during_bring_up_drive

It starts the real host (``lumaviewpro_qt.main``) on the simulator and holds
bring-up at its second step, the first shown. There it asks the window to
close, as a person would, and reads the Closing box's words and the step
the bring-up view shows; it lets bring-up go on and reads the words again
once that step is shown, holding bring-up before the step after it, which
would otherwise take its place unshown. The close then ends once the scope is up. It
prints, on one line after the mark, what it read and the exit code.
"""

from __future__ import annotations

import json
import sys
import threading

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'CLOSE_DURING_BRING_UP_REPORT '
HOLD_S = 30.0

_report: dict = {}


def _drive(host, arguments) -> None:
    from qt.host import ClosingBox

    from _lumascope.modules.scope_session import ScopeSession

    read = threading.Event()
    read_again = threading.Event()
    real_start_window_bring_up = ScopeSession.start_window_bring_up

    def closing_words() -> str | None:
        shown = [box for box in host.window.findChildren(ClosingBox) if box.isVisible()]
        return shown[0].words() if shown else None

    def ask_and_read() -> None:
        try:
            host.request_close()
            _report['words_while_waiting'] = closing_words()
            _report['step_while_waiting'] = host.window.bring_up_view.step
        finally:
            read.set()

    def read_after_next_step() -> None:
        try:
            _report['words_after_next_step'] = closing_words()
            _report['step_after_next_step'] = host.window.bring_up_view.step
        finally:
            read_again.set()

    def start_window_bring_up(*args, on_progress=None, **kwargs):
        steps = {'seen': 0}

        def at_a_step(percent, step):
            steps['seen'] += 1
            if steps['seen'] == 2:
                # Off the UI thread: the close is asked on it, after the first step is shown.
                ScopeSession.post_to_ui(ask_and_read)
                read.wait(HOLD_S)
            elif steps['seen'] == 3:
                read_again.wait(HOLD_S)
            on_progress(percent, step)
            if steps['seen'] == 2:
                ScopeSession.post_to_ui(read_after_next_step)

        return real_start_window_bring_up(*args, on_progress=at_a_step, **kwargs)

    # A stand-in by design: the drive holds bring-up at a step, which the
    # simulator's bring-up passes too quickly for a close to land in.
    ScopeSession.start_window_bring_up = start_window_bring_up


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    code = start_host_here(['--simulate', '--quit-after=0'], background=True)
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
