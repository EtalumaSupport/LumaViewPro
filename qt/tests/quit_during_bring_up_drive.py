# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A Qt window whose event loop ends while the scope is still coming up stops bring-up, rather than waiting it out.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.quit_during_bring_up_drive

It starts the real host (``lumaviewpro_qt.main``) on the simulator and holds
bring-up at its first step. There it ends the event loop without the
window's close (``QApplication.exit``), as a raise before the start has
finished or a platform logout ends it, and keeps bring-up held until the
host asks bring-up's operation to stop, or for HOLD_S if it never asks. It
prints, on one line after the mark, the exit code, whether the stop was
asked, what bring-up's operation settled with, and whether the start
finished.
"""

from __future__ import annotations

import json
import sys
import threading

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'QUIT_DURING_BRING_UP_REPORT '
# Longer than the simulator's whole bring-up, so a host that only waits
# lets bring-up finish and settle with a session.
HOLD_S = 20.0

_report: dict = {}


def _drive(host, arguments) -> None:
    from PySide6.QtWidgets import QApplication

    from _lumascope.modules.scope_session import ScopeSession

    stop_asked = threading.Event()
    real_start_window_bring_up = ScopeSession.start_window_bring_up

    def start_window_bring_up(*args, on_progress=None, **kwargs):
        held = threading.Event()

        def at_a_step(percent, step):
            if not held.is_set():
                held.set()
                # Off the UI thread: the loop is ended from the UI thread.
                ScopeSession.post_to_ui(lambda: QApplication.exit(0))
                _report['stop_asked'] = stop_asked.wait(HOLD_S)
            on_progress(percent, step)

        operation = real_start_window_bring_up(*args, on_progress=at_a_step, **kwargs)
        real_stop = operation.stop

        def stop() -> None:
            real_stop()
            stop_asked.set()

        operation.stop = stop
        return operation

    ScopeSession.start_window_bring_up = start_window_bring_up
    real_close = host.close_what_no_close_closed

    def close_what_no_close_closed() -> None:
        real_close()
        raised = host.bring_up.exception()
        _report['bring_up_ended_with'] = None if raised is None else type(raised).__name__
        _report['started'] = host.started.done()

    host.close_what_no_close_closed = close_what_no_close_closed


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    code = start_host_here(['--simulate', '--quit-after=0'], background=True)
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
