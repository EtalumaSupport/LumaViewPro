# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A Qt start that fails with a person watching: the box that says why waits for their OK, after the scope, window and lock are let go.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.failed_start_box_drive [--raise-while-building]

It starts the real host (``lumaviewpro_qt.main``) on the simulator with no
automation flag, so somebody is there to read a box. The start fails in
bring-up when the installation's files cannot be read; with
``--raise-while-building`` a slot raises on the UI thread between two pieces
of the window's building, the rest of them still to run. With the box up it
raises once more on the UI thread, waits WAIT_S, and presses the box's OK if
it is still there. It prints, on one line after the mark, the exit code, what
the box said, whether it was still up after the wait, and the order of the
session's shutdown, the window's disposal, the lock's release and the box.
"""

from __future__ import annotations

import json
import sys

import lumaviewpro_qt  # noqa: F401 -- first: it puts src/ on the path
from qt.testing import start_host_here

REPORT_MARK = 'FAILED_START_BOX_REPORT '
# Many turns of the event loop: whatever would close the box has run by then.
WAIT_S = 1.0

_report: dict = {'boxes': [], 'still_up': None, 'order': []}


def _recorded(owner, name: str, event: str) -> None:
    """Have ``owner.name`` note ``event`` in the order as it is called."""
    real = getattr(owner, name)

    def called(*args, **kwargs):
        _report['order'].append(event)
        return real(*args, **kwargs)

    setattr(owner, name, called)


def _read_the_box_as_it_is_shown() -> None:
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QMessageBox

    real_exec = QMessageBox.exec

    def raise_again() -> None:
        raise RuntimeError('the drive raised with the box up')

    def shown(box) -> int:
        _report['order'].append('box')
        _report['boxes'].append({'heading': box.text(), 'body': box.informativeText()})

        def press_ok() -> None:
            _report['still_up'] = box.isVisible()
            box.button(QMessageBox.StandardButton.Ok).click()

        QTimer.singleShot(0, raise_again)
        # The box's own timer: a box that has gone presses nothing.
        QTimer.singleShot(int(WAIT_S * 1000), box, press_ok)
        result = real_exec(box)
        if _report['still_up'] is None:
            _report['still_up'] = False
        return result

    QMessageBox.exec = shown


def _raise_while_the_window_is_built() -> None:
    from PySide6.QtCore import QTimer

    from qt.main_window import MainWindow

    real_fit = MainWindow.fit

    def a_slot_raises() -> None:
        raise RuntimeError('the drive raised while the window was built')

    def fit(window, *args, **kwargs):
        pieces = real_fit(window, *args, **kwargs)
        yield next(pieces)
        # A stand-in by design: no simulator fault makes a slot raise.
        QTimer.singleShot(0, a_slot_raises)
        yield from pieces

    MainWindow.fit = fit


if __name__ == '__main__':
    import _lumascope.modules.lvp_lock as lvp_lock
    import qt.host
    from _lumascope.modules.scope_session import ScopeSession

    _read_the_box_as_it_is_shown()
    if '--raise-while-building' in sys.argv[1:]:
        _raise_while_the_window_is_built()
    _recorded(ScopeSession, 'shutdown', 'shutdown')
    _recorded(qt.host.QtHost, 'dispose', 'disposed')
    real_take = lvp_lock.take_instance_lock

    def take_instance_lock(path):
        lock = real_take(path)
        _recorded(lock, 'close', 'lock released')
        return lock

    lvp_lock.take_instance_lock = take_instance_lock
    _report['exit'] = start_host_here(['--simulate', '--skip-startup-motion'], background=True)
    print(REPORT_MARK + json.dumps(_report))
    sys.exit(0)
