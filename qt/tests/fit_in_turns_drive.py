# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window answers between the panels it builds, shows no tool before all are built, and closes part-way.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.fit_in_turns_drive --start
    python -m qt.tests.fit_in_turns_drive --close
    python -m qt.tests.fit_in_turns_drive --quit

It starts the real host (``lumaviewpro_qt.main``) on the simulator. As each
registered panel is built it asks the event loop for a turn, and in that
turn records how many panels have been built and how many are on the screen:
a window built in one go answers none until the last. With ``--start`` it
also records, as each side panel is first shown, whether the startup motion
holds the scope, and closes once the start has finished. With ``--close``
it asks for the close in the third panel's turn and reads the Closing box's
words, and with ``--quit`` it ends
the event loop there, as a platform quit does. It records each call of the
session's shutdown and each listener the window added after the scope came
up and has not removed. It prints, on one line after the mark, the exit code
and what it recorded.
"""

from __future__ import annotations

import importlib
import json
import sys

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'FIT_IN_TURNS_REPORT '
_ASKED_AT_PANEL = 3

_report: dict = {'built_when_answered': [], 'on_screen_when_answered': [], 'shutdowns': 0}
_listeners: list[tuple[str, object]] = []


def _record_listeners(owner) -> None:
    """Keep ``_listeners`` to what is added through ``owner``'s public members and not removed."""

    def recorded(name: str, real, act):
        def call(listener, *args, **kwargs):
            act((name, listener))
            return real(listener, *args, **kwargs)

        return call

    def keep(entry) -> None:
        # The live view adds its frame listener again at each tick, which adds nothing.
        if entry not in _listeners:
            _listeners.append(entry)

    def let_go(entry) -> None:
        if entry in _listeners:
            _listeners.remove(entry)

    for member in dir(type(owner)):
        if member.startswith('add_') and member.endswith('_listener'):
            name = member.removeprefix('add_')
            setattr(owner, member, recorded(name, getattr(owner, member), keep))
            setattr(
                owner, f'remove_{name}', recorded(name, getattr(owner, f'remove_{name}'), let_go)
            )


def _drive(host, arguments, mode: str) -> None:
    from PySide6.QtCore import QEvent, QObject, QTimer
    from PySide6.QtWidgets import QApplication

    from qt.host import ClosingBox
    from qt.main_window import SidePanel
    from qt.panels.registry import PANELS

    built: list = []

    def answered() -> None:
        _report['built_when_answered'].append(len(built))
        _report['on_screen_when_answered'].append(sum(panel.isVisible() for panel in built))
        if len(_report['built_when_answered']) != _ASKED_AT_PANEL:
            return
        if mode == '--close':
            # Confirmed, so a window that answers late, once built, asks nobody.
            host.request_close(confirmed=True)
            _report['words'] = [
                box.words() for box in host.window.findChildren(ClosingBox) if box.isVisible()
            ]
        elif mode == '--quit':
            QApplication.instance().exit(0)

    def record_builds(panel_class) -> None:
        real_init = panel_class.__init__

        def init(self, *args, **kwargs) -> None:
            real_init(self, *args, **kwargs)
            built.append(self)
            QTimer.singleShot(0, answered)

        panel_class.__init__ = init

    for line in PANELS:
        module_name, _, class_name = line.partition(':')
        record_builds(getattr(importlib.import_module(module_name), class_name))

    class SidePanelsShown(QObject):
        def eventFilter(self, receiver: QObject, event: QEvent) -> bool:
            if event.type() == QEvent.Type.Show and isinstance(receiver, SidePanel):
                _report.setdefault('locked_when_shown', []).append(
                    host.session.controls_lock.controls_locked
                )
            return False

    shown = SidePanelsShown(host.window)
    QApplication.instance().installEventFilter(shown)

    def came_up(done) -> None:
        session = done.result()
        for owner in (session, session.scope.imaging, session.scope.runtime_state):
            _record_listeners(owner)
        real_shutdown = session.shutdown

        def shutdown(*args, **kwargs):
            _report['shutdowns'] += 1
            _report['listening_at_shutdown'] = [name for name, _listener in _listeners]
            return real_shutdown(*args, **kwargs)

        session.shutdown = shutdown

    real_start = host.start

    def start() -> None:
        # The bring-up's operation exists once the host has started it.
        real_start()
        host.bring_up.add_done_callback(came_up)

    host.start = start

    def when_started(session) -> None:
        _report['on_screen_once_started'] = sum(panel.isVisible() for panel in host.window.panels)
        _report['listened'] = len(_listeners)
        host.request_close(confirmed=True)

    host.run_when_started(when_started)


if __name__ == '__main__':
    mode = sys.argv[1]
    lumaviewpro_qt._finish_automatically = lambda host, arguments: _drive(host, arguments, mode)
    code = start_host_here(['--simulate', '--quit-after=0', '--no-engineering'], background=True)
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
