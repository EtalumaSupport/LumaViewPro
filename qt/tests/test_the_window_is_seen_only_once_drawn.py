# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window stays unseen until its first picture is drawn, however late the system lets it draw.

A window can draw only once the system has put it on the screen and told it
so. That may come several turns of the event loop after the window is asked
for, and a window seen before then is a blank one.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject
from PySide6.QtGui import QExposeEvent, QRegion
from PySide6.QtWidgets import QApplication

from qt.main_window import MainWindow
from qt.tests.in_process import pump_for, pump_until


class _LateSystem(QObject):
    """Keeps from ``window`` the system's word that it may draw, until ``tell``; and whether its splash was drawn."""

    def __init__(self, app, window) -> None:
        super().__init__()
        self._app = app
        self._window = window
        self._late = True
        self.kept_back = 0
        self.splash_drawn = False
        app.installEventFilter(self)

    def eventFilter(self, receiver: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Expose and receiver is self._window.windowHandle():
            self.kept_back += self._late
            return self._late
        if event.type() == QEvent.Type.Paint and receiver is self._window.bring_up_view:
            self.splash_drawn = True
        return False

    def tell(self) -> None:
        self._late = False
        handle = self._window.windowHandle()
        self._app.sendEvent(handle, QExposeEvent(QRegion(0, 0, handle.width(), handle.height())))


def test_a_window_the_system_shows_late_is_unseen_until_its_splash_is_drawn():
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    window = MainWindow('LumaViewPro', lambda: None)
    system = _LateSystem(app, window)
    try:
        window.open()
        pump_until(app, lambda: system.kept_back)
        pump_for(app, 0.1)
        assert not system.splash_drawn
        assert window.windowOpacity() == 0.0, 'seen before anything was drawn in it'
        system.tell()
        pump_until(app, lambda: window.windowOpacity() == 1.0)
        assert system.splash_drawn
    finally:
        app.removeEventFilter(system)
        window.hide()
        window.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
