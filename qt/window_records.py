# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's own events in the GUI log, as Kivy's: the keys of interest, its state, the focus, and where it and the live image settled.

These are the events nothing in the window's widgets sees: a close by a
key, a minimize, the person moving to another program, and the window's
and the image's geometry a display rate depends on. Kivy records them
from its window's events (``lumaviewpro.py``, ``_on_window_keyboard``,
``_on_window_minimize`` and the rest, ``_log_geometry``); these are the
same records, ``gui_logger.window_event``, ``window_geometry`` and
``view``, in the same words.

Focus is whether LumaViewPro is the active program, as Kivy's window
focus is: a dialog over the window does not take it from LumaViewPro.
The geometry is recorded half a second after the last move, resize, zoom,
pan or new frame size, so a drag records where it settled, in device
pixels from the window's top left.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from PySide6.QtCore import QEvent, QObject, QPoint, Qt, QTimer
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QMainWindow, QWidget

from _lumascope.modules import gui_logger

if TYPE_CHECKING:
    from qt.live_view import LiveView

# How long the geometry rests before it is recorded, as Kivy's trigger.
SETTLED_MS = 500

# Kivy's names for the modifiers, in its sorted order.
_MODIFIER_NAMES = (
    (Qt.KeyboardModifier.AltModifier, 'alt'),
    (Qt.KeyboardModifier.ControlModifier, 'ctrl'),
    (Qt.KeyboardModifier.MetaModifier, 'meta'),
    (Qt.KeyboardModifier.ShiftModifier, 'shift'),
)


class WindowRecords(QObject):
    """Records the window's events; made with the window, on the UI thread, and gone with it."""

    def __init__(self, window: QMainWindow) -> None:
        super().__init__(window)
        self._window = window
        self._live_view: LiveView | None = None
        self._active: bool | None = None
        self._settled = QTimer(self)
        self._settled.setSingleShot(True)
        self._settled.setInterval(SETTLED_MS)
        self._settled.timeout.connect(self._record_geometry)
        # The application's filter sees the window's own events too.
        app = QApplication.instance()
        app.installEventFilter(self)
        app.applicationStateChanged.connect(self._application_state)

    def follow(self, live_view: LiveView) -> None:
        """Record the window's and ``live_view``'s geometry from now on, starting now, as Kivy does once its display is up."""
        self._live_view = live_view
        live_view.placementChanged.connect(self._moved)
        self._moved()

    def eventFilter(self, receiver: QObject, event: QEvent) -> bool:
        kind = event.type()
        if kind == QEvent.Type.KeyPress:
            if _first_delivery(receiver):
                _record_key(cast(QKeyEvent, event))
        elif receiver is self._window:
            if kind == QEvent.Type.WindowStateChange:
                self._state_changed()
            elif kind in (QEvent.Type.Move, QEvent.Type.Resize):
                self._moved()
        return False

    def _state_changed(self) -> None:
        state = self._window.windowState()
        if state & Qt.WindowState.WindowMinimized:
            gui_logger.window_event('minimize')
        elif state & (Qt.WindowState.WindowMaximized | Qt.WindowState.WindowFullScreen):
            gui_logger.window_event('maximize')
        else:
            gui_logger.window_event('restore')

    def _application_state(self, state: Qt.ApplicationState) -> None:
        active = state == Qt.ApplicationState.ApplicationActive
        if active != self._active:
            self._active = active
            gui_logger.window_event('focus', f'focused={active}')

    def _moved(self) -> None:
        # Restarted by each change, so it fires once the window rests.
        if self._live_view is not None:
            self._settled.start()

    def _record_geometry(self) -> None:
        window = self._window
        live_view = self._live_view
        ratio = window.devicePixelRatioF()
        gui_logger.window_geometry(
            (window.x(), window.y()),
            (round(window.width() * ratio), round(window.height() * ratio)),
            ratio,
            (round(live_view.width() * ratio), round(live_view.height() * ratio)),
        )
        image = live_view.image_rect()
        origin = live_view.mapTo(window, QPoint(0, 0))
        gui_logger.view(
            live_view.zoom,
            (
                round((origin.x() + image.left()) * ratio),
                round((origin.y() + image.top()) * ratio),
                round(image.width() * ratio),
                round(image.height() * ratio),
            ),
        )


def _first_delivery(receiver: QObject) -> bool:
    """Whether a key's delivery to ``receiver`` is its first to a widget: Qt offers an unused key to each parent in turn."""
    if not isinstance(receiver, QWidget):
        return False
    focus = QApplication.focusWidget()
    return receiver is focus if focus is not None else receiver.isWindow()


def _record_key(event: QKeyEvent) -> None:
    held = event.modifiers()
    mods = tuple(name for flag, name in _MODIFIER_NAMES if held & flag)
    key = event.key()
    if key == Qt.Key.Key_Escape:
        gui_logger.window_event('keyboard', f'key=Escape mods={mods}')
    elif key == Qt.Key.Key_F4 and 'alt' in mods:
        gui_logger.window_event('keyboard', f'key=Alt-F4 mods={mods}')
    elif key == Qt.Key.Key_Q and 'ctrl' in mods:
        gui_logger.window_event('keyboard', f'key=Ctrl-Q mods={mods}')
