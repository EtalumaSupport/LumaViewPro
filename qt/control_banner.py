# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The control banner: who holds the scope, over the top center of the image, with the way to take it back.

As Kivy's (``ui/lumaviewpro.kv``, ``remote_control_banner_id``): a dark
rounded box sized to its words and button, shown only while a client holds
the control session (``ScopeSession.control``), reading
"Under remote control: <name>" beside "Take back control". The press is
Kivy's ``take_back_control``: the session's ``take_back_control`` on the
worker pool, reported as the person's request.

It lies over the image rather than taking a row of the window, so the image
keeps its size whether a client holds the scope or not. ``MainWindow`` builds
it over the widget that holds the image and releases it as the window
closes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.ui_queue import schedule_ui_latest

if TYPE_CHECKING:
    from _lumascope.modules.scope_session import ScopeSession


class ControlBanner(QFrame):
    """Over ``over``'s top center while a control session is held; hidden otherwise."""

    def __init__(self, session: ScopeSession, over: QWidget) -> None:
        super().__init__(over)
        self._session = session
        self._over = over
        self.setObjectName('control_banner')
        self.setStyleSheet(
            '#control_banner { background: rgba(20, 20, 20, 217); border-radius: 8px; }'
            ' #control_banner QLabel { color: white; }'
        )
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 6, 16, 6)
        layout.setSpacing(16)
        self.words = QLabel()
        layout.addWidget(self.words)
        self.take_back_button = QPushButton('Take back control')
        self.take_back_button.clicked.connect(self._take_back_control)
        layout.addWidget(self.take_back_button)
        self.hide()
        # The box follows the image's width; a resize of the holder places it again.
        over.installEventFilter(self)
        session.add_status_listener(self._status_edge)

    def release(self) -> None:
        """Stop hearing the session; as the window closes."""
        self._session.remove_status_listener(self._status_edge)
        self._over.removeEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self._over and event.type() == QEvent.Type.Resize:
            self._place()
        return False

    def _status_edge(self) -> None:
        schedule_ui_latest((self, 'control'), lambda dt: self.redraw())

    def redraw(self) -> None:
        """Show who holds the scope, or nothing when nobody does."""
        control = self._session.control
        if control is None:
            self.hide()
            return
        self.words.setText(f'Under remote control: {control.name}')
        self.adjustSize()
        self._place()
        self.show()
        self.raise_()

    def _place(self) -> None:
        self.move((self._over.width() - self.width()) // 2, 0)

    def _take_back_control(self) -> None:
        gui_logger.button('TAKE_BACK_CONTROL')
        session = self._session
        # Whatever session is held when the press lands is ended, as Kivy's.
        gui_request.submit_reported(
            session.take_back_control,
            None,
            'TAKE_BACK_CONTROL',
            lane=session.executor_bundle.worker_pool,
        )
