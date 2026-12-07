# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The banner over the middle of the window while a home holds the scope, as Kivy's ``HomingBanner`` (``ui/homing_banner.py``).

'System Homing...' beside a turning arc, on a dark rounded backing, centered
over the window's client area and drawn over the panels, while the
Session's live work holds a home (``live_work.WorkKind.HOME``); hidden
otherwise. The arc turns only while the banner is shown, so a hidden banner
costs no frames. It takes no clicks, as Kivy's Label and BoxLayout take
none. Each run-state edge records ``HOMING_BANNER``, as Kivy's
``publish_run_state`` does.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QObject, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QWidget

from _lumascope.modules import gui_logger, live_work
from _lumascope.modules.ui_queue import schedule_ui_latest

if TYPE_CHECKING:
    from _lumascope.modules.scope_session import ScopeSession

# Kivy's: one turn of the arc a second, an 84 dp box with 28 x 18 dp padding and 18 dp spacing.
_TURN_S = 1.0
_TURN_TICK_MS = 33
_HEIGHT = 84
_PADDING = (28, 18)
_SPACING = 18
_BACKING = QColor.fromRgbF(0.08, 0.08, 0.08, 0.85)
_RADIUS = 12
# The arc: 270 degrees of a 15 dp circle, 3 dp wide, in a 36 dp square.
_ARC_COLOR = QColor.fromRgbF(0.18, 0.66, 0.85, 1.0)
_ARC_BOX = 36
_ARC_RADIUS = 15
_ARC_WIDTH = 3
_ARC_SPAN_DEG = 270
# Kivy's 28 sp, in pixels: a point is a different number of pixels on each platform.
_WORDS_PX = 28


class _Arc(QWidget):
    """The turning arc; ``angle`` in degrees."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(_ARC_BOX, _ARC_BOX)
        self.angle = 0.0

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(_ARC_COLOR)
        pen.setWidthF(_ARC_WIDTH)
        painter.setPen(pen)
        center = self.rect().center()
        circle = QRectF(
            center.x() - _ARC_RADIUS + 0.5,
            center.y() - _ARC_RADIUS + 0.5,
            2 * _ARC_RADIUS,
            2 * _ARC_RADIUS,
        )
        # Qt counts sixteenths of a degree, anticlockwise from three o'clock; the arc turns clockwise.
        painter.drawArc(circle, round(-self.angle * 16), round(-_ARC_SPAN_DEG * 16))
        painter.end()


class HomingBanner(QWidget):
    """Over ``over``'s middle while a home holds the scope; hidden otherwise."""

    def __init__(self, session: ScopeSession, over: QWidget) -> None:
        super().__init__(over)
        self._session = session
        self._over = over
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFixedHeight(_HEIGHT)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(_PADDING[0], _PADDING[1], _PADDING[0], _PADDING[1])
        layout.setSpacing(_SPACING)
        self._arc = _Arc()
        layout.addWidget(self._arc, 0, Qt.AlignmentFlag.AlignVCenter)
        self.words = QLabel('System Homing...')
        font = QFont(self.words.font())
        font.setPixelSize(_WORDS_PX)
        font.setBold(True)
        self.words.setFont(font)
        self.words.setStyleSheet('color: white;')
        layout.addWidget(self.words, 0, Qt.AlignmentFlag.AlignVCenter)
        self._turn = QTimer(self)
        self._turn.setInterval(_TURN_TICK_MS)
        self._turn.timeout.connect(self._turned)
        self._shown_at = 0.0
        self.hide()
        # Centered on the holder; a resize of the holder places it again.
        over.installEventFilter(self)
        session.add_status_listener(self._status_edge)
        self.redraw()

    def release(self) -> None:
        """Stop hearing the session and the clock; as the window closes."""
        self._session.remove_status_listener(self._status_edge)
        self._over.removeEventFilter(self)
        self._turn.stop()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self._over and event.type() == QEvent.Type.Resize:
            self._place()
        return False

    def _status_edge(self) -> None:
        schedule_ui_latest((self, 'homing'), lambda dt: self.redraw())

    def redraw(self) -> None:
        """Show the banner while a home holds the scope, and hide it otherwise; on the UI thread."""
        homing = self._session.live_work.has(live_work.WorkKind.HOME)
        gui_logger.display('HOMING_BANNER', homing)
        if not homing:
            self._turn.stop()
            self.hide()
            return
        if not self.isVisible():
            self._shown_at = time.monotonic()
            self._arc.angle = 0.0
            self._turn.start()
        self.adjustSize()
        self._place()
        self.show()
        self.raise_()

    def _turned(self) -> None:
        self._arc.angle = ((time.monotonic() - self._shown_at) % _TURN_S) / _TURN_S * 360
        self._arc.update()

    def _place(self) -> None:
        self.move(
            (self._over.width() - self.width()) // 2, (self._over.height() - self.height()) // 2
        )

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_BACKING)
        painter.drawRoundedRect(QRectF(self.rect()), _RADIUS, _RADIUS)
        painter.end()
