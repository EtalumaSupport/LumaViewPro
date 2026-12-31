# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The strip of notices that hold nothing: a line across the top of the image for each.

A notice at CAUTION or at no level (``Notification.interrupts`` False) asks
nothing of the person, so it is not a box: it is a line here, its heading,
its words and a Close, the newest at the top. It holds nothing, so the
window behind it takes every press. It stays until the person closes it or
a newer outcome of its operation replaces it (``qt.notifications``). A
line answers ``close()`` and emits ``finished`` once, as a box does, so the
presenter keeps one rule for a line and a box; its opening is recorded as a
dialog's (``qt.dialog_records.record_shown``), its close by the presenter,
and the person's Close by the line's button.

The canvas places the strip across the image between the side panels and
under a banner over the image's top (``qt.main_window.Canvas``); the strip
is as tall as its lines, and hidden while it has none.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from _lumascope.modules import gui_logger
from qt.dialog_records import record_shown
from qt.style import KIVY_LAYOUT_PX, MESSAGE_GROUND, MESSAGE_OUTLINE, MESSAGE_RADIUS_PX


def _rgba(color: QColor) -> str:
    return f'rgba({color.red()}, {color.green()}, {color.blue()}, {color.alpha()})'


def line_sheet(name: str) -> str:
    """The sheet of what lies over the image as a line does, the widget whose object name is ``name``.

    A box's ground, outline and corners (``qt.style``), so a line and a box read alike.
    """
    return (
        f'#{name} {{ background: {_rgba(MESSAGE_GROUND)};'
        f' border-radius: {MESSAGE_RADIUS_PX}px; border: 1px solid {_rgba(MESSAGE_OUTLINE)}; }}'
        f' #{name} QLabel {{ color: white; }}'
    )


class NoticeLine(QFrame):
    """One notice in the strip: its heading, its words and a Close."""

    # Emitted once, as the line leaves, with no result: a box's ``finished``.
    finished = Signal(int)

    def __init__(self, heading: str, words: str, strip: QWidget) -> None:
        super().__init__(strip)
        self._heading = heading
        self._words = words
        self._closed = False
        self.setObjectName('notice_line')
        self.setStyleSheet(line_sheet('notice_line'))
        row = QHBoxLayout(self)
        row.setContentsMargins(16, 12, 12, 12)
        row.setSpacing(16)
        # Shown as written, as a box's are (``questions.headed``).
        head = QLabel(heading)
        head.setTextFormat(Qt.TextFormat.PlainText)
        font = head.font()
        font.setBold(True)
        head.setFont(font)
        row.addWidget(head)
        body = QLabel(words)
        body.setTextFormat(Qt.TextFormat.PlainText)
        body.setWordWrap(True)
        row.addWidget(body, 1)
        self.close_button = QPushButton('Close')
        self.close_button.clicked.connect(lambda checked=False: self._close_pressed())
        row.addWidget(self.close_button)

    def heading(self) -> str:
        return self._heading

    def words(self) -> str:
        return self._words

    def _close_pressed(self) -> None:
        # Recorded from the button, not from close(), which a newer outcome
        # replacing the line also calls: only the person's Close is a response.
        gui_logger.popup_response(self._heading, 'CLOSE')
        self.close()

    def close(self) -> bool:
        """Take the line out of the strip and say so once (``finished``); the person's Close and a replacement alike."""
        if self._closed:
            return True
        self._closed = True
        self.hide()
        self.finished.emit(0)
        self.deleteLater()
        return True


class NoticeStrip(QWidget):
    """The window's strip of notice lines; its owner places it (``place``)."""

    def __init__(self, over: QWidget) -> None:
        super().__init__(over)
        self._column = QVBoxLayout(self)
        self._column.setContentsMargins(0, 0, 0, 0)
        self._column.setSpacing(KIVY_LAYOUT_PX)
        self.hide()

    def lines(self) -> list[NoticeLine]:
        """The lines on the screen, the newest first."""
        found = (self._column.itemAt(i).widget() for i in range(self._column.count()))
        return [line for line in found if isinstance(line, NoticeLine) and not line.isHidden()]

    def add(self, heading: str, words: str) -> NoticeLine:
        """Show a line for a notice, at the top, recorded as shown."""
        line = NoticeLine(heading, words, self)
        self._column.insertWidget(0, line)
        # Shown before the strip is measured: a layout counts no widget that is
        # still hidden, as a child added to a shown parent is.
        line.show()
        line.finished.connect(lambda _result: self._fit())
        record_shown(heading, words)
        self._fit()
        return line

    def place(self, x: int, y: int, width: int) -> None:
        """Across ``width`` from (``x``, ``y``), as tall as its lines."""
        self.setGeometry(x, y, width, self._height(width))

    def _fit(self) -> None:
        if not self.lines():
            self.hide()
            return
        self.resize(self.width(), self._height(self.width()))
        self.show()

    def _height(self, width: int) -> int:
        if self._column.hasHeightForWidth():
            return self._column.heightForWidth(width)
        return self._column.sizeHint().height()
