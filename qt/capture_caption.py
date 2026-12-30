# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The caption over the image's bottom center: a still being captured, or the held picture that is not live.

The status line says the same in small text at the window's edge, away from
the image a person is watching. A dark rounded box holds one line in the
status line's words and, while a sum is taken, a bar of the frames kept. The
window's status tick sets what it shows (``MainWindow._draw_status``) and
``Canvas`` places it over the camera row. It takes no clicks: a click on it
is the image's.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QFrame, QLabel, QProgressBar, QVBoxLayout, QWidget

# The side panels leave 424 px between them in the smallest window: the box
# fits there, and its longest words fit in it.
_WIDTH = 414
_WORDS_PX = 20
_BAR_HEIGHT = 6


class CaptureCaption(QFrame):
    """One line and a bar in a box whose size never changes, so neither moves as the words do; hidden with nothing to say."""

    def __init__(self, over: QWidget) -> None:
        super().__init__(over)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setObjectName('capture_caption')
        self.setStyleSheet(
            '#capture_caption { background: rgba(20, 20, 20, 217); border-radius: 8px; }'
            ' #capture_caption QLabel { color: white; }'
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 8, 16, 8)
        layout.setSpacing(6)
        self.words = QLabel()
        self.words.setTextFormat(Qt.TextFormat.PlainText)
        self.words.setAlignment(Qt.AlignmentFlag.AlignCenter)
        font = QFont(self.words.font())
        font.setPixelSize(_WORDS_PX)
        font.setBold(True)
        self.words.setFont(font)
        layout.addWidget(self.words)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(_BAR_HEIGHT)
        room_kept = self.bar.sizePolicy()
        room_kept.setRetainSizeWhenHidden(True)
        self.bar.setSizePolicy(room_kept)
        self.bar.hide()
        layout.addWidget(self.bar)
        self.setFixedSize(_WIDTH, self.sizeHint().height())
        self.hide()

    def show_line(self, line: tuple[str, tuple[int, int] | None] | None) -> None:
        """Show ``line``, its words and its bar (frames taken, of how many; None for no bar); hidden for None."""
        if line is None:
            self.hide()
            return
        words, bar = line
        self.words.setText(words)
        self.bar.setVisible(bar is not None)
        if bar is not None:
            taken, total = bar
            self.bar.setRange(0, total)
            self.bar.setValue(taken)
        self.show()
