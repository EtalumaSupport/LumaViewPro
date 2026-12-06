# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The shown channel's histogram: 128 bars of the newest frame's 8-bit values, drawn twice a second.

The sample is the API's (``scope.imaging.buffered_image`` with a stride of
4, every fourth pixel of every fourth row, converted to 8 bits), so a 12-bit
frame is binned as the Kivy histogram bins it. No frame is read while a run
holds the scope or while the histogram is not on screen; with no frame the
bars are taken off, since bars left from an earlier frame would describe one
no longer shown. While the live picture is frozen nothing is read, and the
bars stay those of the frame frozen on, as Kivy's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QRectF, QSize
from PySide6.QtGui import QColor, QPainter, QPaintEvent
from PySide6.QtWidgets import QWidget

if TYPE_CHECKING:
    from _lumascope.modules.scope_session import ScopeSession
    from qt.live_view import LiveView

BINS = 128
# The sample's stride: every fourth pixel of every fourth row.
_STRIDE = 4


class Histogram(QWidget):
    """Bars of the newest frame's values, in the shown channel's colour, linear or log."""

    def __init__(
        self, session: ScopeSession, live_view: LiveView, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._session = session
        self._live_view = live_view
        self._heights: np.ndarray | None = None
        self._colour = QColor(200, 200, 200)
        self.logarithmic = False
        self.setMinimumHeight(70)

    def sizeHint(self) -> QSize:
        return QSize(240, 80)

    def blank(self) -> None:
        """Take the bars off."""
        if self._heights is not None:
            self._heights = None
            self.update()

    def refresh(self, colour: tuple[float, float, float]) -> None:
        """Bin the newest buffered frame and draw it, if the picture is live, the histogram on screen and no run holds the scope."""
        if self._live_view.frozen:
            return
        if not self.isVisible():
            return
        if self._session.controls_lock.run_named is not None:
            self.blank()
            return
        sampled, _frame = self._session.scope.imaging.buffered_image(
            force_to_8bit=True, stride=_STRIDE
        )
        if sampled is None:
            self.blank()
            return
        counts, _edges = np.histogram(sampled, bins=BINS, range=(0, 256))
        heights = np.log(counts + 1.0) if self.logarithmic else counts.astype(np.float64)
        top = heights.max()
        if top <= 0:
            self.blank()
            return
        self._heights = heights / top
        self._colour = QColor.fromRgbF(*colour)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(24, 24, 24))
        if self._heights is not None:
            colour = QColor(self._colour)
            colour.setAlphaF(0.8)
            width = self.width() / BINS
            height = self.height()
            for index, share in enumerate(self._heights):
                bar = share * height
                painter.fillRect(QRectF(index * width, height - bar, width, bar), colour)
        painter.end()
