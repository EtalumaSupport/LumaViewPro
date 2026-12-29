# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The shown channel's histogram: the newest frame's 8-bit values in bars, drawn twice a second.

The counts are the API's (``scope.imaging.histogram``), the one binning
every window draws, so Kivy's, this window's and a customer's bars agree;
the heights, linear or log, and the drawing are this window's. No frame is
read while a run holds the scope or while the histogram is not on screen;
with no frame the bars are taken off, since bars left from an earlier frame
would describe one no longer shown. While the live picture is frozen nothing is read, and the
bars stay those of the frame frozen on, as Kivy's.

Under it in engineering mode stand the frame's numbers, its mean, its
standard deviation and its focus score (``scope.imaging.frame_measures``),
filled, kept and taken off with the bars.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QRectF, QSize
from PySide6.QtGui import QColor, QPainter, QPaintEvent
from PySide6.QtWidgets import QLabel, QWidget

if TYPE_CHECKING:
    from lumascope import FrameMeasures
    from _lumascope.modules.scope_session import ScopeSession
    from qt.live_view import LiveView


class FrameNumbers(QLabel):
    """The live frame's mean, standard deviation and focus score, a line each."""

    def __init__(self) -> None:
        super().__init__()
        self.blank()

    def blank(self) -> None:
        """Take the numbers off, their names left."""
        self._show('', '', '')

    def show_measures(self, measures: FrameMeasures, *, score_shown: bool) -> None:
        """Show ``measures``; the score's line says off while its switch is off, and -- where the frame has nothing to focus on."""
        if not score_shown:
            score = 'off'
        elif measures.focus_score is None:
            score = '--'
        else:
            score = f'{measures.focus_score:.0f}'
        statistics = measures.statistics
        self._show(f'{statistics.mean:.2f}', f'{statistics.standard_deviation:.2f}', score)

    def _show(self, mean: str, deviation: str, score: str) -> None:
        lines = (('Mean', mean), ('StdDev', deviation), ('AF Score', score))
        self.setText('\n'.join(f'{name}: {value}'.rstrip() for name, value in lines))


class Histogram(QWidget):
    """Bars of the newest frame's values, in the shown channel's color, linear or log, and the frame's ``numbers`` for the panel to place."""

    def __init__(
        self, session: ScopeSession, live_view: LiveView, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._session = session
        self._live_view = live_view
        self._heights: np.ndarray | None = None
        self._color = QColor(200, 200, 200)
        self.logarithmic = False
        self.numbers = FrameNumbers()
        self.setMinimumHeight(70)

    def sizeHint(self) -> QSize:
        return QSize(240, 80)

    def blank(self) -> None:
        """Take the bars and the numbers off."""
        self.numbers.blank()
        if self._heights is not None:
            self._heights = None
            self.update()

    def refresh(self, color: tuple[float, float, float]) -> None:
        """Bin the newest buffered frame and draw it, if the picture is live, the histogram on screen and no run holds the scope."""
        if self._live_view.frozen:
            return
        if not self.isVisible():
            return
        if self._session.controls_lock.run_named is not None:
            self.blank()
            return
        histogram = self._session.scope.imaging.histogram
        if histogram is None:
            self.blank()
            return
        self._show_numbers()
        counts = np.asarray(histogram.counts)
        heights = np.log(counts + 1.0) if self.logarithmic else counts.astype(np.float64)
        top = heights.max()
        if top <= 0:
            self.blank()
            return
        self._heights = heights / top
        self._color = QColor.fromRgbF(*color)
        self.update()

    def _show_numbers(self) -> None:
        """Fill the numbers from the newest frame, while the window shows them."""
        if not self._session.engineering_mode:
            return
        score_shown = self._session.setting('focus_score_enabled')
        measures = self._session.scope.imaging.frame_measures(focus_score=score_shown)
        if measures is None:
            self.numbers.blank()
            return
        self.numbers.show_measures(measures, score_shown=score_shown)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(24, 24, 24))
        if self._heights is not None:
            color = QColor(self._color)
            color.setAlphaF(0.8)
            width = self.width() / len(self._heights)
            height = self.height()
            for index, share in enumerate(self._heights):
                bar = share * height
                painter.fillRect(QRectF(index * width, height - bar, width, bar), color)
        painter.end()
