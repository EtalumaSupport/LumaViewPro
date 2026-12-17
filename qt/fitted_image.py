# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An image drawn whole in its widget, centered, as a Kivy ``Image`` draws its texture.

``grows`` says whether a small image is drawn larger to fill the widget
(Kivy's ``fit_mode: 'contain'``, the cell-count preview) or kept at its own
size (Kivy's default, the graph's figure, whose pixels are the screen's).
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter, QPaintEvent
from PySide6.QtWidgets import QWidget


def qimage_of(image: np.ndarray) -> QImage:
    """An 8-bit image in memory (mono, red-green-blue, or with alpha) as a ``QImage`` of its own.

    Row 0 is the top, as every frame and file holds it.
    """
    if image.dtype != np.uint8:
        raise ValueError(f'qimage_of needs an 8-bit image; got {image.dtype}')
    image = np.ascontiguousarray(image)
    height, width = image.shape[:2]
    if image.ndim == 2:
        kind = QImage.Format.Format_Grayscale8
    elif image.shape[2] == 3:
        kind = QImage.Format.Format_RGB888
    elif image.shape[2] == 4:
        kind = QImage.Format.Format_RGBA8888
    else:
        raise ValueError(f'qimage_of takes 1, 3 or 4 channels; got {image.shape}')
    # Copied: the QImage must not outlive the array's buffer.
    return QImage(image.data, width, height, image.strides[0], kind).copy()


class FittedImage(QWidget):
    """Draws its image whole and centered: scaled down to fit, and up too when ``grows``."""

    def __init__(self, *, grows: bool) -> None:
        super().__init__()
        self._grows = grows
        self._image: QImage | None = None

    @property
    def image(self) -> QImage | None:
        """The image last shown."""
        return self._image

    def show_image(self, image: QImage | None) -> None:
        """Draw ``image``; None draws nothing."""
        self._image = image
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        if self._image is None:
            return
        size = self._image.deviceIndependentSize()
        scale = min(self.width() / size.width(), self.height() / size.height())
        if not self._grows:
            scale = min(1.0, scale)
        width, height = size.width() * scale, size.height() * scale
        target = QRectF((self.width() - width) / 2, (self.height() - height) / 2, width, height)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(target, self._image)
