# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's one style: the platform's, with Kivy's 5 dp between and around what a layout holds.

Kivy's panels space and pad their rows by 5 dp (``ui/lumaviewpro.kv``); the
platform styles give a layout 6 to 20 px, which is what made the side
panels' pages wider than the panel. A layout that states its own spacing or
margins keeps them; every other one is Kivy's.
"""

from __future__ import annotations

from PySide6.QtWidgets import QProxyStyle, QStyle, QStyleOption, QWidget

# Kivy's spacing and padding, in dp: a Qt logical pixel.
KIVY_LAYOUT_PX = 5

_KIVY_METRICS = {
    QStyle.PixelMetric.PM_LayoutHorizontalSpacing,
    QStyle.PixelMetric.PM_LayoutVerticalSpacing,
    QStyle.PixelMetric.PM_LayoutLeftMargin,
    QStyle.PixelMetric.PM_LayoutTopMargin,
    QStyle.PixelMetric.PM_LayoutRightMargin,
    QStyle.PixelMetric.PM_LayoutBottomMargin,
}


class KivyLayoutStyle(QProxyStyle):
    """The platform's style, its layout spacing and margins Kivy's."""

    def pixelMetric(
        self,
        metric: QStyle.PixelMetric,
        option: QStyleOption | None = None,
        widget: QWidget | None = None,
    ) -> int:
        if metric in _KIVY_METRICS:
            return KIVY_LAYOUT_PX
        return super().pixelMetric(metric, option, widget)
