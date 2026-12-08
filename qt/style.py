# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's one style: the platform's, with Kivy's 5 dp between and around what a layout holds,
and Kivy's flat rounded button on the side panels.

Kivy's panels space and pad their rows by 5 dp (``ui/lumaviewpro.kv``); the
platform styles give a layout 6 to 20 px, which is what made the side
panels' pages wider than the panel. A layout that states its own spacing or
margins keeps them; every other one is Kivy's.

The platform's push button is framed and padded wider than its words; Kivy's
side panels draw every text button as its ``RoundedButton`` (and the toggle
as ``RoundedToggleButton``): a flat 6 dp rounded rectangle, its words 6 dp in
from each edge, in Kivy's colors for normal, hovered, pressed and on.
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


# Kivy's RoundedButton and RoundedToggleButton (``ui/lumaviewpro.kv``), in 0-255.
ROUNDED_BUTTON_SHEET = """
QPushButton {
    color: white;
    background: rgb(89, 97, 107);
    border: none;
    border-radius: 6px;
    padding: 4px 6px;
}
QPushButton:hover { background: rgb(115, 122, 133); }
QPushButton:pressed { background: rgb(64, 71, 82); }
QPushButton:checked { background: rgb(51, 140, 209); }
QPushButton:disabled { color: rgba(255, 255, 255, 77); }
"""
