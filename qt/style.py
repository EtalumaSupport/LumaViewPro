# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's one style: the platform's, with Kivy's 5 dp between and around what a layout holds,
and Kivy's flat rounded button on the side panels.

Kivy's panels space their rows by 5 dp (``ui/lumaviewpro.kv``), and pad a
box only where it says so: a box's padding is 0 unless stated. The platform
styles give every layout 6 to 20 px of each, a share of what made the side
panels' pages wider than the panel. So a layout's spacing is Kivy's 5 dp; a
window's own layout (a dialog's, a message box's) is padded 5 dp; a layout
inside a window is padded only where it states its margins, as Kivy's.

The platform's push button is framed and padded wider than its words; Kivy's
side panels draw every text button as its ``RoundedButton`` (and the toggle
as ``RoundedToggleButton``): a flat 6 dp rounded rectangle, its words 6 dp in
from each edge, in Kivy's colors for normal, hovered, pressed and on.
"""

from __future__ import annotations

from PySide6.QtWidgets import QLayout, QProxyStyle, QStyle, QStyleOption, QWidget

# Kivy's spacing and padding, in dp: a Qt logical pixel.
KIVY_LAYOUT_PX = 5

_SPACING = {
    QStyle.PixelMetric.PM_LayoutHorizontalSpacing,
    QStyle.PixelMetric.PM_LayoutVerticalSpacing,
}
_MARGINS = {
    QStyle.PixelMetric.PM_LayoutLeftMargin,
    QStyle.PixelMetric.PM_LayoutTopMargin,
    QStyle.PixelMetric.PM_LayoutRightMargin,
    QStyle.PixelMetric.PM_LayoutBottomMargin,
}


def kivy_padded(layout: QLayout) -> QLayout:
    """``layout`` padded Kivy's 5 dp on every side, where the Kivy box it stands for states ``padding: '5dp'``."""
    layout.setContentsMargins(KIVY_LAYOUT_PX, KIVY_LAYOUT_PX, KIVY_LAYOUT_PX, KIVY_LAYOUT_PX)
    return layout


class KivyLayoutStyle(QProxyStyle):
    """The platform's style, its layout spacing Kivy's and its margins a window's alone."""

    def pixelMetric(
        self,
        metric: QStyle.PixelMetric,
        option: QStyleOption | None = None,
        widget: QWidget | None = None,
    ) -> int:
        if metric in _SPACING:
            return KIVY_LAYOUT_PX
        if metric in _MARGINS:
            # Asked for no widget, or for a window's own layout: padded.
            return KIVY_LAYOUT_PX if widget is None or widget.isWindow() else 0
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
