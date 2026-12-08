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

Kivy draws its words in Roboto, the face it ships; the side panels draw
theirs in the same face (``kivy_font``), so a row of words is as wide as
Kivy's.
"""

from __future__ import annotations

import functools

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QLayout, QProxyStyle, QStyle, QStyleOption, QWidget

from _lumascope.lib.build_files import build_file
from _lumascope.modules.exceptions import InstallationFileError

# Kivy's spacing and padding, in dp: a Qt logical pixel.
KIVY_LAYOUT_PX = 5

# The face Kivy draws every label and button in, the copy Kivy ships. The
# platform's faces are about a tenth wider at one size, which is what made
# a side panel's text buttons wider than Kivy's.
_KIVY_FONT_FILE = 'data/fonts/Roboto-Regular.ttf'


@functools.cache
def _kivy_font_family() -> str:
    """The family of Kivy's font, loaded into the application once."""
    path = build_file(_KIVY_FONT_FILE)
    loaded = QFontDatabase.addApplicationFont(path)
    families = QFontDatabase.applicationFontFamilies(loaded) if loaded >= 0 else []
    if not families:
        raise InstallationFileError(path, 'is not a font this window can load')
    return families[0]


def kivy_font(pixel_size: int) -> QFont:
    """Kivy's font, Roboto, at ``pixel_size`` logical pixels."""
    font = QFont(_kivy_font_family())
    font.setPixelSize(pixel_size)
    return font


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

# Kivy's ScrollView bar (``kivy/uix/scrollview.py``): 2 dp wide, its
# ``bar_color``, no track and no arrows. The platform's bar stands beside a
# page, 17 of a side panel's 270 px, room Kivy's bar gives the page. Only a
# scroll area's own bar: a list's or a text box's inside a page keeps the
# platform's.
KIVY_SCROLL_BAR_SHEET = """
QScrollArea > QWidget > QScrollBar:vertical {
    width: 2px;
    background: transparent;
    margin: 0;
}
QScrollArea > QWidget > QScrollBar::handle:vertical {
    background: rgba(179, 179, 179, 230);
    min-height: 20px;
}
QScrollArea > QWidget > QScrollBar::add-line:vertical,
QScrollArea > QWidget > QScrollBar::sub-line:vertical { height: 0; }
QScrollArea > QWidget > QScrollBar::add-page:vertical,
QScrollArea > QWidget > QScrollBar::sub-page:vertical { background: none; }
"""
