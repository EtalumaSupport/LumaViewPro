# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's one style: Qt's Fusion, with Kivy's 5 dp between and around what a layout holds,
Kivy's colours, and Kivy's flat rounded button on the side panels.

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

The window's colours are Kivy's on every platform and in every OS theme
(``kivy_palette``): the platform's palette is light on Windows and on macOS
in light mode, and every colour the panels state (white words, Kivy's cyan
headings, a channel's tint) was chosen for Kivy's dark panels. The style is
Fusion on every platform because the macOS and Windows styles draw some
controls natively, ignoring the palette: under them a drop-down's words, a
check box and a radio button were dark on Kivy's dark panel. Fusion draws
every control from the palette, the same on every platform.
"""

from __future__ import annotations

import functools

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QComboBox, QLayout, QProxyStyle, QStyle, QStyleOption, QWidget

from _lumascope.lib.build_files import build_file
from _lumascope.modules.exceptions import InstallationFileError

# Kivy's spacing and padding, in dp: a Qt logical pixel.
KIVY_LAYOUT_PX = 5

# A scroll bar's width. Kivy's is 2 dp drawn over the page; this one stands
# beside the page, so it covers no control, and is thin, so the page loses
# little width (Fusion's 14 px cut a side panel's widest page), yet wide
# enough to grab with a mouse.
SCROLL_BAR_PX = 6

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
    """Fusion, its layout spacing Kivy's and its margins a window's alone."""

    def __init__(self) -> None:
        super().__init__('Fusion')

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
        if metric == QStyle.PixelMetric.PM_ScrollBarExtent:
            return SCROLL_BAR_PX
        return super().pixelMetric(metric, option, widget)

    def polish(self, target):
        # A drop-down's open list in Kivy's option colours: Fusion draws it
        # in the panel's colour with a text box's black words, which cannot
        # be read on the dark panel.
        if isinstance(target, QComboBox):
            view = target.view()
            palette = QPalette(view.palette())
            for role, rgb in _KIVY_OPTION_ROLES.items():
                palette.setColor(QPalette.ColorGroup.Active, role, QColor(*rgb))
                palette.setColor(QPalette.ColorGroup.Inactive, role, QColor(*rgb))
            view.setPalette(palette)
        return super().polish(target)


# Kivy's colours by role, in 0-255. The panel is Kivy's ``rgba: 0.1, 0.1,
# 0.1, 0.7`` (``ui/lumaviewpro.kv``) as it shows beside the image; Kivy's
# text boxes are light with dark words, its drop-downs slate, its tooltips
# black words on white (``ui/tooltip.py``).
_KIVY_ROLES = {
    QPalette.ColorRole.Window: (29, 29, 29),
    QPalette.ColorRole.WindowText: (255, 255, 255),
    QPalette.ColorRole.Base: (236, 236, 236),
    QPalette.ColorRole.AlternateBase: (220, 220, 220),
    QPalette.ColorRole.Text: (0, 0, 0),
    QPalette.ColorRole.PlaceholderText: (110, 110, 110),
    QPalette.ColorRole.Button: (56, 61, 71),
    QPalette.ColorRole.ButtonText: (255, 255, 255),
    QPalette.ColorRole.BrightText: (255, 255, 255),
    QPalette.ColorRole.Highlight: (50, 164, 206),
    QPalette.ColorRole.HighlightedText: (255, 255, 255),
    QPalette.ColorRole.ToolTipBase: (255, 255, 255),
    QPalette.ColorRole.ToolTipText: (0, 0, 0),
    QPalette.ColorRole.Link: (51, 181, 229),
}
# A drop-down's open list: Kivy's ``SpinnerOption`` is its default button,
# mid-grey with white words, lighter than the panel and the closed box, so
# the list stands apart from what it opens over.
_KIVY_OPTION_ROLES = {
    QPalette.ColorRole.Window: (88, 88, 88),
    QPalette.ColorRole.Base: (88, 88, 88),
    QPalette.ColorRole.WindowText: (255, 255, 255),
    QPalette.ColorRole.Text: (255, 255, 255),
}
# A disabled control's words, as Kivy greys them.
_KIVY_DISABLED_WORDS = (128, 128, 128)


def kivy_palette() -> QPalette:
    """Kivy's colours, for the application to set once before any window is made."""
    palette = QPalette()
    for role, rgb in _KIVY_ROLES.items():
        palette.setColor(role, QColor(*rgb))
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
    ):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(*_KIVY_DISABLED_WORDS))
    return palette


# Kivy's accordion bars (``AccordionItem``): a closed bar grey, the open bar
# Kivy's blue, the words white. A tool box draws its bars in the platform's
# style otherwise, light on Windows.
SECTION_BARS_SHEET = """
QToolBox::tab {
    color: white;
    background: rgb(88, 88, 88);
    border: none;
    padding: 4px;
}
QToolBox::tab:selected { background: rgb(50, 164, 206); }
"""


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
