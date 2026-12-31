# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's one style: Qt's Fusion, with Kivy's 5 dp between and around what a layout holds,
Kivy's colors, and Kivy's flat rounded button everywhere.

Kivy's panels space their rows by 5 dp (``ui/lumaviewpro.kv``), and pad a
box only where it says so: a box's padding is 0 unless stated. The platform
styles give every layout 6 to 20 px of each, a share of what made the side
panels' pages wider than the panel. So a layout's spacing is Kivy's 5 dp; a
dialog's own layout (a message box's too) is padded 12 dp, as Kivy's popup
pads what it holds, whether the dialog is a window or drawn inside one
(``qt.box_layer``); any other window's is padded 5 dp; a layout inside a
window is padded only where it states its margins, as Kivy's.

Every push button, in a panel, a dialog, a notice or a question, is drawn as
Kivy's ``RoundedButton`` (and the toggle as ``RoundedToggleButton``): a flat
6 dp rounded rectangle in Kivy's colors for normal, hovered, pressed and on.
Its words are 10 px in from each side, more than Kivy's 6 dp, so that a short
word is still easy to press; a row with no room for that keeps the 6
(``crowded``).

Kivy draws its words in Roboto, the face it ships; the window draws its own
in the same face (``kivy_font``), one size larger. A
section's header is in Inter Medium (``SECTION_HEADERS``).

The window's colors are Kivy's on every platform and in every OS theme
(``kivy_palette``): the platform's palette is light on Windows and on macOS
in light mode, and every color the panels state (white words, Kivy's cyan
headings, a channel's tint) was chosen for Kivy's dark panels. The style is
Fusion on every platform because the macOS and Windows styles draw some
controls natively, ignoring the palette: under them a drop-down's words, a
check box and a radio button were dark on Kivy's dark panel. Fusion draws
every control from the palette, the same on every platform. A drop-down's
open list is Kivy's option gray. That and the button's look are the
application's one stylesheet (``APPLICATION_SHEET``).
"""

from __future__ import annotations

import functools
import string
from dataclasses import dataclass

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFormLayout,
    QLayout,
    QProxyStyle,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleHintReturn,
    QStyleOption,
    QWidget,
)

from _lumascope.lib.build_files import build_file
from _lumascope.modules.exceptions import InstallationFileError

# Kivy's spacing and padding, in dp: a Qt logical pixel.
KIVY_LAYOUT_PX = 5

# What Kivy's popup pads its title and contents by, in dp (``<Popup>`` in Kivy's ``style.kv``).
_POPUP_PADDING_PX = 12

# A popup's share of its window's width: Kivy's popups' size_hint 0.6.
POPUP_SHARE_OF_THE_WINDOW = 0.6

# What a box and a notice line are drawn on over the image: a grey lighter
# than a black image dimmed, a thin light outline and rounded corners, so
# each is seen over any image.
MESSAGE_GROUND = QColor(70, 70, 70)
MESSAGE_OUTLINE = QColor(255, 255, 255, 110)
MESSAGE_RADIUS_PX = 8

# A scroll bar's width. Kivy's is 2 dp drawn over the page; this one stands
# beside the page, so it covers no control, and is thin, so the page loses
# little width (Fusion's 14 px cut a side panel's widest page), yet wide
# enough to grab with a mouse.
SCROLL_BAR_PX = 6

# The face Kivy draws every label and button in, the copy Kivy ships. The
# platform's faces are about a tenth wider at one size, which is what made
# a side panel's text buttons wider than Kivy's.
_KIVY_FONT_FILE = 'data/fonts/Roboto-Regular.ttf'
# The window's text: one size over Kivy's 12 sp, which reads small.
WINDOW_FONT_PX = 13
# The section headers' face: heavier than the rows under them, lighter than bold.
_HEADER_FONT_FILE = 'data/fonts/Inter-Medium.ttf'


@functools.cache
def _font_family(font_file: str) -> str:
    """The family of the font in ``font_file``, loaded into the application once."""
    path = build_file(font_file)
    loaded = QFontDatabase.addApplicationFont(path)
    families = QFontDatabase.applicationFontFamilies(loaded) if loaded >= 0 else []
    if not families:
        raise InstallationFileError(path, 'is not a font this window can load')
    return families[0]


def kivy_font(pixel_size: int) -> QFont:
    """Kivy's font, Roboto, at ``pixel_size`` logical pixels."""
    font = QFont(_font_family(_KIVY_FONT_FILE))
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
    """Fusion, its layout spacing Kivy's, its margins a window's alone, a button and a drop-down as wide as their words, a drop-down the mouse wheel leaves alone, and no button or drop-down given the keyboard by a click."""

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
            # By what it is, not whether it is a window: a held dialog is not one.
            if isinstance(widget, QDialog):
                return _POPUP_PADDING_PX
            # Asked for no widget, or for a window's own layout: padded.
            return KIVY_LAYOUT_PX if widget is None or widget.isWindow() else 0
        # Fusion sizes a drop-down by its own scroll bar's width, though it
        # draws none: answered the page's thin bar, a drop-down comes out too
        # narrow for its longest choice and cuts its last letter.
        if metric == QStyle.PixelMetric.PM_ScrollBarExtent and not isinstance(widget, QComboBox):
            return SCROLL_BAR_PX
        return super().pixelMetric(metric, option, widget)

    def polish(self, target: QWidget | QPalette | QApplication) -> QPalette | None:
        """Give a push button and a drop-down their own width, unless they state another.

        Qt calls this for each widget as it is first shown. A layout
        stretches either across its row by default; a widget still on Qt's
        default policy keeps to its size hint instead, and one whose panel
        states a policy (a section's bar, a turret slot) keeps that.

        A drop-down takes the keyboard by Tab alone, as a button does
        (``styleHint``). On Windows and Linux Qt gives it by a click and by
        the wheel too: after a click, an arrow or a letter would change the
        choice just made, and the wheel would take the person out of the box
        they are typing in and commit the number half typed.
        """
        polished = super().polish(target)
        if isinstance(target, QPushButton):
            policy = target.sizePolicy()
            if policy.horizontalPolicy() == QSizePolicy.Policy.Minimum:
                target.setSizePolicy(QSizePolicy.Policy.Fixed, policy.verticalPolicy())
        elif isinstance(target, QComboBox):
            policy = target.sizePolicy()
            if policy.horizontalPolicy() == QSizePolicy.Policy.Preferred:
                target.setSizePolicy(QSizePolicy.Policy.Fixed, policy.verticalPolicy())
                target.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
                # Unset, Qt keeps the least width it first counted, an empty
                # box's, once the choices are filled in.
                target.setMinimumContentsLength(1)
            if target.focusPolicy() == Qt.FocusPolicy.WheelFocus:
                target.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        return polished

    def styleHint(
        self,
        hint: QStyle.StyleHint,
        option: QStyleOption | None = None,
        widget: QWidget | None = None,
        returnData: QStyleHintReturn | None = None,
    ) -> int:
        if hint == QStyle.StyleHint.SH_FormLayoutFieldGrowthPolicy:
            # Fusion stretches every form field to the form's width, so a
            # drop-down of short words spans the side panel. A field keeps
            # its own width, as on macOS's own style; a field made to
            # stretch (a slider row) still fills its row.
            return QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow.value
        if hint == QStyle.StyleHint.SH_ComboBox_AllowWheelScrolling:
            # Fusion lets a notch over a closed drop-down pick its next
            # choice, as if chosen, so scrolling a panel would change its
            # settings. Answered no, the wheel goes on to the panel.
            return 0
        if hint == QStyle.StyleHint.SH_Button_FocusPolicy:
            # Asked for each push button, checkbox and radio button as it is
            # made. Fusion's lets a click give one the keyboard, and Qt hands
            # a greyed button's on to its neighbour, so a Space after a click
            # would press a button nobody chose.
            return Qt.FocusPolicy.TabFocus.value
        return super().styleHint(hint, option, widget, returnData)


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
# A drop-down's open list: Kivy's ``SpinnerOption`` is its default button, mid-grey with white
# words, lighter than the panel and the closed box, so the list stands apart
# from what it opens over. Under the palette alone Fusion draws the list in
# the panel's colour with a text box's black words, which cannot be read on
# the dark panel. A rule, not a palette set on the list: under a stylesheet
# (the window's, a framed section's) Qt's stylesheet style owns a widget's
# palette and puts back its own over one set on the list.
_OPTION_LIST_SHEET = 'QComboBox QAbstractItemView { color: white; background: rgb(88, 88, 88); }'
# A disabled control's words, as Kivy greys them.
_KIVY_DISABLED_WORDS = (128, 128, 128)


def kivy_palette() -> QPalette:
    """Kivy's colors, for the application to set once before any window is made."""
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


# The solid triangle on Kivy's panel fold tabs (``data/icons/*_arrow_*_arc.png``).
_KIVY_TRIANGLE = (39, 163, 206)
_WHITE = (255, 255, 255)


@dataclass(frozen=True)
class HeaderLevel:
    """How one level of the left panel's accordions draws its headers: its tool box's name, sheet, size and triangle."""

    name: str
    sheet: str
    # The room between two headers, and under an open one above its page;
    # None leaves the style's layout spacing.
    gap_px: int | None
    # A header's height; None leaves the height the tool box gives its words.
    bar_px: int | None
    # The triangle's width, and its colour on a closed and on an open header.
    triangle_px: int
    closed_rgb: tuple[int, int, int]
    open_rgb: tuple[int, int, int]
    # The font file whose family stands at the sheet's ``$family``; None leaves the panel's own face.
    font_file: str | None = None

    def dress(self, widget: QWidget) -> None:
        """Put the level's sheet on ``widget``, the face it names loaded first.

        The sheet names the one family Qt gives the loaded file: with two
        named, Qt on Windows opens every installed font to find fallbacks.
        """
        sheet = self.sheet
        if self.font_file is not None:
            sheet = string.Template(sheet).substitute(family=_font_family(self.font_file))
        widget.setStyleSheet(sheet)


# The object name of the right panel's channel bars, which wear the section
# headers' sheet.
CHANNEL_BAR_NAME = 'channel_bar'


# The two levels of the left panel's headers, drawn as most desktop side
# panels draw theirs, so a header reads as neither a button nor the other
# level. A tool box draws its bars in the platform's style otherwise, light
# on Windows. Neither pads a header top or bottom: a tab's vertical padding moves its
# icon up by as much and leaves its words, so the triangle would sit above
# them.
#
# A section header: full width, square, in Inter Medium (named as the platform
# names the loaded file: by its family's name or by its own), a triangle at
# its leading edge, the fold tabs' blue, white on the open header; closed
# a dark grey well apart from a button's slate, open Kivy's blue, the one
# place that blue fills a header.
#
# The right panel's channel bars are section bars too, push buttons rather
# than tabs, so the one sheet names both, and both are ``bar_px`` tall. A bar
# states its square corner, since the application's button rule rounds a
# button that states none; its words dim when the panel is grayed, as a
# button's do.
SECTION_HEADERS = HeaderLevel(
    name='sections',
    sheet=f"""
QToolBox#sections::tab, QPushButton#{CHANNEL_BAR_NAME} {{
    color: white;
    background: rgb(60, 60, 60);
    border: none;
    border-bottom: 1px solid rgb(20, 20, 20);
    padding: 0px 4px;
    font-family: "$family";
    font-size: 18px;
    font-weight: 500;
}}
QToolBox#sections::tab:selected, QPushButton#{CHANNEL_BAR_NAME}:checked {{
    background: rgb(50, 164, 206);
}}
QPushButton#{CHANNEL_BAR_NAME} {{ border-radius: 0px; text-align: left; }}
QPushButton#{CHANNEL_BAR_NAME}:disabled {{ color: rgba(255, 255, 255, 77); }}
""",
    gap_px=4,
    bar_px=34,
    triangle_px=11,
    closed_rgb=_KIVY_TRIANGLE,
    open_rgb=_WHITE,
    font_file=_HEADER_FONT_FILE,
)
# The object name of a fold's header (``qt.panels.rows.fold``), which wears
# the tool headers' sheet.
FOLD_HEADER_NAME = 'fold_header'

# A tool header, under a section: a fold's header, a checkable push button
# rather than a tab, since a tool box cannot close its only page. Unfilled,
# its words lighter; the open one white and bold on a faint tint, marked by
# a blue leading edge. It states its square corner and its words at its
# leading edge, since the application's button rule rounds and centers a
# button that states none.
TOOL_HEADERS = HeaderLevel(
    name='tools',
    sheet=f"""
QPushButton#{FOLD_HEADER_NAME} {{
    color: rgb(200, 200, 200);
    background: transparent;
    border: none;
    border-left: 3px solid transparent;
    padding: 0px 4px;
}}
QPushButton#{FOLD_HEADER_NAME}:checked {{
    color: white;
    font-weight: bold;
    background: rgb(38, 44, 48);
    border-left: 3px solid rgb(50, 164, 206);
}}
QPushButton#{FOLD_HEADER_NAME} {{ border-radius: 0px; text-align: left; }}
""",
    gap_px=None,
    bar_px=None,
    triangle_px=8,
    closed_rgb=_KIVY_TRIANGLE,
    open_rgb=_KIVY_TRIANGLE,
)


def triangle(is_open: bool, level: HeaderLevel, icon_px: int) -> QIcon:
    """A solid triangle centered in an ``icon_px`` square: pointing down when its header is open, right when closed.

    Drawn at the size of the slot it goes in, since a smaller picture is
    drawn at the slot's top-left, above the header's words.
    """
    scale = 2
    pixmap = QPixmap(icon_px * scale, icon_px * scale)
    pixmap.setDevicePixelRatio(scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(*(level.open_rgb if is_open else level.closed_rgb)))
    center = icon_px / 2
    half = level.triangle_px / 2
    # 1.25 x half long on a base of 2 x half; open and closed are one shape, turned.
    if is_open:
        points = [
            QPointF(center - half, center - half / 2),
            QPointF(center + half, center - half / 2),
            QPointF(center, center + half / 2 * 1.5),
        ]
    else:
        points = [
            QPointF(center - half / 2, center - half),
            QPointF(center - half / 2, center + half),
            QPointF(center + half / 2 * 1.5, center),
        ]
    painter.drawPolygon(points)
    painter.end()
    return QIcon(pixmap)


# The property marking a button in a row with no room for the full side padding.
_CROWDED = 'crowded'

# A button's height: a line of its words and the sheet's padding. For a box or
# a drop-down that stands with buttons and is made as tall.
BUTTON_PX = 26

# Kivy's RoundedButton and RoundedToggleButton (``ui/lumaviewpro.kv``), in
# 0-255. The button Return presses in a dialog has an outline, taken out of
# its padding so that it is no larger for it.
_BUTTON_SHEET = f"""
QPushButton {{
    color: white;
    background: rgb(89, 97, 107);
    border: none;
    border-radius: 6px;
    padding: 5px 10px;
}}
QPushButton[{_CROWDED}="true"] {{ padding: 5px 6px; }}
QPushButton:default {{ border: 1px solid rgb(50, 164, 206); padding: 4px 9px; }}
QPushButton:hover {{ background: rgb(115, 122, 133); }}
QPushButton:pressed {{ background: rgb(64, 71, 82); }}
QPushButton:checked {{ background: rgb(51, 140, 209); }}
QPushButton:disabled {{ color: rgba(255, 255, 255, 77); }}
"""

# For the application to set once, beside the palette.
APPLICATION_SHEET = _OPTION_LIST_SHEET + _BUTTON_SHEET


def crowded(*buttons: QPushButton) -> None:
    """Draw ``buttons``, a row with no room for a button's full side padding, with 6 px beside their words; called as the row is built."""
    for button in buttons:
        button.setProperty(_CROWDED, True)
