# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The panels' shared row shapes: a section heading, a framed section under it, a fold, a form whose long rows wrap, a centered row, a push button, a stack of buttons, an advisory, and text that wraps anywhere; and the block on a widget's signals while a panel draws it."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterator

from PySide6.QtCore import QObject, QSize, QSizeF, Qt
from PySide6.QtGui import QPalette, QTextOption, QWheelEvent
from PySide6.QtWidgets import (
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStyle,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from _lumascope.modules import gui_logger
from qt.control_names import name_control
from qt.style import FOLD_HEADER_NAME, KIVY_LAYOUT_PX, TOOL_HEADERS, triangle

# Kivy's section headings (Adjust Focus, Turret Selection, Acquire Z Stack): in its cyan, one size over its 16 sp.
_HEADING_STYLE = 'color: rgb(51, 181, 229); font-size: 17px;'
# A framed section: a light frame, the heading's words centered on its top
# edge (the cyan heading everywhere, a box per section), its rows padded off
# the frame as a section's are off the panel's edge.
_SECTION_BOX_STYLE = (
    'QGroupBox { border: 1px solid rgb(88, 88, 88); border-radius: 4px;'
    f' margin-top: 15px; padding: 10px {KIVY_LAYOUT_PX}px {KIVY_LAYOUT_PX}px; }}'
    f' QGroupBox::title {{ {_HEADING_STYLE} subcontrol-origin: margin;'
    ' subcontrol-position: top center; padding: 0 6px; }'
)
# Kivy's advisory rows (the 8-bit and JPG depth hints): in its orange, one size over its 11 sp.
_ADVISORY_STYLE = 'color: rgb(255, 153, 0); font-size: 12px;'
# What the binning and summing hints say, Kivy's words: one sentence for both,
# as an 8-bit save drops the range either adds.
DEPTH_TRUNCATION_HINT = (
    '8-bit mode saves at 8-bit -- the added range from summing/binning is not kept. '
    'Switch to a full-depth mode to preserve it.'
)


def heading(text: str, tooltip: str = '') -> QLabel:
    """A section heading, 30 px tall, as Kivy's."""
    label = QLabel(text)
    label.setStyleSheet(_HEADING_STYLE)
    label.setFixedHeight(30)
    label.setToolTip(tooltip)
    return label


def section_box(text: str) -> QGroupBox:
    """A framed section, its title the section heading's words, centered on the frame's top edge."""
    box = QGroupBox(text)
    box.setStyleSheet(_SECTION_BOX_STYLE)
    return box


def fold(title: str, body: QWidget, log_name: str) -> QWidget:
    """``body`` under a header titled ``title``, drawn as a tool header, closed until a person opens it.

    Each press on the header opens or closes the body, recorded as a toggle
    under ``log_name``, the header's name too. A header that closes, where a section's tool box
    always holds one page open.
    """
    header = name_control(QPushButton(title), log_name)
    header.setObjectName(FOLD_HEADER_NAME)
    TOOL_HEADERS.dress(header)
    header.setCheckable(True)
    # A bar a person opens, across the panel.
    header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    icon_px = header.style().pixelMetric(QStyle.PixelMetric.PM_SmallIconSize, None, header)
    header.setIconSize(QSize(icon_px, icon_px))

    def drawn(is_open: bool) -> None:
        header.setIcon(triangle(is_open, TOOL_HEADERS, icon_px))
        body.setVisible(is_open)

    # clicked fires for a person's press only, never for setChecked.
    header.clicked.connect(lambda is_open: gui_logger.toggle(log_name, bool(is_open)))
    header.toggled.connect(drawn)
    header.setIcon(triangle(False, TOOL_HEADERS, icon_px))
    body.setVisible(False)
    folded = QWidget()
    column = QVBoxLayout(folded)
    column.setContentsMargins(0, 0, 0, 0)
    column.addWidget(header)
    column.addWidget(body)
    return folded


def wrap_long_rows(form: QFormLayout) -> None:
    """Make each row of ``form`` whose field does not fit beside its label put the field on the line under it; called once its rows are in.

    Qt's test for a long row leaves out the gap between label and field, so
    a field short by less than the gap is squeezed rather than wrapped, and a
    drop-down loses its last letter. The gap is the labels' own margin here,
    which the test counts.
    """
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    form.setHorizontalSpacing(0)
    for row in range(form.rowCount()):
        label = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
        if label is not None:
            label.widget().setContentsMargins(0, 0, KIVY_LAYOUT_PX, 0)


def centered(widget: QWidget) -> QWidget:
    """``widget`` at its own width in the middle of the row."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addStretch(1)
    layout.addWidget(widget)
    layout.addStretch(1)
    return row


def push_button(text: str, tip: str, name: str, pressed: Callable[[], None]) -> QPushButton:
    """The push button ``name`` that calls ``pressed`` with no arguments."""
    button = name_control(QPushButton(text), name)
    button.setToolTip(tip)
    button.clicked.connect(lambda _checked=False: pressed())
    return button


@contextlib.contextmanager
def signals_blocked(widget: QObject) -> Iterator[None]:
    """Block ``widget``'s signals for a display write, restoring what they were."""
    was = widget.blockSignals(True)
    try:
        yield
    finally:
        widget.blockSignals(was)


def stacked(*buttons: QPushButton) -> QWidget:
    """``buttons`` one under another in the middle of the row, each as wide as the widest."""
    column = QWidget()
    layout = QVBoxLayout(column)
    layout.setContentsMargins(0, 0, 0, 0)
    for button in buttons:
        # Filling the column, whose width is its widest button's: the window's
        # style keeps a button that states no policy to its own words.
        button.setSizePolicy(QSizePolicy.Policy.Preferred, button.sizePolicy().verticalPolicy())
        layout.addWidget(button)
    return centered(column)


def advisory(text: str) -> QLabel:
    """An advisory row: ``text`` wrapped, small, in Kivy's orange; shown only while what it warns of holds."""
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet(_ADVISORY_STYLE)
    return label


class WrappedText(QTextEdit):
    """Words from outside the window, shown as written, breaking inside a word too long for the line.

    A label wraps only between words, so a file's path, which has no
    spaces, makes its whole panel as wide as the path. Read and set as a
    label is (``text``, ``setText``), as tall as its words, and drawn as a
    label is; with ``selectable`` a person selects and copies from it, and
    what is copied is the text itself, its breaks not in it.
    """

    def __init__(
        self,
        *,
        selectable: bool = False,
        alignment: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignLeft,
    ) -> None:
        super().__init__()
        self.setReadOnly(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        # Never a Tab stop: a person tabs through what they can change.
        if selectable:
            self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        else:
            self.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
            self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
        self._draw_as_a_label()
        option = QTextOption(alignment)
        option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        document = self.document()
        document.setDocumentMargin(0)
        document.setDefaultTextOption(option)
        document.documentLayout().documentSizeChanged.connect(self._fit)
        self._fit(document.size())

    def _draw_as_a_label(self) -> None:
        """The panel's background and a label's words: a text box is dark on light by the palette."""
        palette = self.palette()
        for group in (
            QPalette.ColorGroup.Active,
            QPalette.ColorGroup.Inactive,
            QPalette.ColorGroup.Disabled,
        ):
            palette.setColor(
                group,
                QPalette.ColorRole.Text,
                palette.color(group, QPalette.ColorRole.WindowText),
            )
            palette.setColor(group, QPalette.ColorRole.Base, Qt.GlobalColor.transparent)
        self.setPalette(palette)

    def _fit(self, size: QSizeF) -> None:
        self.setFixedHeight(math.ceil(size.height()))

    def text(self) -> str:
        """The words shown, as they were set."""
        return self.toPlainText()

    def setText(self, text: str) -> None:
        """Show ``text`` as written; the same words again change nothing, so a redraw keeps a person's selection."""
        if text != self.toPlainText():
            self.setPlainText(text)

    def wheelEvent(self, event: QWheelEvent) -> None:
        # The section's to scroll by: a text box takes Ctrl and the wheel as a zoom of its words.
        event.ignore()
