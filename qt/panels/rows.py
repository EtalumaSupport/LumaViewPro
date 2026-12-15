# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The panels' shared row shapes: a section heading, a framed section under it, a narrow centered row, and an advisory."""

from __future__ import annotations

from PySide6.QtWidgets import QGroupBox, QHBoxLayout, QLabel, QWidget

from qt.style import KIVY_LAYOUT_PX

# Kivy's section headings (Adjust Focus, Turret Selection, Acquire Z Stack): 16 sp, in its cyan.
_HEADING_STYLE = 'color: rgb(51, 181, 229); font-size: 16px;'
# A framed section: a light frame, the heading's words centred on its top
# edge (Eric, gui 53 and 54: the cyan heading everywhere, a box per section),
# its rows padded off the frame as a section's are off the panel's edge.
_SECTION_BOX_STYLE = (
    'QGroupBox { border: 1px solid rgb(88, 88, 88); border-radius: 4px;'
    f' margin-top: 15px; padding: 10px {KIVY_LAYOUT_PX}px {KIVY_LAYOUT_PX}px; }}'
    f' QGroupBox::title {{ {_HEADING_STYLE} subcontrol-origin: margin;'
    ' subcontrol-position: top center; padding: 0 6px; }'
)
# Kivy's advisory rows (the 8-bit and JPG depth hints): 11 sp, in its orange.
_ADVISORY_STYLE = 'color: rgb(255, 153, 0); font-size: 11px;'
# What the binning and summing hints say, Kivy's words: one sentence for both,
# as an 8-bit save drops the range either adds.
DEPTH_TRUNCATION_HINT = (
    '8-bit mode saves at 8-bit -- the added range from summing/binning is not kept. '
    'Switch to a full-depth mode to preserve it.'
)
# Kivy's narrow rows (Reset Turret Objective, Assign Objective, the Z box,
# Acquire): this share of the column's width, centered.
NARROW = 0.6


def heading(text: str, tooltip: str = '') -> QLabel:
    """A section heading, 30 px tall, as Kivy's."""
    label = QLabel(text)
    label.setStyleSheet(_HEADING_STYLE)
    label.setFixedHeight(30)
    label.setToolTip(tooltip)
    return label


def section_box(text: str) -> QGroupBox:
    """A framed section, its title the section heading's words, centred on the frame's top edge."""
    box = QGroupBox(text)
    box.setStyleSheet(_SECTION_BOX_STYLE)
    return box


def narrow(widget: QWidget) -> QWidget:
    """``widget`` centered at Kivy's narrow share of the row."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    side = round((1 - NARROW) * 50)
    layout.addStretch(side)
    layout.addWidget(widget, round(NARROW * 100))
    layout.addStretch(side)
    return row


def advisory(text: str) -> QLabel:
    """An advisory row: ``text`` wrapped, small, in Kivy's orange; shown only while what it warns of holds."""
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet(_ADVISORY_STYLE)
    return label
