# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Kivy's two shared row shapes in its left panel: a section heading, and a narrow centered row."""

from __future__ import annotations

from PySide6.QtWidgets import QHBoxLayout, QLabel, QWidget

# Kivy's section headings (Adjust Focus, Turret Selection, Acquire Z Stack): 16 sp, in its cyan.
_HEADING_STYLE = 'color: rgb(51, 181, 229); font-size: 16px;'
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
