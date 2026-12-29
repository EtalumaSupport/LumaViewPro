# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Kivy's icon buttons (``IconButton``, ``IconToggleButton``): an image from ``data/icons``, another while pressed."""

from __future__ import annotations

import pathlib

from PySide6.QtCore import QSize
from PySide6.QtWidgets import QToolButton

from _lumascope.lib.build_files import build_file
from qt.control_names import name_control

# Kivy's icon buttons are 40 dp square unless the layout names a size.
ICON_SIZE = QSize(40, 40)


def icon_button(
    icon: str,
    tooltip: str,
    name: str,
    *,
    toggle: bool = False,
    down: str = '',
    size: QSize = ICON_SIZE,
) -> QToolButton:
    """The control ``name``: ``data/icons/<icon>.png`` at ``size``, its pressed image while pressed.

    The pressed image is ``<icon>_down.png`` unless ``down`` names another; a
    toggle shows it while it is on as well, as Kivy's ``IconToggleButton``.
    """
    # Forward slashes, which a style sheet's url() reads on every platform.
    normal = pathlib.Path(build_file(f'data/icons/{icon}.png')).as_posix()
    pressed = pathlib.Path(build_file(f'data/icons/{down or icon + "_down"}.png')).as_posix()
    button = name_control(QToolButton(), name)
    button.setFixedSize(size)
    button.setToolTip(tooltip)
    button.setCheckable(toggle)
    pressed_states = 'QToolButton:pressed, QToolButton:checked' if toggle else 'QToolButton:pressed'
    button.setStyleSheet(
        f'QToolButton {{ border: none; background: transparent; border-image: url("{normal}"); }}'
        f'{pressed_states} {{ border-image: url("{pressed}"); }}'
    )
    return button
