# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The name each control of the window answers to: what a person does with it, never its class or its place.

A script that works the window finds a control by this name, so no two
controls share one. It is Qt's own property for the purpose, the accessible
identifier, which the system's accessibility tools read too; an object name
cannot carry it, since object names choose the style sheets here and several
widgets share one.

The name is the one the control's press is recorded under
(``gui_logger``), but where that is not one control's:

- a control that serves whichever channel is shown leaves the channel out:
  ``LED``, recorded ``LED_BF``;
- buttons that share a record are named for what each does:
  ``LOAD_PROTOCOL``, recorded ``FILE_CHOOSE_OPEN``;
- a slider that shares its record with a box adds ``_SLIDER``, and a side
  panel's fold tab, which shares the panel's, adds ``_TAB``;
- a run button keeps one name for its start and its stop: ``RUN_SCAN``.

The buttons of a box that holds the window, and of a notice, need none: they
are pressed by their words.
"""

from __future__ import annotations

from PySide6.QtWidgets import QWidget


def name_control[Named: QWidget](control: Named, name: str) -> Named:
    """Name ``control``, a control or a panel, ``name``; returns it."""
    control.setAccessibleIdentifier(name)
    return control
