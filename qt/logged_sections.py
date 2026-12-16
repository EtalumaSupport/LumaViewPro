# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An accordion of sections, one open at a time, each open by a person recorded as Kivy records it.

Kivy's ``LoggedAccordionItem`` (``ui/ui_helpers.py``) writes
``gui_logger.select(log_group, log_item)`` when a person opens a closed
item, and nothing when the app opens one. The window's left panel
(``SETTINGS_SECTION``) and Post Processing's tools
(``POST_PROCESSING_TOOL``) are both this.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QAbstractButton, QStyle, QToolBox, QWidget

from _lumascope.modules import gui_logger
from qt.panels import Section
from qt.style import HeaderLevel, triangle


class LoggedSections(QToolBox):
    """``sections`` in order, each page ``page(section)``, headed as ``level`` draws; a person's open recorded under ``log_group``."""

    def __init__(
        self,
        log_group: str,
        sections: list[Section],
        level: HeaderLevel,
        page: Callable[[Section], QWidget] = lambda section: section.widget,
    ) -> None:
        super().__init__()
        # A tool box paints its pages in the button colour; Kivy's sections
        # are the panel's own.
        self.setBackgroundRole(QPalette.ColorRole.Window)
        # Filled, so the room between headers is the panel's, not whatever
        # lies under the tool box (the live view, under a side panel).
        self.setAutoFillBackground(True)
        if level.gap_px is not None:
            self.layout().setSpacing(level.gap_px)
        self.setObjectName(level.name)
        self.setStyleSheet(level.sheet)
        self._level = level
        self._log_group = log_group
        self._sections = sections
        self._choosing = False
        for section in sections:
            self.addItem(page(section), section.title)
        if level.bar_px is not None:
            # The tool box sizes a header to its words alone, whatever its
            # sheet says. Its own headers only: a nested tool box keeps its level's.
            for header in self.findChildren(
                QAbstractButton,
                'qt_toolbox_toolboxbutton',
                Qt.FindChildOption.FindDirectChildrenOnly,
            ):
                header.setFixedHeight(level.bar_px)
        self._draw_triangles()
        self.currentChanged.connect(self._changed)

    def _draw_triangles(self) -> None:
        # The triangle is the item's icon, not a glyph in its title: a
        # header's title is read back as the section's title.
        icon_px = self.style().pixelMetric(QStyle.PixelMetric.PM_SmallIconSize, None, self)
        for index in range(self.count()):
            is_open = index == self.currentIndex()
            self.setItemIcon(index, triangle(is_open, self._level, icon_px))

    @property
    def sections(self) -> list[Section]:
        return list(self._sections)

    def choose(self, title: str) -> bool:
        """Open the section titled ``title``, as the app chooses, unrecorded; False when none has that title."""
        for index, section in enumerate(self._sections):
            if section.title == title:
                self._choosing = True
                try:
                    self.setCurrentIndex(index)
                finally:
                    self._choosing = False
                return True
        return False

    def _changed(self, index: int) -> None:
        self._draw_triangles()
        if not self._choosing and index >= 0:
            gui_logger.select(self._log_group, self._sections[index].log_item)
        self.opened(index)

    def opened(self, index: int) -> None:
        """What a subclass does as ``index`` opens, by a person or the app."""
