# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The left panel's accordion of sections, one open at a time, each open by a person recorded as Kivy records it.

Kivy's ``LoggedAccordionItem`` (``ui/ui_helpers.py``) writes
``gui_logger.select(log_group, log_item)`` when a person opens a closed
item, and nothing when the app opens one. The window's left panel
(``SETTINGS_SECTION``) is this.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QAbstractButton, QStyle, QToolBox, QWidget

from _lumascope.modules import gui_logger
from qt.control_names import name_control
from qt.panels import Section
from qt.style import SECTION_HEADERS, triangle


class LoggedSections(QToolBox):
    """``sections`` in order, each page ``page(section)``, headed as ``SECTION_HEADERS`` draws; a person's open recorded under ``log_group``.

    A header is named ``<log_group>_<log_item>``, its page ``<log_item>_PANEL``.
    """

    def __init__(
        self,
        log_group: str,
        sections: list[Section],
        page: Callable[[Section], QWidget] = lambda section: section.widget,
    ) -> None:
        super().__init__()
        # A tool box paints its pages in the button colour; Kivy's sections
        # are the panel's own.
        self.setBackgroundRole(QPalette.ColorRole.Window)
        # Filled, so the room between headers is the panel's, not whatever
        # lies under the tool box (the live view, under a side panel).
        self.setAutoFillBackground(True)
        self.layout().setSpacing(SECTION_HEADERS.gap_px)
        self.setObjectName(SECTION_HEADERS.name)
        SECTION_HEADERS.dress(self)
        self._log_group = log_group
        self._page = page
        self._sections: list[Section] = []
        self._headers: list[QAbstractButton] = []
        self._choosing = False
        self.currentChanged.connect(self._changed)
        for section in sections:
            self.add(section)

    def add(self, section: Section) -> None:
        """Put ``section`` after the others, closed unless it is the first; unrecorded, as the app adds it."""
        self._sections.append(section)
        self._choosing = True
        try:
            page = name_control(self._page(section), f'{section.log_item}_PANEL')
            self.addItem(page, section.title)
        finally:
            self._choosing = False
        # The tool box sizes a header to its words alone, whatever its
        # sheet says.
        for header in self.findChildren(QAbstractButton, 'qt_toolbox_toolboxbutton'):
            header.setFixedHeight(SECTION_HEADERS.bar_px)
            # The tool box does not say which header is a page's: the one it
            # has just made is the one with no name yet.
            if not header.accessibleIdentifier():
                name_control(header, f'{self._log_group}_{section.log_item}')
                self._headers.append(header)
        self._draw_triangles()

    def _draw_triangles(self) -> None:
        # The triangle is the item's icon, not a glyph in its title: a
        # header's title is read back as the section's title.
        icon_px = self.style().pixelMetric(QStyle.PixelMetric.PM_SmallIconSize, None, self)
        for index in range(self.count()):
            is_open = index == self.currentIndex()
            self.setItemIcon(index, triangle(is_open, SECTION_HEADERS, icon_px))

    @property
    def sections(self) -> list[Section]:
        return list(self._sections)

    def is_open(self, header: QAbstractButton) -> bool:
        """Whether the section ``header`` heads is the open one."""
        return self._headers.index(header) == self.currentIndex()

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
