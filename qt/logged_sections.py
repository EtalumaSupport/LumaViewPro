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

from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QToolBox, QWidget

from _lumascope.modules import gui_logger
from qt.panels import Section
from qt.style import SECTION_BARS_SHEET


class LoggedSections(QToolBox):
    """``sections`` in order, each page ``page(section)``; a person's open recorded under ``log_group``."""

    def __init__(
        self,
        log_group: str,
        sections: list[Section],
        page: Callable[[Section], QWidget] = lambda section: section.widget,
    ) -> None:
        super().__init__()
        # A tool box paints its pages in the button colour; Kivy's sections
        # are the panel's own, and their bars Kivy's.
        self.setBackgroundRole(QPalette.ColorRole.Window)
        self.setStyleSheet(SECTION_BARS_SHEET)
        self._log_group = log_group
        self._sections = sections
        self._choosing = False
        for section in sections:
            self.addItem(page(section), section.title)
        self.currentChanged.connect(self._changed)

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
        if not self._choosing and index >= 0:
            gui_logger.select(self._log_group, self._sections[index].log_item)
        self.opened(index)

    def opened(self, index: int) -> None:
        """What a subclass does as ``index`` opens, by a person or the app."""
