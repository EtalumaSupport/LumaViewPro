# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What a drive sees of the progress popup while it waits: its title, each change of its words, its leaving.

A drive samples it on every pass of its wait, as a person watching the
screen would: the popup is found among the application's windows, so the
drive reads what is shown, not the panel that opened it.
"""

from __future__ import annotations

import time

from PySide6.QtWidgets import QApplication, QLabel

from qt import modality
from qt.progress_dialog import ProgressDialog


def open_popup() -> ProgressDialog | None:
    """The progress popup on the screen now, or None."""
    for widget in QApplication.topLevelWidgets():
        if isinstance(widget, ProgressDialog) and widget.isVisible():
            return widget
    return None


class PopupWatch:
    """One progress popup's time on the screen, from its opening to its leaving."""

    def __init__(self) -> None:
        self.title: str | None = None
        self.holds: bool | None = None
        # Each different set of words it showed, in order; the last is the
        # outcome when the build answered.
        self.words: list[str] = []
        self.gone = False
        # When its words last changed, and how long the last stayed up.
        self._changed_at: float | None = None
        self.last_held_s: float | None = None

    def sample(self) -> bool:
        """Read the popup once; True once a popup seen open has left the screen."""
        popup = open_popup()
        if popup is None:
            if self.title is not None and not self.gone:
                self.gone = True
                self.last_held_s = round(time.monotonic() - self._changed_at, 1)
            return self.gone
        self.title = popup.windowTitle()
        self.holds = modality.holds(popup)
        text = popup.findChild(QLabel).text()
        if not self.words or self.words[-1] != text:
            self.words.append(text)
            self._changed_at = time.monotonic()
        return False

    def seen(self) -> dict[str, object]:
        """What it showed, for a drive's report."""
        return {
            'title': self.title,
            'holds': self.holds,
            'words': self.words,
            'gone': self.gone,
            'last_held_s': self.last_held_s,
        }
