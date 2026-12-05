# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A box that commits what the person typed, and nothing else, as Kivy's ``CommitInput`` (``ui/ui_helpers.py``).

``committed`` carries the box's text when the person presses Enter in it,
whatever it holds, or leaves it edited. A click in and out with nothing
typed commits nothing. Enter gives up the focus before it commits, as
Kivy's does, so the commit's own redraw can write the box.

The owner parses the text: an entry that is no number ('', '-', '.', which
a validator admits while typing) is the owner's to put back and record,
as Kivy's ``typed_number`` callers do.

While the person is in the box nothing written from code is shown:
``show_text`` holds the newest text, and the box shows it as they leave, if
they left it unedited. Left edited, the commit's redraw writes it.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFocusEvent, QKeyEvent
from PySide6.QtWidgets import QLineEdit, QWidget


class CommitBox(QLineEdit):
    """Kivy's ``CommitInput``: ``committed(text)`` on Enter, or on leaving it edited."""

    committed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        # What code wrote while the person was in the box, shown as they leave it unedited.
        self._held: str | None = None

    def show_text(self, text: str) -> None:
        """Show ``text``, or hold it while the person is in the box."""
        if self.hasFocus():
            self._held = text
            return
        self._held = None
        self.setText(text)
        self.setModified(False)

    def put_back(self, text: str) -> None:
        """Show ``text`` now, the person's entry with it, focused or not."""
        self._held = None
        self.setText(text)
        self.setModified(False)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            event.accept()
            text = self.text()
            # Left as committed, not as edited: the focus goes first, then the commit.
            self.setModified(False)
            self._held = None
            self.clearFocus()
            self.committed.emit(text)
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:
        super().focusOutEvent(event)
        if self.isModified():
            self.setModified(False)
            self._held = None
            self.committed.emit(self.text())
        elif self._held is not None:
            held, self._held = self._held, None
            self.setText(held)
            self.setModified(False)
