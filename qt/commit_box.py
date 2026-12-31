# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A box that commits what the person typed, and nothing else, as Kivy's ``CommitInput`` (``ui/ui_helpers.py``).

``committed`` carries the box's text when the person presses Enter in it,
whatever it holds, or leaves it edited. A click in and out with nothing
typed commits nothing. Enter in a box nobody typed in commits the newest
text written from code, shown yet or not. Enter gives up the focus before
it commits, as Kivy's does, so the commit's own redraw can write the box.

The owner of a box for a number reads its text with ``typed_number``: an
entry that is no number ('', '-', '.', which a validator admits while
typing) is the owner's to put back and record.

Qt's ``editingFinished`` commits an edited box too: Qt emits it on a
focus-out whose text the validator accepts, and ``qt.dispatch.leave_field``
emits it for a box left in a window that is not in front, which gets no
focus-out. Each path commits through one routine, once. A focus-out
because the window went behind another, or a popup opened, is no leaving:
the person is still in the box, and nothing commits, as with Qt's own line
edit.

While the person is in the box nothing written from code is shown:
``show_text`` holds the newest text, and the box shows it as they leave, if
they left it unedited. Left edited, the commit's redraw writes it.

The window's first held box (``qt.modality``) opening is no leaving either:
the person comes back to the entry and the highlight as they were. One
opening over a dialog held in the window does leave a box in that dialog. A box
edited or highlighted without the keyboard is one they are coming back to,
since a leaving commits the one and drops the other. Gone gray or hidden
before they are back, it is left then, and commits.

Esc in an edited box puts back the text it showed, as Esc does in a
desktop app's field: the newest written from code, else the text it held
when the person came in; it commits nothing, and the person stays in the
box. Esc in an unedited box is not the box's: its dialog takes it.

A double click highlights the whole of a number, its sign and decimals
included, and the word under the mouse in a name. The highlight stays until
the button is let go, however the mouse moves: Qt's own line edit takes a
move of one pixel for a drag and pulls the highlight to the pointer, so the
number typed next would join the old one.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QFocusEvent, QHideEvent, QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication, QWidget

from qt.widths import TextBox


def typed_number(text: str, cast: Callable[[str], float] = float) -> float | None:
    """The number a box committed, or None for an entry that is no number ('', '-', '.')."""
    try:
        return cast(text)
    except ValueError:
        return None


class CommitBox(TextBox):
    """Kivy's ``CommitInput``: ``committed(text)`` on Enter, or on leaving it edited."""

    committed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        # What code wrote while the person was in the box, shown as they leave it unedited.
        self._held: str | None = None
        # True through a focus-out that is no leaving (another window in front, a popup).
        self._still_in_the_box = False
        # The text the box showed as the person came in, which Esc puts back.
        self._shown_at_entry = ''
        # True from a double click until its button is let go.
        self._double_click_held = False
        self.editingFinished.connect(self._commit_if_edited)

    def show_text(self, text: str) -> None:
        """Show ``text``, or hold it while the person is in the box or coming back to it."""
        if self.hasFocus() or self._to_come_back_to():
            self._held = text
            return
        self._held = None
        self.setText(text)
        self.setModified(False)

    def put_back(self, text: str) -> None:
        """Show ``text`` now, the person's entry with it, focused or not."""
        self._held = None
        self._shown_at_entry = text
        self.setText(text)
        self.setModified(False)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape and self.isModified():
            event.accept()
            self.put_back(self._held if self._held is not None else self._shown_at_entry)
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            event.accept()
            # Unedited, the older text still shown would undo what was written since.
            if self._held is not None and not self.isModified():
                self.setText(self._held)
            text = self.text()
            # Left as committed, not as edited: the focus goes first, then the commit.
            self.setModified(False)
            self._held = None
            self.clearFocus()
            self.committed.emit(text)
            return
        super().keyPressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        # Qt's own first: it starts the count that makes a third press a triple click.
        super().mouseDoubleClickEvent(event)
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._double_click_held = True
        if self.holds == 'number':
            self.selectAll()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self._double_click_held:
            super().mouseMoveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        # A box disabled or covered while the button was down got no release.
        self._double_click_held = False
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._double_click_held = False
        super().mouseReleaseEvent(event)

    def _to_come_back_to(self) -> bool:
        """Whether a held box or another window has the keyboard while the person's entry or highlight stands here."""
        return not self.hasFocus() and (self.isModified() or self.hasSelectedText())

    def _leave_if_to_come_back_to(self) -> None:
        # The focus-out Qt sends a box that has the keyboard as it is disabled or hidden.
        if self._to_come_back_to():
            left = QFocusEvent(QEvent.Type.FocusOut, Qt.FocusReason.OtherFocusReason)
            QApplication.sendEvent(self, left)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.EnabledChange and not self.isEnabled():
            self._leave_if_to_come_back_to()

    def hideEvent(self, event: QHideEvent) -> None:
        super().hideEvent(event)
        # Not with its whole window, minimized or closed: a close sends only what it commits itself.
        if not event.spontaneous() and self.window().isVisible():
            self._leave_if_to_come_back_to()

    def _commit_if_edited(self) -> None:
        if self._still_in_the_box or not self.isModified():
            return
        self.setModified(False)
        self._held = None
        self.committed.emit(self.text())

    def focusInEvent(self, event: QFocusEvent) -> None:
        # Back in a box left edited (from another window, a popup): the
        # person is still mid-entry, and what it showed stays as it was.
        if not self.isModified():
            self._shown_at_entry = self.text()
        super().focusInEvent(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:
        # The window went behind another, or a popup opened: the person is
        # still in the box, as Kivy's focus is the application's own, so the
        # editingFinished Qt's own focus-out emits commits nothing.
        self._still_in_the_box = event.reason() in (
            Qt.FocusReason.ActiveWindowFocusReason,
            Qt.FocusReason.PopupFocusReason,
        )
        try:
            super().focusOutEvent(event)
        finally:
            still, self._still_in_the_box = self._still_in_the_box, False
        if still:
            return
        if self.isModified():
            self._commit_if_edited()
        elif self._held is not None:
            held, self._held = self._held, None
            self.setText(held)
            self.setModified(False)
