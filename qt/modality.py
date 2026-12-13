# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's one way for a box to hold it, as Kivy's modal popups do, with STOP live behind it.

A held box (a question, the objective question, a progress popup, a
popup over the window) takes every mouse press, key and wheel turn while
it is on the screen; the window behind it takes none, so no second piece
of work is pressed behind it. The one exception is a control kept live
(``keep_live``): STOP, which stops the stage whatever is on the screen,
whenever it is lit. Qt's own modality cannot make that exception: a modal
box blocks every widget of every other window. So a held box is not modal
to Qt; one application event filter drops the input meant for anything
outside the box on top, and puts that box back in front.

Boxes stack: the one shown last takes the input, and the ones under it
are held as the window is. A box held to stay on top (a notice) is put
back above any box shown after it, as Kivy puts its open notices back
over a popup as it opens: what just happened is read before the question
that follows it. A box's own child windows (a drop-down's list,
a menu) are inside it.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QApplication, QWidget

# The input a held box keeps from the window behind it. Hover and paint
# pass, so the window still draws and shows its tooltips.
_INPUT = frozenset(
    {
        QEvent.Type.MouseButtonPress,
        QEvent.Type.MouseButtonRelease,
        QEvent.Type.MouseButtonDblClick,
        QEvent.Type.Wheel,
        QEvent.Type.KeyPress,
        QEvent.Type.KeyRelease,
        QEvent.Type.ShortcutOverride,
        QEvent.Type.ContextMenu,
        QEvent.Type.TouchBegin,
        QEvent.Type.TouchUpdate,
        QEvent.Type.TouchEnd,
        QEvent.Type.TabletPress,
        QEvent.Type.TabletRelease,
        QEvent.Type.Close,
    }
)


def _within(widget: QWidget, ancestor: QWidget) -> bool:
    while widget is not None:
        if widget is ancestor:
            return True
        widget = widget.parentWidget()
    return False


class _Hold(QObject):
    """The application's filter: the boxes holding the window, in the order they were shown, and the controls kept live."""

    def __init__(self) -> None:
        super().__init__()
        self.boxes: list[QWidget] = []
        self.live: list[QWidget] = []
        # The boxes kept above every box shown after them.
        self.on_top: list[QWidget] = []

    def top(self) -> QWidget | None:
        for box in reversed(self.boxes):
            if box.isVisible():
                return box
        return None

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Show and watched in self.boxes:
            # Shown again, it is on top again, under the boxes kept on top,
            # which go back above it oldest first.
            self.boxes.remove(watched)
            self.boxes.append(watched)
            if watched not in self.on_top:
                for box in self.on_top:
                    self.boxes.remove(box)
                    self.boxes.append(box)
                    if box.isVisible():
                        box.raise_()
            return False
        if event.type() not in _INPUT or not isinstance(watched, QWidget):
            return False
        if event.type() == QEvent.Type.Close and not event.spontaneous():
            # The program's own close (a box replaced by a newer outcome of
            # its operation, a take-down), not a person's: it passes.
            return False
        top = self.top()
        if top is None or _within(watched, top):
            return False
        if event.type() != QEvent.Type.Close and any(_within(watched, w) for w in self.live):
            return False
        if event.type() == QEvent.Type.Close:
            # Ignored, not only swallowed: the sender reads the event's
            # acceptance to decide whether the window closed.
            event.ignore()
        elif event.type() == QEvent.Type.ShortcutOverride:
            # Accepted, so no shortcut of the window behind fires either.
            event.accept()
        elif event.type() == QEvent.Type.MouseButtonPress:
            top.raise_()
            top.activateWindow()
        return True

    def forget(self, widget: QWidget) -> None:
        for held in (self.boxes, self.live, self.on_top):
            if widget in held:
                held.remove(widget)


_hold: _Hold | None = None


def _the_hold() -> _Hold:
    global _hold
    if _hold is None:
        _hold = _Hold()
        QApplication.instance().installEventFilter(_hold)
    return _hold


def hold(box: QWidget, *, stays_on_top: bool = False) -> None:
    """Make ``box`` hold the window while it is on the screen; called before it is shown.

    ``stays_on_top`` keeps it above every held box shown after it.
    """
    the_hold = _the_hold()
    box.setWindowModality(Qt.WindowModality.NonModal)
    the_hold.boxes.append(box)
    if stays_on_top:
        the_hold.on_top.append(box)
    # The box itself, not the signal's argument: a destroyed object's
    # wrapper is not the one held.
    box.destroyed.connect(lambda _gone=None, box=box: the_hold.forget(box))


def keep_live(control: QWidget) -> None:
    """Keep ``control`` taking presses behind a held box, whenever it is enabled."""
    the_hold = _the_hold()
    the_hold.live.append(control)
    control.destroyed.connect(lambda _gone=None, control=control: the_hold.forget(control))


def holds(box: QWidget) -> bool:
    """Whether ``box`` holds the window when it is on the screen."""
    return _hold is not None and box in _hold.boxes


def held_by() -> QWidget | None:
    """The box on top that holds the window now, or None."""
    return None if _hold is None else _hold.top()
