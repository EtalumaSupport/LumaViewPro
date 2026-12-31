# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's one way for a box to hold it, as Kivy's modal popups do, with STOP live behind it.

A held box (a notice that interrupts, a question, the objective question,
a progress popup, a popup over the window) is drawn inside the window, a
child of its box layer (``qt.box_layer``), and takes every mouse press,
key, shortcut and wheel turn while it is on the screen; the window behind
it takes none, so no second piece of work is pressed behind it. Two things
pass. A control kept live (``keep_live``): STOP, which stops the
stage whatever is on the screen, whenever it is lit. And a person's quit,
by the window's close button, the platform's quit key or its menus: it is
asked of the program, not of the window behind, and the host answers it
with a question over the box. Qt's own modality cannot make the first
exception: a modal box blocks every widget of every other
window. So a held box is not modal to Qt; one application event filter
drops the input meant for anything outside the box on top.

The order of the boxes is the layer's, Qt's sibling order, the order the
window draws: the box raised last is on top and takes the input and the
keyboard. A box held to stay on top (a notice) is raised again above any
box raised after it, as Kivy puts its open notices back over a popup as it
opens: what just happened is read before the question that follows it. A
box's own child windows (a drop-down's list, a menu) are inside it.
"""

from __future__ import annotations

import shiboken6
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton, QWidget

from qt.box_layer import BoxLayer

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
        QEvent.Type.Shortcut,
        QEvent.Type.ContextMenu,
        QEvent.Type.TouchBegin,
        QEvent.Type.TouchUpdate,
        QEvent.Type.TouchEnd,
        QEvent.Type.TabletPress,
        QEvent.Type.TabletRelease,
        QEvent.Type.Close,
    }
)

# What moves a live control's area, which the layer's shape leaves out.
_PLACED = frozenset({QEvent.Type.Move, QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.Hide})

# The property marking a box held to stay above every box raised after it.
_STAYS_ON_TOP = 'lvp_stays_on_top'


def _within(widget: QWidget | None, ancestor: QWidget) -> bool:
    while widget is not None:
        if widget is ancestor:
            return True
        widget = widget.parentWidget()
    return False


def _held(widget: QObject) -> bool:
    return isinstance(widget, QWidget) and isinstance(widget.parentWidget(), BoxLayer)


def _focus_into(box: QWidget) -> None:
    """Give ``box`` the keyboard: its default button, else the first control in it that Tab reaches."""
    target = box.defaultButton() if isinstance(box, QMessageBox) else None
    if target is None:
        target = next(
            (b for b in box.findChildren(QPushButton) if b.isDefault() and b.isVisible()), None
        )
    if target is None:
        widget = box.nextInFocusChain()
        while widget is not None and widget is not box:
            if (
                _within(widget, box)
                and widget.focusPolicy() & Qt.FocusPolicy.TabFocus
                and widget.isVisible()
                and widget.isEnabled()
            ):
                target = widget
                break
            widget = widget.nextInFocusChain()
    (target or box).setFocus(Qt.FocusReason.OtherFocusReason)


class _Hold(QObject):
    """The application's filter: the windows' box layers, and the controls kept live behind a box."""

    def __init__(self) -> None:
        super().__init__()
        self.layers: list[BoxLayer] = []
        self.live: list[QWidget] = []
        self._ordering = False

    def top(self) -> QWidget | None:
        for layer in self.layers:
            for box in reversed(layer.boxes()):
                if box.isVisible():
                    return box
        return None

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        kind = event.type()
        # A spontaneous show or hide is the window system's (the window
        # minimised or restored), not a box opening or leaving.
        if kind == QEvent.Type.Show and not event.spontaneous() and _held(watched):
            self._shown(watched)
            return False
        if kind == QEvent.Type.ZOrderChange and _held(watched):
            self._ordered(watched.parentWidget())
            return False
        if kind == QEvent.Type.Hide and not event.spontaneous() and _held(watched):
            self._left(watched)
            return False
        if kind in _PLACED and isinstance(watched, QWidget) and self._places_a_live(watched):
            self._reshape()
        if kind == QEvent.Type.FocusIn and isinstance(watched, QWidget):
            top = self.top()
            if top is not None and not _within(watched, top):
                # Tab walking out of the box, or the focus given behind it,
                # STOP's included (a press on STOP passes, its focus does not): back in.
                _focus_into(top)
            return False
        if kind not in _INPUT:
            return False
        # A shortcut is delivered to itself, not a widget: it is judged by its owner.
        target = watched if isinstance(watched, QWidget) else watched.parent()
        if not isinstance(target, QWidget):
            return False
        if kind == QEvent.Type.Close and not event.spontaneous():
            # The program's own close (a box replaced by a newer outcome of
            # its operation, a take-down), not a person's: it passes. So does
            # each window's close that Qt answers a quit with.
            return False
        if kind == QEvent.Type.Close and self._holds_boxes(target):
            # The close button of the window the boxes are in: a quit.
            return False
        if kind == QEvent.Type.ShortcutOverride and event.matches(QKeySequence.StandardKey.Quit):
            # Left unaccepted, so the platform's menu takes the key as its Quit.
            return False
        top = self.top()
        if top is None or _within(target, top):
            return False
        if kind != QEvent.Type.Close and self._is_live(target):
            return False
        if kind == QEvent.Type.Close:
            # Ignored, not only swallowed: the sender reads the event's
            # acceptance to decide whether the window closed.
            event.ignore()
        elif kind == QEvent.Type.ShortcutOverride:
            # Accepted, so no shortcut of the window behind fires either.
            event.accept()
        elif kind == QEvent.Type.MouseButtonPress:
            # A press on another of the program's windows (Advanced Settings)
            # brings the window holding the box back in front of it.
            _to_front(top)
        return True

    def _holds_boxes(self, window: QWidget) -> bool:
        return any(layer.window() is window for layer in self.layers)

    def _is_live(self, widget: QWidget) -> bool:
        return any(_within(widget, control) for control in self.live)

    def takes_input(self, widget: QWidget) -> bool:
        top = self.top()
        return top is None or _within(widget, top) or self._is_live(widget)

    def _places_a_live(self, widget: QWidget) -> bool:
        return isinstance(widget, BoxLayer) or any(
            _within(control, widget) for control in self.live
        )

    def _reshape(self) -> None:
        for layer in self.layers:
            if layer.isVisible():
                layer.reshape(self.live)

    def _shown(self, box: QWidget) -> None:
        layer = box.parentWidget()
        layer.reshape(self.live)
        # On top as it shows, the boxes kept on top put back above it. Qt
        # tells no reorder for a box raised that was last already, a box
        # made last of all, so the layer is ordered here, not on the event.
        box.raise_()
        self._ordered(layer)
        _to_front(box)

    def _ordered(self, layer: BoxLayer) -> None:
        if self._ordering:
            return
        self._ordering = True
        try:
            for box in layer.boxes():
                if box.property(_STAYS_ON_TOP) and box.isVisible():
                    box.raise_()
        finally:
            self._ordering = False
        top = self.top()
        if top is not None and not _within(QApplication.focusWidget(), top):
            _focus_into(top)

    def _left(self, box: QWidget) -> None:
        layer = box.parentWidget()
        if not layer.holds():
            # A box hides once as it is made the layer's, before any is up.
            return
        if any(not held.isHidden() for held in layer.boxes() if held is not box):
            top = self.top()
            if top is not None:
                _focus_into(top)
            return
        before, layer.focus_before = layer.focus_before, None
        takes_it = (
            before is not None
            and shiboken6.isValid(before)
            and before.isVisible()
            and before.isEnabled()
        )
        # Before the layer hides: Qt moves the keyboard off a hidden box to the
        # control Tab reaches first, and a text box reached so is highlighted
        # whole. The window has it when no control is to.
        (before if takes_it else layer.window()).setFocus(Qt.FocusReason.PopupFocusReason)
        layer.hide()

    def forget(self, widget: QObject) -> None:
        for held in (self.layers, self.live):
            if widget in held:
                held.remove(widget)


def _to_front(box: QWidget) -> None:
    window = box.window()
    window.raise_()
    window.activateWindow()


_hold: _Hold | None = None


def _the_hold() -> _Hold:
    global _hold
    if _hold is None:
        _hold = _Hold()
        QApplication.instance().installEventFilter(_hold)
    return _hold


def box_layer(over: QWidget) -> BoxLayer:
    """The layer the boxes held over ``over``'s window are drawn in, made over all of ``over``; one per window."""
    the_hold = _the_hold()
    layer = BoxLayer(over)
    the_hold.layers.append(layer)
    # The layer itself, not the signal's argument: a destroyed object's
    # wrapper is not the one held.
    layer.destroyed.connect(lambda _gone=None, layer=layer: the_hold.forget(layer))
    return layer


def hold(box: QWidget, *, stays_on_top: bool = False) -> None:
    """Make ``box`` hold the window it is made over, drawn inside it while on the screen; called before it is shown.

    ``stays_on_top`` keeps it above every held box shown after it.

    Raises:
        LookupError: ``box``'s parent is in no window with a box layer.
    """
    parent = box.parentWidget()
    layer = parent.window().findChild(BoxLayer) if parent is not None else None
    if layer is None:
        raise LookupError(f'{type(box).__name__} is not made over a window that holds boxes')
    # Not modal before it is a child: a modal message box on macOS waits in
    # the system's own alert, and the hold, not Qt, keeps the window's input.
    box.setWindowModality(Qt.WindowModality.NonModal)
    if stays_on_top:
        box.setProperty(_STAYS_ON_TOP, True)
    layer.take(box)


def keep_live(control: QWidget) -> None:
    """Keep ``control`` taking presses behind a held box, whenever it is enabled."""
    the_hold = _the_hold()
    the_hold.live.append(control)
    control.destroyed.connect(lambda _gone=None, control=control: the_hold.forget(control))


def holds(box: QWidget) -> bool:
    """Whether ``box`` holds the window when it is on the screen, drawn inside it.

    False for a box made a window again after it was held: Qt makes a child
    a window when its window modality is set.
    """
    return _held(box) and not box.isWindow()


def takes_input(widget: QWidget) -> bool:
    """Whether a press on ``widget`` reaches it now: no box holds the window, or it is in the box on top or kept live."""
    return _hold is None or _hold.takes_input(widget)


def held_by() -> QWidget | None:
    """The box on top that holds the window now, or None."""
    return None if _hold is None else _hold.top()
