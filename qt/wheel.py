# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""How far a mouse wheel rolled, and in whole notches, the one reading every wheel-driven control in the window shares."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QWheelEvent


def rolled_angle(event: QWheelEvent) -> int:
    """The roll's angle in Qt's eighths of a degree, positive away from the person; 0 for a scroll it does not count.

    macOS turns a wheel's roll sideways while Shift is held, and Qt's Cocoa
    plugin passes the event's horizontal delta through as it is, so the roll
    arrives as ``angleDelta().x()`` with the sign ``y()`` carries unshifted.
    The sideways part counts only under Shift and with no vertical part: a
    trackpad scroll that drifts sideways also has one, and read without
    Shift it would move a control by the drift, not the scroll.
    """
    delta = event.angleDelta()
    if delta.y() or not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
        return delta.y()
    return delta.x()


# Qt's angle for one notch of a wheel; a trackpad sends it in smaller parts.
NOTCH = 120


class Notches:
    """A control's wheel, read in whole notches: a trackpad's parts add up to one before it acts.

    A trackpad swipe sends many events of a fraction of a notch each; a
    control acting once per event, whatever its size, runs to its stop on
    one swipe. The part left over is kept for the next event, so a slow
    swipe acts as often as a wheel turned the same distance.
    """

    def __init__(self) -> None:
        self._angle = 0

    def read(self, event: QWheelEvent) -> int:
        """The whole notches ``event`` completes, positive away from the person; 0 until one is."""
        self._angle += rolled_angle(event)
        notches = int(self._angle / NOTCH)
        self._angle -= notches * NOTCH
        return notches

    def reset(self) -> None:
        """Forget a part of a notch: the control starts afresh."""
        self._angle = 0
