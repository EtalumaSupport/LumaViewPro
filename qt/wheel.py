# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""How far a mouse wheel rolled, the one reading every wheel-driven control in the window shares."""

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
