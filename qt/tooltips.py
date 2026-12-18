# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Show tooltips governs every hint in the window: one application filter drops the hint while the setting is off.

A control sets its hint once, as it is built; the filter decides whether a
resting pointer shows it, as Kivy's one tooltip routine reads the setting
before it shows a hint (``ui/tooltip.py``). The setting is read from the
store each time a hint is asked for, so a change from any client is
followed with nothing kept here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QApplication

if TYPE_CHECKING:
    from _lumascope.modules.scope_session import ScopeSession


class TooltipGate(QObject):
    """The application's event filter that drops a hint's request while ``show_tooltips`` is off; on the UI thread."""

    def __init__(self, session: ScopeSession) -> None:
        super().__init__()
        self._session = session
        QApplication.instance().installEventFilter(self)

    def eventFilter(self, receiver: QObject, event: QEvent) -> bool:
        if event.type() != QEvent.Type.ToolTip:
            return False
        return not self._session.setting('show_tooltips')

    def release(self) -> None:
        """Stop filtering; before the session's shutdown."""
        QApplication.instance().removeEventFilter(self)
