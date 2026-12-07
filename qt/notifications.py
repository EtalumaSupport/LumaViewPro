# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The outcome listener: every notification the API says is shown, as a Qt message box on the UI thread.

Given to ``ScopeSession.create`` as ``outcome_listener``, so it hears
bring-up too. It decides nothing: whether a notification is shown is the
center's ``shown``; its title, words and kind are the outcome's own. A
notification carrying a remedy is an offer, whose confirm asks the Session
to apply it (``ScopeSession.apply_remedy``); a notification with an
``operation_key`` replaces the box still open for the same operation, the
newer by the notifications' own timestamps.

A notice's box is not modal: a person keeps using the window while one is
up. An offer is a question, asked through ``qt.questions`` as every
question is, modal as Kivy's confirmation popup.
"""

from __future__ import annotations

import concurrent.futures
import logging
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QMessageBox, QWidget

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.notification_center import Notification, OutcomeKind, Severity
from _lumascope.modules.ui_queue import schedule_ui
from qt import questions

if TYPE_CHECKING:
    from _lumascope.modules.scope_session import ScopeSession

logger = logging.getLogger('LVP.qt.notifications')


def _icon(n: Notification) -> QMessageBox.Icon:
    """The box's icon from what the outcome is: a notice informs, a refusal warns, a fault is critical."""
    if n.kind == OutcomeKind.NOTICE:
        return QMessageBox.Icon.Information
    if n.kind == OutcomeKind.REFUSAL:
        return QMessageBox.Icon.Warning
    if n.kind == OutcomeKind.FAULT or n.severity.level >= Severity.ERROR.level:
        return QMessageBox.Icon.Critical
    return (
        QMessageBox.Icon.Warning
        if n.severity.level >= Severity.WARNING.level
        else QMessageBox.Icon.Information
    )


class OutcomePresenter:
    """Shows each shown notification; ``listener`` is what the session hears through.

    ``session`` is the bring-up's future: a box opened during bring-up, whose
    remedy is confirmed before the session exists, applies it once the
    session is up.
    """

    def __init__(self, session: concurrent.futures.Future[ScopeSession]) -> None:
        self._session = session
        self._parent: QWidget | None = None
        # Boxes open on behalf of a named operation: key -> (box, monotonic_s).
        # Touched only on the UI thread.
        self._by_operation: dict[str, tuple[QMessageBox, float]] = {}
        # Every open box, so none is collected while it is on screen.
        self._open: set[QMessageBox] = set()

    def set_parent(self, parent: QWidget | None) -> None:
        """The window boxes open over, once it exists."""
        self._parent = parent

    def listener(self, n: Notification) -> None:
        """The outcome listener, on whichever thread posted ``n``."""
        if not n.shown:
            return
        schedule_ui(lambda dt: self._show_superseding(n))

    @property
    def open_boxes(self) -> tuple[QMessageBox, ...]:
        """The boxes on screen now, oldest first is not promised; for a test or a walk."""
        return tuple(self._open)

    def _show_superseding(self, n: Notification) -> None:
        key = n.operation_key
        if not key:
            self._open_box(n)
            return
        recorded = self._by_operation.get(key)
        if recorded is not None:
            box, recorded_s = recorded
            if recorded_s > n.monotonic_s:
                return
            # The close runs _closed, which drops the old box's entry.
            box.close()
        self._by_operation[key] = (self._open_box(n), n.monotonic_s)

    def _open_box(self, n: Notification) -> QMessageBox:
        logger.info(
            f'[Popup    ] show notification -- {gui_logger.one_line(n.title)}: {gui_logger.one_line(n.message)}'
        )
        remedy = n.remedy
        if remedy is not None:
            # An offer is a question, asked as every question is: modal, as Kivy's.
            box = questions.ask(
                self._parent,
                n.title,
                n.message,
                remedy.confirm_text,
                remedy.cancel_text,
                on_confirm=lambda: self._apply_remedy(remedy),
            )
            box.setIcon(_icon(n))
        else:
            box = QMessageBox(self._parent)
            box.setWindowTitle(n.title)
            box.setText(n.title)
            box.setInformativeText(n.message)
            box.setIcon(_icon(n))
            box.setModal(False)
            box.setStandardButtons(QMessageBox.StandardButton.Ok)
            gui_logger.dialog(n.title, n.message)
            box.show()
        box.finished.connect(lambda _result: self._closed(box, n))
        self._open.add(box)
        return box

    def _apply_remedy(self, remedy) -> None:
        def _apply(done: concurrent.futures.Future[ScopeSession]) -> None:
            if done.exception() is not None:
                return
            session = done.result()
            gui_request.submit_reported(
                lambda: session.apply_remedy(remedy.member),
                None,
                'APPLY_REMEDY',
                lane=session.executor_bundle.worker_pool,
            )

        self._session.add_done_callback(_apply)

    def _closed(self, box: QMessageBox, n: Notification) -> None:
        self._open.discard(box)
        key = n.operation_key
        if key and self._by_operation.get(key, (None, 0))[0] is box:
            del self._by_operation[key]
        if n.remedy is None:
            # An offer's close is recorded by the question routine.
            gui_logger.dialog_closed(n.title)
