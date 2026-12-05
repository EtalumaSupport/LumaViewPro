# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's one objective question: which objective is in the light path, as Kivy asks it.

The question is the Session's: ``objective_question`` when one is owed (first
run, or the turret on a slot with no assignment; withheld while the scope is
held or the settings are set aside), ``current_slot_objective_question`` when
a person asks to assign one. ``ObjectiveAsker`` asks it wherever Kivy does
(the start, the settings question resolving, a turret press, a go-to-step and
a full home on a turreted scope, every run-state edge, Assign Objective) and
shows it in one box: modal, with no close button, Cancel the one way to leave
it unanswered. A second request while the box is open is folded into it: the
box on screen is that request's question, and its continuation runs when the
box is answered or cancelled. An answer goes to ``confirm_objective`` for the
slot the box named, and the question is asked again, which shows a box only
when the turret moved meanwhile to another unassigned slot.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.ui_queue import schedule_ui_latest

if TYPE_CHECKING:
    from _lumascope.modules.scope_session import ObjectiveQuestion, ScopeSession

_TITLE = 'Objective'

Continuation = Callable[[], None]


class ObjectiveAsker:
    """The window's objective question; built by the window over its session, released with it."""

    def __init__(self, session: ScopeSession, parent: QWidget | None) -> None:
        self._session = session
        self._parent = parent
        self._box: _ObjectiveBox | None = None
        self._folded: list[Continuation] = []
        session.add_status_listener(self._status_edge)

    def release(self) -> None:
        """Stop listening, and take down a box still open, running nothing; as the window closes."""
        self._session.remove_status_listener(self._status_edge)
        self._folded = []
        if self._box is not None:
            box, self._box = self._box, None
            box.closed_with = lambda chosen: None
            box.done(QDialog.DialogCode.Rejected)

    def ask(self, on_resolved: Continuation | None = None) -> None:
        """Ask the question the Session owes, if it owes one; then ``on_resolved``, however it settles.

        ``on_resolved`` runs once the objective is settled: answered,
        cancelled, folded into a box already open, not owed, or the question
        itself raising (reported once, unasked). It is not run while the
        settings are set aside: the question is owed but unanswerable, and
        the host asks again once they resolve.
        """
        session = self._session

        def _ask() -> None:
            question = session.objective_question
            if question is None:
                if session.bring_up_record.settings_set_aside is None:
                    self._resolve(on_resolved)
                return
            self._show(question, on_resolved)

        # False only when the read raised: a continuation run inside it was
        # contained by _resolve, so it is never run twice.
        if not gui_request.run_unasked(_ask, 'OBJECTIVE_QUESTION'):
            self._resolve(on_resolved)

    def ask_to_assign(self) -> None:
        """A person's Assign Objective: the question for the slot in the light path, owed or not."""
        session = self._session
        gui_request.run_reported(
            lambda: self._show(session.current_slot_objective_question, None),
            None,
            'ASSIGN_OBJECTIVE',
        )

    def _status_edge(self) -> None:
        # The Session withholds the question while an activity holds the
        # scope; the edge that ends the hold asks it again.
        schedule_ui_latest((self, 'edge'), lambda dt: self.ask())

    def _resolve(self, on_resolved: Continuation | None) -> None:
        if on_resolved is None:
            return
        gui_request.run_unasked(on_resolved, 'OBJECTIVE_CONTINUATION')

    def _show(self, question: ObjectiveQuestion, on_resolved: Continuation | None) -> None:
        if self._box is not None:
            gui_logger.dialog(_TITLE, 'request folded into the question on screen')
            self._folded.append(lambda: self._resolve(on_resolved))
            return
        box = _ObjectiveBox(self._session, question, self._parent)

        def _closed(chosen: str | None) -> None:
            self._box = None
            folded, self._folded = self._folded, []
            if chosen is not None:
                self._apply(chosen, question.turret_slot, on_resolved)
            else:
                self._resolve(on_resolved)
            for continuation in folded:
                continuation()

        box.closed_with = _closed
        self._box = box
        box.show_question()

    def _apply(self, chosen: str, slot: int | None, on_resolved: Continuation | None) -> None:
        session = self._session

        def _after() -> None:
            # Asked again: a box shows only when the turret moved, while this
            # one was open, to another slot with no assignment. The Session
            # has the answer either way, so the continuation runs.
            self.ask()
            self._resolve(on_resolved)

        gui_request.run_reported(
            lambda: session.confirm_objective(chosen, slot=slot), _after, 'OBJECTIVE_ANSWER'
        )


class _ObjectiveBox(QDialog):
    """The question on screen: the catalogue under its makers, Cancel and Confirm; modal, with no close button."""

    def __init__(
        self, session: ScopeSession, question: ObjectiveQuestion, parent: QWidget | None
    ) -> None:
        super().__init__(parent)
        self.closed_with: Callable[[str | None], None] = lambda chosen: None
        self.setWindowTitle(_TITLE)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setWindowFlags(
            (self.windowFlags() | Qt.WindowType.CustomizeWindowHint)
            & ~Qt.WindowType.WindowCloseButtonHint
        )
        if question.turret_slot is not None:
            first_line = (
                f'Please confirm the objective installed at turret position {question.turret_slot}.'
            )
        else:
            first_line = 'Please confirm the installed objective.'
        self._words = f'{first_line}\nThis sets the image scale recorded with every capture.'

        # Each maker's name heads its objectives, not a choice; the order is
        # the catalogue's.
        model = QStandardItemModel(self)
        objectives = [session.scope.objective(choice) for choice in question.choices]
        for maker, theirs in itertools.groupby(objectives, key=lambda o: o.manufacturer):
            header = QStandardItem(maker)
            header.setFlags(Qt.ItemFlag.NoItemFlags)
            model.appendRow(header)
            for objective in theirs:
                item = QStandardItem(objective.id)
                item.setData(objective.id, Qt.ItemDataRole.UserRole)
                model.appendRow(item)
        self._choices = QComboBox()
        self._choices.setModel(model)
        # The Session proposes one of its choices: an unknown proposal falls
        # back to the catalogue's default, which the catalogue must hold.
        self._choices.setCurrentIndex(
            self._choices.findData(question.proposed, Qt.ItemDataRole.UserRole)
        )

        cancel = QPushButton('Cancel')
        confirm = QPushButton('Confirm')
        cancel.clicked.connect(self.reject)
        confirm.clicked.connect(self.accept)
        buttons = QHBoxLayout()
        buttons.addWidget(cancel)
        buttons.addWidget(confirm)
        layout = QVBoxLayout(self)
        words = QLabel(self._words)
        words.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(words)
        layout.addWidget(self._choices, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addLayout(buttons)
        self.finished.connect(self._finished)

    def show_question(self) -> None:
        gui_logger.dialog(_TITLE, self._words)
        self.show()

    def keyPressEvent(self, event) -> None:
        # Escape is a close, and the box has none: Cancel is the one way out.
        if event.key() == Qt.Key.Key_Escape:
            return
        super().keyPressEvent(event)

    def _finished(self, result: int) -> None:
        gui_logger.dialog_closed(_TITLE)
        self.deleteLater()
        if result == QDialog.DialogCode.Accepted:
            chosen = self._choices.currentData(Qt.ItemDataRole.UserRole)
            gui_logger.popup_response(_TITLE, f'OBJECTIVE:{chosen}')
            self.closed_with(chosen)
        else:
            gui_logger.popup_response(_TITLE, 'CANCEL')
            self.closed_with(None)
