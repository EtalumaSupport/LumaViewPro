# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's one objective question: which objective is in the light path, as Kivy asks it.

The question is the Session's, and so is the moment to ask it: the Session
tells each change of ``objective_question``'s answer
(``add_objective_question_listener``), whatever caused it, a turret move, an
answer, a run's end or another client's control session ending alike.
``ObjectiveAsker`` shows the question told last in one box: it holds the
window (``qt.modality``); Cancel and Esc each leave
it unanswered, recorded CANCEL once. It has no default button: it opens
unasked with the Session's proposal chosen, so an Enter meant for another
box would set an objective, and the image scale, nobody chose; Confirm
takes a click. A question told
while the box is open replaces it, since the turret moved to another
unassigned slot; None told closes it unanswered, since an answer sent then
would be refused or stale. A person's Assign Objective asks
``current_slot_objective_question``, owed or not, in the same box. An answer
goes to ``confirm_objective`` for the slot the box named; the Session tells
what follows.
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
    QDialogButtonBox,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.scope_session import ScopeSession
from qt import modality
from qt.control_names import name_control

if TYPE_CHECKING:
    from _lumascope.modules.scope_session import ObjectiveQuestion, ObjectiveQuestionChanged

_TITLE = 'Objective'

Continuation = Callable[[], None]


class ObjectiveAsker:
    """The window's objective question; built by the window over its session, released with it."""

    def __init__(self, session: ScopeSession, parent: QWidget | None) -> None:
        self._session = session
        self._parent = parent
        self._box: _ObjectiveBox | None = None
        # The event record the Session told last, None until its first tell;
        # the start's step waiting on the objective, None until the start has
        # ended. Nothing is shown before then.
        self._told: ObjectiveQuestionChanged | None = None
        self._on_settled: Continuation | None = None
        session.add_objective_question_listener(self._question_told)

    def release(self) -> None:
        """Stop listening, and take down a box still open, running nothing; as the window closes."""
        self._session.remove_objective_question_listener(self._question_told)
        self._on_settled = None
        self._take_down_the_box()

    def start_asking(self, on_settled: Continuation) -> None:
        """Show the question from the start's end on, the one told last first; called once by the host.

        A question told before then waits for it: the Session's first tell
        and the host's end of the startup motion reach the UI thread from two
        threads, so the tell can come first, and the panels the box's answer
        redraws are started only at the start's end.

        Args:
            on_settled: The start's step waiting on the objective, run each
                time the objective settles: the box answered or cancelled, or
                None told while no settings file is set aside. The host
                latches it, because what the turret carries decides whether
                the saved protocol can be performed at all.
        """
        self._on_settled = on_settled
        if self._told is not None:
            self._show_the_told_question()

    def ask_to_assign(self) -> None:
        """A person's Assign Objective: the question for the slot in the light path, owed or not."""
        session = self._session
        gui_request.run_reported(
            lambda: self._show(session.current_slot_objective_question, None),
            None,
            'ASSIGN_OBJECTIVE',
        )

    def _question_told(self, changed: ObjectiveQuestionChanged) -> None:
        # On the Session's worker: a state, so the UI thread shows the newest.
        ScopeSession.post_state_to_ui(
            (self, 'objective_question'), lambda: self._show_told(changed)
        )

    def _show_told(self, changed: ObjectiveQuestionChanged) -> None:
        self._told = changed
        if self._on_settled is not None:
            self._show_the_told_question()

    def _show_the_told_question(self) -> None:
        on_settled = self._on_settled
        question = self._told.question

        def _ask() -> None:
            if question is not None:
                self._show(question, on_settled)
                return
            self._take_down_the_box()
            # While a settings file is set aside the question is owed but
            # withheld: its answer could not be kept. The start's step waits
            # for the question told once the file is retired.
            if self._session.bring_up_record.settings_set_aside is None:
                self._resolve(on_settled)

        # False only when the box could not be shown: a continuation run
        # inside was contained by _resolve, so it is never run twice.
        if not gui_request.run_unasked(_ask, 'OBJECTIVE_QUESTION'):
            self._resolve(on_settled)

    def _take_down_the_box(self) -> None:
        """Close the box on screen unanswered, running nothing."""
        if self._box is None:
            return
        box, self._box = self._box, None
        box.closed_with = lambda chosen: None
        box.done(QDialog.DialogCode.Rejected)

    def _resolve(self, on_resolved: Continuation | None) -> None:
        if on_resolved is None:
            return
        gui_request.run_unasked(on_resolved, 'OBJECTIVE_CONTINUATION')

    def _show(self, question: ObjectiveQuestion, on_resolved: Continuation | None) -> None:
        # The newest question takes the screen: the one before it is stale.
        self._take_down_the_box()
        box = _ObjectiveBox(self._session, question, self._parent)

        def _closed(chosen: str | None) -> None:
            self._box = None
            if chosen is not None:
                self._apply(chosen, question.turret_slot, on_resolved)
            else:
                self._resolve(on_resolved)

        box.closed_with = _closed
        self._box = box
        box.show_question()

    def _apply(self, chosen: str, slot: int | None, on_resolved: Continuation | None) -> None:
        session = self._session
        gui_request.run_reported(
            lambda: session.confirm_objective(chosen, slot=slot),
            lambda: self._resolve(on_resolved),
            'OBJECTIVE_ANSWER',
        )


class _ObjectiveBox(QDialog):
    """The question on screen: the catalogue under its makers, Cancel and Confirm in the platform's order; it holds the window."""

    def __init__(
        self, session: ScopeSession, question: ObjectiveQuestion, parent: QWidget | None
    ) -> None:
        super().__init__(parent)
        self.closed_with: Callable[[str | None], None] = lambda chosen: None
        self.setWindowTitle(_TITLE)
        modality.hold(self)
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
        name_control(self, 'OBJECTIVE_QUESTION')
        self._choices = name_control(QComboBox(), 'OBJECTIVE_CHOICE')
        self._choices.setModel(model)
        # The Session proposes one of its choices: an unknown proposal falls
        # back to the catalogue's default, which the catalogue must hold.
        self._choices.setCurrentIndex(
            self._choices.findData(question.proposed, Qt.ItemDataRole.UserRole)
        )

        # Confirm takes the Yes role, which every platform's order places
        # where it places an accept: a button box makes its first accept
        # button the default as it shows, and the box has none.
        buttons = QDialogButtonBox()
        cancel = buttons.addButton('Cancel', QDialogButtonBox.ButtonRole.RejectRole)
        confirm = buttons.addButton('Confirm', QDialogButtonBox.ButtonRole.YesRole)
        for button in (cancel, confirm):
            button.setAutoDefault(False)
        cancel.clicked.connect(self.reject)
        confirm.clicked.connect(self._confirm_pressed)
        layout = QVBoxLayout(self)
        words = QLabel(self._words)
        words.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(words)
        layout.addWidget(self._choices, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(buttons)
        self.finished.connect(self._finished)

    def show_question(self) -> None:
        self.show()

    # The response is recorded at the person's gesture, as Kivy's: Cancel
    # and Esc both reach reject(); a box taken down
    # unanswered (replaced, or closed by None told) is done() without it,
    # and is no person's answer.
    def reject(self) -> None:
        gui_logger.popup_response(_TITLE, 'CANCEL')
        super().reject()

    def _confirm_pressed(self) -> None:
        chosen = self._choices.currentData(Qt.ItemDataRole.UserRole)
        gui_logger.popup_response(_TITLE, f'OBJECTIVE:{chosen}')
        self.accept()

    def _finished(self, result: int) -> None:
        gui_logger.dialog_closed(_TITLE)
        self.deleteLater()
        if result == QDialog.DialogCode.Accepted:
            self.closed_with(self._choices.currentData(Qt.ItemDataRole.UserRole))
        else:
            self.closed_with(None)
