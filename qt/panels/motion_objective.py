# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The objective question as a box: which objective is in the light path, chosen from the catalogue.

The question is the Session's (``objective_question`` when one is owed,
``current_slot_objective_question`` when a person asks to assign one): it
names the turret slot it is about, the catalogue's choices and the proposed
one. The box shows it and hands the choice back through
``session.confirm_objective(chosen, slot=question.turret_slot)``; Cancel
answers nothing. The box is non-modal, so a run's screen is never held
behind it, and it logs what it showed and what the person did with it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QLabel, QVBoxLayout, QWidget

from _lumascope.modules import gui_logger

if TYPE_CHECKING:
    from _lumascope.modules.scope_session import ObjectiveQuestion, ScopeSession

_TITLE = 'Objective'


class ObjectiveQuestionBox(QDialog):
    """One objective question on screen; ``on_answer(objective_id, slot)`` runs for its OK."""

    def __init__(
        self,
        session: ScopeSession,
        question: ObjectiveQuestion,
        on_answer: Callable[[str, int | None], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(_TITLE)
        self._question = question
        self._on_answer = on_answer
        if question.turret_slot is not None:
            first_line = (
                f'Please confirm the objective installed at turret position {question.turret_slot}.'
            )
        else:
            first_line = 'Please confirm the installed objective.'
        self._words = f'{first_line}\nThis sets the image scale recorded with every capture.'

        self._choices = QComboBox()
        for objective_id in question.choices:
            self._choices.addItem(objective_id, objective_id)
            record = session.scope.objective(objective_id)
            self._choices.setItemData(
                self._choices.count() - 1, record.description, Qt.ItemDataRole.ToolTipRole
            )
        self._choices.setCurrentIndex(max(0, self._choices.findData(question.proposed)))

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(self._words))
        layout.addWidget(self._choices)
        layout.addWidget(buttons)
        self.finished.connect(self._closed)

    def open(self) -> None:
        gui_logger.dialog(_TITLE, self._words)
        # Shown, not QDialog.open(): open() makes the box window-modal,
        # which would hold the window behind it.
        self.setModal(False)
        self.show()

    def _closed(self, result: int) -> None:
        if result == QDialog.DialogCode.Accepted:
            chosen = self._choices.currentData()
            gui_logger.popup_response(_TITLE, f'OK {chosen}')
            self._on_answer(chosen, self._question.turret_slot)
        else:
            gui_logger.popup_response(_TITLE, 'Cancel')
        gui_logger.dialog_closed(_TITLE)
        self.deleteLater()
