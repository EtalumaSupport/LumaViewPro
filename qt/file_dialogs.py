# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's one file picker: every folder, file and save question the window asks goes through here.

Each routine asks, records the choice or the cancel (``gui_logger``) under
the button's ``context``, and answers the path chosen, or None for a cancel.
The press's own record stays with the press: the picker may come later than
it, after a question about unsaved changes, or not at all.

The system's picker takes no press a script can send. A script that works
the window answers for it instead: while a ``ScriptedAnswers`` is in place
(``answer_by``), no picker opens.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable

from PySide6.QtWidgets import QFileDialog, QWidget

from _lumascope.modules import gui_logger


class ScriptedAnswers:
    """A script's answers to the window's pickers, one given ahead of each.

    An answer waits until a picker takes it, across any question in between.
    A picker that finds none waiting is canceled and kept in ``unanswered``.

    Attributes:
        unanswered: The ``context`` of each picker that found no answer, in order.
    """

    def __init__(self) -> None:
        self.unanswered: list[str] = []
        self._waiting: list[str | None] = []

    @property
    def waiting(self) -> bool:
        """Whether an answer is still waiting for a picker to take it."""
        return bool(self._waiting)

    def answer_next(self, path: str | None) -> None:
        """Give the next picker ``path``, whole as the picker would answer it; None cancels it.

        Raises:
            RuntimeError: an earlier answer has not been taken yet.
        """
        if self._waiting:
            raise RuntimeError(f'a picker answer is already waiting: {self._waiting[0]!r}')
        self._waiting.append(path)

    def _take(self, context: str) -> str | None:
        if not self._waiting:
            self.unanswered.append(context)
            return None
        return self._waiting.pop()


_script: ScriptedAnswers | None = None


def answer_by(script: ScriptedAnswers | None) -> None:
    """Have ``script`` answer every picker from now on; None gives them back to the person."""
    global _script
    _script = script


def choose_folder(
    parent: QWidget, title: str, start: pathlib.Path | str, *, context: str
) -> str | None:
    """Ask for a folder, the question opening at ``start``."""
    return _choose(
        'FOLDER_CHOOSE',
        context,
        lambda: QFileDialog.getExistingDirectory(parent, title, str(start)),
    )


def choose_file(
    parent: QWidget, title: str, start: pathlib.Path | str, kinds: str, *, context: str
) -> str | None:
    """Ask for a file to open, of ``kinds``, the question opening at ``start``."""
    return _choose(
        'FILE_CHOOSE',
        context,
        lambda: QFileDialog.getOpenFileName(parent, title, str(start), kinds)[0],
    )


def choose_save_file(
    parent: QWidget,
    title: str,
    start: pathlib.Path | str,
    kinds: str,
    *,
    context: str,
    suffix: str,
) -> str | None:
    """Ask for the file to save as, of ``kinds``; ``suffix`` is added to a name typed without one.

    The dialog adds it, so its question about replacing a file is about the
    name that will be written.
    """

    def ask() -> str:
        # Qt's one-call save question takes no suffix.
        dialog = QFileDialog(parent, title, str(start), kinds)
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix(suffix)
        try:
            return dialog.selectedFiles()[0] if dialog.exec() and dialog.selectedFiles() else ''
        finally:
            # Its parent would keep it, hidden, with the keyboard's focus still in it.
            dialog.deleteLater()

    return _choose('FILE_SAVE', context, ask)


def _choose(record: str, context: str, ask: Callable[[], str]) -> str | None:
    """The one path every question takes: the script's answer or the person's, recorded once."""
    chosen = ask() if _script is None else _script._take(context)
    if not chosen:
        gui_logger.select(record, f'context={context} canceled')
        return None
    gui_logger.select(record, f'context={context} path={chosen}')
    return chosen
