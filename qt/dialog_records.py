# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every dialog the window shows is recorded once as it opens, in the main log and the GUI log: one application filter.

A dialog is what the person saw, so a support bundle must say what was on
the screen. Recording at each site is a rule every new box has to remember,
and a box that forgets is missing from the bundle where it mattered; Kivy
records every popup from its one ``Popup.open`` (``ui/notification_popup.py``
``_install_dialog_open_logging``), and this is Qt's one place: a dialog that
shows passes through it, whoever built it.

The record is Kivy's: ``[Popup    ] show dialog -- <title>: <body>`` in the
main log, and ``gui_logger.dialog(title, body)``. A message box is titled
by its heading and its body is its words, since the window's boxes carry the
heading in the box (``qt.questions.headed``); any other dialog is titled by
its window title, its body the first three of its words, as Kivy's
``_describe_dialog_body`` reads a popup's labels. A notice line, shown in
the window's notice strip rather than as a dialog, is recorded in the same
words by the strip (``record_shown``).
"""

from __future__ import annotations

import logging

from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QMessageBox

from _lumascope.modules import gui_logger

logger = logging.getLogger('LVP.qt.dialog_records')

# As many of a dialog's words as Kivy's record reads.
_WORDS_READ = 3


class DialogRecords(QObject):
    """The application's event filter that records a dialog as it opens; on the UI thread.

    Made with the window, so it is there before any box can open, and gone
    with its owner, which takes it off the application.
    """

    def __init__(self, owner: QObject | None = None) -> None:
        super().__init__(owner)
        QApplication.instance().installEventFilter(self)

    def eventFilter(self, receiver: QObject, event: QEvent) -> bool:
        # A spontaneous show is the system's, a minimised box restored: not an opening.
        if (
            event.type() == QEvent.Type.Show
            and not event.spontaneous()
            and isinstance(receiver, QDialog)
        ):
            record_shown(*_described(receiver))
        return False

    def release(self) -> None:
        """Stop recording; for an owner that outlives its window."""
        QApplication.instance().removeEventFilter(self)


def record_shown(title: str, body: str) -> None:
    """Record what was put on the screen, in Kivy's words, in the main log and the GUI log."""
    logger.info(
        f'[Popup    ] show dialog -- {gui_logger.one_line(title)}: {gui_logger.one_line(body)}'
    )
    gui_logger.dialog(title, body)


def _described(dialog: QDialog) -> tuple[str, str]:
    if isinstance(dialog, QMessageBox):
        return dialog.text(), dialog.informativeText()
    words = [
        label.text().strip()
        for label in dialog.findChildren(QLabel)
        if not label.isHidden() and label.text().strip()
    ][:_WORDS_READ]
    title = dialog.windowTitle() or type(dialog).__name__
    return title, ' | '.join(words) if words else '(no text content)'
