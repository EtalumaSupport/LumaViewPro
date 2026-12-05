# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's two questions, as Kivy's ``show_confirmation_popup`` and ``show_choice_popup`` (``ui/notification_popup.py``).

Every question the window puts to a person is one of these: confirm or
cancel, or one of several choices or decide later. Each is modal over the
whole application, as Kivy's popup is, without blocking the event loop: the
answer arrives through its callback. Each records its showing
(``gui_logger.dialog``), the person's answer (``popup_response``) and its
close (``dialog_closed``), in Kivy's words: ``CONFIRM:<text>``,
``CANCEL:<text>``, ``CHOICE:<text>``, ``LATER:<text>``. The box is
returned, so a caller can follow its close.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractButton, QMessageBox, QWidget

from _lumascope.modules import gui_logger


def _box(parent: QWidget | None, title: str, message: str) -> QMessageBox:
    box = QMessageBox(parent)
    box.setWindowTitle(title)
    # The title in the box too, as Kivy's popup heads it: macOS draws no title on a box.
    box.setText(title)
    box.setInformativeText(message)
    box.setWindowModality(Qt.WindowModality.ApplicationModal)
    box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    # Recorded leaving the screen however it closed, as Kivy's every popup is.
    box.finished.connect(lambda _result: gui_logger.dialog_closed(title))
    return box


def ask(
    parent: QWidget | None,
    title: str,
    message: str,
    confirm_text: str,
    cancel_text: str,
    on_confirm: Callable[[], None],
    on_cancel: Callable[[], None] | None = None,
) -> QMessageBox:
    """Ask ``message`` with a confirm and a cancel button; ``on_confirm`` or ``on_cancel`` runs with the answer."""
    box = _box(parent, title, message)
    confirm = box.addButton(confirm_text, QMessageBox.ButtonRole.AcceptRole)
    cancel = box.addButton(cancel_text, QMessageBox.ButtonRole.RejectRole)
    # Escape and the title bar's close are the cancel, so no close goes unanswered.
    box.setEscapeButton(cancel)

    def answered(button: QAbstractButton) -> None:
        if button is confirm:
            gui_logger.popup_response(title, f'CONFIRM:{confirm_text}')
            on_confirm()
        else:
            gui_logger.popup_response(title, f'CANCEL:{cancel_text}')
            if on_cancel is not None:
                on_cancel()

    box.buttonClicked.connect(answered)
    gui_logger.dialog(title, message)
    box.show()
    return box


def ask_choice(
    parent: QWidget | None,
    title: str,
    message: str,
    choices: Sequence[str],
    on_choice: Callable[[int], None],
    on_later: Callable[[], None],
    later_text: str = 'Not Now',
) -> QMessageBox:
    """Ask ``message`` with a button per choice and a decide-later button; ``on_choice(index)`` or ``on_later()`` runs."""
    box = _box(parent, title, message)
    buttons = [box.addButton(words, QMessageBox.ButtonRole.AcceptRole) for words in choices]
    later = box.addButton(later_text, QMessageBox.ButtonRole.RejectRole)
    box.setEscapeButton(later)

    def answered(button: QAbstractButton) -> None:
        if button in buttons:
            index = buttons.index(button)
            gui_logger.popup_response(title, f'CHOICE:{choices[index]}')
            on_choice(index)
        else:
            gui_logger.popup_response(title, f'LATER:{later_text}')
            on_later()

    box.buttonClicked.connect(answered)
    gui_logger.dialog(title, message)
    box.show()
    return box
