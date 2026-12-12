# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's questions, as Kivy's ``show_confirmation_popup`` and ``show_choice_popup`` (``ui/notification_popup.py``).

Every question the window puts to a person is one of these: confirm or
cancel; Save, Don't Save or Cancel; or one of several choices or decide
later. Each holds the whole
window, as Kivy's popup does, STOP alone live behind it (``qt.modality``),
without blocking the event loop: the
answer arrives through its callback. Each records its showing
(``gui_logger.dialog``), the person's answer (``popup_response``) and its
close (``dialog_closed``), in Kivy's words: ``CONFIRM:<text>``,
``CANCEL:<text>``, ``CHOICE:<text>``, ``LATER:<text>``, and a close with no
button pressed as the cancel or decide-later, ``CANCEL:dismissed_without_button``
or ``LATER:dismissed_without_button``. The box is returned, so a caller can
follow its close.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractButton, QMessageBox, QWidget

from _lumascope.modules import gui_logger
from qt import modality

# A close with no button pressed (the title bar's, Alt+F4), recorded in Kivy's words.
_NO_BUTTON = 'dismissed_without_button'

# Every box's title bar: the box's own title is its heading.
_BOX_WINDOW_TITLE = 'LumaViewPro'


def headed(box: QMessageBox, title: str, body: str) -> QMessageBox:
    """``box`` headed with ``title`` once on every platform, ``body`` beneath it; returns ``box``.

    The title is the box's heading, as Kivy's popup heads itself, and the
    title bar names the program: macOS draws no title on a box, and Windows
    draws the title bar and the heading both. Every message box the window
    shows is headed here (``test_every_message_box_is_headed_once``); its
    icon, buttons and hold stay its own.
    """
    box.setWindowTitle(_BOX_WINDOW_TITLE)
    box.setText(title)
    box.setInformativeText(body)
    return box


def _box(
    parent: QWidget | None,
    title: str,
    message: str,
    answer: Callable[[QAbstractButton | None], None],
) -> QMessageBox:
    """The box, answered from its close: ``answer`` gets the button clicked, or None for a close without one.

    Every close emits ``finished`` once, a click and the title bar's close
    alike, where ``buttonClicked`` comes only from a click; the answer is
    connected before the close's record, so the record reads answer, then close.
    """
    box = headed(QMessageBox(parent), title, message)
    modality.hold(box)
    box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    box.finished.connect(lambda _result: answer(box.clickedButton()))
    # Recorded leaving the screen however it closed, as Kivy's every popup is.
    box.finished.connect(lambda _result: gui_logger.dialog_closed(title))
    return box


def _confirm_or_cancel(
    parent: QWidget | None,
    title: str,
    message: str,
    confirms: Sequence[tuple[str, QMessageBox.ButtonRole, Callable[[], None], bool]],
    cancel_text: str,
    on_cancel: Callable[[], None] | None,
) -> QMessageBox:
    """Ask ``message`` with a button per confirm, each ``(words, role, on_confirm, enabled)``, and a cancel button."""
    buttons: list[tuple[QAbstractButton, str, Callable[[], None]]] = []

    def answered(button: QAbstractButton | None) -> None:
        for confirm, words, on_confirm in buttons:
            if button is confirm:
                gui_logger.popup_response(title, f'CONFIRM:{words}')
                on_confirm()
                return
        # Escape and the title bar's close are the cancel, so no close goes unanswered.
        words = cancel_text if button is not None else _NO_BUTTON
        gui_logger.popup_response(title, f'CANCEL:{words}')
        if on_cancel is not None:
            on_cancel()

    box = _box(parent, title, message, answered)
    for words, role, on_confirm, enabled in confirms:
        confirm = box.addButton(words, role)
        confirm.setEnabled(enabled)
        buttons.append((confirm, words, on_confirm))
    cancel = box.addButton(cancel_text, QMessageBox.ButtonRole.RejectRole)
    box.setEscapeButton(cancel)
    gui_logger.dialog(title, message)
    box.show()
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
    return _confirm_or_cancel(
        parent,
        title,
        message,
        [(confirm_text, QMessageBox.ButtonRole.AcceptRole, on_confirm, True)],
        cancel_text,
        on_cancel,
    )


def ask_to_save(
    parent: QWidget | None,
    title: str,
    message: str,
    on_save: Callable[[], None],
    on_discard: Callable[[], None],
    *,
    can_save: bool,
) -> QMessageBox:
    """Ask Save, Don't Save or Cancel before unsaved work is lost, as a desktop app asks; Cancel runs nothing.

    Recorded ``CONFIRM:Save``, ``CONFIRM:Don't Save`` or ``CANCEL:Cancel``.
    Save is greyed when ``can_save`` is False, as the panel's own Save is
    while a run holds the scope, leaving Don't Save and Cancel.
    """
    return _confirm_or_cancel(
        parent,
        title,
        message,
        [
            ('Save', QMessageBox.ButtonRole.AcceptRole, on_save, can_save),
            ("Don't Save", QMessageBox.ButtonRole.DestructiveRole, on_discard, True),
        ],
        'Cancel',
        None,
    )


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
    buttons: list[QAbstractButton] = []

    def answered(button: QAbstractButton | None) -> None:
        if button is not None and button in buttons:
            index = buttons.index(button)
            gui_logger.popup_response(title, f'CHOICE:{choices[index]}')
            on_choice(index)
            return
        # Escape and the title bar's close are the decide-later.
        words = later_text if button is not None else _NO_BUTTON
        gui_logger.popup_response(title, f'LATER:{words}')
        on_later()

    box = _box(parent, title, message, answered)
    buttons.extend(box.addButton(words, QMessageBox.ButtonRole.AcceptRole) for words in choices)
    later = box.addButton(later_text, QMessageBox.ButtonRole.RejectRole)
    box.setEscapeButton(later)
    gui_logger.dialog(title, message)
    box.show()
    return box
