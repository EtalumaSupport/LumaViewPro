# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's questions, as Kivy's ``show_confirmation_popup`` and ``show_choice_popup`` (``ui/notification_popup.py``).

Every question the window puts to a person is one of these: confirm or
cancel; Save, Don't Save or Cancel; or one of several choices or decide
later. Each holds the whole
window, as Kivy's popup does, STOP alone live behind it (``qt.modality``),
without blocking the event loop: the
answer arrives through its callback. Each records the person's answer
(``popup_response``) and its close (``dialog_closed``), in Kivy's words, its
showing recorded as every dialog's is (``qt.dialog_records``): ``CONFIRM:<text>``,
``CANCEL:<text>``, ``CHOICE:<text>``, ``LATER:<text>``, and a close with no
button pressed as the cancel or decide-later, ``CANCEL:dismissed_without_button``
or ``LATER:dismissed_without_button``. The box is returned, so a caller can
follow its close.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QAbstractButton, QLabel, QMessageBox, QWidget

from _lumascope.modules import gui_logger
from qt import modality
from qt.style import POPUP_SHARE_OF_THE_WINDOW

# A close with no button pressed (the program's own, an offer replaced by a newer outcome), recorded in Kivy's words.
_NO_BUTTON = 'dismissed_without_button'

# The title bar of a box shown as a window of its own (About): the box's own title is its heading.
_BOX_WINDOW_TITLE = 'LumaViewPro'

# The box's heading and body, by the object names Qt gives them.
_TEXT_LABELS = ('qt_msgbox_label', 'qt_msgbox_informativelabel')

# The heading a title, bigger and bold over its words, which are not bold.
_TEXT_SHEET = (
    'QLabel#qt_msgbox_label { font-size: 18pt; font-weight: bold; }'
    ' QLabel#qt_msgbox_informativelabel { font-weight: normal; }'
)


def headed(box: QMessageBox, title: str, body: str) -> QMessageBox:
    """``box`` headed with ``title`` once on every platform, ``body`` beneath it, and sized as it shows; returns ``box``.

    The title is the box's heading, as Kivy's popup heads itself. A box held
    inside the window has no title bar; one shown as a window of its own
    (About) has its title bar name the program: macOS draws no title on a
    box, and Windows draws the title bar and the heading both. Every message box the window
    shows is headed here (``test_every_message_box_is_headed_once``); its
    icon, buttons and hold stay its own. Its width is ``_SizedAtShow``'s.
    """
    box.setWindowTitle(_BOX_WINDOW_TITLE)
    # Shown as written: a client's name, a path or an error's text may look
    # like markup, which Qt's guess would draw as markup or drop.
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.setText(title)
    box.setInformativeText(body)
    # Qt gives the words no format of their own; an empty body has no label.
    words = box.findChild(QLabel, 'qt_msgbox_informativelabel')
    if words is not None:
        words.setTextFormat(Qt.TextFormat.PlainText)
    # Styled once, here: a box restyled as it shows hides and re-shows its
    # buttons, and the keyboard leaves the box with them.
    box.setStyleSheet(_TEXT_SHEET)
    box.installEventFilter(_SizedAtShow(box))
    return box


def _widest_qt_allows(screen_width: int) -> int:
    """The widest Qt lets a message box be on a screen ``screen_width`` wide.

    Measured on 1024 to 2560 px screens: Qt holds a box to it as it sizes
    the box and does not publish it, so
    ``test_a_message_box_is_a_share_of_its_window`` fails if it moves.
    """
    return screen_width if screen_width <= 1024 else min(screen_width - 480, 1000)


class _SizedAtShow(QObject):
    """Sizes its box as it is shown, before Qt's own sizing runs.

    Left to Qt, a box takes its short heading's width and the body wraps to
    it, and a width set on the box is overwritten at every show. The box is
    made ``POPUP_SHARE_OF_THE_WINDOW`` of its window's width (of its screen's
    with no window behind it), no wider than Qt allows, by giving its text
    labels that width less the box's margins and icon column. It is done at
    the show, not when the box is headed, because an icon set afterwards
    widens the margins and the window may be resized before the box opens;
    and capped, because Qt holds the box to its limit while wider labels run
    past its edge, their words lost.
    """

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Show and isinstance(watched, QMessageBox):
            _size(watched)
        return False


def _size(box: QMessageBox) -> None:
    if box.icon() == QMessageBox.Icon.NoIcon:
        # Qt keeps the icon's column, a spacer, with no icon in it: the words start at the margin.
        layout = box.layout()
        for index in range(layout.count()):
            spacer = layout.itemAt(index).spacerItem()
            if spacer is not None and layout.getItemPosition(index)[1] == 0:
                spacer.changeSize(0, 0)
    screen_width = box.screen().availableGeometry().width()
    parent = box.parentWidget()
    beneath = parent.window().width() if parent is not None else screen_width
    width = min(int(POPUP_SHARE_OF_THE_WINDOW * beneath), _widest_qt_allows(screen_width))
    _text_width(box, width)
    box.layout().activate()
    # With the labels at the box's width, what the layout asks beyond it is the margins and icon column.
    beyond = box.layout().totalMinimumSize().width() - width
    _text_width(box, width - beyond)


def _text_width(box: QMessageBox, width: int) -> None:
    # A minimum width, not a style: it leaves the box's buttons as they are.
    for name in _TEXT_LABELS:
        label = box.findChild(QLabel, name)
        if label is not None:
            label.setMinimumWidth(width)


def _box(
    parent: QWidget | None,
    title: str,
    message: str,
    answer: Callable[[QAbstractButton | None], None],
    *,
    stays_on_top: bool = False,
) -> QMessageBox:
    """The box, answered from its close: ``answer`` gets the button clicked, or None for a close without one.

    Every close emits ``finished`` once, a click and the program's own close
    alike, where ``buttonClicked`` comes only from a click; the answer is
    connected before the close's record, so the record reads answer, then close.
    """
    box = headed(QMessageBox(parent), title, message)
    modality.hold(box, stays_on_top=stays_on_top)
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
    *,
    stays_on_top: bool,
) -> QMessageBox:
    """Ask ``message`` with a button per confirm, each ``(words, role, on_confirm, enabled)``, and a cancel button.

    The first confirm is the default; the cancel is when that confirm is gray.
    """
    buttons: list[tuple[QAbstractButton, str, Callable[[], None]]] = []

    def answered(button: QAbstractButton | None) -> None:
        for confirm, words, on_confirm in buttons:
            if button is confirm:
                gui_logger.popup_response(title, f'CONFIRM:{words}')
                on_confirm()
                return
        # Escape and a close with no button are the cancel, so no close goes unanswered.
        words = cancel_text if button is not None else _NO_BUTTON
        gui_logger.popup_response(title, f'CANCEL:{words}')
        if on_cancel is not None:
            on_cancel()

    box = _box(parent, title, message, answered, stays_on_top=stays_on_top)
    for words, role, on_confirm, enabled in confirms:
        confirm = box.addButton(words, role)
        confirm.setEnabled(enabled)
        buttons.append((confirm, words, on_confirm))
    cancel = box.addButton(cancel_text, QMessageBox.ButtonRole.RejectRole)
    box.setEscapeButton(cancel)
    if not confirms[0][3]:
        # A gray button takes no keyboard: left the default, the keyboard
        # would stay behind the box, where every key is dropped.
        box.setDefaultButton(cancel)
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
    *,
    stays_on_top: bool = False,
) -> QMessageBox:
    """Ask ``message`` with a confirm and a cancel button; ``on_confirm`` or ``on_cancel`` runs with the answer.

    ``stays_on_top`` is ``modality.hold``'s: the question opens over a notice.
    """
    return _confirm_or_cancel(
        parent,
        title,
        message,
        [(confirm_text, QMessageBox.ButtonRole.AcceptRole, on_confirm, True)],
        cancel_text,
        on_cancel,
        stays_on_top=stays_on_top,
    )


def ask_to_save(
    parent: QWidget | None,
    title: str,
    message: str,
    on_save: Callable[[], None],
    on_discard: Callable[[], None],
    *,
    can_save: bool,
    stays_on_top: bool = False,
) -> QMessageBox:
    """Ask Save, Don't Save or Cancel before unsaved work is lost, as a desktop app asks; Cancel runs nothing.

    Recorded ``CONFIRM:Save``, ``CONFIRM:Don't Save`` or ``CANCEL:Cancel``.
    Save is grayed when ``can_save`` is False, as the panel's own Save is
    while a run holds the scope, leaving Don't Save and Cancel.
    ``stays_on_top`` is ``modality.hold``'s: the question opens over a notice.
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
        stays_on_top=stays_on_top,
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
        # Escape and a close with no button are the decide-later.
        words = later_text if button is not None else _NO_BUTTON
        gui_logger.popup_response(title, f'LATER:{words}')
        on_later()

    box = _box(parent, title, message, answered)
    buttons.extend(box.addButton(words, QMessageBox.ButtonRole.AcceptRole) for words in choices)
    later = box.addButton(later_text, QMessageBox.ButtonRole.RejectRole)
    box.setEscapeButton(later)
    box.show()
    return box
