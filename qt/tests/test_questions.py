# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's questions, as Kivy's ``show_confirmation_popup`` and ``show_choice_popup``, and Save, Don't Save or Cancel.

Pins ``qt.questions``: each box holds the whole window (``qt.modality``), its
decide-later or cancel button is the one Escape presses, and the showing, the
answer and the close are recorded in Kivy's words. A plain window with a box
layer, as the main window has, holds the boxes on the offscreen platform,
and the records are read from ``gui_logger``, the showing written by the
window's dialog records (``qt.dialog_records``).
"""

import sys
import time

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QMessageBox, QWidget

from _lumascope.modules import gui_logger
from qt import modality, questions
from qt.dialog_records import DialogRecords
from qt.tests.in_process import the_windows_style


def _pump_until(app, done) -> None:
    deadline = time.monotonic() + 5
    while not done() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


@pytest.fixture(autouse=True)
def _dialogs_recorded():
    """The window's dialog records, as the main window makes them, gone after the test."""
    QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    recorder = DialogRecords()
    yield
    recorder.release()


@pytest.fixture
def window():
    """A window the questions are drawn in, as the main window draws them."""
    shown = QWidget()
    shown.resize(1200, 800)
    modality.box_layer(shown)
    shown.show()
    yield shown
    shown.close()
    # The test's closed boxes are deleted while this still holds the window:
    # a box's deletion may free the last other hold on it (the presenter's),
    # and the window's deletion then deletes the box a second time.
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _records(monkeypatch) -> list[tuple[str, ...]]:
    records: list[tuple[str, ...]] = []
    monkeypatch.setattr(gui_logger, 'dialog', lambda title, body: records.append(('shown', title)))
    monkeypatch.setattr(
        gui_logger, 'popup_response', lambda title, response: records.append((title, response))
    )
    monkeypatch.setattr(
        gui_logger, 'dialog_closed', lambda title: records.append(('closed', title))
    )
    return records


def test_a_confirmation_holds_the_window_and_records_its_answer_in_kivys_words(monkeypatch, window):
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    records = _records(monkeypatch)
    answers: list[str] = []
    box = questions.ask(
        window,
        'Unsaved Changes',
        'Discard them?',
        'Discard',
        'Cancel',
        on_confirm=lambda: answers.append('confirm'),
        on_cancel=lambda: answers.append('cancel'),
    )
    app.processEvents()
    assert modality.holds(box)
    assert [b.text() for b in box.buttons()] == ['Discard', 'Cancel']
    # The title heads the box, as Kivy's popup's does, and only there: the
    # title bar names the program, so Windows draws the title once and the
    # Mac, whose alert draws no title bar, still shows it. Qt keeps no
    # window title on a macOS box at all.
    assert box.text() == 'Unsaved Changes'
    assert box.informativeText() == 'Discard them?'
    assert box.windowTitle() == ('' if sys.platform == 'darwin' else 'LumaViewPro')
    next(b for b in box.buttons() if b.text() == 'Discard').click()
    app.processEvents()
    assert answers == ['confirm']
    assert records == [
        ('shown', 'Unsaved Changes'),
        ('Unsaved Changes', 'CONFIRM:Discard'),
        ('closed', 'Unsaved Changes'),
    ]

    # Escape is the cancel.
    records.clear()
    box = questions.ask(
        window,
        'Unsaved Changes',
        'Discard them?',
        'Discard',
        'Cancel',
        on_confirm=lambda: answers.append('confirm'),
        on_cancel=lambda: answers.append('cancel'),
    )
    app.processEvents()
    QTest.keyClick(box, Qt.Key.Key_Escape)
    # Escape animates its button's click, which lands after a short timer.
    _pump_until(app, lambda: len(answers) == 2)
    assert answers == ['confirm', 'cancel']
    assert records[1:] == [('Unsaved Changes', 'CANCEL:Cancel'), ('closed', 'Unsaved Changes')]


def test_return_answers_the_box_on_top_with_the_keyboard_in_a_field_behind_it():
    """A question, a notice that holds the window and a question over a question each take the keyboard as they open.

    Asked while a field behind holds the keyboard, as a panel's does, the box
    on top has a button with the keyboard, and Return answers it.
    """
    app = QApplication.instance()
    shown = QWidget()
    shown.resize(1200, 800)
    field = QLineEdit(shown)
    modality.box_layer(shown)
    shown.show()
    answered: list[str] = []

    def lone_question() -> QMessageBox:
        return questions.ask(shown, 'Q', 'a question', 'Yes', 'No', lambda: answered.append('Q'))

    def notice() -> QMessageBox:
        # Made as the window makes a notice that interrupts (``qt.notifications``).
        box = questions.headed(QMessageBox(shown), 'N', 'a notice')
        modality.hold(box, stays_on_top=True)
        box.setStandardButtons(QMessageBox.StandardButton.Ok)
        box.accepted.connect(lambda: answered.append('N'))
        box.show()
        return box

    def question_over_a_question() -> QMessageBox:
        questions.ask(shown, 'Under', 'beneath', 'Yes', 'No', lambda: answered.append('Under'))
        app.processEvents()
        return questions.ask(shown, 'Over', 'on top', 'Yes', 'No', lambda: answered.append('Over'))

    unanswered = []
    for opened, answer in ((lone_question, 'Q'), (notice, 'N'), (question_over_a_question, 'Over')):
        field.setFocus()
        app.processEvents()
        box = opened()
        app.processEvents()
        focused = QApplication.focusWidget()
        QTest.keyClick(focused, Qt.Key.Key_Return)
        app.processEvents()
        if answer not in answered:
            unanswered.append((answer, type(focused).__name__))
        box.close()
        for held in [b for b in shown.findChildren(QMessageBox) if b.isVisible()]:
            held.close()
        app.processEvents()
    assert unanswered == []
    shown.close()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_a_box_shows_its_heading_and_words_as_written_never_as_markup(window):
    """A heading or words that look like markup (a holder's name, a path, an error's text) are shown as written.

    Qt's labels guess rich text from a tag, so ``<b>`` would turn bold and an
    unknown tag would vanish with the words inside it.
    """
    title, body = '<b>Held</b>', 'C:\\<data> & <i>x</i>'
    box = questions.headed(QMessageBox(window), title, body)
    try:
        formats = {
            label.text(): label.textFormat()
            for label in box.findChildren(QLabel)
            if label.text() in (title, body)
        }
        assert formats == {title: Qt.TextFormat.PlainText, body: Qt.TextFormat.PlainText}
    finally:
        box.deleteLater()


def test_the_button_return_presses_is_outlined_and_no_wider_for_it(window):
    """In the window's own style, one button of a question has an edge of another colour: its default, the one Return presses."""
    app = QApplication.instance()
    with the_windows_style(app):
        box = questions.ask(window, 'T', 'Go on?', 'Same', 'Same', on_confirm=lambda: None)
        app.processEvents()
        try:
            edges = {
                button.isDefault(): button.grab()
                .toImage()
                .pixelColor(button.width() // 2, 0)
                .getRgb()
                for button in box.buttons()
            }
            assert set(edges) == {True, False}
            assert edges[True] != edges[False], edges
            assert len({button.sizeHint().width() for button in box.buttons()}) == 1
        finally:
            box.close()


def test_a_choice_offers_not_now_and_records_the_choice_in_kivys_words(monkeypatch, window):
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    records = _records(monkeypatch)
    answers: list[object] = []
    box = questions.ask_choice(
        window,
        'Turret Slot',
        'Which slot?',
        ['Slot 1', 'Slot 3'],
        on_choice=answers.append,
        on_later=lambda: answers.append('later'),
    )
    app.processEvents()
    assert modality.holds(box)
    assert [b.text() for b in box.buttons()] == ['Slot 1', 'Slot 3', 'Not Now']
    next(b for b in box.buttons() if b.text() == 'Slot 3').click()
    app.processEvents()
    assert answers == [1]
    assert records[1:] == [('Turret Slot', 'CHOICE:Slot 3'), ('closed', 'Turret Slot')]

    # Escape is the decide-later.
    records.clear()
    box = questions.ask_choice(
        window,
        'Turret Slot',
        'Which slot?',
        ['Slot 1', 'Slot 3'],
        on_choice=answers.append,
        on_later=lambda: answers.append('later'),
    )
    app.processEvents()
    QTest.keyClick(box, Qt.Key.Key_Escape)
    # Escape animates its button's click, which lands after a short timer.
    _pump_until(app, lambda: len(answers) == 2)
    assert answers == [1, 'later']
    assert records[1:] == [('Turret Slot', 'LATER:Not Now'), ('closed', 'Turret Slot')]


def test_a_save_question_offers_save_dont_save_and_cancel_and_greys_save_when_it_cannot(
    monkeypatch, window
):
    """Before unsaved work is lost: Save, Don't Save or Cancel, recorded in Kivy's words.

    Save and Don't Save each run their own answer; Escape is the Cancel,
    which runs neither; Save is greyed when the caller says it cannot save.
    """
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    records = _records(monkeypatch)
    answers: list[str] = []

    def save_question(*, can_save: bool = True):
        box = questions.ask_to_save(
            window,
            'Unsaved Changes',
            'Save them first?',
            on_save=lambda: answers.append('save'),
            on_discard=lambda: answers.append('discard'),
            can_save=can_save,
        )
        app.processEvents()
        return box

    box = save_question()
    assert modality.holds(box)
    assert sorted(b.text() for b in box.buttons()) == sorted(['Save', "Don't Save", 'Cancel'])
    next(b for b in box.buttons() if b.text() == 'Save').click()
    app.processEvents()
    box = save_question()
    next(b for b in box.buttons() if b.text() == "Don't Save").click()
    app.processEvents()
    assert answers == ['save', 'discard']

    records.clear()
    box = save_question()
    QTest.keyClick(box, Qt.Key.Key_Escape)
    # Escape animates its button's click, which lands after a short timer.
    _pump_until(app, lambda: len(records) == 3)
    assert answers == ['save', 'discard']
    assert records[1:] == [('Unsaved Changes', 'CANCEL:Cancel'), ('closed', 'Unsaved Changes')]

    box = save_question(can_save=False)
    enabled = {b.text(): b.isEnabled() for b in box.buttons()}
    assert enabled == {'Save': False, "Don't Save": True, 'Cancel': True}
    box.reject()
    app.processEvents()


def test_escape_and_enter_cancel_a_save_question_whose_save_is_grey(monkeypatch, window):
    """Asked as the window closes during a run: a grey button takes no keyboard, so the question opens on Cancel.

    A control behind holds the keyboard as it opens, as a panel's does: left
    there, every key would go to the window the box holds, and be dropped.
    """
    app = QApplication.instance()
    records = _records(monkeypatch)
    behind = QLineEdit(window)
    behind.show()
    answers: list[str] = []
    unanswered = []
    for key in (Qt.Key.Key_Escape, Qt.Key.Key_Return):
        records.clear()
        behind.setFocus()
        box = questions.ask_to_save(
            window,
            'Unsaved Changes',
            'Save them first?',
            on_save=lambda: answers.append('save'),
            on_discard=lambda: answers.append('discard'),
            can_save=False,
        )
        app.processEvents()
        QTest.keyClick(window.windowHandle(), key)
        # Escape animates its button's click, which lands after a short timer.
        _pump_until(app, lambda: len(records) == 3)
        if records[1:] != [('Unsaved Changes', 'CANCEL:Cancel'), ('closed', 'Unsaved Changes')]:
            unanswered.append((key.name, list(records)))
            box.reject()
            app.processEvents()
    assert unanswered == []
    assert answers == []


def test_a_question_closed_without_a_button_gives_its_cancel_or_later_once(monkeypatch, window):
    """A close with no button pressed (an offer replaced by a newer outcome) answers as Kivy's dismissed popup does.

    The close is a ``QCloseEvent`` to the box, which emits no
    ``buttonClicked``; the cancel's (or later's) action runs once, recorded in
    Kivy's words, ``CANCEL:dismissed_without_button`` and
    ``LATER:dismissed_without_button``, before the close.
    """
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    records = _records(monkeypatch)
    answers: list[object] = []
    box = questions.ask(
        window,
        'Settings file could not be used',
        'Continue with the defaults?',
        'Continue',
        'Quit',
        on_confirm=lambda: answers.append('confirm'),
        on_cancel=lambda: answers.append('cancel'),
    )
    app.processEvents()
    app.sendEvent(box, QCloseEvent())
    app.processEvents()
    assert answers == ['cancel']
    assert records[1:] == [
        ('Settings file could not be used', 'CANCEL:dismissed_without_button'),
        ('closed', 'Settings file could not be used'),
    ]

    records.clear()
    box = questions.ask_choice(
        window,
        'Turret Slot',
        'Which slot?',
        ['Slot 1', 'Slot 3'],
        on_choice=answers.append,
        on_later=lambda: answers.append('later'),
    )
    app.processEvents()
    app.sendEvent(box, QCloseEvent())
    app.processEvents()
    assert answers == ['cancel', 'later']
    assert records[1:] == [
        ('Turret Slot', 'LATER:dismissed_without_button'),
        ('closed', 'Turret Slot'),
    ]
