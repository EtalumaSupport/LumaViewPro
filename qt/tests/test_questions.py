# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's two questions, as Kivy's ``show_confirmation_popup`` and ``show_choice_popup``.

Pins ``qt.questions``: each box is modal over the whole application, its
decide-later or cancel button is the one Escape presses, and the showing, the
answer and the close are recorded in Kivy's words. No window: the offscreen
platform carries the boxes, and the records are read from ``gui_logger``.
"""

import time

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from _lumascope.modules import gui_logger
from qt import questions


def _pump_until(app, done) -> None:
    deadline = time.monotonic() + 5
    while not done() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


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


def test_a_confirmation_is_modal_and_records_its_answer_in_kivys_words(monkeypatch):
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    records = _records(monkeypatch)
    answers: list[str] = []
    box = questions.ask(
        None,
        'Unsaved Changes',
        'Discard them?',
        'Discard',
        'Cancel',
        on_confirm=lambda: answers.append('confirm'),
        on_cancel=lambda: answers.append('cancel'),
    )
    app.processEvents()
    assert box.windowModality() == Qt.WindowModality.ApplicationModal
    assert [b.text() for b in box.buttons()] == ['Discard', 'Cancel']
    # The title heads the box, as Kivy's popup's does.
    assert box.text() == 'Unsaved Changes'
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
        None,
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


def test_a_choice_offers_not_now_and_records_the_choice_in_kivys_words(monkeypatch):
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    records = _records(monkeypatch)
    answers: list[object] = []
    box = questions.ask_choice(
        None,
        'Turret Slot',
        'Which slot?',
        ['Slot 1', 'Slot 3'],
        on_choice=answers.append,
        on_later=lambda: answers.append('later'),
    )
    app.processEvents()
    assert box.windowModality() == Qt.WindowModality.ApplicationModal
    assert [b.text() for b in box.buttons()] == ['Slot 1', 'Slot 3', 'Not Now']
    next(b for b in box.buttons() if b.text() == 'Slot 3').click()
    app.processEvents()
    assert answers == [1]
    assert records[1:] == [('Turret Slot', 'CHOICE:Slot 3'), ('closed', 'Turret Slot')]

    # Escape is the decide-later.
    records.clear()
    box = questions.ask_choice(
        None,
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
