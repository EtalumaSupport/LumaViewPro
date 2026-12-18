# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every dialog over the window is recorded once as it opens, in the main log and the GUI log, as Kivy's every popup is.

Pins ``qt.dialog_records`` as the main window makes it: a question, a box
built with no record of its own (the Closing box's kind) and a dialog opened
twice are each recorded at each opening, once, in Kivy's words, whoever
built them. No session: the window is the dialogs' parent, on the
offscreen platform.
"""

import logging

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QVBoxLayout

from _lumascope.modules import gui_logger
from qt import questions
from qt.host import ClosingBox
from qt.main_window import MainWindow


def test_every_dialog_is_recorded_once_as_it_opens_in_both_logs(monkeypatch, caplog):
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    shown: list[tuple[str, str]] = []
    monkeypatch.setattr(gui_logger, 'dialog', lambda title, body: shown.append((title, body)))
    caplog.set_level(logging.INFO)
    window = MainWindow('LumaViewPro', lambda: None)
    # On the screen: a box held by the window is drawn inside it, and shows with it.
    window.show()
    opened: list[QDialog] = []
    try:
        opened.append(
            questions.ask(
                window,
                'Unsaved Changes',
                'Discard them?',
                'Discard',
                'Cancel',
                on_confirm=lambda: None,
            )
        )
        closing = ClosingBox('Closing LumaViewPro...', window, lambda: None)
        closing.show()
        opened.append(closing)
        settings = QDialog(window)
        settings.setWindowTitle('Advanced Settings')
        layout = QVBoxLayout(settings)
        for words in ('Protocol', 'Stage', 'Separate folders', 'Frames'):
            layout.addWidget(QLabel(words))
        settings.show()
        settings.hide()
        settings.show()
        opened.append(settings)
        app.processEvents()

        three_words = 'Protocol | Stage | Separate folders'
        assert shown == [
            ('Unsaved Changes', 'Discard them?'),
            ('Closing', 'Closing LumaViewPro...'),
            ('Advanced Settings', three_words),
            ('Advanced Settings', three_words),
        ]
        main_log = [
            r.getMessage() for r in caplog.records if r.getMessage().startswith('[Popup    ] show')
        ]
        assert main_log == [
            '[Popup    ] show dialog -- Unsaved Changes: Discard them?',
            '[Popup    ] show dialog -- Closing: Closing LumaViewPro...',
            f'[Popup    ] show dialog -- Advanced Settings: {three_words}',
            f'[Popup    ] show dialog -- Advanced Settings: {three_words}',
        ]
    finally:
        for dialog in opened:
            dialog.done(QDialog.DialogCode.Rejected)
        window.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
