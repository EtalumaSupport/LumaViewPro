# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's progress popup: its one button says Close, and Escape is that Close.

Pins ``qt.progress_dialog.ProgressDialog``: the button only takes the popup
off the screen while the work runs on, so it reads Close, not Cancel; Escape
closes it the same way, as in any desktop app; a window-system close still
leaves it on the screen. A Close is recorded as the popup's response,
``CANCEL``, the word Kivy's record keeps. No window: the offscreen platform
carries the popup, and the records are read from ``gui_logger``.
"""

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton, QWidget

from _lumascope.modules import gui_logger
from qt import modality
from qt.progress_dialog import ProgressDialog


def _records(monkeypatch) -> list[tuple[str, ...]]:
    records: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        gui_logger, 'popup_response', lambda title, response: records.append((title, response))
    )
    monkeypatch.setattr(
        gui_logger, 'dialog_closed', lambda title: records.append(('closed', title))
    )
    return records


def test_the_progress_popup_is_closed_by_its_close_button_and_by_escape(monkeypatch):
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    records = _records(monkeypatch)
    window = QWidget()
    window.resize(1000, 800)
    try:
        popup = ProgressDialog(window, 'Enhance', 'Enhancing...')
        app.processEvents()
        assert modality.holds(popup)
        assert [b.text() for b in popup.findChildren(QPushButton)] == ['Close']
        # The window system's close is still refused: only Close and Escape take it away.
        popup.close()
        app.processEvents()
        assert popup.isVisible()
        popup.findChild(QPushButton).click()
        app.processEvents()
        assert not popup.isVisible()
        assert records == [('Enhance', 'CANCEL'), ('closed', 'Enhance')]

        records.clear()
        popup = ProgressDialog(window, 'Stitch', 'Stitching...')
        app.processEvents()
        QTest.keyClick(popup, Qt.Key.Key_Escape)
        app.processEvents()
        assert not popup.isVisible()
        assert records == [('Stitch', 'CANCEL'), ('closed', 'Stitch')]
    finally:
        window.deleteLater()
        app.processEvents()
