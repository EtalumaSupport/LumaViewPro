# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's progress popup: its one button says Close, or Stop for work that stops, and Escape is a Close.

Pins ``qt.progress_dialog.ProgressDialog``: for work given no stop (the
support report's zips) the button only takes the popup off the screen while
the work runs on, so it reads Close, not Cancel; Escape closes it the same
way, as in any desktop app; a close event still leaves it on the screen. A
Close is recorded as the popup's response, ``CANCEL``, the word Kivy's
record keeps. For work given its stop (a build) the button reads Stop until
the work's outcome is shown: pressed, it calls the stop, recorded ``STOP``,
and the popup stays for the work's end; Escape is still a Close. A plain window with a box layer holds the
popup, as the main window does, and the records are read from
``gui_logger``. A popup its work dismisses after a delay goes then, and one
already gone is left alone.
"""

import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QLabel, QProgressBar, QPushButton, QWidget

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
    modality.box_layer(window)
    window.show()
    try:
        popup = ProgressDialog(window, 'Enhance', 'Enhancing...')
        app.processEvents()
        assert modality.holds(popup)
        assert [b.text() for b in popup.findChildren(QPushButton)] == ['Close']
        # A close event is still refused: only Close and Escape take it away.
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


def test_the_progress_popup_of_work_that_stops_has_a_stop_until_its_outcome(monkeypatch):
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    records = _records(monkeypatch)
    window = QWidget()
    window.resize(1000, 800)
    modality.box_layer(window)
    window.show()
    stops = []
    try:
        popup = ProgressDialog(window, 'Stitch', 'Stitching...', stop=lambda: stops.append(1))
        app.processEvents()
        button = popup.findChild(QPushButton)
        assert button.text() == 'Stop'
        button.click()
        app.processEvents()
        # The stop was asked once; the popup stays for the work's end.
        assert stops == [1]
        assert popup.isVisible()
        assert not button.isEnabled()
        assert records == [('Stitch', 'STOP')]
        # The work answered: nothing is left to stop, and the button is a Close.
        popup.show_outcome('Stitched 4 images')
        assert (button.text(), button.isEnabled()) == ('Close', True)
        button.click()
        app.processEvents()
        assert not popup.isVisible()
        assert stops == [1]

        records.clear()
        popup = ProgressDialog(window, 'Enhance', 'Enhancing...', stop=lambda: stops.append(2))
        app.processEvents()
        QTest.keyClick(popup, Qt.Key.Key_Escape)
        app.processEvents()
        # Escape is a Close: the popup goes, nothing is stopped.
        assert not popup.isVisible()
        assert stops == [1]
        assert records == [('Enhance', 'CANCEL'), ('closed', 'Enhance')]
    finally:
        window.deleteLater()
        app.processEvents()


# Prose that wraps at the popup's width, and a Windows path wider than its
# line, which has nowhere to wrap.
_PROSE = 'The cell count found 42 objects across the images in the folder. ' * 4
_PATH = (
    'C:\\Users\\researcher\\Documents\\LumaViewPro\\ProtocolData\\'
    'Confluence_96well_plate_B_run42_with_a_long_experiment_name\\stitched_composite_images'
)


def test_the_progress_popup_is_as_tall_as_its_words_at_its_share_of_the_window():
    """Pins ``ProgressDialog``'s size: 60% of the main window wide, as Kivy's, as tall as its words.

    Its bar and Close stand at the heights Qt draws them, never a share of
    the window's height; wrapped prose gets exactly its lines' height, the
    case that tells a height read at the popup's width from one read at its
    preferred width (``adjustSize``'s); shorter words shrink it about its
    centre; a word that cannot wrap widens it to show the word whole, and
    the popup is its share again once the word goes.
    """
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    window = QWidget()
    window.resize(1512, 860)
    modality.box_layer(window)
    window.show()
    popup = ProgressDialog(window, 'Generating Support Report...', 'Collecting logs')
    try:
        app.processEvents()
        share = round(1512 * 0.6)
        words, bar = popup.findChild(QLabel), popup.findChild(QProgressBar)
        close = popup.findChild(QPushButton)
        one_line = popup.height()
        assert popup.width() == share
        assert bar.height() == bar.sizeHint().height()
        assert close.height() == close.sizeHint().height()

        def needed() -> int:
            return words.heightForWidth(words.width())

        popup.show_outcome(_PROSE)
        app.processEvents()
        assert needed() > words.fontMetrics().lineSpacing()
        assert words.height() == needed()
        assert popup.width() == share
        centre = popup.geometry().center()

        popup.say('Collecting logs')
        app.processEvents()
        assert popup.height() == one_line
        assert abs(popup.geometry().center().y() - centre.y()) <= 1

        popup.say(_PATH)
        app.processEvents()
        assert popup.width() > share
        assert words.width() >= words.minimumSizeHint().width()

        popup.say('Collecting logs')
        app.processEvents()
        assert popup.width() == share
    finally:
        # An open popup holds the whole application, so a test after this one would be pressed behind it.
        popup.dismiss()
        window.deleteLater()
        app.processEvents()


def test_the_progress_popup_dismissed_after_a_delay_goes_then_and_one_already_gone_is_left_alone(
    monkeypatch,
):
    """Pins ``ProgressDialog.dismiss_after``: the popup stays up until the delay ends, then goes.

    Its work takes it away, so nothing is recorded as a person's response,
    only the dialog's close. A popup a person already closed, and Qt already
    deleted, is given no timer: the work's late dismissal raises nothing and
    records nothing more.
    """
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    records = _records(monkeypatch)
    window = QWidget()
    window.resize(1000, 800)
    modality.box_layer(window)
    window.show()
    try:
        popup = ProgressDialog(window, 'Stitch', 'Stitching...')
        popup.show_outcome('Stitched 4 images')
        left = QSignalSpy(popup.finished)
        popup.dismiss_after(0.2)
        app.processEvents()
        assert popup.isVisible()
        assert left.wait(5000)
        assert not popup.isVisible()
        assert records == [('closed', 'Stitch')]

        records.clear()
        popup = ProgressDialog(window, 'Enhance', 'Enhancing...')
        popup.findChild(QPushButton).click()
        # The popup deletes itself as it leaves; Qt does that at the deferred-delete pass.
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert not shiboken6.isValid(popup)
        popup.dismiss_after(0)
        app.processEvents()
        assert records == [('Enhance', 'CANCEL'), ('closed', 'Enhance')]
    finally:
        window.deleteLater()
        app.processEvents()
