# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's outcome boxes: a later outcome of the same operation replaces the box still open for it.

Pins ``qt.notifications.OutcomePresenter`` as a listener of a real
``NotificationCenter``, its posts delivered through the Qt UI dispatcher.
A plain window with a box layer and a notice strip holds the boxes and the
lines, as the main window does, on the offscreen platform.
"""

import time

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QApplication, QLabel, QWidget

from _lumascope.modules.notification_center import NotificationCenter, Severity
from _lumascope.modules.scope_session import ScopeSession
from qt.dialog_records import DialogRecords
from qt.dispatch import install_ui_dispatcher
from qt import modality
from qt.notice_strip import NoticeLine, NoticeStrip
from qt.notifications import OutcomePresenter


@pytest.fixture
def window():
    """A window the boxes and notice lines are drawn in, as the main window draws them."""
    QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    shown = QWidget()
    shown.resize(1200, 800)
    modality.box_layer(shown)
    NoticeStrip(shown).place(0, 0, 1200)
    shown.show()
    yield shown
    shown.close()
    # The test's closed boxes are deleted while this still holds the window:
    # a box's deletion may free the last other hold on it (the presenter's),
    # and the window's deletion then deletes the box a second time.
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_a_second_refusal_of_one_operation_replaces_the_open_box_with_its_own(window):
    """A person refused twice, the first box still up, sees one box: the second refusal's."""
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    install_ui_dispatcher()
    center = NotificationCenter()
    # A stand-in by design: no remedy is confirmed here, so no session is handed.
    presenter = OutcomePresenter(window, lambda use: None)
    center.add_listener(presenter.listener)

    def shown_words() -> list[str]:
        return [box.informativeText() for box in presenter.open_boxes if box.isVisible()]

    def pump_until(done) -> None:
        deadline = time.monotonic() + 5
        while not done() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)

    try:
        center.warning(
            'UI:PROTOCOL_PERIOD', 'Protocol Refused', 'the first', operation_key='k', solicited=True
        )
        pump_until(lambda: shown_words() == ['the first'])
        assert shown_words() == ['the first']

        center.warning(
            'UI:PROTOCOL_PERIOD',
            'Protocol Refused',
            'the second',
            operation_key='k',
            solicited=True,
        )
        pump_until(lambda: shown_words() == ['the second'])
        assert shown_words() == ['the second']
    finally:
        for box in presenter.open_boxes:
            box.close()
        ScopeSession.set_ui_dispatcher(None)


def test_a_shown_box_draws_no_icon_whatever_its_severity(window):
    """A warning, a critical and an offer each open a box with no icon, as Kivy's popups draw none."""
    from PySide6.QtWidgets import QMessageBox

    from _lumascope.modules.exceptions import Remedy, RemedyName

    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    install_ui_dispatcher()
    center = NotificationCenter()
    # A stand-in by design: no remedy is confirmed here, so no session is handed.
    presenter = OutcomePresenter(window, lambda use: None)
    center.add_listener(presenter.listener)

    def shown_titles() -> set[str]:
        return {box.text() for box in presenter.open_boxes if box.isVisible()}

    try:
        center.warning('UI:W', 'A Warning', 'words', solicited=True)
        center.critical('UI:C', 'A Critical', 'words', solicited=True)
        center.warning(
            'UI:O',
            'An Offer',
            'words',
            solicited=True,
            remedy=Remedy(RemedyName.RECOVER_FILE_WRITER, 'Recover', 'Leave it'),
        )
        expected = {'A Warning', 'A Critical', 'An Offer'}
        deadline = time.monotonic() + 5
        while shown_titles() != expected and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert shown_titles() == expected
        drawn = {
            box.text(): box.icon()
            for box in presenter.open_boxes
            if box.icon() != QMessageBox.Icon.NoIcon
        }
        assert drawn == {}
    finally:
        for box in presenter.open_boxes:
            box.close()
        ScopeSession.set_ui_dispatcher(None)


def test_a_notice_the_api_says_interrupts_holds_the_window_with_stop_live_and_one_that_does_not_holds_nothing(
    monkeypatch,
):
    """``Notification.interrupts`` decides the hold, the box heads with ``Notification.heading``.

    A CAUTION notice is a line in the window's notice strip, inside the
    window, and holds nothing: the window behind it takes a press, and its
    Close takes it away. A WARNING notice holds the window: only STOP is
    pressed behind it, a press outside it leaves it open, and once read the
    window is free. Each line and box shows, and its opening and close
    record, the heading with its level, as Kivy's popup records its title.
    """
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QHBoxLayout, QMessageBox, QPushButton, QWidget

    from _lumascope.modules import gui_logger
    from _lumascope.modules.exceptions import (
        DuplicateCaptureFilenamesNotice,
        ExposureAtMaximumNotice,
    )

    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    install_ui_dispatcher()
    # The window's dialog records, as the main window makes them.
    recorder = DialogRecords()
    records: list[tuple[str, str]] = []
    monkeypatch.setattr(gui_logger, 'dialog', lambda title, body: records.append(('open', title)))
    monkeypatch.setattr(
        gui_logger, 'dialog_closed', lambda title: records.append(('closed', title))
    )
    monkeypatch.setattr(
        gui_logger,
        'popup_response',
        lambda title, response: records.append((response, title)),
    )
    pressed: list[str] = []
    window = QWidget()
    stop = QPushButton('STOP')
    other = QPushButton('Capture')
    stop.clicked.connect(lambda: pressed.append('STOP'))
    other.clicked.connect(lambda: pressed.append('Capture'))
    row = QHBoxLayout(window)
    row.addWidget(stop)
    row.addWidget(other)
    modality.keep_live(stop)
    modality.box_layer(window)
    NoticeStrip(window).place(0, 0, 600)
    window.show()
    center = NotificationCenter()
    # A stand-in by design: no remedy is confirmed here, so no session is handed.
    presenter = OutcomePresenter(window, lambda use: None)
    # Heard at every severity, as the Session registers its outcome listener.
    center.add_listener(presenter.listener, min_severity=Severity.DEBUG)

    def shown() -> list:
        return [box for box in presenter.open_boxes if box.isVisible()]

    def pump_until(done) -> None:
        deadline = time.monotonic() + 5
        while not done() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)

    try:
        center.report_outcome(
            ExposureAtMaximumNotice(100.0, 20.0), solicited=True, category='UI:AUTO_GAIN'
        )
        pump_until(lambda: len(shown()) == 1)
        (caution,) = shown()
        assert isinstance(caution, NoticeLine)
        assert not caution.isWindow() and caution.window() is window
        assert caution.heading() == 'Caution: Exposure at the Maximum'
        assert modality.held_by() is None
        QTest.mouseClick(other, Qt.MouseButton.LeftButton)
        assert pressed == ['Capture']
        QTest.mouseClick(caution.close_button, Qt.MouseButton.LeftButton)
        pump_until(lambda: not shown())

        center.report_outcome(
            DuplicateCaptureFilenamesNotice(colliding_steps=2, shared_names=1),
            solicited=False,
            category='UI:LOAD_PROTOCOL',
        )
        pump_until(lambda: len(shown()) == 1)
        (warning,) = shown()
        assert warning.text() == 'Warning: Duplicate Filenames in Protocol'
        assert modality.held_by() is warning
        QTest.mouseClick(other, Qt.MouseButton.LeftButton)
        QTest.mouseClick(stop, Qt.MouseButton.LeftButton)
        assert pressed == ['Capture', 'STOP']
        assert warning.isVisible()
        QTest.mouseClick(warning.button(QMessageBox.StandardButton.Ok), Qt.MouseButton.LeftButton)
        pump_until(lambda: not shown())
        assert modality.held_by() is None
        QTest.mouseClick(other, Qt.MouseButton.LeftButton)
        assert pressed == ['Capture', 'STOP', 'Capture']

        assert records == [
            ('open', 'Caution: Exposure at the Maximum'),
            ('CLOSE', 'Caution: Exposure at the Maximum'),
            ('closed', 'Caution: Exposure at the Maximum'),
            ('open', 'Warning: Duplicate Filenames in Protocol'),
            ('OK', 'Warning: Duplicate Filenames in Protocol'),
            ('closed', 'Warning: Duplicate Filenames in Protocol'),
        ]
    finally:
        from PySide6.QtCore import QEvent

        for box in presenter.open_boxes:
            box.close()
        window.close()
        # A closed box is deleted later, and its close connection holds the
        # presenter, which holds the window. Deleted while this test still holds
        # the window: left to a later test, the box's deletion frees the last
        # hold on its own parent, whose deletion deletes the box again.
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        ScopeSession.set_ui_dispatcher(None)
        recorder.release()


def test_a_held_box_under_another_is_still_replaced_by_its_operations_newer_outcome(window):
    """Both holding the window, the older refusal under a later notice: the newer refusal of the
    older's operation still replaces it, since the hold stops a person's close, not the window's."""
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    install_ui_dispatcher()
    center = NotificationCenter()
    # A stand-in by design: no remedy is confirmed here, so no session is handed.
    presenter = OutcomePresenter(window, lambda use: None)
    center.add_listener(presenter.listener, min_severity=Severity.DEBUG)

    def shown_words() -> set[str]:
        return {box.informativeText() for box in presenter.open_boxes if box.isVisible()}

    def pump_until(done) -> None:
        deadline = time.monotonic() + 5
        while not done() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)

    try:
        center.warning(
            'UI:PROTOCOL_PERIOD', 'Protocol Refused', 'the first', operation_key='k', solicited=True
        )
        center.warning('UI:OTHER', 'Another', 'on top', solicited=True)
        pump_until(lambda: shown_words() == {'the first', 'on top'})
        center.warning(
            'UI:PROTOCOL_PERIOD',
            'Protocol Refused',
            'the second',
            operation_key='k',
            solicited=True,
        )
        pump_until(lambda: shown_words() == {'the second', 'on top'})
        assert shown_words() == {'the second', 'on top'}
    finally:
        for box in presenter.open_boxes:
            box.close()
        ScopeSession.set_ui_dispatcher(None)


def test_a_box_the_person_closed_is_not_reopened_by_an_older_outcome_of_its_operation_arriving_late(
    window,
):
    """A person who closed an operation's newest box does not see an older outcome of it come back
    when that one is delivered late: the newer one still decides, as Kivy's record keeps it."""
    from PySide6.QtWidgets import QMessageBox

    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    install_ui_dispatcher()
    center = NotificationCenter()
    posted = []
    center.add_listener(posted.append)
    # A stand-in by design: no remedy is confirmed here, so no session is handed.
    presenter = OutcomePresenter(window, lambda use: None)

    def shown_words() -> set[str]:
        return {box.informativeText() for box in presenter.open_boxes if box.isVisible()}

    def pump_until(done) -> None:
        deadline = time.monotonic() + 5
        while not done() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)

    try:
        center.warning(
            'UI:PROTOCOL_PERIOD', 'Protocol Refused', 'the older', operation_key='k', solicited=True
        )
        center.warning(
            'UI:PROTOCOL_PERIOD', 'Protocol Refused', 'the newer', operation_key='k', solicited=True
        )
        center.warning('UI:OTHER', 'Another', 'after both', solicited=True)
        older, newer, marker = posted
        assert older.monotonic_s < newer.monotonic_s

        presenter.listener(newer)
        pump_until(lambda: shown_words() == {'the newer'})
        (box,) = presenter.open_boxes
        box.button(QMessageBox.StandardButton.Ok).click()
        pump_until(lambda: not shown_words())
        assert not shown_words()

        # The marker is delivered after the late one, so once it shows the late one has been heard.
        presenter.listener(older)
        presenter.listener(marker)
        pump_until(lambda: 'after both' in shown_words())
        assert shown_words() == {'after both'}
    finally:
        for box in presenter.open_boxes:
            box.close()
        ScopeSession.set_ui_dispatcher(None)


def test_a_caution_line_is_newest_on_top_and_replaced_by_a_newer_outcome_of_its_operation(
    window, monkeypatch
):
    """Two cautions are two lines, the newer on top; a newer caution of the first's operation
    replaces its line in place of adding one, as a newer outcome replaces a box. The
    replacement is no person's response, so it records none."""
    from _lumascope.modules import gui_logger
    from _lumascope.modules.exceptions import ExposureAtMaximumNotice

    responses: list[tuple[str, str]] = []
    monkeypatch.setattr(
        gui_logger, 'popup_response', lambda title, response: responses.append((response, title))
    )

    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    install_ui_dispatcher()
    center = NotificationCenter()
    # A stand-in by design: no remedy is confirmed here, so no session is handed.
    presenter = OutcomePresenter(window, lambda use: None)
    center.add_listener(presenter.listener, min_severity=Severity.DEBUG)
    strip = window.findChild(NoticeStrip)

    def ceilings() -> list[str]:
        """Each line's exposure ceiling, top first."""
        return [line.words().split(' ms ')[0].rsplit(' ', 1)[1] for line in strip.lines()]

    def pump_until(done) -> None:
        deadline = time.monotonic() + 5
        while not done() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)

    def caution(ceiling_ms: float, key: str) -> None:
        center.report_outcome(
            ExposureAtMaximumNotice(ceiling_ms, 20.0),
            solicited=True,
            category='UI:AUTO_GAIN',
            operation_key=key,
        )

    try:
        caution(100.0, 'gain')
        pump_until(lambda: ceilings() == ['100'])
        caution(200.0, 'other')
        pump_until(lambda: ceilings() == ['200', '100'])
        assert ceilings() == ['200', '100']

        caution(300.0, 'gain')
        pump_until(lambda: ceilings() == ['300', '200'])
        assert ceilings() == ['300', '200']
        assert modality.held_by() is None
        assert responses == []
    finally:
        for line in presenter.open_boxes:
            line.close()
        ScopeSession.set_ui_dispatcher(None)


def test_every_notice_line_is_as_tall_as_its_words_need_however_many_are_up(window):
    """A second and a third notice, and a close out of order: every line has the height its words
    need at the strip's width, so none is up with its words cut away."""
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    strip = window.findChild(NoticeStrip)

    def cut() -> dict[str, tuple[int, int]]:
        """Each line shorter than its words need: its height and the height it needs."""
        app.processEvents()
        return {
            line.heading(): (line.height(), line.heightForWidth(line.width()))
            for line in strip.lines()
            if line.height() < line.heightForWidth(line.width())
        }

    strip.add('First', 'A line of words. ' * 4)
    assert cut() == {}
    second = strip.add('Second', 'A line of words. ' * 40)
    assert cut() == {}
    strip.add('Third', 'A line of words. ' * 4)
    assert cut() == {}
    second.close()
    assert [line.heading() for line in strip.lines()] == ['Third', 'First']
    assert cut() == {}


def test_a_notice_lines_heading_and_words_are_shown_as_written_never_as_markup(window):
    """A line's heading and words that look like markup are shown as written, as a box's are."""
    strip = window.findChild(NoticeStrip)
    line = strip.add('<b>Heading</b>', 'saved to <folder> & <i>x</i>')
    try:
        formats = {label.text(): label.textFormat() for label in line.findChildren(QLabel)}
        assert formats == {
            '<b>Heading</b>': Qt.TextFormat.PlainText,
            'saved to <folder> & <i>x</i>': Qt.TextFormat.PlainText,
        }
    finally:
        line.close()
