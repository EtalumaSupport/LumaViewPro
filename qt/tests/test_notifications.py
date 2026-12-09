# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's outcome boxes: a later outcome of the same operation replaces the box still open for it.

Pins ``qt.notifications.OutcomePresenter`` as a listener of a real
``NotificationCenter``, its posts delivered through the Qt UI dispatcher.
No window: the offscreen platform carries the boxes.
"""

import time

from PySide6.QtWidgets import QApplication

from _lumascope.modules.notification_center import NotificationCenter
from _lumascope.modules.scope_session import ScopeSession
from qt.dispatch import install_ui_dispatcher
from qt.notifications import OutcomePresenter


def test_a_second_refusal_of_one_operation_replaces_the_open_box_with_its_own():
    """A person refused twice, the first box still up, sees one box: the second refusal's."""
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    install_ui_dispatcher()
    center = NotificationCenter()
    # A stand-in by design: no remedy is confirmed here, so no session is handed.
    presenter = OutcomePresenter(lambda use: None)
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


def test_a_shown_box_draws_no_icon_whatever_its_severity():
    """A warning, a critical and an offer each open a box with no icon, as Kivy's popups draw none."""
    from PySide6.QtWidgets import QMessageBox

    from _lumascope.modules.exceptions import Remedy, RemedyName

    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    install_ui_dispatcher()
    center = NotificationCenter()
    # A stand-in by design: no remedy is confirmed here, so no session is handed.
    presenter = OutcomePresenter(lambda use: None)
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
