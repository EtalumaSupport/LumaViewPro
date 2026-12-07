# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's outcome boxes: a later outcome of the same operation replaces the box still open for it.

Pins ``qt.notifications.OutcomePresenter`` as a listener of a real
``NotificationCenter``, its posts delivered through the Qt UI dispatcher.
No window: the offscreen platform carries the boxes.
"""

import concurrent.futures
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
    presenter = OutcomePresenter(concurrent.futures.Future())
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
