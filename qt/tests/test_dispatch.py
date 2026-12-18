# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt UI dispatcher: what LVP's UI queue posts from any thread runs on the Qt main thread, in post order.

Pins ``ScopeSession.set_ui_dispatcher``'s contract as the Qt dispatcher
meets it, through ``ui_queue.schedule_ui`` and ``schedule_ui_latest``, the
surface every lane and listener posts through. No window: the offscreen
platform carries the event loop.
"""

import threading

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from _lumascope.modules import ui_queue
from _lumascope.modules.scope_session import ScopeSession
from qt.dispatch import install_ui_dispatcher


def test_posts_from_another_thread_run_on_the_main_thread_in_order_with_a_state_shown_once():
    # The platform is named on the application's command line, not in the
    # environment, which the windows other tests start would inherit.
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    install_ui_dispatcher()
    ran: list[tuple[str, bool]] = []
    main = threading.main_thread()

    def record(name):
        return lambda dt: ran.append((name, threading.current_thread() is main))

    def post_from_a_worker():
        ui_queue.schedule_ui(record('first'))
        ui_queue.schedule_ui_latest(('test', 'state'), record('stale state'))
        ui_queue.schedule_ui(record('second'))
        ui_queue.schedule_ui_latest(('test', 'state'), record('newest state'))
        ui_queue.schedule_ui(lambda dt: app.quit())

    try:
        worker = threading.Thread(target=post_from_a_worker)
        # A bound, so a dispatcher that delivers nothing fails rather than hangs.
        QTimer.singleShot(5000, app.quit)
        QTimer.singleShot(0, worker.start)
        app.exec()
        worker.join()
        assert ran == [('first', True), ('second', True), ('newest state', True)]
    finally:
        ScopeSession.set_ui_dispatcher(None)
