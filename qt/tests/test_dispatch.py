# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt UI dispatcher: what LVP's UI queue posts from any thread runs on the Qt main thread, in post order.

Pins ``ScopeSession.set_ui_dispatcher``'s contract as the Qt dispatcher
meets it, through ``ui_queue.schedule_ui`` and ``schedule_ui_latest``, the
surface every lane and listener posts through. No window: the offscreen
platform carries the event loop.
"""

import logging
import sys
import threading
import time
from types import SimpleNamespace

from PySide6.QtCore import QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from _lumascope.modules import ui_queue
from _lumascope.modules.scope_session import ScopeSession
from qt.dispatch import (
    UI_HOLD_REPORT_S,
    UI_HOLD_TICK_S,
    LoopExceptionHandler,
    UiHoldWatch,
    install_ui_dispatcher,
)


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


def _held_lines(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == 'LVP.qt.dispatch' and 'The UI thread was held' in r.getMessage()
    ]


def test_a_ui_thread_held_past_a_second_is_said_once_less_the_stretch_no_thread_ran(caplog):
    """Pins ``UiHoldWatch``: a hold of the main thread past ``UI_HOLD_REPORT_S`` is logged once, on its return.

    The warning line is the watch's product, read as such. A hold the
    session's heartbeat says no thread of the process ran through (the host
    slept, the process was stopped) is not the UI thread's and says nothing.
    """
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    caplog.set_level(logging.WARNING, logger='LVP.qt.dispatch')
    watch = UiHoldWatch()
    try:
        time.sleep(UI_HOLD_REPORT_S + 0.5)
        QTest.qWait(int(UI_HOLD_TICK_S * 1000) + 200)
        held = _held_lines(caplog)
        assert len(held) == 1, held

        caplog.clear()

        # A stand-in by design: the session's heartbeat is the watch's
        # collaborator, and a stretch in which no thread of the process ran
        # is a stall no test can cause; here it covers the whole gap.
        watch.set_session(
            SimpleNamespace(
                metrics_logger=SimpleNamespace(stopped_within=lambda began, ended: ended - began)
            )
        )
        time.sleep(UI_HOLD_REPORT_S + 0.5)
        QTest.qWait(int(UI_HOLD_TICK_S * 1000) + 200)
        assert _held_lines(caplog) == []
    finally:
        watch.stop()
        watch.deleteLater()
        app.processEvents()


def test_after_the_start_a_raise_no_call_caught_is_reported_and_an_exit_request_still_ends_it(
    monkeypatch,
):
    """Pins ``LoopExceptionHandler`` once ``started``: an ``Exception`` is reported unasked under ``UI:UNCAUGHT``, once, and the window stays up.

    Anything not an ``Exception`` (an exit request, a ``KeyboardInterrupt``)
    still goes to the crash hook, which ends the application, and is not
    reported. The crash hook is the handler's to call, not this test's to
    run: it ends the process.
    """
    from _lumascope.modules.notification_center import Severity, notifications

    crashed: list[type] = []
    # A stand-in by design: the crash hook ends the process; the subject is the handler's routing.
    monkeypatch.setattr(sys, 'excepthook', lambda kind, value, traceback: crashed.append(kind))
    handler = LoopExceptionHandler()
    handler.started = True
    heard = []

    def hear(notification) -> None:
        heard.append(notification)

    notifications.add_listener(hear, min_severity=Severity.DEBUG)
    try:
        try:
            raise ValueError('a slot bug')
        except ValueError as escaped:
            handler(type(escaped), escaped, escaped.__traceback__)
        assert [(n.category, n.solicited) for n in heard] == [('UI:UNCAUGHT', False)]
        assert crashed == []

        heard.clear()
        interrupt = KeyboardInterrupt()
        handler(KeyboardInterrupt, interrupt, None)
        assert crashed == [KeyboardInterrupt]
        assert heard == []
    finally:
        notifications.remove_listener(hear)
