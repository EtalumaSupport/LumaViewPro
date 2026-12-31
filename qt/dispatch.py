# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt GUI's UI thread: the process's UI dispatcher, its input count, a Scheduler on the Qt clock, the loop's one exception handler, and the hold reporter.

The dispatcher is what ``ScopeSession.set_ui_dispatcher`` takes: a function
``schedule(func, timeout)`` that runs ``func(dt)`` on the Qt main thread,
and that thread. Every lane's completion, run delivery and listener post
goes through LVP's own ordered queue (``_lumascope.modules.ui_queue``); the
queue hands this dispatcher one drain at a time, so the Qt side only moves a
callable across threads. A queued signal does that: emitted from any
thread, its slot runs on the thread its receiver lives on, in post order.

The input count is the dispatcher's ``input_count``, the Qt form of Kivy's
frame count: each mouse press and key press is one input, counted once, where
the window system hands it to a window (``isWindowType()``); the widgets the
same press then reaches, and its release, are the same input. A press away
from the control that has the keyboard takes it from that control first, so a
key pressed next moves no slider and changes no choice the person has left; a
line edit commits inside that input, as Kivy's touch does, and a button
pressed off a refused edit knows of the refusal
(``gui_request.refused_in_this_input``). A close
request is an input too (``advance_input``): it is no press when it comes from
the title bar or the keyboard's quit.

The scheduler is the ``Scheduler`` protocol on Qt timers, for the GUI's own
periodic display refresh (a status line, a readout). The session keeps its
own threading-timer scheduler for every API-side periodic job: a safety
bound on the UI clock would stop ticking when the window freezes, so this
one is never handed to the session.

A raise out of any slot, delivery or tick reaches ``sys.excepthook``:
PySide6 hands it there and the event loop goes on. ``LoopExceptionHandler``
is that hook, the Qt host's one handler for what no call caught, the policy
the Kivy host's main-loop handler holds: before the start has finished a
raise is a start that failed and ends the application through the crash
hook, kept so the launch can tell the person why; after it, LVP's own raise
is reported unasked and the window stays up.
"""

from __future__ import annotations

import datetime
import logging
import sys
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import QCoreApplication, QEvent, QObject, Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import QApplication, QLineEdit

from _lumascope.modules import wall_time
from _lumascope.modules.scheduler import TickCallback
from _lumascope.modules.ui_queue import UiDispatcher
from qt import modality

if TYPE_CHECKING:
    from _lumascope.modules.scope_session import ScopeSession

logger = logging.getLogger('LVP.qt.dispatch')

# How often the UI thread looks at its own gap, and the gap it reports; the
# Kivy host's figures, so the two hosts' logs read alike.
UI_HOLD_TICK_S = 0.25
UI_HOLD_REPORT_S = 1.0


class LoopExceptionHandler:
    """``sys.excepthook`` for the Qt host: what no call caught, once the loop runs.

    Installed by the host after the program's logging has started, over the
    crash hook that start installed; ``started`` is set as the start's last
    step. Before it, and for anything not an ``Exception`` at any time, the
    crash hook records the raise and the application ends. After it, the
    raise is reported unasked under ``UI:UNCAUGHT`` and the loop goes on.

    ``start_failure`` is the first ``Exception`` that ended the start, the
    one the person is told; None while there is none.
    """

    def __init__(self) -> None:
        self.started = False
        self.start_failure: Exception | None = None
        self._crash_hook = sys.excepthook

    def install(self) -> None:
        sys.excepthook = self

    def uninstall(self) -> None:
        """Give ``sys.excepthook`` back to the crash hook, once the loop has ended.

        A box shown after the loop runs a loop of its own, which this
        handler's exit would end before the box was read.
        """
        sys.excepthook = self._crash_hook

    def __call__(self, kind, value, traceback) -> None:
        if self.started and isinstance(value, Exception):
            from _lumascope.modules.scope_session import ScopeSession

            ScopeSession.report_uncaught(value)
            return
        if self.start_failure is None and isinstance(value, Exception):
            self.start_failure = value
        self._crash_hook(kind, value, traceback)
        app = QCoreApplication.instance()
        if app is not None:
            app.exit(1)


class _Deliverer(QObject):
    """Moves a callable onto the thread this object lives on, the Qt main thread.

    Built on the main thread, before the session, and kept for the process.
    """

    _posted = Signal(object, float, float)

    def __init__(self) -> None:
        super().__init__()
        # Queued even from the main thread itself, so a post made inside a
        # delivery runs after it, never inside it.
        self._posted.connect(self._deliver, Qt.ConnectionType.QueuedConnection)

    def schedule(self, func: Callable[[float], object], timeout: float) -> None:
        """Run ``func(dt)`` on the main thread, ``timeout`` seconds from now; from any thread.

        ``dt`` is the seconds from the post to the call.
        """
        self._posted.emit(func, float(timeout), time.monotonic())

    @Slot(object, float, float)
    def _deliver(self, func: Callable[[float], object], timeout: float, posted: float) -> None:
        if timeout > 0:
            QTimer.singleShot(int(timeout * 1000), self, lambda: func(time.monotonic() - posted))
            return
        # The queue's drain re-raises an entry's raise after putting the
        # entries behind it back, and asks its next drain; the raise goes on
        # to the loop's handler.
        func(time.monotonic() - posted)


_deliverer: _Deliverer | None = None


class _InputCount(QObject):
    """The application's event filter that counts a person's inputs; built on the main thread, kept for the process."""

    _PRESSES = (QEvent.Type.MouseButtonPress, QEvent.Type.KeyPress)

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def advance(self) -> None:
        self.count += 1

    def eventFilter(self, receiver: QObject, event: QEvent) -> bool:
        kind = event.type()
        if kind in self._PRESSES and receiver.isWindowType():
            self.count += 1
            if kind == QEvent.Type.MouseButtonPress:
                self._take_the_keyboard(receiver, event)
        return False

    @staticmethod
    def _take_the_keyboard(window: QObject, event: QEvent) -> None:
        """Take the keyboard from the control the press leaves; one pressed itself keeps it only if a click gives it."""
        # That control and the widget pressed, found in the window the press was
        # handed to, at the press's own position there: never re-derived from
        # the screen or from which window is active.
        top = next(
            (top for top in QApplication.topLevelWidgets() if top.windowHandle() is window), None
        )
        if top is None:
            return
        focused = top.focusWidget()
        if focused is None:
            return
        pressed = top.childAt(event.position().toPoint()) or top
        if (pressed is focused or focused.isAncestorOf(pressed)) and (
            focused.focusPolicy() & Qt.FocusPolicy.ClickFocus
        ):
            return
        if isinstance(focused, QLineEdit):
            leave_field(focused)
        else:
            focused.clearFocus()
        box = modality.held_by()
        if box is not None and box.isAncestorOf(focused):
            # The box holding the window keeps the keyboard, so Escape still closes it.
            box.setFocus(Qt.FocusReason.MouseFocusReason)


def leave_field(field: QLineEdit) -> None:
    """Take the focus from ``field``, so what was typed there commits, as leaving a Kivy box does.

    In the active window Qt's focus-out emits ``editingFinished``. A window
    that is not active (a quit from the Dock while another application is in
    front) keeps its focus widget but gets no focus-out from Qt: a value typed
    there is committed as the focus-out would commit it. Kivy's focus is the
    application's own, whichever window is active.
    """
    had_focus = field.hasFocus()
    field.clearFocus()
    if not had_focus and field.isModified():
        field.editingFinished.emit()


_input_count: _InputCount | None = None


def advance_input() -> None:
    """Count an input that is no press (a close request); on the main thread, after ``install_ui_dispatcher``."""
    if _input_count is None:
        raise RuntimeError('advance_input runs after install_ui_dispatcher')
    _input_count.advance()


def install_ui_dispatcher() -> UiDispatcher:
    """Make the Qt main thread the process's UI thread, counting its inputs; on that thread, after the QApplication, before the session is built.

    Returns:
        The dispatcher given to ``ScopeSession.set_ui_dispatcher``.
    """
    from _lumascope.modules.scope_session import ScopeSession

    global _deliverer, _input_count
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError('install_ui_dispatcher runs on the Qt main thread')
    if _deliverer is None:
        _deliverer = _Deliverer()
    if _input_count is None:
        _input_count = _InputCount()
        QApplication.instance().installEventFilter(_input_count)
    counter = _input_count
    dispatcher = UiDispatcher(
        schedule=_deliverer.schedule,
        thread=threading.main_thread(),
        input_count=lambda: counter.count,
    )
    ScopeSession.set_ui_dispatcher(dispatcher)
    return dispatcher


class _Schedule:
    """One schedule of a ``QtScheduler``: the handle its caller holds."""

    def __init__(self, callback: TickCallback, interval_s: float, *, once: bool):
        self.callback = callback
        self.interval_s = interval_s
        self.once = once
        self.canceled = False
        self.timer: QTimer | None = None


class QtScheduler(QObject):
    """The ``Scheduler`` protocol on Qt timers: every tick runs on the Qt main thread.

    Safe to call from any thread: a schedule made off the main thread is
    armed there by a queued signal. A tick's raise goes to the loop's
    handler, and an interval's timer keeps running, so a readout that fails
    once is told and drawn again at its next tick.
    """

    _arm = Signal(object)
    _disarm = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._schedules: set[_Schedule] = set()
        self._closed = False
        self._arm.connect(self._arm_here, Qt.ConnectionType.QueuedConnection)
        self._disarm.connect(self._disarm_here, Qt.ConnectionType.QueuedConnection)

    def schedule_interval(self, callback: TickCallback, interval_s: float) -> _Schedule:
        return self._add(callback, interval_s, once=False)

    def schedule_once(self, callback: TickCallback, delay_s: float) -> _Schedule:
        return self._add(callback, delay_s, once=True)

    def unschedule(self, handle: object) -> None:
        if not isinstance(handle, _Schedule):
            return
        with self._lock:
            if handle.canceled:
                return
            handle.canceled = True
            self._schedules.discard(handle)
        self._disarm.emit(handle)

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            schedules, self._schedules = self._schedules, set()
        for handle in schedules:
            handle.canceled = True
            self._disarm.emit(handle)

    def _add(self, callback: TickCallback, interval_s: float, *, once: bool) -> _Schedule:
        handle = _Schedule(callback, interval_s, once=once)
        with self._lock:
            if self._closed:
                raise RuntimeError('QtScheduler is shut down; refusing a new schedule')
            self._schedules.add(handle)
        self._arm.emit(handle)
        return handle

    @Slot(object)
    def _arm_here(self, handle: _Schedule) -> None:
        if handle.canceled:
            return
        timer = QTimer(self)
        timer.setSingleShot(handle.once)
        timer.setInterval(max(0, int(handle.interval_s * 1000)))
        timer.timeout.connect(lambda: self._tick(handle))
        handle.timer = timer
        timer.start()

    @Slot(object)
    def _disarm_here(self, handle: _Schedule) -> None:
        timer, handle.timer = handle.timer, None
        if timer is not None:
            timer.stop()
            timer.deleteLater()

    def _tick(self, handle: _Schedule) -> None:
        if handle.canceled:
            return
        if handle.once:
            self.unschedule(handle)
        handle.callback()


class UiHoldWatch(QObject):
    """Say once, on its return, that the Qt main thread was held past ``UI_HOLD_REPORT_S``.

    A timer every ``UI_HOLD_TICK_S`` measures the gap since its last tick;
    a gap past the threshold is the thread's hold, less any stretch in which
    no thread of the process ran (the session's heartbeat), the Kivy host's
    ``report_ui_thread_hold`` line in the same words.
    """

    def __init__(self) -> None:
        super().__init__()
        self._session: ScopeSession | None = None
        self._last = time.monotonic()
        self._timer = QTimer(self)
        self._timer.setInterval(int(UI_HOLD_TICK_S * 1000))
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    def set_session(self, session: ScopeSession | None) -> None:
        """Take the session's heartbeat into account from now; None before it exists."""
        self._session = session

    def stop(self) -> None:
        self._timer.stop()

    def _tick(self) -> None:
        now = time.monotonic()
        gap, self._last = now - self._last, now
        if gap <= UI_HOLD_REPORT_S:
            return
        stopped_s = 0.0
        if self._session is not None:
            stopped_s = self._session.metrics_logger.stopped_within(now - gap, now)
        if gap - stopped_s <= UI_HOLD_REPORT_S:
            return
        ended = wall_time.now()
        began = ended - datetime.timedelta(seconds=gap)
        stopped = f'; for {stopped_s:.1f} s of it no LVP thread ran' if stopped_s else ''
        logger.warning(
            f'[UI        ] The UI thread was held {gap - stopped_s:.1f} s, '
            f'{began.time().isoformat(timespec="milliseconds")} - '
            f'{ended.time().isoformat(timespec="milliseconds")}{stopped}'
        )
