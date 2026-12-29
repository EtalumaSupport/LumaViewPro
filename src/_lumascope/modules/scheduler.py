# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""Pluggable Scheduler protocol for periodic background work.

Lumascope-side periodic work (metrics logging, recording health
checks, camera-temp logging, future pollers) needs to fire on a
cadence regardless of whether the host process is a Kivy app, a REST
server, a headless soak harness, or a CLI tool.

This module formalizes the previously-informal "pass two callables
matching ``Clock.schedule_interval / Clock.unschedule``" pattern into
a real ``Scheduler`` protocol whose reference implementation is
:class:`ThreadingTimerScheduler` -- plain daemon threads, one timebase
for every host. The API layer deliberately carries NO UI-clock
scheduler: a periodic safety bound armed on a UI loop stops ticking
when the UI freezes, and a single implementation means the GUI,
tests, and headless all exercise the same path. The GUI's Clock stays
in ``ui/`` for display refresh only.

Imports nothing GUI.
"""

from __future__ import annotations

import threading
from typing import Protocol, runtime_checkable
from collections.abc import Callable

from _lumascope.lvp_logger import logger


# A tick callback takes no arguments: every scheduler calls ``cb()``.
# One convention, so no scheduler guesses a callback's signature by
# catching TypeError -- which re-ran a callback whose own TypeError it
# took for the wrong signature, and reported that instead of the error.
TickCallback = Callable[[], None]


@runtime_checkable
class Scheduler(Protocol):
    """Pluggable periodic-task scheduler.

    Implementations let MetricsLogger (and any future Lumascope-side
    periodic work) fire on a cadence without coupling to a specific
    event loop. The protocol is intentionally tiny -- four methods --
    so the surface stays implementable from any host environment.

    All methods are safe to call from any thread. Cancellation must
    be idempotent (canceling an already-canceled handle is a no-op).
    """

    def schedule_interval(self, callback: TickCallback, interval_s: float) -> object:
        """Schedule ``callback`` to fire every ``interval_s`` seconds.

        Returns an opaque handle suitable for ``unschedule(handle)``.
        ``callback`` is called with no arguments.
        """
        ...

    def schedule_once(self, callback: TickCallback, delay_s: float) -> object:
        """Fire ``callback`` once, ``delay_s`` seconds from now, on the scheduler's thread.

        A raising ``callback`` is reported as a raising tick is. Returns
        an opaque handle suitable for ``unschedule(handle)``, which
        cancels it if it has not fired.
        """
        ...

    def unschedule(self, handle: object) -> None:
        """Cancel the schedule represented by ``handle``. Idempotent."""
        ...

    def shutdown(self) -> None:
        """Cancel every schedule this scheduler owns + release resources.

        Idempotent. After ``shutdown()`` the scheduler refuses new
        ``schedule_interval`` and ``schedule_once`` calls.
        """
        ...


class _PeriodicTimer:
    """Internal: one schedule, on one daemon thread that waits out the interval between its callbacks.

    The thread lives as long as the schedule. A thread started for each
    callback is held up while Windows loads a library, over a second for a
    large one, though every running thread goes on: the callback is late by
    that much, and a heartbeat reads its own lateness as a process that
    stopped.
    """

    def __init__(
        self,
        callback: TickCallback,
        interval_s: float,
        on_error: Callable[[BaseException], None] | None = None,
        name: str = 'PeriodicTimer',
    ):
        self._callback = callback
        self._interval_s = interval_s
        self._on_error = on_error
        self._name = name
        self._canceled = threading.Event()

    def _run(self) -> None:
        while not self._canceled.wait(self._interval_s):
            try:
                self._callback()
            except Exception as e:
                if self._on_error is not None:
                    try:
                        self._on_error(e)
                    except Exception:
                        # An error handler that itself throws must not replace
                        # the error it was handed, nor end the schedule -- but
                        # discarding it hid a broken on_error completely, so
                        # the original failure and the handler's both vanished.
                        logger.exception(
                            f'[Scheduler ] on_error callback failed while handling: {e}'
                        )

    def start(self) -> _PeriodicTimer:
        threading.Thread(target=self._run, name=self._name, daemon=True).start()
        return self  # Returning self so the scheduler can use it as the handle.

    def cancel(self) -> None:
        self._canceled.set()


class ThreadingTimerScheduler:
    """Scheduler implementation backed by plain daemon threads.

    Used by REST API, headless soak harness, CLI tools -- any
    environment without a Kivy Clock. Each schedule gets its own daemon
    timer thread, which runs every callback of it, the interval waited
    out after each. Daemon threading is intentional: an unexpected
    interpreter exit must not hang on a pending timer.

    Safe to construct from any thread. Callbacks fire on the timer
    thread, NOT on the calling thread -- callbacks that need to
    serialize with other work should use their own lock.
    """

    def __init__(
        self,
        name_prefix: str = 'LVP-MetricsTimer',
        on_callback_error: Callable[[BaseException], None] | None = None,
    ):
        """Initialize.

        Args:
            name_prefix: Thread-name prefix for daemon timers; helps
                ``threading.enumerate()`` / debugger output identify
                the source.
            on_callback_error: Optional hook called with the exception
                when a callback raises. Default behavior is to swallow
                the exception silently (matches Kivy's Clock behavior
                for unhandled exceptions in scheduled callbacks).
        """
        self._name_prefix = name_prefix
        self._on_callback_error = on_callback_error
        self._timers: list[_PeriodicTimer] = []
        self._closed = False
        self._lock = threading.Lock()
        self._next_id = 0

    def schedule_interval(self, callback: TickCallback, interval_s: float) -> _PeriodicTimer:
        if self._closed:
            raise RuntimeError('ThreadingTimerScheduler is shutdown; refusing new schedule')
        timer = self._timer(callback, interval_s)
        timer.start()
        return timer

    def schedule_once(self, callback: TickCallback, delay_s: float) -> _PeriodicTimer:
        if self._closed:
            raise RuntimeError('ThreadingTimerScheduler is shutdown; refusing new schedule')

        # The timer cancels itself before the callback runs, so it does not
        # fire again whether the callback returns or raises, and a raise still
        # reaches the timer's own error report.
        def _once() -> None:
            self.unschedule(timer)
            callback()

        timer = self._timer(_once, delay_s)
        timer.start()
        return timer

    def _timer(self, callback: TickCallback, interval_s: float) -> _PeriodicTimer:
        """A named, tracked timer for ``callback``, not yet started."""
        with self._lock:
            self._next_id += 1
            tid = self._next_id
        timer = _PeriodicTimer(
            callback=callback,
            interval_s=interval_s,
            on_error=self._on_callback_error,
            name=f'{self._name_prefix}-{tid}',
        )
        with self._lock:
            self._timers.append(timer)
        return timer

    def unschedule(self, handle):
        if handle is None:
            return
        if not isinstance(handle, _PeriodicTimer):
            return
        handle.cancel()
        with self._lock:
            try:
                self._timers.remove(handle)
            except ValueError:
                pass

    def shutdown(self):
        with self._lock:
            timers = list(self._timers)
            self._timers.clear()
            self._closed = True
        for t in timers:
            try:
                t.cancel()
            except Exception:
                pass
