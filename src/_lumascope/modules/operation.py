# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An operation the API started, as the caller holds it: one kind of handle for every one.

An ``Operation`` is a ``concurrent.futures.Future``, so ``result``,
``exception``, ``done``, ``add_done_callback``, ``concurrent.futures.wait``
and ``asyncio.wrap_future`` behave as a Future's do. What it adds:

- It is running from construction: the operation is under way by the time
  the caller holds it, so ``cancel()`` is False and only its producer
  settles it: a holder's ``set_result`` or ``set_exception`` is refused
  (``OperationSettleRefusedError``), and a producer settles through the base
  class, ``concurrent.futures.Future.set_result(op, value)``.
- Its done-callbacks run on one callback thread, one at a time in the order
  their operations settled -- never on the thread that settled it (the
  motion monitor, a lane, a run's thread), so a callback may itself wait on
  any operation without holding the producer that would settle it.
- ``stop()`` stops the operation's work while it is under way, and does
  nothing once it is done or when the operation has no stop. A request's
  operation (``ScopeSession.start_request``) is done when its call
  returns, and its ``stop()`` goes on reaching the work that call started.
- ``progress()`` answers where it has got, for an operation that keeps a
  progress record (a run's ``RunProgress``); None for one that does not.
- ``files`` is a run's second operation, done once its files are written;
  None on every other operation.
- A producer whose end is a delivery (a run's ``run_ended``) settles it
  through ``settling(op, ...)``: inside that delivery, the delivering thread's
  ``result()``, ``exception()`` and ``done()`` answer at once, while every
  other observer sees it done only once the delivery has returned.
- A ``result()`` or ``exception()`` on the UI thread for an operation not
  yet done is refused (``BlockingCallRefusedError``, ``'wait_on_ui_thread'``),
  and on the motion monitor's thread, which ends every move and calls the
  position and turret listeners, ``'wait_on_motion_monitor'``. A waiting
  form, which starts an operation and then waits on it, is refused the same
  way before it starts (``refuse_waiting_on_this_thread``).
"""

import concurrent.futures
import contextlib
import functools
import queue
import threading
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

from _lumascope.lvp_logger import logger
from _lumascope.modules import ui_queue
from _lumascope.modules.activity_claim import started_in_control
from _lumascope.modules.api_surface import api, api_fields
from _lumascope.modules.exceptions import (
    BlockingCallRefusedError,
    OperationSettleRefusedError,
    OperationWaitExpiredError,
)
from _lumascope.modules.finite_number import refuse_unless_wait_s

if TYPE_CHECKING:
    from _lumascope.modules.sequenced_capture_runner import RunFiles, RunProgress


class _CallbackThread:
    """The one thread every operation's done-callbacks run on, started on first use."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queue: queue.SimpleQueue | None = None
        self._thread: threading.Thread | None = None

    def hand(self, callback: Callable[['Operation'], object], op: 'Operation') -> None:
        with self._lock:
            if self._thread is None:
                self._queue = queue.SimpleQueue()
                self._thread = threading.Thread(
                    target=self._serve, args=(self._queue,), name='operation_callbacks', daemon=True
                )
                self._thread.start()
            self._queue.put((callback, op))

    @staticmethod
    def _serve(handed: queue.SimpleQueue) -> None:
        from _lumascope.modules.notification_center import notifications

        for callback, op in iter(handed.get, None):
            # A callback is the caller's code and nobody waits on it here,
            # so its raise is reported, as a raising UI callback is.
            notifications.reported(functools.partial(callback, op), category='Operation')

    def join(self, timeout_s: float) -> None:
        """Run every callback handed so far, then end the thread; the next hand starts another.

        Waits at most *timeout_s*: a callback is the caller's code, and one
        that does not return -- or that waits on the close that is joining
        it -- keeps its thread past the bound, logged, rather than holding
        the close.
        """
        with self._lock:
            thread, handed = self._thread, self._queue
            self._thread = self._queue = None
        if thread is None:
            return
        handed.put(None)
        # Called from a callback (a session closed by its own done-callback),
        # the thread ends once that callback returns; it cannot wait for itself.
        if thread is threading.current_thread():
            return
        thread.join(timeout=timeout_s)
        if thread.is_alive():
            logger.warning(
                f'[Operation] a done-callback was still running {timeout_s:g} s into the '
                'close; its thread is left to finish it'
            )


_callbacks = _CallbackThread()


# As a lane's worker join is bounded: long enough for any callback that
# returns, short enough that one that never does cannot hold the close.
_JOIN_S = 5.0


def join_callback_thread() -> None:
    """Run every done-callback handed so far, then end the callback thread.

    A session's shutdown calls it, after the hardware teardown that may
    settle operations of its own.
    """
    _callbacks.join(_JOIN_S)


# Set on the motion monitor's thread, by that thread as it starts.
_motion_monitor = threading.local()


def this_thread_is_the_motion_monitor() -> None:
    """Mark the calling thread as the one that ends every move, so no wait is made on it."""
    _motion_monitor.here = True


def refuse_waiting_on_this_thread(member: str) -> None:
    """Refuse a wait on a thread that must not wait, before anything is started.

    Those are the UI thread, which draws the window, and the motion
    monitor's, which calls the position and turret listeners and is the only
    one that ends a move: a wait for a move made there waits for itself.

    A waiting form calls it first: refused only at its wait, the caller
    would be told "refused" while the operation it had already started
    went on.

    Raises:
        BlockingCallRefusedError: ``'wait_on_ui_thread'``, this is the UI
            thread; ``'wait_on_motion_monitor'``, the motion monitor's.
    """
    if threading.current_thread() is ui_queue.ui_thread():
        raise BlockingCallRefusedError('wait_on_ui_thread', member)
    if getattr(_motion_monitor, 'here', False):
        raise BlockingCallRefusedError('wait_on_motion_monitor', member)


@api_fields('files')
class Operation[T](concurrent.futures.Future[T]):
    """One operation in flight: its outcome, its done-callbacks, its stop and its progress.

    ``T`` is what ``result()`` returns once it is done: each member that
    starts one says it (``Operation[RunOutcome]`` for a run,
    ``Operation[None]`` for a move).

    A REST client holds one as a job: ``GET /api/v1/jobs/{id}`` reads it,
    ``POST /api/v1/jobs/{id}/stop`` is its ``stop()``, and the job's
    ``progress`` is its ``progress()``, or, for a member that takes
    ``on_progress``, what it last reported there (the REST guide's Jobs).

    Attributes:
        files: A run's files, as their own operation: done once the run's
            images are on disk or given up on, its hyperstack build (when it
            has one) has ended and its ``files_written`` has been delivered,
            with the run's ``RunFiles``. None on every other operation.
    """

    files: 'Operation[RunFiles] | None'

    def __init__(
        self,
        *,
        stop: Callable[[], object] | None = None,
        progress: 'Callable[[], RunProgress] | None' = None,
        files: 'Operation[RunFiles] | None' = None,
        stops_after_done: bool = False,
    ) -> None:
        super().__init__()
        self.set_running_or_notify_cancel()
        self._stop = stop
        # A request's: done when its call returns, while the work the call
        # started, which its stop reaches, goes on.
        self._stops_after_done = stops_after_done
        self._progress = progress
        self.files = files
        # Set only while a producer delivers this operation's end on one
        # thread: that thread and the outcome it is delivering.
        self._own: tuple[threading.Thread, object, BaseException | None] | None = None
        # Made in a control session -- on its holder's call, or on a lane
        # running the holder's work -- it keeps that session from going
        # silent until it is done.
        started_in_control(self)

    @api(is_stop=True)
    def stop(self) -> None:
        """Stop this operation's work; only asks, and the operation ends on its own.

        It ends all of that work, what has not begun included, and withholds
        nothing else asked for: a caller that stops its own move can move
        again at once. A stop that reaches the board halts every axis, so
        another move under way then ends stopped too.

        Does nothing once the operation is done, or once its work has ended
        and it is still telling its listeners, or when it has no stop (a
        still): a stop that arrives late never touches another operation.
        A request's operation (``ScopeSession.start_request``) is the one
        exception: it is done when its call returns, and its stop is the stop
        of the operation that call started, before and after that, which
        keeps the rule for itself.

        Raises:
            HardwareCommandRefusedError: a move's or a home's stop:
                ``'not_connected'`` or ``'axis_absent'``, no motor controller;
                ``'home_not_stoppable'``, a home drives on a board that cannot
                stop one. A run's and a recording's stop raise nothing.
            MotorStopFailedError: a move's or a home's STOP was not taken by
                the board, so the stage may still be moving.
        """
        if self._stop is None or (super().done() and not self._stops_after_done):
            return
        self._stop()

    @api(reads=True)
    def progress(self) -> 'RunProgress | None':
        """Where this operation has got, read now; None for one that keeps no progress record.

        Raises:
            Nothing.
        """
        return None if self._progress is None else self._progress()

    @classmethod
    def following[R](
        cls,
        waiter: 'concurrent.futures.Future[R]',
        *,
        stop: Callable[[], object] | None = None,
        first: Callable[[], object] | None = None,
    ) -> 'Operation[R]':
        """The operation a lane task's *waiter* settles: done with its outcome, once *first()* has run.

        For a producer whose task holds something it releases when the task
        ends: *first* runs on the thread that settles *waiter*, before this
        operation is done, so whoever reads the outcome finds it let go. A
        done-callback on the operation itself would run that release on the
        callback thread, after a waiting caller was already told.
        """
        op = cls(stop=stop)

        def settle(settled: concurrent.futures.Future) -> None:
            try:
                if first is not None:
                    first()
            finally:
                exception = settled.exception()
                if exception is None:
                    concurrent.futures.Future.set_result(op, settled.result())
                else:
                    concurrent.futures.Future.set_exception(op, exception)

        waiter.add_done_callback(settle)
        return op

    @classmethod
    def all_of[R](cls, operations: 'tuple[Operation, ...]', *, result: R = None) -> 'Operation[R]':
        """One operation for several started together: done once every one is, raising the first one's raise.

        Its ``result()`` is *result*, None unless the producer states what
        the operations together did (a plate move to the nearest point gives
        the point it went to). ``stop()`` stops each one still under way.
        With none, it is done at once. Once done it holds none of the
        operations it joined.
        """
        # Let go of once the join settles. A settled Future keeps its
        # done-callbacks, so each joined operation keeps ``one_ended`` and,
        # through it, this join. Were the operations held after settling, an
        # operation joined again into a later join would keep every
        # operation before it reachable from the newest.
        held = [operations]

        def stop() -> None:
            for op in held[0]:
                op.stop()

        joined = cls(stop=stop)
        if not operations:
            concurrent.futures.Future.set_result(joined, result)
            return joined
        lock = threading.Lock()
        left = [len(operations)]

        def one_ended(_op: concurrent.futures.Future) -> None:
            with lock:
                left[0] -= 1
                if left[0]:
                    return
            settled, held[0] = held[0], ()
            raised = next((op.exception() for op in settled if op.exception() is not None), None)
            if raised is None:
                concurrent.futures.Future.set_result(joined, result)
            else:
                concurrent.futures.Future.set_exception(joined, raised)

        # Counted on each settling thread, not the callback thread: a
        # done-callback that waits on the joined operation would otherwise
        # hold the one thread its count needs.
        for op in operations:
            concurrent.futures.Future.add_done_callback(op, one_ended)
        return joined

    def set_result(self, result: object) -> None:
        """Refused: only the operation's producer settles it, through the base class.

        Raises:
            OperationSettleRefusedError: ``'settled_by_its_producer'``, always.
        """
        raise OperationSettleRefusedError('Operation.set_result')

    def set_exception(self, exception: BaseException | None) -> None:
        """Refused: only the operation's producer settles it, through the base class.

        Raises:
            OperationSettleRefusedError: ``'settled_by_its_producer'``, always.
        """
        raise OperationSettleRefusedError('Operation.set_exception')

    @api(in_process=True)
    def add_done_callback(self, fn: Callable[['Operation'], object]) -> None:
        """Run ``fn(self)`` on the callback thread once this operation is done.

        Every operation's callbacks run on that one thread, one at a time in
        the order their operations settled; a callback's raise is reported,
        not raised to anyone.

        Args:
            fn: Called with this operation once it is done.

        Raises:
            Nothing.
        """
        super().add_done_callback(lambda op: _callbacks.hand(fn, op))

    @api(in_process=True)
    def done(self) -> bool:
        """Whether this operation is done: its outcome is set and every observer may read it.

        Raises:
            Nothing.
        """
        if self._delivering_here() is not None:
            return True
        return super().done()

    @api(in_process=True)
    def result(self, timeout: float | None = None) -> T:
        """What the operation ended with, waiting up to ``timeout`` for it; the Future's ``result``.

        An operation that ended in a raise raises it here: the entry of the
        member that started it names what it can raise. A run that failed or
        was stopped raises nothing: its ``RunOutcome`` says how it ended, as
        a stopped recording's ``RecordingFinished`` does.

        Args:
            timeout: The longest wait for the operation to end, in seconds,
                0 to 30 days; None waits for as long as it takes. Named as
                Python's ``concurrent.futures.Future`` names it, where the
                rest of the API says ``timeout_s``.

        Raises:
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``,
                ``timeout`` is not a wait from 0 to 30 days.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, this is the UI
                thread and the operation is not done.
                ``'wait_on_motion_monitor'``, this is the motion monitor's
                thread, in a position or turret listener, and the operation is
                not done.
            OperationWaitExpiredError: ``'still_running'``, a ``TimeoutError``:
                ``timeout`` ran out with the operation still going; it goes on.
        """
        own = self._delivering_here()
        if own is not None:
            result, exception = own
            if exception is not None:
                raise exception
            return result
        self._refuse_a_wait_here('Operation.result')
        self._wait(timeout)
        return super().result()

    @api(in_process=True)
    def exception(self, timeout: float | None = None) -> BaseException | None:
        """What the operation raised, waiting up to ``timeout`` for it; None when it ended with a result.

        Args:
            timeout: The longest wait for the operation to end, in seconds,
                0 to 30 days; None waits for as long as it takes. Named as
                Python's ``concurrent.futures.Future`` names it, where the
                rest of the API says ``timeout_s``.

        Raises:
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``,
                ``timeout`` is not a wait from 0 to 30 days.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, this is the UI
                thread and the operation is not done.
                ``'wait_on_motion_monitor'``, this is the motion monitor's
                thread, in a position or turret listener, and the operation is
                not done.
            OperationWaitExpiredError: ``'still_running'``, a ``TimeoutError``:
                ``timeout`` ran out with the operation still going; it goes on.
        """
        own = self._delivering_here()
        if own is not None:
            return own[1]
        self._refuse_a_wait_here('Operation.exception')
        self._wait(timeout)
        return super().exception()

    def _delivering_here(self) -> tuple[object, BaseException | None] | None:
        own = self._own
        if own is None or own[0] is not threading.current_thread():
            return None
        return own[1], own[2]

    def _wait(self, timeout: float | None) -> None:
        # Asked of the Future's own state, not by catching its TimeoutError,
        # so an operation that ended in a TimeoutError of its own is never
        # taken for a wait that ran out.
        if timeout is not None:
            refuse_unless_wait_s(timeout, 'timeout')
        if not concurrent.futures.wait((self,), timeout).done:
            raise OperationWaitExpiredError(self, timeout)

    def _refuse_a_wait_here(self, member: str) -> None:
        if not super().done():
            refuse_waiting_on_this_thread(member)


@contextlib.contextmanager
def settling(
    op: Operation, *, result: object = None, exception: BaseException | None = None
) -> Iterator[None]:
    """Deliver *op*'s end on this thread, then settle it with *result* or *exception*.

    For a producer whose end is a delivery: what runs inside reads the
    outcome at once, every other observer once the delivery has returned.
    It settles even when the delivery raises. A function here, not a member
    of the operation: a holder entering it would forge the outcome and
    overwrite the producer's delivery.
    """
    op._own = (threading.current_thread(), result, exception)
    try:
        yield
    finally:
        op._own = None
        if exception is None:
            concurrent.futures.Future.set_result(op, result)
        else:
            concurrent.futures.Future.set_exception(op, exception)
