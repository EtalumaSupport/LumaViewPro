# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A person's request from any GUI: sent, reported as their answer, redrawn.

The one routine every LVP GUI sends a gesture through. ``run_reported``
runs a member that waits on no lane, here; ``submit_reported`` runs one
that does, on the lane its caller names. Either way what the call raises
is reported once, as the person's answer, under ``UI:<label>``, and the
widget is redrawn exactly once whatever the outcome. A call that returns
the ``Operation`` it started is followed to its end: what that operation
settles with is reported under the same label. ``run_unasked`` runs
an edge no person asked for. A start pressed in the same input that
committed a refused edit asks ``refused_in_this_input`` and starts nothing.

Below the GUI: no toolkit is imported. What it needs of a GUI is the UI
queue (``ui_queue.schedule_ui``) and the GUI's input count
(``UiDispatcher.input_count``), both set through
``ScopeSession.set_ui_dispatcher``; the executor a request runs on is the
caller's to name.
"""

from __future__ import annotations

import concurrent.futures
import logging
import threading
import typing

from _lumascope.modules import ui_queue
from _lumascope.modules.caller import Caller, calling
from _lumascope.modules.operation import Operation
from _lumascope.modules.ui_queue import schedule_ui as _schedule_ui

if typing.TYPE_CHECKING:
    from _lumascope.modules.sequential_io_executor import SequentialIOExecutor

logger = logging.getLogger('LVP.modules.gui_request')


def run_reported(
    call: typing.Callable[[], object],
    redraw: typing.Callable[[], None] | None,
    label: str,
) -> None:
    """Run an API call a person asked for, here, and report its outcome; then redraw.

    The one place in the GUI where an API call's exception is caught. The
    exception is the API's answer, and the reporter shows it as its type says
    -- a refusal as a warning under its own title, a fault as an error -- so
    no widget writes its own popup or decides what an outcome means. The
    redraw then shows the scope's state read back from the API, whatever the
    call did; a widget changes nothing ahead of that answer.

    For members that do not wait on a lane: the call runs on this thread,
    before the next thing this thread does, so a continuation that reads what
    the call applied sees it. A member that waits on a lane raises here, by
    name, instead of freezing the window; it goes through submit_reported.

    A call that raises is also recorded against the frame it ran in, for
    refused_in_this_input: a button whose own touch committed a refused
    edit does not act on the value the person just tried to change.

    Args:
        call: The API call, closed over any value a widget holds. When it
            returns the ``Operation`` it started, what that operation
            settles with is reported under *label* too (``_to_its_end``);
            any other return is ignored.
        redraw: Shows the API's state, or None when the call's own callback
            already does.
        label: The gesture's interaction-log label; the outcome's category.
    """
    from _lumascope.modules.sequential_io_executor import inline_outcome

    global _unanswered_frame
    with inline_outcome():
        if not _reported(lambda: _to_its_end(call, label), label):
            _unanswered_frame = _input_frame()
    _reported(redraw, label)


# The frame in which run_reported last reported a call that raised.
_unanswered_frame: int | None = None


def _input_frame() -> int | None:
    """The input the GUI is handling now, by its own count; None with no count."""
    return ui_queue.ui_input_count()


def refused_in_this_input() -> bool:
    """Whether a request made in the input now being handled was not taken.

    A GUI commits a focused field in the input that leaves it, before that
    input's button handler runs: Kivy in one frame of its Clock. A button
    pressed straight off an edit the API refused would otherwise act on the
    value the person just tried to change, so a handler that acts on such a
    value asks this first and does nothing when it is true. The input is the
    GUI's own count, ``UiDispatcher.input_count``; a host with none has no
    inputs, and the answer is False.
    """
    return _unanswered_frame is not None and _unanswered_frame == _input_frame()


def start_pressed_off_a_refused_edit(
    starter: str, redraw: typing.Callable[[], None] | None
) -> bool:
    """Whether a run or capture button's press carried a refused edit, so it starts nothing.

    Every starter asks this after its own Stop, which still stops: a start
    would run on the stored value the person just tried to change, while
    the refusal is shown. When it is true the press is logged as starting
    nothing and the button is drawn again, ending whatever its press set
    (a pending flag, the toggle Kivy flipped).

    Args:
        starter: What the button starts, as the log names it.
        redraw: The button's own end-of-request redraw; None for a button
            whose press sets nothing (the still's Capture).
    """
    if not refused_in_this_input():
        return False
    logger.info(f'[LVP Main  ] {starter} not started: the press left a refused edit')
    if redraw is not None:
        redraw()
    return True


def submit_reported(
    call: typing.Callable[[], object],
    redraw: typing.Callable[[], None] | None,
    label: str,
    *,
    ahead_of_queue: bool = False,
    lane: SequentialIOExecutor,
    budget_of: typing.Callable[..., object] | None = None,
    unasked: bool = False,
) -> Operation:
    """Run an API call that may block off the GUI thread and report its outcome; then redraw.

    run_reported's twin for members that wait on a lane (hardware, a lane's
    answer). The redraw is scheduled back onto the GUI thread afterwards,
    whatever the outcome; an ``Operation`` the call returns is followed to
    its end as run_reported's is. The call reads no widget and touches
    nothing in the GUI: any value a widget holds is read before this is called and
    closed over.

    Where the call runs:
        lane: The one lane every member in *call* dispatches to (the camera
            lane for camera members, the MOTION lane for motion ones, the IO
            lane for LED ones). The call runs on that lane's worker, where its
            members run inline, so a person's actions on one device run in the order
            they were made while the other device's lane keeps working -- a
            gain change does not wait behind a home. Only a call whose
            members all dispatch to this one lane may name it: a member
            that dispatches elsewhere raises on the lane worker rather than
            wait on another lane. Or an executor that is not a lane, for a
            call that waits on several lanes for minutes (the support
            report on ``diagnostics_executor``), so it holds neither a
            device lane nor the worker pool a Stop goes through.
            Or the session's worker pool (``executor_bundle.worker_pool``),
            for a call that spans lanes (a run's start or Stop): one worker,
            so actions run in the order they were made, and a Stop submitted
            at high priority goes first. Always named: the GUI holds the
            session, and this module holds none.

    The redraw runs exactly once per submit, whatever the outcome: the call
    returned or raised, the lane refused the task at submit, while it was
    queued or as it left the queue, or the executor was not taking work. A
    widget that shows a request as pending is cleared only by its redraw,
    so a lost redraw leaves it dead. An executor that is not taking work
    (closing down, or fenced by a run for work the scope's claim admits)
    never runs the task and answers nothing, so that one outcome is redrawn
    from here; every other outcome reaches the task's callback once. On a
    lane during a run, the claim refuses the gesture first and it is told
    once as the run's refusal, as it is during a home. The executor's own
    narration is the record of a refused or dropped call, under the
    gesture's label.

    One executor path runs no callback, so its redraw is lost: a task whose
    worker was abandoned by wedge recovery while stuck inside it.

    ``ahead_of_queue`` is for a Stop: it goes ahead of every queued request, so a
    person stopping a run is never kept waiting behind work they asked for
    before it.

    ``budget_of`` is the API member *call* runs, when that member declares
    how long it may legitimately take (``@slow_task_budget``): the task
    carries the member's budget, so a member that runs for minutes is not
    logged as a slow task each time it succeeds. The cost is the member's;
    the GUI only says which member it called.

    ``unasked`` is for a call no person made: a display's own repeating
    read. Its raise is reported as ``run_unasked`` reports one, never as a
    person's answer; ``run_unasked`` itself runs on the caller's thread,
    where a call that waits on a lane would hold the window.

    Returns:
        The request's ``Operation``, settled where its redraw is run, so it
        settles once on every path the redraw does: with the call's return
        when it returned; with what it raised, reported first, when it
        raised; with the executor's answer when the executor refused it or
        let it go unrun; with ``SessionClosingError`` when the executor was
        not taking work. LVP's own widgets read at most its ``done()``; ``ScopeSession.start_request``
        hands it to its caller. Its ``stop()`` stops the ``Operation`` the
        call returns: held while the request is queued or its call runs,
        sent on the moment the call returns, and sent straight on after.
    """
    from _lumascope.modules.executor_registry import session_lane_closed
    from _lumascope.modules.sequential_io_executor import (
        PRIORITY_HIGH,
        PRIORITY_MED,
        SLOW_TASK_BUDGET_ATTR,
        IOTask,
    )

    held = _HeldStop()
    request: Operation = Operation(stop=held.stop, stops_after_done=True)
    # The call's outcome once it has run: its return and what it raised.
    ran: list[tuple[object, Exception | None]] = []

    def _redraw(result: object = None, exception: BaseException | None = None):
        # The task's own answer is None here when the call ran: the call's
        # raise ended at the reporter, so the call's outcome is read from ran.
        if ran:
            result, exception = ran[0]
        if exception is None:
            concurrent.futures.Future.set_result(request, result)
        else:
            concurrent.futures.Future.set_exception(request, exception)
        _schedule_ui(lambda dt: _reported(redraw, label))

    def _call():
        # Kept for the request's Operation, then raised on to the reporter.
        try:
            result = _to_its_end(call, label)
        except Exception as raised:
            ran.append((None, raised))
            raise
        ran.append((result, None))
        # After the return is kept: a stop asked before it that raises is
        # reported under the label, and the request still settles with the
        # Operation the call started.
        held.started(result)

    def _off_the_gui_thread():
        # The GUI's request, on whichever worker or lane runs it.
        with calling(Caller.GUI):
            _contained(_call, label, solicited=not unasked)

    # The executor names a refused task by its action, so the action carries
    # the gesture's label rather than this wrapper's name.
    _off_the_gui_thread.__name__ = _off_the_gui_thread.__qualname__ = f'UI:{label}'
    budget = getattr(budget_of, SLOW_TASK_BUDGET_ATTR, None)
    if budget is not None:
        setattr(_off_the_gui_thread, SLOW_TASK_BUDGET_ATTR, budget)

    priority = PRIORITY_HIGH if ahead_of_queue else PRIORITY_MED
    queued = lane.put(
        IOTask(action=_off_the_gui_thread, callback=_redraw, pass_result=True, priority=priority)
    )
    if queued is None:
        _redraw(exception=session_lane_closed(f'UI:{label}'))
    return request


class _HeldStop:
    """A request's stop: held until its call returns the Operation it started, then that one's.

    A stop asked before the return reaches the started Operation once, on
    the request's worker as the call returns; one asked after reaches it on
    the asker's thread. Neither is sent while the lock is held: a run's
    stop takes the run's own lock, and a move's reaches the board.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._asked = False
        self._started: Operation | None = None

    def stop(self) -> None:
        with self._lock:
            self._asked = True
            started = self._started
        if started is not None:
            started.stop()

    def started(self, returned: object) -> None:
        """The call's return: an Operation is stopped now when a stop was asked before it."""
        if not isinstance(returned, Operation):
            return
        with self._lock:
            self._started = returned
            asked = self._asked
        if asked:
            returned.stop()


def press_stop(stop_motion: typing.Callable[[], object]) -> None:
    """A press of the red STOP: ``stop_motion`` at once, reported as any request is.

    Sent on a thread of its own. Not the GUI thread: on a board that has
    stopped answering a STOP holds its exchange for seconds, and the window
    would freeze for them. Not the MOTION lane or the worker pool: either may
    be held by the very work the person is stopping. Every press sends; the API
    decides what a press stops and what it refuses.
    """

    def _press():
        with calling(Caller.GUI):
            _reported(stop_motion, 'STOP')

    threading.Thread(target=_press, name='STOP', daemon=True).start()


def run_unasked(call: typing.Callable[[], object], label: str) -> bool:
    """Run for an edge no person asked for; a raise is reported, not raised.

    A run-state edge redraws on the clock, a step-list change redraws the
    step editor, the application's close stops a live run. Nothing waits on
    these calls, so a fault stops here -- reported as unasked, which an
    unattended run's mute and the repeat window apply to -- and the next
    edge runs again. The main loop's handler reports the same way what no
    call caught, but only once the start has finished (before then the
    raise ends the application), and a callback's remaining work is lost
    with the raise; here the caller learns whether the call got through.

    True when *call* returned, False when it raised and was reported: a
    step that must follow whether or not the call got through runs on
    False, without deciding what the outcome meant.
    """
    return _contained(call, label, solicited=False)


def _to_its_end(call: typing.Callable[[], object], label: str) -> object:
    """Run *call*; when it returns the ``Operation`` it started, report what that settles with.

    A ``start_`` member returns at once, and most of its failures settle
    later in its ``Operation`` (a still with no objective confirmed, a
    home that faults, a move the lid stopped). The person's request ends
    when that work does, so its raise is reported under the request's
    label, as their answer, once: an outcome the API already reported (a
    motion monitor's fault) is the same object, logged once and shown at
    most once. The callback runs on the operations' callback thread,
    where a done operation's ``result`` is never refused.
    """
    returned = call()
    if isinstance(returned, Operation):
        returned.add_done_callback(lambda ended: _reported(ended.result, label))
    return returned


def _reported(fn: typing.Callable[[], object] | None, label: str) -> bool:
    """Run *fn* and hand whatever it raises to the one reporter, as a person's request.

    The reporting core both boundary forms share. A redraw goes through it
    too, so a widget that fails to draw is reported as a fault rather than
    exiting the app from a clock callback. True when *fn* returned.
    """
    return _contained(fn, label, solicited=True)


def _category(label: str) -> str:
    """A GUI outcome's category: its gesture's label under ``UI``."""
    return f'UI:{label}'


def _contained(fn: typing.Callable[[], object] | None, label: str, *, solicited: bool) -> bool:
    """Run *fn* through the one reporter's routine, under the GUI's category for *label*.

    The main loop's handler reports, through
    ``ScopeSession.report_uncaught``, what no call caught. True when *fn*
    returned (or there was none), False when it raised.
    """
    if fn is None:
        return True
    from _lumascope.modules.notification_center import notifications

    return notifications.reported(fn, category=_category(label), solicited=solicited)
