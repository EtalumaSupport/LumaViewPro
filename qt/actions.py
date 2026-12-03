# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""How a Qt widget sends what a person asked for to the API: ``submit``.

Every request goes off the UI thread as one task on an executor, never run
on the Qt main thread: a member that waits on a lane would freeze the
window, and one that does not is no slower for it. The executor's own task
epilogue is the reporter: a raise is reported where its flight ends, as its
type says, solicited when someone asked for it outside a run, so no widget
catches, words or decides an outcome. The redraw then runs on the UI
thread, once, whatever the outcome, and shows the state read back from the
API: a widget changes nothing ahead of that answer.

A gesture is logged by the widget, through ``gui_logger``, before it calls
``submit``; ``label`` names the task in the executor's log and the outcome's
category.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from _lumascope.modules.caller import Caller, calling
from _lumascope.modules.ui_queue import schedule_ui

if TYPE_CHECKING:
    from _lumascope.modules.scope_session import ScopeSession
    from _lumascope.modules.sequential_io_executor import SequentialIOExecutor


def submit(
    session: ScopeSession,
    call: Callable[[], object],
    *,
    label: str,
    redraw: Callable[[], None] | None = None,
    lane: SequentialIOExecutor | None = None,
    stop: bool = False,
    budget_of: Callable[..., object] | None = None,
) -> None:
    """Run ``call`` off the UI thread as the GUI's request; then ``redraw`` on the UI thread.

    Args:
        session: The session whose executors run the call.
        call: The API call, closed over every value a widget holds: it
            reads no widget. Its return is ignored.
        label: The gesture's name, upper case (``'LED_TOGGLE'``).
        redraw: Shows the API's state on the UI thread once the call has
            returned or raised, or was refused at submit; None when a
            listener already redraws.
        lane: The one lane every member in ``call`` dispatches to (the
            camera lane for camera members, the IO lane for motion and LED
            ones), so a person's actions on one device run in order while the
            other device keeps working. None: the session's worker pool, one
            worker, for a call that spans lanes (a run's start or Stop).
        stop: For a Stop: it goes ahead of every queued request.
        budget_of: The API member ``call`` runs, when it declares how long
            it may take (``@slow_task_budget``), so a long member is not
            logged as a slow task.
    """
    from _lumascope.modules.sequential_io_executor import (
        PRIORITY_HIGH,
        PRIORITY_MED,
        SLOW_TASK_BUDGET_ATTR,
        IOTask,
    )

    def _as_the_gui() -> object:
        with calling(Caller.GUI):
            return call()

    # The executor names a task by its action, so the action carries the
    # gesture's label.
    _as_the_gui.__name__ = _as_the_gui.__qualname__ = f'UI:{label}'
    budget = getattr(budget_of, SLOW_TASK_BUDGET_ATTR, None)
    if budget is not None:
        setattr(_as_the_gui, SLOW_TASK_BUDGET_ATTR, budget)

    executor = lane if lane is not None else session.executor_bundle.worker_pool
    queued = executor.put(
        IOTask(
            action=_as_the_gui,
            callback=redraw,
            priority=PRIORITY_HIGH if stop else PRIORITY_MED,
        )
    )
    # A refused submit runs no callback; the executor has narrated the
    # refusal, and the widget is drawn again from the API's state.
    if queued is None and redraw is not None:
        schedule_ui(lambda dt: redraw())
