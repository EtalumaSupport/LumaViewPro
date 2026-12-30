# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A run event's handler that raises is reported once, as itself, and never
takes the application down.

A handler handed to the UI scheduler runs on a later Clock tick, after the
call that scheduled it has returned, so nothing around the scheduling call
sees its raise; the app's crash guard would report it as an uncaught fault,
or end the app during the start. So the catch has to sit inside the
function the dispatcher runs, around the handler: a ``try`` around the
scheduling call catches nothing on the GUI host. The report is the
handler's own exception, under the event's name: a refusal stays a refusal
and a fault a fault, never a run cleanup failure with LED, camera and stage
advice.

The re-raise is the right DEFAULT and is left alone everywhere else; a
core bug should be loud.
"""

import contextlib

import pytest

from _lumascope.modules import ui_queue
from _lumascope.modules.exceptions import ProtocolRunRefusedError, RunCleanupFailedError
from _lumascope.modules.notification_center import notifications
from _lumascope.modules.run_events import (
    FilesWritten,
    RunEnded,
    RunEvents,
    ScanStarted,
    StepStarted,
    deliver,
)
from _lumascope.modules.run_outcome import FilesOutcome
from _lumascope.modules.scope_session import ScopeSession


@pytest.fixture
def immediate_gui_dispatcher():
    """An inline dispatcher: each callback runs at once, unguarded, as a GUI tick runs it."""
    ScopeSession.set_ui_dispatcher(
        ui_queue.UiDispatcher(schedule=lambda func, timeout: func(timeout), thread=None)
    )
    yield
    ScopeSession.set_ui_dispatcher(None)


@pytest.fixture
def deferring_gui_dispatcher():
    """A dispatcher that runs what it is handed only when the test says: a later tick."""
    queued = []
    ScopeSession.set_ui_dispatcher(
        ui_queue.UiDispatcher(schedule=lambda func, timeout: queued.append(func), thread=None)
    )
    yield queued
    ScopeSession.set_ui_dispatcher(None)


@pytest.fixture
def reported(monkeypatch):
    seen = []
    monkeypatch.setattr(
        notifications, 'report_outcome', lambda ex, *a, **k: seen.append((ex, a, k))
    )
    return seen


def _on_ui(event, handler):
    """A GUI's run events: *handler* for *event*, delivered on the UI thread."""
    return RunEvents(**{event: handler}, on_ui_thread=True)


def _run_ended():
    """A run_ended record; the handlers here raise without reading it."""
    return RunEnded(outcome=None, run_dir=None, protocol=None)


def _raise(ex):
    def _handler(_record):
        raise ex

    return _handler


def test_a_raising_handler_does_not_reach_the_event_loop(immediate_gui_dispatcher, reported):
    """This is the crash: the exception used to escape to Kivy and exit."""
    deliver(
        _on_ui('run_ended', _raise(RuntimeError('handler exploded'))), 'run_ended', _run_ended()
    )


def test_a_fault_is_reported_once_as_that_fault_under_the_events_name(
    immediate_gui_dispatcher, reported
):
    fault = RuntimeError('handler exploded')
    deliver(
        _on_ui('files_written', _raise(fault)),
        'files_written',
        FilesWritten(run_dir=None, status=FilesOutcome.WRITTEN),
    )

    assert len(reported) == 1, reported
    ex, _args, kwargs = reported[0]
    assert ex is fault, "the report is the handler's own exception, not a wrapper"
    assert not isinstance(ex, RunCleanupFailedError)
    assert kwargs == {'solicited': False, 'category': 'files_written'}


def test_a_refusal_is_reported_once_as_that_refusal(immediate_gui_dispatcher, reported):
    refusal = ProtocolRunRefusedError(reason='already_running', message='No.')
    deliver(_on_ui('run_ended', _raise(refusal)), 'run_ended', _run_ended())

    assert [ex for ex, _a, _k in reported] == [refusal]


def test_a_handler_that_raises_after_the_scheduling_returned_is_still_caught(
    deferring_gui_dispatcher, reported
):
    fault = RuntimeError('raised on a later tick')
    deliver(_on_ui('step_started', _raise(fault)), 'step_started', StepStarted(step_index=0))
    assert reported == [], 'nothing has run yet: the dispatcher deferred it'

    (queued,) = deferring_gui_dispatcher
    queued(0)

    assert [ex for ex, _a, _k in reported] == [fault]


def test_a_healthy_handler_runs_with_its_record(immediate_gui_dispatcher, reported):
    seen = []
    started = ScanStarted(scan_index=1, scans_remaining=2, period_s=60.0)
    deliver(_on_ui('scan_started', seen.append), 'scan_started', started)

    assert len(seen) == 1 and seen[0] is started, seen
    assert reported == []


def test_the_delivery_is_left_once_the_handler_and_its_report_are_done(
    deferring_gui_dispatcher, reported
):
    marks = []

    @contextlib.contextmanager
    def _delivery():
        marks.append('entered')
        yield
        marks.append('left')

    deliver(
        _on_ui('run_ended', _raise(RuntimeError('x'))),
        'run_ended',
        _run_ended(),
        delivery=_delivery(),
    )
    assert marks == [], 'the delivery is entered on the thread that runs the handler'
    deferring_gui_dispatcher[0](0)
    assert marks == ['entered', 'left'] and len(reported) == 1


def test_no_handler_still_enters_and_leaves_the_delivery(reported):
    marks = []

    @contextlib.contextmanager
    def _delivery():
        marks.append('entered')
        yield
        marks.append('left')

    deliver(RunEvents(), 'run_ended', _run_ended(), delivery=_delivery())
    assert marks == ['entered', 'left'], 'a wait must never wait on a delivery that will not come'


def test_the_unguarded_scheduler_still_propagates(deferring_gui_dispatcher):
    """Why the delivery's catch has to exist, and that it stays narrowly scoped.

    Raw schedule_ui on the GUI branch raises into the toolkit's handler when
    the UI thread runs it -- that is the documented app-wide policy and the
    delivery deliberately does not touch it. The dispatcher defers, as
    Clock.schedule_once and Qt's deliverer do, so the post returns and the
    raise comes when the toolkit runs the drain.
    """
    ui_queue.schedule_ui(_raise(RuntimeError('boom')))
    with pytest.raises(RuntimeError, match='boom'):
        deferring_gui_dispatcher[0](0)


def test_a_raising_run_ended_handler_is_reported_once_as_itself(monkeypatch):
    """A run_ended handler that raises is reported by the event delivery,
    once, as its own exception -- never as a scope cleanup failure."""
    from _lumascope.modules.notification_center import notifications
    from _lumascope.modules.run_events import RunEnded, RunEvents, deliver

    reported = []
    monkeypatch.setattr(notifications, 'report_outcome', lambda ex, **kw: reported.append((ex, kw)))
    boom = RuntimeError('shader boom')

    def _raise(_ended):
        raise boom

    deliver(
        RunEvents(run_ended=_raise),
        'run_ended',
        RunEnded(outcome=None, run_dir=None, protocol=None),
    )
    assert reported == [(boom, {'solicited': False, 'category': 'run_ended'})], reported
