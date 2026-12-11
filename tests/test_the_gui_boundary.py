# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The GUI hands an API call's outcome to the one reporter, then redraws from the API.

run_reported runs a call that does not wait on a lane where it is made;
submit_reported runs one that may wait on the GUI's worker pool. Either way
the outcome is shown as its type says, the redraw runs whatever happened, and
a redraw that raises is one reported fault, never an exit from a clock
callback. A blocking call handed to the inline form fails at once, by name,
before anything waits: on the GUI's thread a wait freezes the window.
"""

from __future__ import annotations

import threading
import time
import types

import pytest

import _lumascope.modules.app_context as _app_ctx
from _lumascope.modules.exceptions import BlockingCallRefusedError, HardwareCommandRefusedError
from _lumascope.modules.notification_center import Severity
from _lumascope.modules.lumascope_api._lumascope import scope_lane_closed
from _lumascope.modules.executor_registry import session_lane_closed
from _lumascope.modules.sequential_io_executor import IOTask, SequentialIOExecutor, inline_outcome
from ui import ui_helpers
from _lumascope.modules.gui_request import run_reported, submit_reported
from tests.protocol_drives import run_identity
from tests.stock_channels import LED0

_WAIT_S = 2.0


@pytest.fixture
def lane():
    ex = SequentialIOExecutor(closed_answer=scope_lane_closed, name='TEST_IO')
    ex.start()
    yield ex
    ex.shutdown(wait=False)


@pytest.fixture
def pool(monkeypatch):
    ex = SequentialIOExecutor(
        closed_answer=session_lane_closed, name='WORKER_POOL', priority_aware=True, lane=False
    )
    ex.start()
    monkeypatch.setattr(_app_ctx, 'ctx', types.SimpleNamespace(worker_pool=ex))
    # Headless: a scheduled redraw runs as soon as it is scheduled.
    monkeypatch.setattr('_lumascope.modules.gui_request._schedule_ui', lambda fn: fn(0))
    yield ex
    ex.shutdown(wait=False)


def _refuse():
    raise HardwareCommandRefusedError('scope_held', 'select_objective', 'protocol')


def _fail():
    raise RuntimeError('board gone')


def _submit_and_wait(call, redraw, label):
    done = threading.Event()

    def _redraw():
        try:
            if redraw is not None:
                redraw()
        finally:
            done.set()

    submit_reported(call, _redraw, label, lane=_app_ctx.ctx.worker_pool)
    assert done.wait(_WAIT_S)


class TestTheInlineForm:
    def test_runs_the_call_on_the_calling_thread(self, centre_posts):
        where = []
        run_reported(lambda: where.append(threading.current_thread()), None, 'TEST')
        assert where == [threading.current_thread()]

    @pytest.mark.parametrize(
        ('call', 'expected'),
        [
            (lambda: None, []),
            (_refuse, [(Severity.WARNING, 'Microscope Busy')]),
            (_fail, [(Severity.ERROR, 'Operation failed')]),
        ],
        ids=['success', 'refusal', 'fault'],
    )
    def test_shows_the_outcome_as_typed_and_redraws_after_it(self, centre_posts, call, expected):
        order = []
        run_reported(
            call, lambda: order.append([(n.severity, n.title) for n in centre_posts]), 'TEST'
        )
        assert order == [expected], 'the redraw ran once, after the outcome was shown'

    def test_a_redraw_that_raises_is_one_reported_fault(self, centre_posts):
        run_reported(lambda: None, _fail, 'TEST')
        assert [(n.severity, n.category) for n in centre_posts] == [(Severity.ERROR, 'UI:TEST')]

    def test_a_call_that_would_wait_on_a_lane_fails_by_name_and_never_waits(
        self, centre_posts, lane
    ):
        ran = []
        run_reported(
            lambda: lane.call(IOTask(action=ran.append, args=(1,)), 'move', 5.0), None, 'T'
        )
        assert ran == []
        assert [(n.severity, n.category) for n in centre_posts] == [(Severity.WARNING, 'UI:T')]

    def test_the_lane_refuses_a_wait_from_inside_the_form(self, lane):
        ran = []
        with inline_outcome(), pytest.raises(BlockingCallRefusedError) as refused:
            lane.call(IOTask(action=ran.append, args=(1,)), 'move', 5.0)
        assert (refused.value.reason, refused.value.member) == ('blocking_inline', 'move')
        assert ran == []

    def test_the_mark_does_not_outlive_the_call(self, centre_posts, lane):
        run_reported(_fail, None, 'T')
        run_reported(lambda: run_reported(lambda: None, None, 'INNER'), None, 'OUTER')
        # Outside the form a blocking call waits as it always did.
        assert lane.call(IOTask(action=lambda: 'answered'), 'read', 5.0) == 'answered'


class TestThePoolForm:
    def test_runs_the_call_on_the_worker_pool(self, centre_posts, pool):
        where = []
        _submit_and_wait(lambda: where.append(threading.current_thread().name), None, 'TEST')
        assert where and where[0] != threading.current_thread().name

    @pytest.mark.parametrize(
        ('call', 'expected'),
        [
            (lambda: None, []),
            (_refuse, [(Severity.WARNING, 'Microscope Busy')]),
            (_fail, [(Severity.ERROR, 'Operation failed')]),
        ],
        ids=['success', 'refusal', 'fault'],
    )
    def test_shows_the_outcome_and_redraws_after_it(self, centre_posts, pool, call, expected):
        seen_at_redraw = []
        _submit_and_wait(
            call, lambda: seen_at_redraw.append([(n.severity, n.title) for n in centre_posts]), 'T'
        )
        assert seen_at_redraw == [expected]

    def test_a_blocking_member_waits_on_its_lane_from_the_pool(self, centre_posts, pool, lane):
        answers = []
        _submit_and_wait(
            lambda: answers.append(lane.call(IOTask(action=lambda: 'moved'), 'move', 5.0)),
            None,
            'T',
        )
        assert answers == ['moved']
        assert centre_posts == []

    def test_a_pool_that_takes_no_work_still_redraws(self, centre_posts, pool):
        pool.shutdown(wait=False)
        redrawn = []
        submit_reported(
            lambda: None, lambda: redrawn.append(True), 'T', lane=_app_ctx.ctx.worker_pool
        )
        assert redrawn == [True]

    def test_a_stop_goes_ahead_of_queued_requests(self, centre_posts, pool):
        started = threading.Event()
        release = threading.Event()
        order = []

        def _hold():
            started.set()
            release.wait(_WAIT_S)

        submit_reported(_hold, None, 'HOLD', lane=_app_ctx.ctx.worker_pool)
        assert started.wait(_WAIT_S), 'the pool never ran the first request'
        submit_reported(
            lambda: order.append('queued'), None, 'QUEUED', lane=_app_ctx.ctx.worker_pool
        )
        done = threading.Event()
        submit_reported(
            lambda: order.append('stop'),
            done.set,
            'STOP',
            ahead_of_queue=True,
            lane=_app_ctx.ctx.worker_pool,
        )
        release.set()
        assert done.wait(_WAIT_S)
        assert order[0] == 'stop', f'a Stop waited behind earlier requests: {order}'


class TestTheLaneForm:
    """A call submitted to its member's lane redraws exactly once, whatever the lane does.

    A widget that shows a request as pending is cleared only by its redraw:
    a lost redraw leaves it dead, so every outcome is counted, including the
    lane refusing the task after it was queued.
    """

    @pytest.fixture
    def headless(self, monkeypatch):
        monkeypatch.setattr('_lumascope.modules.gui_request._schedule_ui', lambda fn: fn(0))

    @pytest.fixture
    def claim(self, lane):
        from _lumascope.modules.activity_claim import ActivityClaim

        c = ActivityClaim()
        lane.ask_claim(c)
        return c

    @staticmethod
    def _settle(lane):
        # Everything the lane owes this submit has been answered once a task
        # queued after it has run.
        assert lane.call(IOTask(action=lambda: None), 'settle', _WAIT_S) is None

    def _submit(self, lane, call, label='T'):
        redrawn = []
        submit_reported(call, lambda: redrawn.append(label), label, lane=lane)
        self._settle(lane)
        return redrawn

    def test_runs_the_call_on_the_lane_and_redraws_once(self, centre_posts, headless, lane):
        where = []
        redrawn = self._submit(lane, lambda: where.append(threading.current_thread().name))
        assert where == ['TEST_IO_WORKER']
        assert redrawn == ['T']
        assert centre_posts == []

    def test_a_call_that_raises_is_one_fault_and_one_redraw(self, centre_posts, headless, lane):
        redrawn = self._submit(lane, _fail)
        assert [(n.severity, n.category) for n in centre_posts] == [(Severity.ERROR, 'UI:T')]
        assert redrawn == ['T']

    def test_a_refusal_at_submit_redraws_once(self, centre_posts, headless, lane, claim):
        held = claim.try_claim('protocol', run=run_identity())
        ran = []
        redrawn = []
        try:
            submit_reported(lambda: ran.append(1), lambda: redrawn.append('T'), 'T', lane=lane)
        finally:
            held.release()
        self._settle(lane)
        assert ran == []
        assert [n.title for n in centre_posts] == ['Microscope Busy']
        assert redrawn == ['T']

    def test_a_refusal_while_queued_redraws_once(self, centre_posts, headless, lane, claim):
        gate = threading.Event()
        started = threading.Event()

        def _busy():
            started.set()
            gate.wait(_WAIT_S)

        lane.put(IOTask(action=_busy))
        assert started.wait(_WAIT_S), 'the worker is running the task ahead of ours'
        ran = []
        redrawn = []
        submit_reported(lambda: ran.append(1), lambda: redrawn.append('T'), 'T', lane=lane)
        held = claim.try_claim('protocol', run=run_identity())
        try:
            gate.set()
            deadline = time.monotonic() + _WAIT_S
            while not redrawn and time.monotonic() < deadline:
                time.sleep(0.01)
        finally:
            held.release()
        self._settle(lane)
        assert ran == []
        assert [n.title for n in centre_posts] == ['Microscope Busy']
        assert redrawn == ['T']

    def test_a_lane_that_takes_no_work_redraws_once(self, centre_posts, headless, lane):
        lane.shutdown(wait=False)
        redrawn = []
        submit_reported(lambda: None, lambda: redrawn.append('T'), 'T', lane=lane)
        assert redrawn == ['T']

    def test_a_refusal_names_the_gesture_not_the_wrapper(self, centre_posts, headless, lane, claim):
        held = claim.try_claim('protocol', run=run_identity())
        try:
            submit_reported(lambda: None, None, f'LED_{LED0}', lane=lane)
        finally:
            held.release()
        self._settle(lane)
        assert [n.category for n in centre_posts] == [f'Task:UI:LED_{LED0}']


def test_a_home_button_whose_home_faults_shows_it_once_and_redraws_the_axis(
    gui_ctx, centre_posts, monkeypatch
):
    """The home settles after the press returned: its fault is the press's answer, told once."""
    import concurrent.futures
    import sys

    from _lumascope.drivers.exceptions import BoardNoReplyError
    from _lumascope.modules.operation import Operation
    from tests.scope_fakes import home_sim_scope

    home_sim_scope(gui_ctx.scope)
    monkeypatch.setattr(sys.modules['kivy.app'].App, 'get_running_app', lambda: None)

    def no_reply():
        # a stand-in by design: a motor board that stops answering mid-home,
        # a fault the fast simulated board cannot yet produce.
        raise BoardNoReplyError('no response from motor board')

    monkeypatch.setattr(gui_ctx.scope._motion_driver, 'zhome', no_reply)
    redrawn = threading.Event()
    # a stand-in by design: the axis's redraw reads panels the Kivy tree
    # builds; the subject is that it runs once the home has settled.
    monkeypatch.setattr(ui_helpers, '_handle_ui_update_for_axis', lambda axis: redrawn.set())
    centre_posts.clear()

    ui_helpers.move_home('Z')
    assert redrawn.wait(10.0), 'the axis was never redrawn'
    ran = threading.Event()
    marker = Operation()
    concurrent.futures.Future.set_result(marker, None)
    # Done-callbacks run in order on one thread: the marker's runs after the home's.
    marker.add_done_callback(lambda _done: ran.set())
    assert ran.wait(10.0)

    shown = [(n.category, n.reason) for n in centre_posts if n.shown]
    assert shown == [('UI:HOME_Z', 'driver_failed')]


def test_a_burst_of_scroll_ticks_is_one_jog_of_the_last_ticks_speed(gui_ctx, monkeypatch):
    from ui import shader

    jogs = []
    # a stand-in by design: the subject is the debounce, which hands the
    # jog on; the jog itself is the API's (test_a_jog_needs_a_known_objective).
    monkeypatch.setattr(ui_helpers, 'jog', lambda *a: jogs.append(a))
    viewer = types.SimpleNamespace(_scroll_z_pending=None)
    for pending in [(1.0, False), (2.0, False), (-1.5, True)]:
        viewer._scroll_z_pending = pending
    shader.ShaderViewer._flush_scroll_z(viewer, 0)

    assert jogs == [('Z', -1.5, True)], 'one jog, of the last tick, at its speed and coarseness'


class TestALongMemberCarriesItsBudget:
    """A member that declares how long it may run is not a slow task when it runs that long."""

    def test_the_task_carries_the_members_declared_budget(self, monkeypatch):
        from _lumascope.modules.scope_session import SUPPORT_REPORT_SLOW_TASK_S, ScopeSession

        queued = []
        executor = types.SimpleNamespace(put=lambda task: queued.append(task) or task)
        submit_reported(
            lambda: None, None, 'TEST', lane=executor, budget_of=ScopeSession.make_support_report
        )
        assert queued[0].resolve_slow_task_threshold() == SUPPORT_REPORT_SLOW_TASK_S

    def test_a_call_with_no_member_keeps_the_default(self):
        queued = []
        executor = types.SimpleNamespace(put=lambda task: queued.append(task) or task)
        submit_reported(lambda: None, None, 'TEST', lane=executor)
        assert queued[0].resolve_slow_task_threshold() == IOTask.DEFAULT_SLOW_TASK_THRESHOLD_SEC
