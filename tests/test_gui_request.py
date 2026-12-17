# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A person's request from any GUI is reported as their answer, with no GUI loaded.

``gui_request`` is the routine every LVP GUI sends a gesture through, below
the toolkit. These pin, with no toolkit imported, the contract both GUIs
rely on: a call's raise is reported once, as the person's answer, under
``UI:<label>``, wherever the call ran, but a call no person made (a
display's own repeating read) is reported unsolicited; the redraw runs once
whatever the outcome; and the refused-edit check answers per the GUI's own
input count.
"""

from __future__ import annotations

import threading

import pytest

from _lumascope.modules import gui_request
from _lumascope.modules.exceptions import HardwareCommandRefusedError
from _lumascope.modules.lumascope_api._lumascope import scope_lane_closed
from _lumascope.modules.notification_center import Severity
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.sequential_io_executor import SequentialIOExecutor
from _lumascope.modules.ui_queue import UiDispatcher

_WAIT_S = 10.0


def _refuse():
    raise HardwareCommandRefusedError('scope_held', 'select_objective', 'protocol')


def _fail():
    raise RuntimeError('board gone')


@pytest.fixture
def lane():
    ex = SequentialIOExecutor(closed_answer=scope_lane_closed, name='TEST_IO')
    ex.start()
    yield ex
    ex.shutdown(wait=False)


@pytest.fixture
def inputs():
    """A GUI whose input count the test sets; its redraws run where scheduled."""
    count = [7]
    ScopeSession.set_ui_dispatcher(
        UiDispatcher(schedule=lambda fn, _t: fn(0), thread=None, input_count=lambda: count[0])
    )
    yield count
    ScopeSession.set_ui_dispatcher(None)


def _posts(centre_posts):
    return [(n.category, n.solicited, n.severity) for n in centre_posts]


def test_an_inline_refusal_is_the_persons_answer_and_the_widget_is_redrawn(centre_posts):
    redrawn = []

    gui_request.run_reported(_refuse, lambda: redrawn.append(True), 'SELECT')

    assert _posts(centre_posts) == [('UI:SELECT', True, Severity.WARNING)]
    assert redrawn == [True]


def test_a_fault_on_a_lane_is_reported_inside_the_task_as_the_persons_answer(centre_posts, lane):
    """Not the executor's own report (``Task:``, solicited only for a refusal)."""
    redrawn = threading.Event()

    gui_request.submit_reported(_fail, redrawn.set, 'MOVE_Z', lane=lane)

    assert redrawn.wait(_WAIT_S)
    assert _posts(centre_posts) == [('UI:MOVE_Z', True, Severity.ERROR)]


def test_an_unasked_call_on_a_lane_is_reported_as_nobodys_request(centre_posts, lane):
    """A display's own read: its fault is posted unsolicited, and the redraw still runs."""
    redrawn = threading.Event()

    gui_request.submit_reported(_fail, redrawn.set, 'FAN_READ', lane=lane, unasked=True)

    assert redrawn.wait(_WAIT_S)
    assert _posts(centre_posts) == [('UI:FAN_READ', False, Severity.ERROR)]


def test_a_lane_that_takes_no_work_runs_no_call_and_still_redraws(centre_posts, lane):
    lane.shutdown(wait=True)
    ran, redrawn = [], []

    gui_request.submit_reported(
        lambda: ran.append(True), lambda: redrawn.append(True), 'LED_ON', lane=lane
    )

    assert ran == []
    assert redrawn == [True]


def test_a_start_in_the_input_that_committed_a_refused_edit_starts_nothing(centre_posts, inputs):
    gui_request.run_reported(_refuse, None, 'STEP_X')

    assert gui_request.refused_in_this_input() is True
    inputs[0] = 8
    assert gui_request.refused_in_this_input() is False


def test_a_host_with_no_input_count_never_holds_a_start_back(centre_posts):
    gui_request.run_reported(_refuse, None, 'STEP_X')

    assert gui_request.refused_in_this_input() is False
