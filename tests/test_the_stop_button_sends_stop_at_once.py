# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The GUI's STOP sends ``stop_motion`` at once, whatever the GUI is waiting on.

A press runs on a thread of its own: never the GUI thread, which a board
that has stopped answering would freeze for the STOP's whole exchange; never
the IO lane or the worker pool, which may be held by the very work the
person is stopping. Every press sends, and its outcome goes to the GUI's one
reporter.
"""

from __future__ import annotations

import threading

import pytest

from _lumascope.modules.gui_request import press_stop
from _lumascope.modules.sequential_io_executor import IOTask
from tests.scope_fakes import home_sim_scope

_WAIT_S = 5.0


@pytest.fixture
def session(sim_session):
    home_sim_scope(sim_session.scope)
    return sim_session


def _hold(executor):
    """Keep *executor* busy until the returned event is set."""
    entered, release = threading.Event(), threading.Event()

    def busy():
        entered.set()
        release.wait(_WAIT_S)

    executor.put(IOTask(action=busy))
    assert entered.wait(_WAIT_S)
    return release


def test_a_press_sends_stop_off_the_gui_thread_with_the_lane_and_pool_held(session):
    pressed = []
    told = threading.Event()

    def heard():
        pressed.append(threading.current_thread() is threading.main_thread())
        told.set()

    session.scope.motion.add_stop_press_listener(heard)
    lane_held = _hold(session.scope.motion_lane())
    pool_held = _hold(session.executor_bundle.worker_pool)
    try:
        press_stop(session.scope.motion.stop_motion)
        assert told.wait(_WAIT_S), 'the STOP waited behind the lane or the pool'
    finally:
        lane_held.set()
        pool_held.set()

    assert pressed == [False], 'the STOP was sent on the GUI thread'


def test_every_press_sends(session):
    presses = threading.Semaphore(0)
    session.scope.motion.add_stop_press_listener(presses.release)

    press_stop(session.scope.motion.stop_motion)
    press_stop(session.scope.motion.stop_motion)

    assert presses.acquire(timeout=_WAIT_S)
    assert presses.acquire(timeout=_WAIT_S), 'a second press was not sent'
