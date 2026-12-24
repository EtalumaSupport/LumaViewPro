# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``ScopeSession.start_request``: a window's one door for a person's request.

The call runs on the session's one ordered worker; what it raises is
reported once under ``UI:<label>``; the redraw runs once whatever the
outcome; and the returned ``Operation`` settles on every path: with the
call's return, with its raise, or with ``SessionClosingError`` when the
session closed before the call ran. A Stop goes ahead of every request
still queued. A call that returns the ``Operation`` it started is followed
to its end: what that operation settles with is reported under the same
label, and an outcome the API already reported is shown once.
"""

from __future__ import annotations

import concurrent.futures
import threading

import pytest

from _lumascope.modules.exceptions import (
    MoveFaultError,
    MoveStoppedError,
    ObjectiveUnknownError,
    SessionClosingError,
)
from _lumascope.modules.notification_center import Severity
from _lumascope.modules.operation import Operation
from tests.scope_fakes import home_sim_scope

_WAIT_S = 30.0


def _redraw_counted():
    """A redraw that counts its runs, and the event its first run sets."""
    runs = []
    drawn = threading.Event()

    def redraw():
        runs.append(True)
        drawn.set()

    return redraw, runs, drawn


def _hold_the_worker(session):
    """A request that holds the session's one worker until the returned event is set."""
    release = threading.Event()
    held = threading.Event()

    def hold():
        held.set()
        release.wait(_WAIT_S)

    session.start_request(hold, label='HOLD')
    assert held.wait(_WAIT_S), 'the holding request never ran'
    return release


def test_a_raising_request_is_reported_once_redrawn_once_and_settles_with_its_raise(
    sim_session, centre_posts
):
    failure = RuntimeError('board gone')

    def fail():
        raise failure

    redraw, runs, drawn = _redraw_counted()

    request = sim_session.start_request(fail, label='MOVE_Z', redraw=redraw)

    assert request.exception(timeout=_WAIT_S) is failure
    assert drawn.wait(_WAIT_S)
    assert [(n.solicited, n.severity) for n in centre_posts if n.category == 'UI:MOVE_Z'] == [
        (True, Severity.ERROR)
    ]
    assert runs == [True]


def test_a_request_settles_with_its_return_and_a_run_it_started_stops_through_that(
    sim_session, tmp_path
):
    """The run's Stop is the Operation the request's result hands back."""
    home_sim_scope(sim_session.scope)
    sim_session.set_channel_settings('BF', acquire='image')
    # Scans a second apart for an hour: the run is still going when it is stopped.
    sim_session.set_setting('protocol.period_minutes', 1 / 60)
    sim_session.set_setting('protocol.duration_hours', 1.0)
    motion = sim_session.scope.motion
    motion.move_xy(x_um=40000.0)
    motion.move_xy(y_um=30000.0)
    motion.move_z(1000.0)
    motion.wait_until_finished_moving(timeout_s=60)
    here = sim_session.plate_position
    config = sim_session.get_sequenced_capture_config(tiling='1x1', use_zstacking=False)
    config['positions'] = [{'x': here.x_mm, 'y': here.y_mm, 'z': here.z_um, 'name': 'P0'}]
    protocol = sim_session.scope.protocols.create_protocol(input_config=config)

    request = sim_session.start_request(
        lambda: sim_session.protocol_runner.start_protocol(
            protocol=protocol, parent_dir=str(tmp_path), enable_image_saving=False
        ),
        label='RUN',
    )
    run = request.result(timeout=_WAIT_S)
    run.stop()

    assert run.result(timeout=120).status == 'aborted'


def _started_work(stop=None):
    """An Operation standing for the work a request's call starts, and the record of its stops.

    A stand-in by design: the door is the subject, and the work it follows
    is its interchangeable collaborator; it is never settled, so its stop
    is always under way.
    """
    stops = []

    def recorded():
        stops.append(threading.current_thread().name)
        if stop is not None:
            stop()

    return Operation(stop=recorded), stops


def test_a_stop_asked_while_the_call_runs_stops_the_operation_it_returns(sim_session):
    """A window's Stop pressed while the request still runs (Scan's moves) ends what it starts."""
    work, stops = _started_work()
    running = threading.Event()
    returns = threading.Event()

    def call():
        running.set()
        returns.wait(_WAIT_S)
        return work

    request = sim_session.start_request(call, label='SCAN')
    assert running.wait(_WAIT_S)
    request.stop()
    assert stops == [], 'held: nothing started yet'
    returns.set()

    assert request.result(timeout=_WAIT_S) is work
    assert len(stops) == 1


def test_a_stop_after_the_request_settled_reaches_the_operation_it_started(sim_session):
    work, stops = _started_work()

    request = sim_session.start_request(lambda: work, label='SCAN')
    assert request.result(timeout=_WAIT_S) is work
    request.stop()

    assert stops == [threading.current_thread().name]


def test_a_request_that_started_nothing_has_nothing_to_stop(sim_session):
    request = sim_session.start_request(lambda: None, label='LED_ON')
    assert request.result(timeout=_WAIT_S) is None

    request.stop()


def test_a_held_stop_that_raises_is_reported_under_the_label_and_the_request_keeps_its_work(
    sim_session, centre_posts
):
    """Sent as the call returns, its raise is the person's answer; the window still gets the run."""
    refused = RuntimeError('the stop was not taken')

    def raising():
        raise refused

    work, stops = _started_work(raising)
    release = _hold_the_worker(sim_session)
    try:
        # Asked while the request is still queued: held until its call returns.
        request = sim_session.start_request(lambda: work, label='SCAN')
        request.stop()
    finally:
        release.set()

    assert request.result(timeout=_WAIT_S) is work
    assert len(stops) == 1
    told = [n for n in centre_posts if n.category == 'UI:SCAN']
    assert [(n.solicited, n.severity) for n in told] == [(True, Severity.ERROR)]


def test_a_request_sent_after_the_close_settles_closing_and_redraws_once(sim_session):
    sim_session.shutdown()
    ran = []
    redraw, runs, drawn = _redraw_counted()

    request = sim_session.start_request(lambda: ran.append(True), label='LED_ON', redraw=redraw)

    assert drawn.wait(_WAIT_S)
    assert isinstance(request.exception(timeout=_WAIT_S), SessionClosingError)
    assert ran == []
    assert runs == [True]


def test_a_request_still_queued_when_the_close_ends_the_worker_settles_closing(sim_session):
    release = _hold_the_worker(sim_session)
    ran = []
    redraw, runs, drawn = _redraw_counted()
    queued = sim_session.start_request(lambda: ran.append(True), label='LED_ON', redraw=redraw)
    try:
        sim_session.shutdown()
    finally:
        release.set()

    assert drawn.wait(_WAIT_S)
    assert isinstance(queued.exception(timeout=_WAIT_S), SessionClosingError)
    assert ran == []
    assert runs == [True]


def test_a_stop_queued_behind_a_running_request_runs_before_the_requests_queued_with_it(
    sim_session,
):
    release = _hold_the_worker(sim_session)
    order = []
    try:
        asked = sim_session.start_request(lambda: order.append('asked'), label='MOVE_Z')
        stop = sim_session.start_request(
            lambda: order.append('stop'), label='STOP', ahead_of_queue=True
        )
    finally:
        release.set()

    asked.result(timeout=_WAIT_S)
    stop.result(timeout=_WAIT_S)
    assert order == ['stop', 'asked']


def _after_the_callbacks_handed_so_far():
    """Wait for every done-callback handed so far: they run in order, on one thread.

    Handed so far, not every one an operation has: its ``exception()`` returns
    before its settling thread hands its callbacks, so a marker handed on its
    return can run first. A test waits for what a callback does, then for this.
    """
    ran = threading.Event()
    marker = Operation()
    concurrent.futures.Future.set_result(marker, None)
    marker.add_done_callback(lambda _done: ran.set())
    assert ran.wait(_WAIT_S), 'the callback thread never reached the marker'


@pytest.mark.parametrize(
    'sim_session', [{'microscope': 'LS850', 'objective_confirmed': None}], indirect=True
)
def test_a_still_its_operation_refuses_is_heard_once_under_the_requests_label(
    sim_session, centre_posts
):
    """The still's refusal settles in its operation, after the request returned."""
    request = sim_session.start_request(
        lambda: sim_session.manual_capture.start_save_still(bullseye=False, crosshairs=False),
        label='SAVE_STILL',
    )
    still = request.result(timeout=_WAIT_S)
    refused = still.exception(timeout=_WAIT_S)
    # The door reports the still from its done-callback, which can run after
    # this thread sees the refusal: wait for the report, then for every
    # callback handed with it.
    assert centre_posts.wait_for(lambda n: n.category == 'UI:SAVE_STILL', _WAIT_S)
    _after_the_callbacks_handed_so_far()

    assert (type(refused), refused.reason) == (ObjectiveUnknownError, 'objective_not_confirmed')
    heard = [
        (n.solicited, n.reason, n.shown) for n in centre_posts if n.category == 'UI:SAVE_STILL'
    ]
    assert heard == [(True, 'objective_not_confirmed', True)]


@pytest.mark.slow
@pytest.mark.parametrize('sim_session', [{'microscope': 'LS720'}], indirect=True)
def test_a_move_the_lid_stops_is_shown_once_under_the_requests_label(sim_session, centre_posts):
    """The LS720's lid read on the move's arrival poll ends it; the window that asked is told."""
    scope = sim_session.scope
    scope.motion.home()
    limits = scope.motion.axis_limits('X')
    start = scope.motion.get_current_position('X')
    far = limits.min_um if start - limits.min_um > limits.max_um - start else limits.max_um
    driver = scope._motion_driver
    polled = driver.target_status

    def lid_opens_at_the_first_poll(axis):
        # The lid opened mid-move: the simulated board's interlock, set on
        # the monitor's first poll so the move is surely under way.
        scope.simulation.interlock(lid_open=True)
        return polled(axis)

    driver.target_status = lid_opens_at_the_first_poll
    centre_posts.clear()

    request = sim_session.start_request(
        lambda: scope.motion.start_move_xy(x_um=far), label='MOVE_X'
    )
    move = request.result(timeout=_WAIT_S)
    stopped = move.exception(timeout=_WAIT_S)
    # Reported from the door's done-callback, which can run after this thread
    # sees the stop: wait for the report, then for every callback handed with it.
    assert centre_posts.wait_for(lambda n: n.category == 'UI:MOVE_X', _WAIT_S)
    _after_the_callbacks_handed_so_far()

    assert (type(stopped), stopped.reason) == (MoveStoppedError, 'lid_open_mid_move')
    shown = [(n.category, n.solicited, n.title) for n in centre_posts if n.shown]
    assert shown == [('UI:MOVE_X', True, 'Lid Open')]


def test_a_move_whose_fault_the_monitor_reported_is_shown_once(
    sim_session, centre_posts, monkeypatch
):
    """The door reports the same object the monitor did: one outcome, shown once.

    Green before the door followed moves too, when only the monitor told it;
    it fails if the door's report of the settled move shows it again.
    """
    home_sim_scope(sim_session.scope)
    motion = sim_session.scope.motion
    real_status = motion._read_target_status
    # a stand-in by design: a Z that never arrives, a stall the simulator
    # cannot yet produce; the monitor's stall window shortened to match.
    monkeypatch.setattr(
        motion, '_read_target_status', lambda ax: False if ax == 'Z' else real_status(ax)
    )
    monkeypatch.setattr(motion, '_MOVE_STALL_WINDOW_S', 0.3)
    centre_posts.clear()

    request = sim_session.start_request(
        lambda: motion.start_move_z(motion.get_current_position('Z') + 100.0), label='MOVE_Z'
    )
    move = request.result(timeout=_WAIT_S)
    fault = move.exception(timeout=_WAIT_S)
    _after_the_callbacks_handed_so_far()

    assert (type(fault), fault.reason) == (MoveFaultError, 'stalled')
    shown = [n.category for n in centre_posts if n.reason == 'stalled' and n.shown]
    assert shown == ['Motion'], 'shown once, as the monitor told it'
