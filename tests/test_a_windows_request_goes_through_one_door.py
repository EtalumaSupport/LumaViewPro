# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``ScopeSession.start_request``: a window's one door for a person's request.

The call runs on the session's one ordered worker; what it raises is
reported once under ``UI:<label>``; the redraw runs once whatever the
outcome; and the returned ``Operation`` settles on every path: with the
call's return, with its raise, or with ``SessionClosingError`` when the
session closed before the call ran. A Stop goes ahead of every request
still queued.
"""

from __future__ import annotations

import threading

from _lumascope.modules.exceptions import SessionClosingError
from _lumascope.modules.notification_center import Severity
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
        stop = sim_session.start_request(lambda: order.append('stop'), label='STOP', stop=True)
    finally:
        release.set()

    asked.result(timeout=_WAIT_S)
    stop.result(timeout=_WAIT_S)
    assert order == ['stop', 'asked']
