# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A status listener may read anything the session answers, and stop what it hears begin.

A listener is called on the thread that made the change, before the call
that made it returns. Told while that thread held a lock of the recording
engine, the run's start or a lane's queue, a listener that read
``held_by_other()``, or stopped the recording it heard begin, waited for its
own caller: the start never returned, a STOP pressed after it never reached
the board, and nothing was said. So a tell waits until the lock is let go.

Every call here that could wait for good runs on a thread of its own and is
given a bound, so a listener told under a lock again fails its test by name
and the suite goes on.
"""

import threading

import pytest

import _lumascope.modules.manual_recording as manual_recording_module
from _lumascope.modules import activity_claim
from _lumascope.modules.activity_claim import ActivityClaim
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.sequential_io_executor import IOTask
from _lumascope.modules.video_recording import VideoRecordingEngine
from tests.settings_fixtures import complete_settings

_BOUND_S = 15.0


def _answer(call):
    """What ``call`` returns, or its raise; a call that does not return in time fails the test."""
    answered, raised = [], []

    def ask():
        try:
            answered.append(call())
        except BaseException as ex:
            raised.append(ex)

    asker = threading.Thread(target=ask, daemon=True)
    asker.start()
    asker.join(_BOUND_S)
    assert not asker.is_alive(), f'{call} never returned: its listener waits for its own caller'
    if raised:
        raise raised[0]
    return answered[0]


@pytest.fixture
def session(tmp_path):
    """A homed session, its close given a bound: after a hung start a close hangs too."""
    session = ScopeSession.create(
        complete_settings(
            microscope='LS850',
            live_folder=str(tmp_path),
            video_recording_format='mp4',
            frame={'width': 200, 'height': 160},
            BF={'exposure_ms': 1.0, 'acquire': 'image'},
            Ex488={'exposure_ms': 1.0, 'illumination_ma': 100.0, 'acquire': 'image'},
        ),
        simulate=True,
    )
    session.startup_motion()
    yield session
    _answer(session.shutdown)


class TestARecording:
    @pytest.mark.parametrize(
        'stop',
        [
            lambda session: session.manual_recording.stop(),
            lambda session: session.scope.motion.stop_motion(),
        ],
        ids=['stop', 'STOP'],
    )
    def test_a_listener_stops_the_recording_it_hears_begin(self, session, stop):
        def stop_it():
            if session.manual_recording.is_recording:
                stop(session)

        session.add_status_listener(stop_it)
        operation = _answer(session.manual_recording.start)
        assert operation.result(timeout=_BOUND_S).end_reason == 'stopped'

    def test_a_stop_asked_as_the_recording_takes_the_scope_ends_it_as_it_goes_live(self, session):
        # The first edge is the scope taken, before the recording is live: a
        # stop asked there, and nowhere after, is kept.
        recording = session.manual_recording
        live_when_asked = []

        def stop_once():
            if session.something_to_stop and not live_when_asked:
                live_when_asked.append(recording.is_recording)
                recording.stop()

        session.add_status_listener(stop_once)
        operation = _answer(recording.start)
        assert live_when_asked == [False]
        assert not recording.is_recording
        assert operation.result(timeout=_BOUND_S).end_reason == 'stopped'

    def test_a_listener_gives_up_the_recording_it_hears_begin(self, session):
        session.add_status_listener(session.discard_pending_video)
        operation = _answer(session.manual_recording.start)
        assert operation.result(timeout=_BOUND_S).end_reason == 'discarded'
        assert session.live_work.work == ()

    def test_a_listener_stops_it_again_as_it_closes(self, session):
        recording = session.manual_recording
        heard_closed = []

        def stop_it_again():
            if recording.is_draining and not recording.is_recording:
                heard_closed.append(True)
                recording.stop()

        operation = _answer(recording.start)
        session.add_status_listener(stop_it_again)
        _answer(recording.stop)
        assert heard_closed
        assert operation.result(timeout=_BOUND_S).end_reason == 'stopped'

    def test_a_listener_waits_for_a_lock_the_stopping_thread_holds(self, session):
        # A script's own lock, held while it calls the API and taken in its
        # listener: the stop's own edge is heard on the stopping thread, so
        # it is one that thread can take twice.
        script = threading.RLock()
        live = threading.Event()

        def take_the_scripts_lock():
            if session.manual_recording.is_recording:
                live.set()
            if live.is_set():
                with script:
                    pass

        session.add_status_listener(take_the_scripts_lock)
        started = []

        def stop_under_the_scripts_lock():
            with script:
                starter = threading.Thread(
                    target=lambda: started.append(session.manual_recording.start()), daemon=True
                )
                starter.start()
                assert live.wait(_BOUND_S), 'the recording was never heard live'
                session.manual_recording.stop()
            return starter

        _answer(stop_under_the_scripts_lock).join(_BOUND_S)
        assert started, 'the start never returned'
        assert started[0].result(timeout=_BOUND_S).end_reason == 'stopped'

    def test_the_last_status_heard_is_the_sessions(self, session, monkeypatch):
        # The stop's own edge is read while the recording is still being
        # saved, and stored only once its end has been told on another thread.
        closing_read, over = threading.Event(), threading.Event()
        kept, told_meanwhile = {}, []
        real_finalize = VideoRecordingEngine._finalize_locked

        def finalize_after_the_closing_read(engine, take):
            assert closing_read.wait(_BOUND_S), 'the stop was never told'
            return real_finalize(engine, take)

        monkeypatch.setattr(
            VideoRecordingEngine, '_finalize_locked', finalize_after_the_closing_read
        )
        operation = _answer(session.manual_recording.start)

        def keep():
            work = session.status.live_work.work
            if threading.current_thread() is not stopper:
                kept['work'] = work
                if closing_read.is_set() and not work:
                    over.set()
                return
            closing_read.set()
            told_meanwhile.append(over.wait(_BOUND_S))
            kept['work'] = work

        stopper = threading.Thread(target=session.manual_recording.stop, daemon=True)
        session.add_status_listener(keep)
        stopper.start()
        operation.result(timeout=2 * _BOUND_S)
        stopper.join(_BOUND_S)
        assert not stopper.is_alive()
        assert told_meanwhile[0], "the recording's end waited for its stop to be told"
        assert kept['work'] == session.live_work.work == ()

    def test_STOP_is_lit_while_the_start_waits_and_a_stop_asked_then_ends_it(
        self, session, monkeypatch
    ):
        # The start waits for a change to come into force, up to two
        # exposures: the scope is taken, so STOP is lit before the wait.
        lit, at_the_wait = [], []
        stoppers = []
        real_wait = manual_recording_module.wait_for_changes_in_force

        def wait_with_a_stop_asked(*args, **kwargs):
            at_the_wait.extend(lit[-1:])
            stoppers.append(threading.Thread(target=session.manual_recording.stop, daemon=True))
            stoppers[0].start()
            return real_wait(*args, **kwargs)

        monkeypatch.setattr(
            manual_recording_module, 'wait_for_changes_in_force', wait_with_a_stop_asked
        )
        session.add_status_listener(lambda: lit.append(session.something_to_stop))
        operation = _answer(session.manual_recording.start)
        assert at_the_wait == [True], 'STOP was dark while the recording was set up'
        assert operation.result(timeout=_BOUND_S).end_reason == 'stopped'
        stoppers[0].join(_BOUND_S)


class TestARun:
    def test_a_listener_reads_who_holds_the_scope_and_the_last_runs_progress(self, session):
        first = _answer(session.protocol_runner.start_composite)
        first.result(timeout=2 * _BOUND_S)
        heard = []

        def read():
            heard.append((session.held_by_other(), session.last_run().progress().is_live))

        session.add_status_listener(read)
        heard.clear()
        second = _answer(session.protocol_runner.start_composite)
        assert (True, True) in heard, f'the run was not heard as it began: {heard}'
        assert second.result(timeout=2 * _BOUND_S).status == 'completed'

    def test_a_listener_that_presses_STOP_as_a_run_starts_ends_the_run(self, session):
        def press_stop():
            if session.held_by_other():
                session.scope.motion.stop_motion()

        session.add_status_listener(press_stop)
        run = _answer(session.protocol_runner.start_composite)
        outcome = run.result(timeout=2 * _BOUND_S)
        assert (outcome.status, outcome.reason) == ('aborted', 'stage_stopped')


def test_a_listener_told_of_a_silent_sessions_end_starts_work_on_the_lane_that_ended_it(
    session, monkeypatch
):
    # A client takes control and goes away while a task keeps the camera lane
    # busy and another waits behind it. The lane ends the session as it judges
    # the waiting task, and the listener takes a still on that same lane.
    under_way, let_go = threading.Event(), threading.Event()
    lane = session.camera_executor

    def keep_the_lane():
        under_way.set()
        let_go.wait(_BOUND_S)

    lane.put(IOTask(action=keep_the_lane))
    assert under_way.wait(_BOUND_S)
    waiting = lane.put(IOTask(action=lambda: 'ran'), return_future=True)
    session.take_control('plate reader')
    stills = []

    def take_a_still():
        if session.control is None and not stills:
            stills.append(None)
            stills[0] = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)

    session.add_status_listener(take_a_still)
    monkeypatch.setattr(activity_claim, 'CONTROL_SILENCE_S', 0.0)
    let_go.set()

    assert waiting.result(timeout=_BOUND_S) == 'ran'
    assert session.control is None
    assert stills[0].result(timeout=_BOUND_S)


def test_two_edges_made_in_one_step_are_heard_once_with_the_state_after_both():
    heard = []
    claim = ActivityClaim(on_transition=lambda: heard.append(claim.owner))
    with claim.telling_after():
        claim.try_claim('recording').release()
        assert heard == []
    assert heard == [None]
