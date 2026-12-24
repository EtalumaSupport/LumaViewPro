# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Anything slow is a job, for every call alike.

A call runs on a thread of its own and its route waits what the client
says it will wait (``Prefer: wait``, 2 s by default, at most 60 s, the
wait applied named in ``Preference-Applied``). A call still running then
is ``202 Accepted`` with the job's address, and the job, read with its
own ``Prefer: wait``, ends ``completed`` with the result a 200 would have
carried, ``failed`` with the problem, or ``stopped`` when a stop ended it,
its result or notice kept; reading it is 200 whatever its status. A
member's own progress report is the job's ``progress``. A running call a
member hands back is a job too: the call is answered that job once it
returns, whatever the client's wait, and makes no job of its own; every
such call takes the next id. A job answered in a body is ``202``, with
where and how soon to read it, while it runs, and ``200`` once it has
ended. ``POST .../stop`` on it is its operation's stop, answered the job,
which ends as the stop leaves it -- a stopped run ``stopped`` with its
outcome ``aborted``, a still, which has no stop, as it would have -- and
a stop the scope refuses is the answer; a stop after the job ended
answers the job, its result kept. A call adopted as a job holds no
operation, and its stop is ``409`` ``not_stoppable``. ``DELETE`` forgets
an ended job and refuses a running one, ``409`` ``job_running``. Past the
live limit a call is refused before it runs, and many clients waiting on
jobs hold no thread a new call needs.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import gc
import threading
import time

import pytest
from fastapi.testclient import TestClient

import _lumascope.rest.jobs
from _lumascope.modules import wall_time
from _lumascope.modules.axes import Axis, HomeTarget
from _lumascope.modules.exceptions import (
    INTERNAL_FAULT_SENTENCE,
    STOPPED_MID_MOVE,
    HoldEndedError,
    HomingStoppedError,
    MoveStoppedError,
    MoveSupersededError,
)
from _lumascope.modules.notification_center import UNTYPED_FAULT_TITLE
from _lumascope.modules.operation import Operation
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest import problems
from _lumascope.rest.app import build_app
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings
from tests.test_the_event_stream_carries_what_the_scope_tells import _serving


@pytest.fixture
def live(tmp_path):
    folder = tmp_path / 'live'
    folder.mkdir()
    return folder


@pytest.fixture
def session(live):
    s = ScopeSession.create(complete_settings(live_folder=str(live)), simulate=True)
    yield s
    s.shutdown()


@pytest.fixture
def client(session):
    # One event loop for every request, as the server runs.
    with TestClient(build_app(session)) as client:
        yield client


@pytest.fixture
def held(session, monkeypatch):
    """``leds_off`` held until the test lets it go, then done as the scope does it."""
    release = threading.Event()
    calls = []
    real = session.scope.illumination.leds_off

    def leds_off():
        calls.append(1)
        assert release.wait(10)
        return real()

    monkeypatch.setattr(session.scope.illumination, 'leds_off', leds_off)
    release.calls = calls
    yield release
    release.set()


def test_a_call_past_the_clients_wait_is_a_job_that_ends_in_its_answer(client, held):
    accepted = client.post('/api/v1/scope/illumination/leds_off', headers={'Prefer': 'wait=0'})

    assert accepted.status_code == 202
    job = accepted.json()
    assert accepted.headers['Location'] == f'/api/v1/jobs/{job["id"]}'
    assert accepted.headers['Retry-After'] == str(_lumascope.rest.jobs.RETRY_AFTER_S)
    assert accepted.headers['Preference-Applied'] == 'wait=0'
    assert (job['member'], job['status'], job['ended']) == (
        'scope/illumination/leds_off',
        'running',
        None,
    )
    assert 'result' not in job

    held.set()
    ended = client.get(accepted.headers['Location'], headers={'Prefer': 'wait=10'})

    assert ended.status_code == 200
    assert ended.json()['status'] == 'completed'
    assert ended.json()['result'] is None
    assert ended.json()['ended'] is not None


def test_a_call_that_ends_as_its_wait_runs_out_is_answered_its_own_answer(
    session, held, monkeypatch
):
    """A call that ends between its client's wait and its listing as a job is
    answered as a call that ended within the wait is: 200 with its own
    answer, never a job body under the member's 200."""
    ended = threading.Event()
    real_end = _lumascope.rest.jobs.JobRegistry._end
    real_adopt = _lumascope.rest.jobs.JobRegistry.adopt

    def end(self, job, answer):
        real_end(self, job, answer)
        ended.set()

    def adopt(self, job):
        # a stand-in by design: lets the held call end after the wait ran out
        # and before the job is listed, a window no scheduling reaches on its own.
        held.set()
        assert ended.wait(10)
        return real_adopt(self, job)

    monkeypatch.setattr(_lumascope.rest.jobs.JobRegistry, '_end', end)
    monkeypatch.setattr(_lumascope.rest.jobs.JobRegistry, 'adopt', adopt)
    with TestClient(build_app(session)) as client:
        answered = client.post('/api/v1/scope/illumination/leds_off', headers={'Prefer': 'wait=0'})

    assert answered.status_code == 200, answered.text
    assert answered.json() is None
    assert answered.headers['Preference-Applied'] == 'wait=0'
    assert 'Location' not in answered.headers


def test_a_job_read_as_finished_has_its_end_time_however_soon_it_is_read():
    # Read as soon as its end is recorded: the status and the end time are
    # one record, so no read sees the one without the other.
    async def read_as_it_ends():
        jobs = _lumascope.rest.jobs.JobRegistry(ended=lambda job: None)
        answer = problems.result(None, None)
        job = jobs.run(
            lambda: answer,
            'scope/illumination/leds_off',
            'request-1',
            member='scope/illumination/leds_off',
            requested=wall_time.now(),
            progress=None,
        )
        jobs.adopt(job)
        await jobs.answer(job)
        return jobs.get(job.id).view(), answer

    view, answer = asyncio.run(read_as_it_ends())

    assert view['status'] == 'completed'
    assert view['ended'] == answer.ended.isoformat()


@pytest.mark.parametrize('prefer', ['wait=3; note=x', 'wait="3"', 'note=x, wait=3'])
def test_a_wait_is_read_in_every_form_rfc_7240_writes(client, prefer):
    answered = client.get('/api/v1/app_version', headers={'Prefer': prefer})

    assert answered.headers['Preference-Applied'] == 'wait=3'


@pytest.mark.parametrize('prefer', ['respond-async', 'respond-async, wait=30'])
def test_a_call_asked_to_respond_async_is_answered_at_once_as_its_job(client, held, prefer):
    """``respond-async`` is a wait of none, and wins over a ``wait`` beside it."""
    accepted = client.post('/api/v1/scope/illumination/leds_off', headers={'Prefer': prefer})

    assert accepted.status_code == 202
    assert accepted.headers['Preference-Applied'] == 'respond-async'
    held.set()
    client.get(accepted.headers['Location'], headers={'Prefer': 'wait=10'})


def test_a_wait_that_is_no_whole_number_is_ignored_and_the_call_runs_once(session, monkeypatch):
    # Sent as a raw latin-1 byte to a real server, which reads '\xb2' as
    # U+00B2, a superscript two, a digit to str.isdigit that float will not
    # read; the TestClient re-encodes it as two characters, U+00C2 then
    # U+00B2, which no reader takes for a digit. Read after the
    # call had started, it answered 500 and left the call running with no job.
    calls = []
    real = session.scope.illumination.leds_off

    def leds_off():
        calls.append(1)
        return real()

    monkeypatch.setattr(session.scope.illumination, 'leds_off', leds_off)

    with _serving(session) as client:
        answered = client.post(
            '/api/v1/scope/illumination/leds_off', headers={'Prefer': b'wait=\xb2'}
        )

    assert answered.status_code == 200, answered.text
    assert 'Preference-Applied' not in answered.headers
    assert calls == [1]


def test_a_call_inside_the_wait_is_answered_and_the_wait_is_capped(client):
    answered = client.get('/api/v1/app_version', headers={'Prefer': 'wait=999'})

    assert answered.status_code == 200
    assert answered.headers['Preference-Applied'] == f'wait={int(_lumascope.rest.jobs.WAIT_CAP_S)}'
    unsaid = client.get('/api/v1/app_version')
    assert 'Preference-Applied' not in unsaid.headers


def test_an_operations_job_names_no_wait_applied_as_a_slow_calls_does(client, session, held):
    """``Preference-Applied`` on a 202 tells a call that outlived its wait from an operation's job, as ``lvp.call`` reads it."""
    home_sim_scope(session.scope)
    wait = {'Prefer': 'wait=0'}

    started = client.post('/api/v1/scope/motion/start_move_z', json={'z_um': 3000.0}, headers=wait)
    slow = client.post('/api/v1/scope/illumination/leds_off', headers=wait)

    assert started.json()['member'] == 'scope/motion/start_move_z'
    assert 'Preference-Applied' not in started.headers
    assert slow.status_code == 202
    assert slow.headers['Preference-Applied'] == 'wait=0'


def test_a_job_that_fails_reads_200_with_its_problem(client, session, monkeypatch):
    release = threading.Event()

    def fails():
        assert release.wait(10)
        raise ValueError('bad shape (3,)')

    monkeypatch.setattr(session.scope.illumination, 'leds_off', fails)
    accepted = client.post('/api/v1/scope/illumination/leds_off', headers={'Prefer': 'wait=0'})
    release.set()

    ended = client.get(accepted.headers['Location'], headers={'Prefer': 'wait=10'})

    assert ended.status_code == 200
    job = ended.json()
    assert job['status'] == 'failed'
    assert (job['error']['status'], job['error']['title'], job['error']['detail']) == (
        500,
        UNTYPED_FAULT_TITLE,
        INTERNAL_FAULT_SENTENCE,
    )


def test_an_answer_the_wire_cannot_carry_is_a_failed_job_and_the_listing_still_reads(
    client, session, monkeypatch
):
    # JSON has no NaN. Found only when the answer was rendered, a NaN held
    # by a job failed every read of it and of the whole job listing; refused
    # where the call ends, the job holds the problem.
    release = threading.Event()

    # a stand-in by design: no simulated member answers NaN; the camera's
    # cached gain did, from a fault the simulator cannot produce.
    def answers_nan():
        assert release.wait(10)
        return float('nan')

    monkeypatch.setattr(session.scope.camera, 'read_gain_db', answers_nan)
    accepted = client.get('/api/v1/scope/camera/read_gain_db', headers={'Prefer': 'wait=0'})
    release.set()

    ended = client.get(accepted.headers['Location'], headers={'Prefer': 'wait=10'})

    assert ended.status_code == 200
    job = ended.json()
    assert job['status'] == 'failed'
    assert (job['error']['status'], job['error']['kind']) == (500, 'fault')
    assert job['error']['reason'] == 'no_wire_form'
    assert client.get('/api/v1/jobs').status_code == 200


def test_a_start_members_progress_is_its_jobs_progress(client, live):
    """A start member that reports to a callback: its route answers the
    operation's job at once, and the job's progress is the call's own
    report."""
    accepted = _answered_as_its_job(
        client.post('/api/v1/start_make_logs_zip', json={'output_dir': 'reports'})
    )

    job = client.get(f'/api/v1/jobs/{accepted["id"]}', headers={'Prefer': 'wait=30'}).json()

    assert job['status'] == 'completed'
    assert job['member'] == 'start_make_logs_zip'
    assert job['progress']['progress_pct'] == 100.0
    assert (live / job['result']['path']['name']).is_file()


def test_a_running_call_a_member_hands_back_is_a_job(client):
    job = _answered_as_its_job(client.post('/api/v1/scope/motion/start_home'))

    assert job['member'] == 'scope/motion/start_home'
    ended = client.get(f'/api/v1/jobs/{job["id"]}', headers={'Prefer': 'wait=30'}).json()
    assert ended['status'] == 'completed'
    # Only a run's operation has files of its own to name.
    assert 'files' not in ended
    assert client.get('/api/v1/jobs').json()[0]['id'] == job['id']


def test_a_start_that_ends_after_its_client_has_closed_is_its_own_end_and_no_fault(session, caplog):
    """A move still running when the client's ``with`` ends ends as the move does, and tells no one.

    The guide's way to test a client: the job's loop closes with the
    ``with``, and the move is stopped by the session's shutdown after it.
    The motor board runs at its own speed, so the move is still under way
    when the shutdown comes: on the fast tier a loaded host reached the top
    first, and the move ended arrived, with nothing to stop.
    """
    home_sim_scope(session.scope)
    session.scope._motion_driver.set_timing_mode('realistic')
    top = session.scope.motion.axis_limits('Z').max_um
    with TestClient(build_app(session)) as client:
        started = client.post(
            '/api/v1/scope/motion/start_move_z',
            json={'z_um': top},
            headers={'Prefer': 'respond-async'},
        )
        assert (started.status_code, started.json()['status']) == (202, 'running')
    with caplog.at_level('INFO', logger='LVP.outcomes'):
        session.shutdown()

    outcomes = [r.getMessage() for r in caplog.records if r.name == 'LVP.outcomes']
    assert any('MoveStoppedError' in line for line in outcomes), outcomes
    assert not [line for line in outcomes if '[Operation] raised' in line], outcomes


def test_a_job_that_ends_after_its_client_has_gone_is_read_ended_by_the_next(session, held):
    """One application is one registry: a call that outlived its client's
    ``with`` and ended after it is read ended through the next ``with``."""
    app = build_app(session)
    with TestClient(app) as first:
        accepted = first.post('/api/v1/scope/illumination/leds_off', headers={'Prefer': 'wait=0'})
        assert (accepted.status_code, accepted.json()['status']) == (202, 'running')
    held.set()
    with TestClient(app) as second:
        ended = second.get(accepted.headers['Location'], headers={'Prefer': 'wait=10'})

    assert (ended.status_code, ended.json()['status']) == (200, 'completed')


def _answered_as_its_job(answer):
    """The job *answer* carries, which is 202 with where and how soon to read it while the job runs, 200 once it has ended."""
    job = answer.json()
    if job['status'] == 'running':
        assert answer.status_code == 202, job
        assert answer.headers['Location'] == f'/api/v1/jobs/{job["id"]}'
        assert answer.headers['Retry-After'] == str(_lumascope.rest.jobs.RETRY_AFTER_S)
    else:
        assert answer.status_code == 200, job
        assert 'Retry-After' not in answer.headers
    return job


def _posted(client, path, **kwargs):
    """POST *path* on a thread of its own; the thread, and a list its answer lands in."""
    answers = []
    poster = threading.Thread(target=lambda: answers.append(client.post(path, **kwargs)))
    poster.start()
    return poster, answers


def test_a_start_that_outlives_the_clients_wait_is_one_job_its_operation(
    client, session, monkeypatch
):
    """The client is handed the operation's own job, never a job of the call around it."""
    home_sim_scope(session.scope)
    reached, release = threading.Event(), threading.Event()
    real = session.scope.motion.start_move_z_by

    def dispatched_once_released(*args, **kwargs):
        reached.set()
        assert release.wait(10)
        return real(*args, **kwargs)

    # a stand-in by design: holds the start past the client's wait; the
    # simulated board dispatches a move at once.
    monkeypatch.setattr(session.scope.motion, 'start_move_z_by', dispatched_once_released)
    poster, answers = _posted(
        client,
        '/api/v1/scope/motion/start_move_z_by',
        json={'dz_um': 10.0},
        headers={'Prefer': 'wait=0'},
    )
    assert reached.wait(10)
    release.set()
    poster.join(10)

    (started,) = answers
    job = _answered_as_its_job(started)
    # Listed once the answered job has ended: by then the call has returned
    # whatever it hands back, so a job of its operation would be held too.
    client.get(f'/api/v1/jobs/{job["id"]}', headers={'Prefer': 'wait=30'})
    assert [j['id'] for j in client.get('/api/v1/jobs').json()] == [job['id']]


def test_a_run_started_past_the_clients_wait_is_stopped_by_the_job_it_answered(
    client, session, monkeypatch
):
    home_sim_scope(session.scope)
    session.set_channel_settings('BF', acquire='image')
    reached, release = _scans_held_at_their_first_step(session, monkeypatch)
    runner = session.protocol_runner
    held_start = runner.start_single_scan
    dispatching, dispatch = threading.Event(), threading.Event()

    def dispatched_once_released(*args, **kwargs):
        dispatching.set()
        assert dispatch.wait(10)
        return held_start(*args, **kwargs)

    # a stand-in by design: holds the run's start past the client's wait; a
    # simulated run prepares inside it.
    monkeypatch.setattr(runner, 'start_single_scan', dispatched_once_released)
    protocol = client.post('/api/v1/create_empty_protocol').json()['handle']
    assert client.post('/api/v1/add_step', json={'protocol': protocol}).status_code == 200
    try:
        poster, answers = _posted(
            client,
            '/api/v1/protocol_runner/start_single_scan',
            json={'protocol': protocol, 'enable_image_saving': False},
            headers={'Prefer': 'wait=0'},
        )
        assert dispatching.wait(10)
        dispatch.set()
        poster.join(10)
        assert reached.wait(30)
        (started,) = answers
        location = started.headers['Location']

        stopping = client.post(f'{location}/stop')

        assert stopping.status_code == 202
        assert stopping.json()['progress']['is_stopping'] is True
    finally:
        dispatch.set()
        release.set()
    ended = client.get(location, headers={'Prefer': 'wait=30'}).json()
    assert (ended['result']['status'], ended['result']['reason']) == ('aborted', 'stopped')


def test_a_start_is_answered_on_return_whatever_the_clients_wait(client, session, monkeypatch):
    """``Prefer: wait`` is a blocking call's: a start answers its running job once dispatched."""
    home_sim_scope(session.scope)
    session.set_channel_settings('BF', acquire='image')
    reached, release = _scans_held_at_their_first_step(session, monkeypatch)
    protocol = client.post('/api/v1/create_empty_protocol').json()['handle']
    assert client.post('/api/v1/add_step', json={'protocol': protocol}).status_code == 200
    try:
        poster, answers = _posted(
            client,
            '/api/v1/protocol_runner/start_single_scan',
            json={'protocol': protocol, 'enable_image_saving': False},
            headers={'Prefer': 'wait=60'},
        )
        assert reached.wait(30)
        # Bounded far below the client's wait: a route that spent the wait on
        # the run would still be waiting, since the run is held here.
        poster.join(10)

        (started,) = answers
        assert started.status_code == 202
        assert started.json()['status'] == 'running'
    finally:
        release.set()
        poster.join(30)
    client.get(started.headers['Location'], headers={'Prefer': 'wait=30'})


@pytest.mark.slow
def test_an_adopted_call_is_not_stoppable_and_is_forgotten_only_once_ended(client, held):
    accepted = client.post('/api/v1/scope/illumination/leds_off', headers={'Prefer': 'wait=0'})
    location = accepted.headers['Location']

    stopped = client.post(f'{location}/stop')
    forgotten = client.delete(location)
    assert (stopped.status_code, stopped.json()['reason']) == (409, 'not_stoppable')
    assert (forgotten.status_code, forgotten.json()['reason']) == (409, 'job_running')
    assert client.get(location).json()['status'] == 'running'

    held.set()
    client.get(location, headers={'Prefer': 'wait=10'})
    assert client.delete(location).status_code == 204
    assert client.get(location).status_code == 404


def test_a_stop_after_the_run_ended_answers_the_job_with_its_result_kept(client, session):
    """A client's stop that lands just after the run ended loses nothing.

    It answers the ended job, its outcome in ``result``, and the job is
    still read at its id.
    """
    home_sim_scope(session.scope)
    session.set_channel_settings('BF', acquire='image')
    protocol = client.post('/api/v1/create_empty_protocol').json()['handle']
    assert client.post('/api/v1/add_step', json={'protocol': protocol}).status_code == 200
    job = client.post(
        '/api/v1/protocol_runner/start_single_scan',
        json={'protocol': protocol, 'enable_image_saving': False},
    ).json()
    location = f'/api/v1/jobs/{job["id"]}'
    ended = client.get(location, headers={'Prefer': 'wait=30'}).json()
    assert ended['status'] == 'completed'

    late = _answered_as_its_job(client.post(f'{location}/stop'))

    assert (late['id'], late['status'], late['result']) == (job['id'], 'completed', ended['result'])
    assert client.get(location).json()['result'] == ended['result']


@pytest.mark.slow
def test_a_running_job_is_not_forgotten(client, session, monkeypatch):
    """``DELETE`` forgets only an ended job: a running run is refused and runs on."""
    home_sim_scope(session.scope)
    session.set_channel_settings('BF', acquire='image')
    reached, release = _scans_held_at_their_first_step(session, monkeypatch)
    protocol = client.post('/api/v1/create_empty_protocol').json()['handle']
    assert client.post('/api/v1/add_step', json={'protocol': protocol}).status_code == 200
    try:
        job = client.post(
            '/api/v1/protocol_runner/start_single_scan',
            json={'protocol': protocol, 'enable_image_saving': False},
        ).json()
        assert reached.wait(30)
        location = f'/api/v1/jobs/{job["id"]}'

        refused = client.delete(location)

        assert (refused.status_code, refused.json()['reason']) == (409, 'job_running')
        running = client.get(location).json()
        assert (running['status'], running['progress']['is_stopping']) == ('running', False)
    finally:
        release.set()
    ended = client.get(location, headers={'Prefer': 'wait=30'}).json()
    assert ended['result']['status'] == 'completed'


def _scans_held_at_their_first_step(session, monkeypatch):
    """The shared runner's scans, each held at its first step until *release* is set.

    ``step_started`` is delivered on the run's own thread on a host with no
    UI dispatcher, as the server is, so the run waits in it.
    """
    reached, release = threading.Event(), threading.Event()
    runner = session.protocol_runner
    real = runner.start_single_scan

    def held(*args, events, **kwargs):
        def step_started(started):
            events.step_started(started)
            reached.set()
            release.wait(30)

        return real(*args, events=dataclasses.replace(events, step_started=step_started), **kwargs)

    monkeypatch.setattr(runner, 'start_single_scan', held)
    return reached, release


@pytest.mark.slow
def test_a_run_job_stopped_while_it_runs_reads_stopped_its_outcome_kept(
    client, session, monkeypatch
):
    home_sim_scope(session.scope)
    session.set_channel_settings('BF', acquire='image')
    reached, release = _scans_held_at_their_first_step(session, monkeypatch)
    protocol = client.post('/api/v1/create_empty_protocol').json()['handle']
    assert client.post('/api/v1/add_step', json={'protocol': protocol}).status_code == 200
    try:
        job = client.post(
            '/api/v1/protocol_runner/start_single_scan',
            json={'protocol': protocol, 'enable_image_saving': False},
        ).json()
        assert reached.wait(30)
        location = f'/api/v1/jobs/{job["id"]}'
        running = client.get(location).json()
        assert running['status'] == 'running'
        assert (running['progress']['is_live'], running['progress']['is_stopping']) == (True, False)

        stopping = _answered_as_its_job(client.post(f'{location}/stop'))

        assert (stopping['id'], stopping['status']) == (job['id'], 'running')
        assert stopping['progress']['is_stopping'] is True
    finally:
        release.set()
    ended = client.get(location, headers={'Prefer': 'wait=30'}).json()
    assert ended['status'] == 'stopped'
    assert (ended['result']['status'], ended['result']['reason']) == ('aborted', 'stopped')


def test_a_stop_is_answered_while_the_loops_shared_pool_is_full(client):
    """A stop never waits behind the previews and encodes that fill the loop's default pool."""
    full = threading.Event()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)

    async def fill_the_pool():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(pool)
        for _ in range(2):
            loop.run_in_executor(None, full.wait, 30)

    job = _answered_as_its_job(
        client.post('/api/v1/scope/motion/start_home', headers={'Prefer': 'wait=0'})
    )
    client.portal.call(fill_the_pool)
    try:
        stopper, answers = _posted(client, f'/api/v1/jobs/{job["id"]}/stop')
        stopper.join(10)

        # The stop came back: this scope refuses a running home's stop, and a
        # home that ended first is answered as its job.
        (answer,) = answers
        assert answer.json().get('reason', answer.json().get('id')) in (
            'home_not_stoppable',
            job['id'],
        )
    finally:
        full.set()
        pool.shutdown()


def test_a_runs_job_names_its_files_job_which_ends_once_they_are_written(client, session, live):
    """A run's job ends as the run lets go of the scope; its images are written after.

    The run's job names the job of its files, which a client waits on by
    ``Prefer: wait`` before it reads the run's folder or starts the next run,
    which is refused ``'files_writing'`` until then.
    """
    home_sim_scope(session.scope)
    session.set_channel_settings('BF', acquire='image')
    protocol = client.post('/api/v1/create_empty_protocol').json()['handle']
    for _ in range(2):
        assert client.post('/api/v1/add_step', json={'protocol': protocol}).status_code == 200
    start = '/api/v1/protocol_runner/start_single_scan'

    run = client.post(start, json={'protocol': protocol}).json()
    ended = client.get(f'/api/v1/jobs/{run["id"]}', headers={'Prefer': 'wait=30'}).json()
    assert ended['status'] == 'completed', ended
    assert 'files' in ended, ended
    files_job = f'/api/v1/jobs/{ended["files"]["id"]}'
    files = client.get(files_job, headers={'Prefer': 'wait=30'}).json()

    assert files['status'] == 'completed', files
    assert (files['result']['status'], files['result']['written']) == ('written', 2)
    assert len(list((live / ended['progress']['run_dir']['name']).glob('*.tiff'))) == 2
    # The same files job however often the run's job is read.
    assert client.get(f'/api/v1/jobs/{run["id"]}').json()['files']['id'] == files['id']
    again = _answered_as_its_job(client.post(start, json={'protocol': protocol}))
    client.get(f'/api/v1/jobs/{again["id"]}', headers={'Prefer': 'wait=30'})


def test_a_job_is_passed_as_an_argument_by_its_id(client, session, monkeypatch):
    home_sim_scope(session.scope)
    held = threading.Event()
    real_leds_off = session.scope.illumination.leds_off

    def leds_off_once_released(*args, **kwargs):
        assert held.wait(10)
        return real_leds_off(*args, **kwargs)

    # Held so it is a job, adopted, when the client's wait ends.
    monkeypatch.setattr(session.scope.illumination, 'leds_off', leds_off_once_released)
    session.set_channel_settings('BF', acquire='image')
    reached, release = _scans_held_at_their_first_step(session, monkeypatch)
    protocol = client.post('/api/v1/create_empty_protocol').json()['handle']
    assert client.post('/api/v1/add_step', json={'protocol': protocol}).status_code == 200
    try:
        run = client.post(
            '/api/v1/protocol_runner/start_single_scan',
            json={'protocol': protocol, 'enable_image_saving': False},
        ).json()
        assert reached.wait(30)

        # The scope is held by the run itself, and by something else for anything else.
        assert client.get('/api/v1/held_by_other', params={'run': run['id']}).json() is False
        assert client.get('/api/v1/held_by_other').json() is True
        # A job the argument names that is not held, or that is no
        # operation, refuses the request naming the argument: the route is there.
        unknown = client.get('/api/v1/held_by_other', params={'run': '999'})
        adopted = client.post(
            '/api/v1/scope/illumination/leds_off', headers={'Prefer': 'wait=0'}
        ).json()
        no_operation = client.get('/api/v1/held_by_other', params={'run': adopted['id']})
        for refused in (unknown, no_operation):
            assert (
                refused.status_code,
                refused.json()['reason'],
                [(tuple(e['loc']), e['type']) for e in refused.json()['errors'] or ()],
            ) == (422, 'invalid_request', [(('query', 'run'), 'not_held')])
    finally:
        release.set()
        held.set()


def test_a_still_job_stopped_while_it_runs_is_accepted_and_ends_as_it_would_have(
    client, session, monkeypatch
):
    """A still has no stop, and asking it to stop is not refused (Eric, 2026-10-13)."""
    release = threading.Event()
    real = session.manual_capture._take

    def held(request):
        assert release.wait(10)
        return real(request)

    # a stand-in by design: holds the still on the camera lane so the stop
    # meets it running; the simulated camera captures at once.
    monkeypatch.setattr(session.manual_capture, '_take', held)
    try:
        job = client.post(
            '/api/v1/manual_capture/start_save_still', json={'bullseye': False, 'crosshairs': False}
        ).json()
        location = f'/api/v1/jobs/{job["id"]}'

        asked = client.post(f'{location}/stop')

        assert asked.status_code == 202
        assert asked.json()['status'] == 'running'
    finally:
        release.set()
    ended = client.get(location, headers={'Prefer': 'wait=30'}).json()
    assert ended['status'] == 'completed'
    assert len(ended['result']) == 1


@pytest.mark.slow
def test_a_stop_the_scope_refuses_is_the_stops_answer(tmp_path, monkeypatch):
    """A home on the EL-0940, whose board takes no stop while it homes.

    The firmware tier, for the real ``MotorBoard``'s answer that it cannot
    stop a home.
    """
    session = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path), microscope='LS850', simulator_tier='firmware'),
        simulate=True,
    )
    scope = session.scope
    homing = threading.Event()
    release = threading.Event()
    real = scope._motion_driver.zhome

    def held(*args, **kwargs):
        homing.set()
        assert release.wait(30)
        return real(*args, **kwargs)

    # a stand-in by design: holds the home on the board until the stop is
    # answered, so the stop meets it driving; the simulated board homes at
    # once, and a stop that came after the home had ended would be answered
    # as nothing to stop.
    monkeypatch.setattr(scope._motion_driver, 'zhome', held)
    try:
        with TestClient(build_app(session)) as client:
            job = client.post('/api/v1/scope/motion/start_home', json={'target': 'Z'}).json()
            assert homing.wait(30)

            refused = client.post(f'/api/v1/jobs/{job["id"]}/stop')
            release.set()

            assert (refused.status_code, refused.json()['reason']) == (409, 'home_not_stoppable')
            ended = client.get(f'/api/v1/jobs/{job["id"]}', headers={'Prefer': 'wait=60'})
            assert ended.json()['status'] == 'completed'
    finally:
        release.set()
        session.shutdown()


@pytest.mark.slow
def test_a_call_past_the_live_limit_is_refused_before_it_runs(client, held, monkeypatch):
    monkeypatch.setattr(_lumascope.rest.jobs, 'LIVE_LIMIT', 0)

    refused = client.post('/api/v1/scope/illumination/leds_off')

    assert (refused.status_code, refused.json()['reason']) == (503, 'overloaded')
    assert refused.headers['Retry-After'] == str(_lumascope.rest.jobs.RETRY_AFTER_S)
    assert held.calls == []


def test_a_call_that_hands_out_a_job_is_refused_while_the_limit_of_jobs_runs(
    client, session, monkeypatch
):
    # The first job is a move held part of the way, so it runs until the
    # test lets it go: a home on the fast simulator could end before the
    # second call, and that call would be the one job running, not refused.
    home_sim_scope(session.scope)
    held = session.scope.simulation.start_hold_axis('Z')
    first = client.post('/api/v1/scope/motion/start_move_z_by', json={'dz_um': 100.0}).json()
    held.result(10)
    monkeypatch.setattr(_lumascope.rest.jobs, 'LIVE_LIMIT', 1)

    refused = client.post('/api/v1/scope/motion/start_home')
    # A call that hands out no job is not refused for running jobs.
    answered = client.get('/api/v1/app_version')

    assert (refused.status_code, refused.json()['reason']) == (503, 'overloaded')
    assert answered.status_code == 200
    session.scope.simulation.clear()
    client.get(f'/api/v1/jobs/{first["id"]}', headers={'Prefer': 'wait=30'})


def test_a_finished_job_past_the_count_bound_is_let_go(client, held, monkeypatch):
    monkeypatch.setattr(_lumascope.rest.jobs, 'FINISHED_LIMIT', 1)

    def finished_job():
        # Held until it is a job, then let finish: a call that ended inside
        # the zero wait would be answered 200, with no job.
        held.clear()
        accepted = client.post('/api/v1/scope/illumination/leds_off', headers={'Prefer': 'wait=0'})
        held.set()
        client.get(accepted.headers['Location'], headers={'Prefer': 'wait=10'})
        return accepted

    oldest = finished_job()
    newer = finished_job()

    finished_job()

    assert client.get(oldest.headers['Location']).status_code == 404
    assert client.get(newer.headers['Location']).status_code == 200


@pytest.mark.slow
def test_a_job_the_bounds_let_go_keeps_nothing_of_its_operation(client, session, monkeypatch):
    """A finished job let go keeps no operation alive, so a server's memory is the bounds' (rest.md, Limits).

    Each move is an operation the scope lets go of once it is done; only
    the server could keep it. With the bound at one job, twenty moves leave
    at most the listed job's operation and the scope's own last move.
    """
    monkeypatch.setattr(_lumascope.rest.jobs, 'FINISHED_LIMIT', 1)
    home_sim_scope(session.scope)
    gc.collect()
    before = {id(o) for o in gc.get_objects() if isinstance(o, Operation)}

    for i in range(20):
        job = client.post('/api/v1/scope/motion/start_move_z', json={'z_um': 3000.0 + 10 * i})
        ended = client.get(f'/api/v1/jobs/{job.json()["id"]}', headers={'Prefer': 'wait=30'})
        assert ended.json()['status'] == 'completed', ended.text

    gc.collect()
    kept = [o for o in gc.get_objects() if isinstance(o, Operation) and id(o) not in before]
    assert len(kept) <= 2, f'{len(kept)} of 20 moves still held'


def test_many_clients_waiting_on_a_job_hold_nothing_a_new_call_needs(client, held):
    """A new call is answered while 45 clients still wait on a job.

    A wait that held what a new call needs would answer it only once a
    waiter's own wait ran out, so the call is bounded by the waiters' wait,
    never by how fast the host is: a loaded host answers it in about half
    a second, a held one in no less than the wait.
    """
    waiters_wait_s = 10
    accepted = client.post('/api/v1/scope/illumination/leds_off', headers={'Prefer': 'wait=0'})
    location = accepted.headers['Location']
    waiting = [
        threading.Thread(
            target=client.get,
            args=(location,),
            kwargs={'headers': {'Prefer': f'wait={waiters_wait_s}'}},
        )
        for _ in range(45)
    ]
    for t in waiting:
        t.start()
    time.sleep(0.2)

    start = time.monotonic()
    answered = client.get('/api/v1/app_version')
    took = time.monotonic() - start
    still_waiting = sum(t.is_alive() for t in waiting)

    held.set()
    for t in waiting:
        t.join(waiters_wait_s)
    assert answered.status_code == 200
    assert still_waiting == len(waiting), (
        f'answered only after {len(waiting) - still_waiting} waiters gave up'
    )
    assert took < waiters_wait_s / 2, f'{took:.3f} s behind {len(waiting)} waiting clients'


def test_every_start_takes_the_next_id_a_move_to_where_z_already_is_too(client, session):
    """A start a client makes is its own job: a move to the Z the axis holds
    ends at once, answered 200 with a job of its own, never an earlier move's
    job a client may have forgotten (rest.md, Jobs: every call held as a job
    takes the next id)."""
    home_sim_scope(session.scope)
    move = {'z_um': 3200.0}
    first = client.post('/api/v1/scope/motion/start_move_z', json=move).json()
    client.get(f'/api/v1/jobs/{first["id"]}', headers={'Prefer': 'wait=30'})

    held = [client.post('/api/v1/scope/motion/start_move_z', json=move) for _ in range(2)]

    assert [a.status_code for a in held] == [200, 200], [a.text for a in held]
    jobs = [a.json() for a in held]
    assert [j['status'] for j in jobs] == ['completed', 'completed'], jobs
    assert len({first['id'], *(j['id'] for j in jobs)}) == 3, jobs


def test_a_recording_job_stopped_reads_stopped_its_result_kept(client):
    started = client.post('/api/v1/manual_recording/start', json={}).json()
    location = f'/api/v1/jobs/{started["id"]}'

    client.post(f'{location}/stop')

    ended = client.get(location, headers={'Prefer': 'wait=30'}).json()
    assert ended['status'] == 'stopped', ended
    assert ended['result']['end_reason'] == 'stopped', ended


def test_a_move_a_later_command_superseded_ends_its_job_stopped(client, session):
    # The move is held part of the way, so the second command finds it
    # under way; nothing failed, so the first job is not ``failed``.
    home_sim_scope(session.scope)
    held = session.scope.simulation.start_hold_axis('Z')
    first = client.post('/api/v1/scope/motion/start_move_z_by', json={'dz_um': 100.0}).json()
    held.result(10)

    later = client.post('/api/v1/scope/motion/start_move_z_by', json={'dz_um': -100.0}).json()
    ended = client.get(f'/api/v1/jobs/{first["id"]}', headers={'Prefer': 'wait=30'}).json()

    assert ended['status'] == 'stopped', ended
    error = ended['error']
    assert (error['reason'], error['kind'], error['title']) == (
        'superseded',
        'quiet',
        'Move Superseded',
    ), error
    session.scope.simulation.clear()
    client.get(f'/api/v1/jobs/{later["id"]}', headers={'Prefer': 'wait=30'})


def test_a_job_reads_stopped_only_when_a_stop_or_a_later_command_ended_it():
    """A move, a home or a hold a stop ended, or a move another command
    superseded, answers with ``stopped`` marked; one the lid stopped or a
    clear released does not, nor does a fault."""
    stops = [
        MoveStoppedError(Axis.X, 'stopped'),
        MoveSupersededError(Axis.X, 'superseded'),
        HomingStoppedError(HomeTarget.Z, 'stopped', (Axis.Z,)),
        HoldEndedError(Axis.X, 'stopped'),
    ]
    others = [
        MoveStoppedError(Axis.X, STOPPED_MID_MOVE['lid_open']),
        HoldEndedError(Axis.X, 'released'),
        RuntimeError('a fault'),
    ]

    marked = {
        f'{type(e).__name__} {getattr(e, "reason", "")}': problems.answered_by_member(
            e, 'r'
        ).stopped
        for e in stops + others
    }

    assert marked == {
        **{f'{type(e).__name__} {e.reason}': True for e in stops},
        **{f'{type(e).__name__} {getattr(e, "reason", "")}': False for e in others},
    }


@pytest.mark.slow
def test_a_composite_whose_merge_made_no_file_is_a_completed_job_whose_run_failed(tmp_path):
    """The job's status is the call's and the run's is in its result: a
    composite that captured every channel and made no composite is a
    ``completed`` job whose ``result`` reads ``failed`` / ``composite_failed``,
    ``merge_reason`` saying why and ``artifact_path`` None.

    The lever is the run folder: a file where the merge writes its
    ``Composite`` folder, put there as the camera delivers each frame, so
    every capture lands and the merge alone fails."""
    from tests.stock_channels import LED0
    from tests.test_composite_run_e2e import headless_settings, open_composite_session

    runs = tmp_path / 'runs'
    runs.mkdir()
    settings = headless_settings(tmp_path, acquiring=('BF', LED0))
    with open_composite_session(settings) as (session, _runner):
        camera = session.scope._camera_driver
        real_grab = camera.grab_new_capture

        def grab_beside_a_file_where_the_composite_goes(timeout_s):
            for run_dir in runs.iterdir():
                if not (run_dir / 'Composite').exists():
                    (run_dir / 'Composite').write_text('not a folder')
            return real_grab(timeout_s)

        camera.grab_new_capture = grab_beside_a_file_where_the_composite_goes
        with TestClient(build_app(session)) as client:
            started = client.post(
                '/api/v1/protocol_runner/start_composite', json={'parent_dir': 'runs'}
            )
            job = started.json()
            assert started.status_code in (200, 202), job
            ended = client.get(f'/api/v1/jobs/{job["id"]}', headers={'Prefer': 'wait=60'}).json()

    assert ended['status'] == 'completed', ended
    result = ended['result']
    assert (result['status'], result['reason'], result['merge_reason']) == (
        'failed',
        'composite_failed',
        'merge_raised',
    ), result
    assert result['artifact_path'] is None, result
    assert result['captures']['captured'] == result['captures']['asked'] == 2, result
