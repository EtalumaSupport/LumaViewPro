# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""While a control session is held, another client's post-processing is refused.

A build and a cell-count method save never asked the control session: a
second client's enhance was accepted while an integration held the scope,
wrote into the holder's folder, and kept the holder's next run and
recording refused ``post_processing_running`` while it ran. Each build's
start and the method save are now a guarded write at their entry, on the
caller's thread: refused ``control_session_held`` before anything is
queued, the holder's own passing. The guard ends once the build is on the
lane, never held while it is waited for, so a take during a build is still
told the build, ``post_processing_running``. A build asked from a task the
lane is running -- a run's processors, the stitcher plugin's stitch -- is
part of that task, admitted with it, and runs inline.
"""

import concurrent.futures
import threading

import pytest
from fastapi.testclient import TestClient

from _lumascope.modules import quick_enhance
from _lumascope.modules.exceptions import ControlSessionRefusedError, PostProcessingRefusedError
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.sequential_io_executor import IOTask
from _lumascope.rest.app import build_app
from tests.settings_fixtures import complete_settings

_WAIT_S = 10.0


@pytest.fixture
def session(tmp_path):
    session = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    yield session
    session.shutdown()


@pytest.fixture
def client(session):
    with TestClient(build_app(session)) as client:
        yield client


def _answer(client, response):
    """The call's own answer, read through its job when the route answered it still running."""
    answer = response.json()
    while answer.get('ended', True) is None:
        answer = client.get(f'/api/v1/jobs/{answer["id"]}', headers={'Prefer': 'wait=60'}).json()
    return answer.get('error', answer)


def test_another_clients_enhance_is_refused_and_the_holders_is_admitted(client, tmp_path):
    (tmp_path / 'empty').mkdir()
    held = client.post('/api/v1/take_control', json={'name': 'plate reader'}).json()
    holder = {'Control-Session': held['control_session_id']}

    refused = client.post('/api/v1/post_processing/start_enhance', json={'target': 'empty'})
    admitted = client.post(
        '/api/v1/post_processing/start_enhance', json={'target': 'empty'}, headers=holder
    )

    assert refused.status_code == 409
    assert refused.json()['reason'] == 'control_session_held'
    # Past the session, the holder's enhance reaches the folder, which holds no image.
    assert _answer(client, admitted)['reason'] == 'no_images'

    client.post('/api/v1/end_control', json={'control_session_id': held['control_session_id']})
    after = client.post('/api/v1/post_processing/start_enhance', json={'target': 'empty'})
    assert _answer(client, after)['reason'] == 'no_images'


def test_another_clients_method_save_is_refused_and_writes_nothing(client, session, tmp_path):
    method = session.post_processing.default_cell_count_method.to_dict()
    held = client.post('/api/v1/take_control', json={'name': 'plate reader'}).json()
    holder = {'Control-Session': held['control_session_id']}

    refused = client.post(
        '/api/v1/post_processing/save_cell_count_method',
        json={'method': method, 'file_path': 'stranger.json'},
    )
    saved = client.post(
        '/api/v1/post_processing/save_cell_count_method',
        json={'method': method, 'file_path': 'holder.json'},
        headers=holder,
    )

    assert refused.status_code == 409
    assert refused.json()['reason'] == 'control_session_held'
    assert not (tmp_path / 'stranger.json').exists()
    assert saved.status_code == 200, saved.text
    assert (tmp_path / 'holder.json').exists()


def test_a_take_while_a_build_is_waited_for_is_told_the_build(session, tmp_path, monkeypatch):
    """The blocking form waits on the lane outside its guard: a take is told
    ``post_processing_running``, never ``write_in_flight``."""
    (tmp_path / 'empty').mkdir()
    started, release = threading.Event(), threading.Event()
    real_export = quick_enhance.QuickEnhancer.export_folder

    def held_export(self, *args, **kwargs):
        started.set()
        release.wait(_WAIT_S)
        return real_export(self, *args, **kwargs)

    monkeypatch.setattr(quick_enhance.QuickEnhancer, 'export_folder', held_export)
    outcome = {}

    def enhance():
        try:
            session.post_processing.enhance(tmp_path / 'empty')
        except PostProcessingRefusedError as refused:
            outcome['reason'] = refused.reason

    waiting = threading.Thread(target=enhance)
    waiting.start()
    try:
        assert started.wait(_WAIT_S), 'the enhance never reached the lane'
        with pytest.raises(ControlSessionRefusedError) as refused:
            session.take_control('plate reader')
        assert refused.value.reason == 'post_processing_running'
    finally:
        release.set()
        waiting.join(_WAIT_S)
    assert outcome == {'reason': 'no_images'}


def test_a_build_asked_from_a_task_the_lane_runs_runs_inline(session, tmp_path):
    """A run's processors run on the post-processing lane and may ask a build
    there: it runs inline, never queued behind the task it is part of."""
    (tmp_path / 'empty').mkdir()

    def processors():
        with pytest.raises(PostProcessingRefusedError) as refused:
            session.post_processing.enhance(tmp_path / 'empty')
        return refused.value.reason

    waiter = concurrent.futures.Future()
    waiter.set_running_or_notify_cancel()
    session.post_processing.lane.submit(IOTask(action=processors), 'processors', waiter=waiter)

    assert waiter.result(timeout=_WAIT_S) == 'no_images'
