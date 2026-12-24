# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A wire client holds a live object by its handle, and reaches its members through it.

A protocol crosses the wire as ``{"handle": <id>, "type": <class name>}``;
an operation in flight, a run or a move, is a job instead, and the
session's protocol runner is a field at fixed routes. A protocol's members
are at ``/api/v1/handles/Protocol/<id>/<member>``, and a client passes one
as an argument by its id. An id not held is 404 in the URL and 422 as an
argument, where the route is there. One object has one id. ``GET /api/v1/handles``
lists the held ids, so a client whose answer was lost finds its handle;
``DELETE`` forgets an id and never the object. A call whose answer can
carry a new handle is refused while the limit is held, before the member
runs, so no answer loses its handle.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import _lumascope.rest.handles
from _lumascope.rest.handles import HandleRegistry
from _lumascope.modules.api_surface import API, fields_of, mark_of, reads_of
from _lumascope.modules.exceptions import ServerRefusedError
from _lumascope.modules.protocol import Protocol
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.app import build_app
from tests.settings_fixtures import complete_settings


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


def _members(cls) -> set[tuple[str, str]]:
    """``(method, member)`` for each wire member *cls* marks, from the marks themselves."""
    found = {('get', n) for k in cls.__mro__ for n in fields_of(k)}
    for klass in cls.__mro__:
        for name, value in vars(klass).items():
            if mark_of(value) == API:
                get = isinstance(value, property) or reads_of(value)
                found.add(('get' if get else 'post', name))
    return found


@pytest.mark.slow
def test_the_live_objects_a_client_can_be_handed_each_have_their_members(client):
    paths = client.get('/api/v1/openapi.json').json()['paths']
    served = {
        (method, path.removeprefix('/api/v1/handles/'))
        for path, ops in paths.items()
        for method in ops
        if path.startswith('/api/v1/handles/')
    }

    assert {path.split('/')[0] for _, path in served} == {'Protocol'}
    assert {
        (method, path.split('/', 2)[2])
        for method, path in served
        if path.startswith('Protocol/{handle_id}/')
    } == _members(Protocol)
    assert ('delete', 'Protocol/{handle_id}') in served


class _Live:
    """A live object; the registry holds any."""


def test_one_object_has_one_id():
    # No served member hands out an object it handed out before, so the
    # registry is asked directly.
    registry = HandleRegistry()
    held = _Live()

    first = registry.mint(held)

    assert registry.mint(held) == first == {'handle': first['handle'], 'type': '_Live'}
    second = registry.mint(_Live())
    assert second != first
    assert registry.listing() == [first, second]


def test_a_handles_members_are_reached_through_it(client):
    protocol = client.post('/api/v1/create_empty_protocol').json()

    steps = client.get(f'/api/v1/handles/Protocol/{protocol["handle"]}/num_steps')

    assert steps.json() == 0


def test_a_handle_is_passed_as_an_argument_by_its_id(client, live):
    protocol = client.post('/api/v1/create_empty_protocol').json()

    saved = client.post(
        '/api/v1/save_protocol', json={'protocol': protocol['handle'], 'file_path': 'plate.tsv'}
    )

    assert saved.json()['name'] == 'plate.tsv'
    assert (live / 'plate.tsv').is_file()


def test_a_handle_its_url_names_that_is_not_held_is_404(client):
    client.post('/api/v1/create_empty_protocol')

    answer = client.get('/api/v1/handles/Protocol/999/num_steps')

    assert (answer.status_code, answer.json()['reason']) == (404, 'not_found')


def test_an_argument_naming_a_handle_not_held_is_refused_naming_it(client):
    """The route is there, so the request must change: 422, its ``errors`` naming the argument.

    A job named as an argument: ``test_anything_slow_is_a_job.py``.
    """
    client.post('/api/v1/create_empty_protocol')
    sent = {
        ('body', 'protocol'): client.post(
            '/api/v1/save_protocol', json={'protocol': '999', 'file_path': 'x'}
        ),
        ('query', 'protocol'): client.get('/api/v1/protocol_size_advisory?protocol=999'),
    }

    answered = {
        loc: (
            a.status_code,
            a.json()['reason'],
            [(tuple(e['loc']), e['type']) for e in a.json()['errors'] or ()],
        )
        for loc, a in sent.items()
    }

    assert answered == {loc: (422, 'invalid_request', [(loc, 'not_held')]) for loc in sent}


def test_an_id_held_for_another_type_is_not_found():
    # A protocol is the one type on the wire, so the registry is asked directly.
    registry = HandleRegistry()
    held = registry.mint(_Live())

    with pytest.raises(ServerRefusedError) as refused:
        registry.get(held['handle'], Protocol)

    assert refused.value.reason == 'not_found'


def test_forgetting_an_id_lets_go_of_the_id(client):
    protocol = client.post('/api/v1/create_empty_protocol').json()
    kept = client.post('/api/v1/create_empty_protocol').json()

    assert client.delete(f'/api/v1/handles/Protocol/{protocol["handle"]}').status_code == 204
    assert client.delete(f'/api/v1/handles/Protocol/{protocol["handle"]}').status_code == 404
    assert client.get(f'/api/v1/handles/Protocol/{protocol["handle"]}/num_steps').status_code == (
        404
    )
    assert client.get('/api/v1/handles').json() == [kept]


def test_a_call_that_would_hand_out_past_the_limit_is_refused_until_a_handle_is_forgotten(
    client, monkeypatch
):
    # A handle is held until a client forgets it, so no wait lifts the
    # limit: the refusal sends no Retry-After, and a forget lifts it.
    monkeypatch.setattr(_lumascope.rest.handles, 'LIMIT', 1)
    held = client.post('/api/v1/create_empty_protocol').json()

    refused = client.post('/api/v1/create_empty_protocol')

    assert (refused.status_code, refused.json()['reason']) == (409, 'too_many_handles')
    assert 'Retry-After' not in refused.headers
    assert client.get('/api/v1/handles').json() == [held]
    # A call that hands nothing out is not refused.
    assert client.get('/api/v1/status').status_code == 200

    assert client.delete(f'/api/v1/handles/Protocol/{held["handle"]}').status_code == 204
    assert client.post('/api/v1/create_empty_protocol').status_code == 200


def test_a_parameter_no_client_can_fill_is_not_on_the_wire(client):
    paths = client.get('/api/v1/openapi.json').json()
    operation = paths['paths']['/api/v1/protocol_runner/start_autofocus']['post']
    schema_ref = operation['requestBody']['content']['application/json']['schema']
    name = (schema_ref.get('$ref') or schema_ref['anyOf'][0]['$ref']).rsplit('/', 1)[1]

    assert 'claim' not in paths['components']['schemas'][name]['properties']
