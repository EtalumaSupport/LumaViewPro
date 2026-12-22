# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every answer the REST server sends is described in its OpenAPI description.

A client that reads ``/api/v1/openapi.json`` -- Swagger, a generated client,
an importer -- learns what each route answers on success from the member's
declared return type, read into its wire form by ``wire_encoding.outbound``
from the table ``encode`` follows. Read from the description an application
over a simulated session builds:

- every member route's 200 is its answer's schema, never ``{}``, and bare
  (an object with no keys, an array of nothing said) only where the
  member's own type says no more (a bare ``dict``); its 202 is the job;
  a member that hands back an operation answers its job, 202 while it
  runs and 200 once it has ended, both that job;
- a route that is not JSON declares what it is: a file, a JPEG, an MJPEG
  stream, an event stream; the server's own JSON routes their models;
- each event the stream sends has a component, listed by ``/events``;
- the untyped places in what answers and events carry -- a keyless
  object, an array of nothing said, a value of no type -- are counted, a
  ratchet, so they only fall as their owners type them;
- no component name is one FastAPI made up for a clash, or one of the
  server's own models, since the last class of a name would silently stand
  for every annotation that names it; two project classes of one name are
  refused by the table every answer is read from (``wire_encoding.closure``);
- every enum an answer or argument reaches crosses as its name, a
  ``StrEnum`` as its value: what ``encode`` sends is what is declared;
- no string in the description names a private path (``_lumascope``, a
  file under ``src/``), which a client can neither import nor open.
"""

from __future__ import annotations

import enum
import inspect
import json
import pathlib
import re
import typing

import pytest

from _lumascope.modules import wire_encoding
from tests import ratchets as _ratchets
from _lumascope.rest import routes as rest_routes
from tests.ast_seams import MemberNames

# Keyless objects, arrays of nothing said and values of no type, over every
# route's 200 and 202 and every event, each component counted once. An
# equality, not a ceiling: a ceiling left two above the count let a new
# untyped read (get_zstack_params, a dict) in unnoticed. A typed answer
# lowers the pin in the same commit, as an answer leaving the wire does.
# 40 since the camera's frame size read answers a FrameSize; 38 since the
# held frame size answers one too, and the frame-limit view went; 35 since
# the bench tools' three runs left the wire (C6); 28 since six of the
# Session's settings documents left it and the turret's slot map is typed
# (census C's row B9); 27 since the imaging API's scale-bar dict left it
# for the Session's scale_bar_enabled; 25 since the camera's binning and
# frame setters answer a FrameSize, over the wire their read's; 23 since
# the motor and LED boards' identities are records; 18 since the camera's
# link is a record, its temperatures a typed mapping, and its diagnostic
# snapshot, profile and the system summary left for published reads; 19
# since post-processing publishes its default cell-count method, the dict
# count_cells takes, until W4 gives that argument its record; 18 since
# the session's sequenced capture config, a dict, left the wire with the
# protocol builder's dict door; 17 since a protocol's step is a record;
# 16 since the cell-count method is a record; 15 since the bookmark saves
# answer the PlateLocation the bookmark read does; 14 since a protocol's
# channel settings are records; 13 since the whole-settings snapshot, a
# dict, left the wire for setting; 12 since the settings template, a
# dict, left the surface; 9 since the frame at a binning and the camera's
# alignment answer a FrameSize; 8 since apply answers a
# CameraSettingsInEffect; 7 since a failed job's error is a Problem.
UNTYPED_PIN = 7

_SERVER_MODELS = MemberNames(
    ('src/_lumascope/rest/routes.py', 'src/_lumascope/rest/app.py'),
    {'Handle', 'Job', 'JobProgress', 'PathAnswer', 'Versions'},
)
# A JSON Schema keyword that says what a value is.
_TYPING = {'type', '$ref', 'anyOf', 'oneOf', 'allOf', 'enum', 'const'}


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    """The application's description, its member routes, its events' models, and their records."""
    from _lumascope.modules.scope_session import ScopeSession
    from _lumascope.rest import events
    from _lumascope.rest.app import build_app
    from tests.settings_fixtures import complete_settings

    live = tmp_path_factory.mktemp('live')
    session = ScopeSession.create(complete_settings(live_folder=str(live)), simulate=True)
    classes = wire_encoding.project_classes()
    aliases = wire_encoding.project_aliases()
    handed_out = wire_encoding.handed_out(ScopeSession, classes, aliases)
    try:
        described = build_app(session).openapi()
        published = events.published(session, handed_out)
        records = events.records(session)
    finally:
        session.shutdown()
    member_routes = rest_routes.routes(ScopeSession, handed_out=handed_out)
    for cls in sorted(handed_out, key=lambda c: c.__name__):
        member_routes += rest_routes.routes(cls, handed_out=handed_out)
    return described, member_routes, published, records


def _url(route: rest_routes.Route) -> str:
    from _lumascope.modules.scope_session import ScopeSession

    if route.root is ScopeSession:
        return f'/api/v1/{route.path}'
    return f'/api/v1/handles/{route.root.__name__}/{{handle_id}}/{route.path}'


def _operation(described: dict, route: rest_routes.Route) -> dict:
    return described['paths'][_url(route)][route.method]


def _json(response: dict) -> dict:
    return response['content']['application/json']['schema']


def _bare(schema: dict) -> bool:
    """A value that says nothing of itself: no type, an object with no keys, an array of nothing."""
    if not _TYPING & set(schema):
        return True
    kinds = schema.get('type')
    kinds = kinds if isinstance(kinds, list) else [kinds]
    if 'object' in kinds and 'properties' not in schema:
        values = schema.get('additionalProperties')
        return not (isinstance(values, dict) and _TYPING & set(values))
    if 'array' in kinds:
        return 'prefixItems' not in schema and not _TYPING & set(schema.get('items', {}))
    return False


def _untyped(described: dict, events: dict) -> list[str]:
    """Each untyped place in what the routes answer and the events carry, by where it is."""
    schemas = described['components']['schemas']
    found, followed = [], set()

    def walk(node: object, where: str) -> None:
        if isinstance(node, list):
            for i, item in enumerate(node):
                walk(item, f'{where}/{i}')
            return
        if not isinstance(node, dict):
            return
        if '$ref' in node:
            name = node['$ref'].rsplit('/', 1)[-1]
            if name in followed:
                return
            followed.add(name)
            if name in rest_routes._JOBS:
                # An operation's job is ``Job`` with its result typed: its
                # own place is its result; the rest are Job's, counted there.
                walk(schemas[name]['properties']['result'], f'{name}.result')
                walk({'$ref': '#/components/schemas/Job'}, 'Job')
            else:
                walk(schemas[name], name)
            return
        if _bare(node):
            found.append(where)
            return
        for key in ('anyOf', 'oneOf', 'allOf', 'prefixItems'):
            walk(node.get(key), f'{where}/{key}')
        for key in ('items', 'additionalProperties'):
            if isinstance(node.get(key), dict):
                walk(node[key], f'{where}/{key}')
        for name, field in node.get('properties', {}).items():
            walk(field, f'{where}.{name}')

    for path, operations in described['paths'].items():
        for method, operation in operations.items():
            for status in ('200', '202'):
                response = operation['responses'].get(status, {})
                if 'application/json' not in response.get('content', {}):
                    continue
                answer = _json(response)
                # A setting's PUT answers what its read does: one place,
                # counted at the GET (each carries a title of its own).
                read = operations.get('get', {}).get('responses', {}).get(status, {})
                if method == 'put' and 'application/json' in read.get('content', {}):
                    untitled = {k: v for k, v in answer.items() if k != 'title'}
                    if {k: v for k, v in _json(read).items() if k != 'title'} == untitled:
                        continue
                walk(answer, f'{method.upper()} {path} {status}')
    for model in events.values():
        walk({'$ref': f'#/components/schemas/{model.__name__}'}, model.__name__)
    return found


def test_every_member_route_declares_its_answer_and_its_job(built):
    described, member_routes, _events, _records = built
    wrong = []
    for route in member_routes:
        responses = _operation(described, route)['responses']
        if route.member.returns_job:
            # Answered its operation's job, running or ended; a member that
            # may answer None instead answers 200 null (last_run before any
            # run), so its 200 declares the null too.
            name = rest_routes.job_answer(route.member.returns).__name__
            job = {'$ref': f'#/components/schemas/{name}'}
            or_none = any(
                a.form == wire_encoding.SCALAR and a.name == 'None' for a in route.member.returns
            )
            ended = {'anyOf': [job, {'type': 'null'}]} if or_none else job
            # The framework titles a union it generates; the title says nothing.
            said = [
                {k: v for k, v in _json(responses[code]).items() if k != 'title'}
                if code in responses
                else None
                for code in ('200', '202')
            ]
            if said != [ended, job]:
                wrong.append(
                    f'{_url(route)}: not answered 200 with {json.dumps(ended)} and 202 with '
                    f'{job["$ref"]}'
                )
            continue
        answer = _json(responses['200'])
        if answer == {}:
            wrong.append(f'{_url(route)}: 200 is {{}}')
            continue
        top = answer.get('anyOf', [answer])
        # A setter's PUT answers its read, not what the setter returns.
        returns = (route.sets or route.member).returns
        said_nothing = [
            a
            for a in returns
            if a.form in (wire_encoding.ARRAY, wire_encoding.OBJECT) and not (a.items or a.parts)
        ]
        bare = [s for s in top if _bare(s)]
        if len(bare) != len(said_nothing):
            wrong.append(f'{_url(route)}: 200 {json.dumps(answer)} for {returns}')
        # Any other call is the job of a call that outlived its wait.
        if _json(responses['202']) != {'$ref': '#/components/schemas/Job'}:
            wrong.append(f'{_url(route)}: 202 is not the job')
    assert len(member_routes) > 200
    assert not wrong, '\n'.join(wrong)


def test_every_route_is_described_in_its_own_words(built):
    """A route's description is its member's docstring or its field's own entry.

    A field has no docstring of its own: its words are its class's
    ``Attributes:`` entry, the reference's too. Read off a function the
    field does not have, the description was ``NoneType``'s, "The type of
    the None singleton." A route with no words at all is refused too: on
    Python 3.12 ``NoneType`` has no docstring, so only the missing words
    themselves can catch it on every Python.
    """
    described, member_routes, _events, _records = built
    borrowed = {t.__doc__ for t in (type(None), object, bool, int, float, str, dict, list, tuple)}
    wrong = [
        _url(route)
        for route in member_routes
        if not (words := _operation(described, route).get('description')) or words in borrowed
    ]
    assert not wrong, '\n'.join(wrong)
    capabilities = described['paths']['/api/v1/scope/capabilities']['get']
    assert capabilities['description'].startswith('What this scope has'), capabilities


def test_a_record_s_properties_say_its_fields_words(built):
    """Each property of a record says its field's words, the reference's, at every builder.

    A field's words are its class's ``Attributes:`` entry
    (``field_descriptions``); the description reads them there at each of
    its four builders, sampled once each: an answer record, an inbound
    record (published as one schema with its answer's, which the
    description is not built without when the two differ), a record read
    from a query string, and an event. The whole set
    is held where the words are written (``test_every_field_is_described``).
    An answer's own description leaves its ``Attributes:`` section out, so a
    field's words are said once.
    """
    from _lumascope.modules.api_surface import field_descriptions, markdown_of
    from _lumascope.modules.coord_transformations import PlateLocation, StageOffset
    from _lumascope.modules.run_events import ScanStarted
    from _lumascope.modules.run_outcome import RunOutcome

    described, _routes, published, _records = built
    schemas = described['components']['schemas']

    def words(cls: type, field: str) -> str:
        return markdown_of(field_descriptions(cls)[field])

    answer = schemas['RunOutcome']['properties']['autofocus_data_path']
    assert answer.get('description') == words(RunOutcome, 'autofocus_data_path'), answer
    # One schema with its answer's, published where the two agree.
    inbound = schemas['PlateLocation']['properties']['x_mm']
    assert inbound.get('description') == words(PlateLocation, 'x_mm'), inbound
    read = described['paths']['/api/v1/scope/runtime_state/plate_to_stage']['get']
    query = [
        p.get('description') for p in read['parameters'] if p.get('name') == 'stage_offset.x_um'
    ]
    assert query == [words(StageOffset, 'x_um')], query
    event = published['scan_started'].model_json_schema()['properties']['scan_index']
    assert event.get('description') == words(ScanStarted, 'scan_index'), event
    twice = sorted(
        name
        for name, schema in schemas.items()
        if re.search(r'^Attributes:|\*\*Attributes\*\*', schema.get('description') or '', re.M)
    )
    assert not twice, f"an answer's description says its fields' words again: {twice}"


def test_a_call_s_properties_say_its_parameters_words(built):
    """Each property a call is read by says its parameter's words, the reference's.

    A parameter's words are its member's ``Args:`` entry; a body's
    property and a query string's key read them there, sampled once each.
    Every parameter has its words where they are written
    (``test_every_parameter_is_described``). An operation's description
    leaves its ``Args:`` section out, so a parameter's words are said once.
    """
    from _lumascope.modules.api_surface import entries_of, markdown_of
    from _lumascope.modules.lumascope_api.camera import CameraAPI
    from _lumascope.modules.lumascope_api.motion import MotionAPI

    described, _routes, _events, _records = built

    def words(member: object, parameter: str) -> str:
        return markdown_of(entries_of(inspect.getdoc(member) or '', 'Args')[parameter])

    body = described['components']['schemas']['MotionAPI_start_move_z']['properties']['z_um']
    assert body.get('description') == words(MotionAPI.start_move_z, 'z_um'), body
    read = described['paths']['/api/v1/scope/camera/applied_gain_db_for']['get']
    query = [p.get('description') for p in read['parameters'] if p.get('name') == 'stored_gain_db']
    assert query == [words(CameraAPI.applied_gain_db_for, 'stored_gain_db')], query
    twice = sorted(
        f'{method.upper()} {path}'
        for path, operations in described['paths'].items()
        for method, operation in operations.items()
        if re.search(r'^Args:|\*\*Args\*\*', operation.get('description') or '', re.M)
    )
    assert not twice, f"an operation's description says its parameters' words again: {twice}"


def test_the_description_names_no_private_path(built):
    """A REST client reads the description's words as the reference's: no
    string in it names ``_lumascope`` or a file under ``src/``, which a
    client can neither import nor open."""
    from tests.api_reference import PRIVATE_PATH

    described, _routes, _events, _records = built
    named = []

    def walk(value: object, where: str) -> None:
        if isinstance(value, str):
            if PRIVATE_PATH.search(value):
                named.append(f'  {where}: {value[:120]!r}')
        elif isinstance(value, dict):
            for key, inner in value.items():
                walk(inner, f'{where}/{key}')
        elif isinstance(value, list):
            for i, inner in enumerate(value):
                walk(inner, f'{where}/{i}')

    walk(described, '')
    assert not named, 'the OpenAPI description names a private path:\n' + '\n'.join(named)


def test_a_route_that_is_not_json_declares_what_it_is(built):
    described, _routes, events, _records = built
    sent = {
        '/api/v1/files/{name}': 'application/octet-stream',
        '/api/v1/live': 'multipart/x-mixed-replace',
        '/api/v1/live.jpg': 'image/jpeg',
        '/api/v1/events': 'text/event-stream',
    }
    declared = {
        path: list(described['paths'][path]['get']['responses']['200']['content']) for path in sent
    }
    assert declared == {path: [media] for path, media in sent.items()}
    listing = described['paths']['/api/v1/events']['get']['responses']['200']['description']
    for name, model in events.items():
        assert f'`{name}`: `#/components/schemas/{model.__name__}`' in listing
        assert model.__name__ in described['components']['schemas']


def test_the_servers_own_routes_declare_their_models(built):
    described, _routes, _events, _records = built
    ref = '#/components/schemas/'
    assert _json(described['paths']['/api']['get']['responses']['200']) == {
        '$ref': f'{ref}Versions'
    }
    for path, model in (
        ('/api/v1/handles', 'Handle'),
        ('/api/v1/jobs', 'Job'),
    ):
        listing = _json(described['paths'][path]['get']['responses']['200'])
        assert listing['items'] == {'$ref': f'{ref}{model}'}, path
    job = _json(described['paths']['/api/v1/jobs/{job_id}']['get']['responses']['200'])
    assert job == {'$ref': f'{ref}Job'}


def test_the_untyped_places_in_answers_and_events_do_not_grow(built):
    described, _routes, events, _records = built
    untyped = _untyped(described, events)
    _ratchets.observe(
        'rest: untyped places in answers and events', len(untyped), UNTYPED_PIN, rule='equal'
    )
    assert len(untyped) == UNTYPED_PIN, (
        f'{len(untyped)} untyped places in answers and events, against the pin of '
        f'{UNTYPED_PIN}: over it, type the new one (a record, a typed array or mapping); '
        f'under it, lower the pin in this commit.\n  ' + '\n  '.join(untyped)
    )


def _reached(member_routes: list[rest_routes.Route], records: dict[str, type]) -> set[type]:
    """Every project class an answer, an argument or an event reaches."""
    found: set[type] = set()

    def out(alternatives: tuple[wire_encoding.Outbound, ...]) -> None:
        for a in alternatives:
            if a.cls is not None and a.cls not in found:
                found.add(a.cls)
                for _f, alts in a.fields:
                    out(alts)
            out(a.items)
            for part in a.parts:
                out(part)

    def into(alternatives: tuple[wire_encoding.Inbound, ...]) -> None:
        for a in alternatives:
            if a.cls is not None:
                found.add(a.cls)
            into(a.items)
            for _f, alts in a.fields:
                into(alts)

    classes = wire_encoding.project_classes()
    aliases = wire_encoding.project_aliases()
    for record in records.values():
        out(wire_encoding.outbound(record.__name__, classes, aliases))
    for route in member_routes:
        found.add(route.owner)
        out(route.member.returns)
        for parameter in route.member.parameters:
            into(parameter.alternatives)
    return found


def test_every_event_the_stream_sends_has_its_row_in_the_reference(built):
    # A client learns the stream's events from the reference's Events table;
    # an event sent with no row there is one it never knows to listen for.
    from tests.api_reference import REFERENCE

    _, _, published, _ = built
    events = REFERENCE.read_text(encoding='utf-8').split('\n## Events\n', 1)[1].split('\n## ')[0]
    rows = set(re.findall(r'^\| `([a-z_]+)` \|', events, flags=re.MULTILINE))
    assert set(published) - rows == set(), (
        f'sent by the event stream with no row in its Events table: {sorted(set(published) - rows)}'
    )


def test_no_two_classes_on_the_wire_share_a_name(built):
    described, member_routes, events, records = built
    reached = _reached(member_routes, records)
    event_models = {
        m.__name__ for m in events.values() if m not in rest_routes._ANSWER_RECORDS.values()
    }
    clashing = sorted({c.__name__ for c in reached} & {*_SERVER_MODELS, *event_models})
    assert clashing == [], 'a project class is named as one of the server models'
    made_up = [n for n in described['components']['schemas'] if '__' in n]
    assert made_up == [], f'FastAPI renamed clashing components: {made_up}'


def test_every_enum_on_the_wire_crosses_in_its_declared_form(built, tmp_path):
    _described, member_routes, _events, records = built
    enums = sorted(
        (c for c in _reached(member_routes, records) if issubclass(c, enum.Enum)),
        key=lambda c: c.__name__,
    )

    def no_handle(obj):
        raise AssertionError(obj)

    drifted = []
    for cls in enums:
        declared = [m.value if issubclass(cls, enum.StrEnum) else m.name for m in cls]
        sent = [
            json.loads(
                json.dumps(
                    wire_encoding.encode(
                        m, live_folder=pathlib.Path(tmp_path), handle=no_handle, job=no_handle
                    )
                )
            )
            for m in cls
        ]
        described = list(
            typing.get_args(
                rest_routes.answer_type((wire_encoding.Outbound('enum', cls.__name__, cls),))
            )
        )
        if not sent == described == declared:
            drifted.append(
                f'{cls.__name__}: declared {declared}, described {described}, sent {sent}'
            )
    assert enums, 'no enum reached: the walk is broken'
    assert not drifted, '\n'.join(drifted)
