# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A wire client reaches every member marked for the wire, at the route its Python name gives.

The REST server serves exactly the marked set: the Session's member ``m``
at ``/api/v1/m``, a sub-object's member below the sub-object's name. A read
-- a property, or a method marked ``reads`` -- is ``GET`` and answers its
encoded value, a read method's arguments in the query string; any other
method is ``POST`` and takes its arguments as a JSON object by parameter
name. Either is checked before the member is reached, so arguments that do
not fit are 422 and never a half-made call. A path argument is a
live-folder name, reaching the member resolved, and a name outside the
live folder is refused before the member runs.
"""

from __future__ import annotations

import enum

import pytest
from fastapi.testclient import TestClient

from _lumascope.modules import wire_encoding
from _lumascope.modules.api_surface import (
    API,
    api,
    IN_PROCESS,
    fields_of,
    is_engineering,
    is_record,
    mark_of,
    reads_of,
    sets_of,
)
from _lumascope.modules.coord_transformations import StageOffset
from _lumascope.modules.exceptions import ConfigurationDefectError
from _lumascope.modules.frame_validity import FrameRule, FrameValiditySource
from _lumascope.modules.lumascope_api.camera import AutoGainSettings, CameraAutoMode
from _lumascope.modules.lumascope_api.illumination import LedReading, LedState
from _lumascope.modules.notification_center import UNTYPED_FAULT_TITLE
from _lumascope.modules.operation import Operation
from _lumascope.modules.scope_session import ScopeSession
import _lumascope.rest.app
from _lumascope.rest.app import SERVER_SEGMENTS, build_app
from _lumascope.rest.routes import routes
from tests.scope_fakes import led_reading
from tests.settings_fixtures import complete_settings
from tests.stock_channels import LED2


@pytest.fixture
def live(tmp_path):
    folder = tmp_path / 'live'
    folder.mkdir()
    return folder


@pytest.fixture
def session(live):
    s = ScopeSession.create(complete_settings(live_folder=str(live)), simulate=True)
    # Homed, so every read the walks take answers: a held position read
    # refuses on a scope that has not placed its axes.
    s.scope.motion.home()
    yield s
    s.shutdown()


@pytest.fixture
def client(session):
    # One event loop for every request, as the server runs.
    with TestClient(build_app(session)) as client:
        yield client


def _wire_routes(session) -> set[tuple[str, str]]:
    """``(method, path)`` for every wire member under the live session.

    Walked from the marks and the live objects, not from the annotations the
    server reads: a read that holds a live object with members of its own is
    a sub-object, every other read a ``GET`` (an enum is a value, wherever it
    is declared), every method marked ``reads`` a ``GET``, every method
    marked ``sets`` a ``PUT`` on its read's path, and every other marked
    method a ``POST``.
    """
    found = set()

    def walk(obj, prefix):
        cls = type(obj)
        reads = [n for k in cls.__mro__ for n in fields_of(k)]
        for klass in cls.__mro__:
            for name, value in vars(klass).items():
                if mark_of(value) != API:
                    continue
                if isinstance(value, property):
                    reads.append(name)
                elif sets_of(value) is not None:
                    found.add(('put', f'{prefix}/{sets_of(value)}'))
                else:
                    found.add(('get' if reads_of(value) else 'post', f'{prefix}/{name}'))
        for name in reads:
            value = getattr(obj, name)
            if (
                type(value).__module__.startswith('_lumascope.modules')
                and not is_record(type(value))
                and not isinstance(value, enum.Enum)
            ):
                walk(value, f'{prefix}/{name}')
            else:
                found.add(('get', f'{prefix}/{name}'))

    walk(session, '/api/v1')
    return found


@pytest.mark.slow
def test_the_routes_are_exactly_the_wire_members(client, session):
    paths = client.get('/api/v1/openapi.json').json()['paths']
    served = {
        (method, path)
        for path, ops in paths.items()
        for method in ops
        if path.removeprefix('/api/v1/').split('/')[0] not in SERVER_SEGMENTS
    }

    assert served - {('get', '/api')} == _wire_routes(session)
    # The sub-objects are reached, not only the Session's own members.
    assert ('post', '/api/v1/scope/motion/start_move_xy') in served
    assert ('get', '/api/v1/manual_recording/is_recording') in served
    # A setting is its read's URL, written by PUT, and its setter has no route.
    assert {
        ('get', '/api/v1/scope/camera/binning'),
        ('put', '/api/v1/scope/camera/binning'),
    } <= served
    assert not {p for _, p in served if p.endswith('/set_binning')}


def test_the_run_starter_is_reached_at_fixed_routes_as_its_siblings_are(client):
    """The protocol runner is a session field, as ``manual_capture`` is: its
    members are at ``/api/v1/protocol_runner/<member>``, with no call that
    hands out a handle first and no handle routes."""
    paths = client.get('/api/v1/openapi.json').json()['paths']

    assert 'post' in paths['/api/v1/protocol_runner/start_single_scan']
    assert '/api/v1/protocol_runner' not in paths
    assert not [p for p in paths if p.startswith('/api/v1/handles/ProtocolRunner/')]


def test_a_display_hint_and_a_host_path_have_no_route(client):
    """Where a control's sliders stop is a display hint, never a bound, and the
    session's data folder is a path on the host: neither is a wire client's,
    so neither is served."""
    paths = client.get('/api/v1/openapi.json').json()['paths']

    assert {'/api/v1/channel_sliders', '/api/v1/installation_path'} & set(paths) == set()


@pytest.mark.slow
def test_every_engineering_member_is_in_process_and_served_nowhere(client, session):
    """A bench tool is the engineering plugin's, called in-process; a wire
    client reaches none (C6).

    The test above holds the routes equal to the members marked for the wire,
    so a bench tool marked onto the wire would pass there; this one walks
    every object a session reaches and names each engineering member that is
    not in-process or is served.
    """
    engineering = {}
    seen = set()

    def walk(obj):
        if id(obj) in seen:
            return
        seen.add(id(obj))
        cls = type(obj)
        reads = [n for k in cls.__mro__ for n in fields_of(k)]
        for klass in cls.__mro__:
            for name, value in vars(klass).items():
                if mark_of(value) is None:
                    continue
                if is_engineering(value):
                    engineering[f'{cls.__name__}.{name}'] = mark_of(value)
                if isinstance(value, property) and mark_of(value) == API:
                    reads.append(name)
        for name in reads:
            child = getattr(obj, name)
            if type(child).__module__.startswith('_lumascope.modules') and not is_record(
                type(child)
            ):
                walk(child)

    walk(session)
    # The camera's four (W3b), diagnostics' and the simulator's seventeen
    # faults: a walk that reached none of them would pass the two checks
    # below on nothing.
    assert len(engineering) >= 36
    assert {n: m for n, m in engineering.items() if m != IN_PROCESS} == {}

    paths = client.get('/api/v1/openapi.json').json()['paths']
    served = {path.rsplit('/', 1)[-1] for path in paths}
    assert served & {n.split('.')[-1] for n in engineering} == set()


@pytest.mark.slow
def test_a_wire_client_reads_settings_by_path_and_not_by_document(client, session):
    """The Session's slices of the settings store are not served, nor is the
    whole-store snapshot, which is a worker's in-process copy: a wire client
    reads a setting by its path, and that is what the snapshot holds."""
    documents = {
        'get_channel_configs',
        'get_auto_gain_settings',
        'capture_settings_snapshot',
    }
    paths = client.get('/api/v1/openapi.json').json()['paths']
    assert {path.rsplit('/', 1)[-1] for path in paths} & documents == set()

    assert client.get('/api/v1/settings_snapshot').status_code == 404
    one = client.get('/api/v1/setting', params={'path': 'video.max_fps'})
    assert one.status_code == 200, one.text
    assert one.json() == session.settings_snapshot['video']['max_fps']


def test_the_versions_are_answered_unversioned(client):
    assert client.get('/api').json() == {'versions': ['v1']}


def test_a_read_answers_its_encoded_value(client, session):
    assert client.get('/api/v1/app_version').json() == session.app_version
    assert client.get('/api/v1/engineering_mode').json() is False
    assert set(client.get('/api/v1/status').json()) == {
        'live_work',
        'controls_lock',
        'control',
        'something_to_stop',
        'run_refused',
        'axis_positions',
        'turret_status',
        'camera_streaming',
        'host_reading',
        'slow_camera_stop',
        'simulator_tier',
    }


def test_a_read_method_is_a_get_its_arguments_converted_from_the_query(client, session):
    """A read method is asked with GET (B2): each argument a query key, its
    text converted to the parameter's type, a list its key repeated, a
    record one key a field; a key it does not take, a value that will not
    convert or half a record is 422 naming the key, and POST is 405."""
    limits = client.get('/api/v1/scope/motion/axis_limits', params={'axis': 'Z'})
    assert limits.json() == session.scope.motion.axis_limits('Z').to_dict()
    assert client.post('/api/v1/scope/motion/axis_limits', json={'axis': 'Z'}).status_code == 405

    frame = client.get('/api/v1/scope/camera/frame_at_binning', params={'binning': '2'})
    assert frame.status_code == 200, frame.text
    assert frame.json() == session.scope.camera.frame_at_binning(2).to_dict()
    sources = client.get(
        '/api/v1/scope/imaging/changes_in_force',
        params=[('exclude_sources', 'gain'), ('exclude_sources', 'exposure')],
    )
    assert sources.status_code == 200, sources.text
    assert isinstance(sources.json(), bool)

    offset = {'x_mm': 10, 'y_mm': 20, 'stage_offset.x_um': 3, 'stage_offset.y_um': 4}
    stage = client.get('/api/v1/scope/runtime_state/plate_to_stage', params=offset)
    expected = session.scope.runtime_state.plate_to_stage(
        10.0, 20.0, stage_offset=StageOffset(x_um=3.0, y_um=4.0)
    )
    assert stage.json() == expected.to_dict()

    for params, key in (
        ({'axis': 'Z', 'bogus': '1'}, 'query/bogus'),
        ({'binning': 'two'}, 'query/binning'),
        ({**offset, 'stage_offset.y_um': None}, 'query/stage_offset.y_um'),
    ):
        path = (
            '/api/v1/scope/runtime_state/plate_to_stage'
            if 'x_mm' in params
            else '/api/v1/scope/camera/frame_at_binning'
            if 'binning' in params
            else '/api/v1/scope/motion/axis_limits'
        )
        refused = client.get(path, params={k: v for k, v in params.items() if v is not None})
        assert refused.status_code == 422, refused.text
        assert key in refused.json()['detail'], refused.text


class _NameOrNumber:
    @api(reads=True)
    def read(self, channel: int | str) -> int:
        """A fixture member.

        Args:
            channel: The channel read or set.
        """
        return 0


class _TextOrBool:
    @api(reads=True)
    def read(self, flag: bool | str = False) -> int:
        """A fixture member.

        Args:
            flag: A flag sent as text or a bool.
        """
        return 0


class _RequiredNone:
    @api(reads=True)
    def read(self, run: int | None) -> int:
        """A fixture member.

        Args:
            run: A run, or None.
        """
        return 0


class _HandsOutARun:
    @api(reads=True)
    def read(self) -> Operation:
        raise NotImplementedError


class _APropertyHandsOutARun:
    @api
    @property
    def run(self) -> Operation | None:
        raise NotImplementedError


def _black_level_in_force(client) -> bool:
    """The wire's ``changes_in_force``, every source but the black level left out."""
    others = [('exclude_sources', s) for s in FrameValiditySource if s != 'black_level']
    answer = client.get('/api/v1/scope/imaging/changes_in_force', params=others)
    assert answer.status_code == 200, answer.text
    return answer.json()


def _black_level_waiting(session, count: int) -> None:
    """A black-level change from now on waits ``count`` frames, and one is made."""
    frame_validity = session.scope.imaging._frame_validity
    rules = dict(frame_validity.rules())
    rules['black_level'] = FrameRule(skip=count, provenance=None, steady=None)
    frame_validity.use_rules(rules)
    session.scope.camera.set_black_level(4.0)


@pytest.mark.slow
def test_a_wire_client_is_told_a_change_is_not_in_force_while_its_frames_are_owed(client, session):
    """``changes_in_force`` on the wire is the capture's own answer: a
    change is in force once its count of frames has come, so a REST client
    is not told it has settled while frames are still owed."""
    _black_level_waiting(session, count=10**6)
    assert _black_level_in_force(client) is False

    _black_level_waiting(session, count=0)
    assert _black_level_in_force(client) is True


def test_a_read_a_query_string_cannot_carry_or_that_hands_out_a_run_is_refused_when_built():
    """Each refusal is the routes' build's, so no such read is ever served:
    text cannot tell the number 3 from the name '3', nor true from 'true'; a query string says
    None only by leaving the key out; and a GET must hand out nothing."""
    cases = {
        _NameOrNumber: (wire_encoding.NoWireFormError, 'a name or a number'),
        _TextOrBool: (wire_encoding.NoWireFormError, 'a name or a number'),
        _RequiredNone: (wire_encoding.NoWireFormError, 'required, and may be None'),
        _HandsOutARun: (TypeError, 'marked reads but can answer a running call'),
        _APropertyHandsOutARun: (TypeError, 'a property but can answer a running call'),
    }
    wrong = []
    for cls, (refusal, words) in cases.items():
        try:
            routes(cls, handed_out=frozenset())
        except refusal as e:
            if words not in str(e):
                wrong.append(f'{cls.__name__}: refused for another reason: {e}')
            continue
        wrong.append(f'{cls.__name__}: built')
    assert wrong == []


def test_a_sub_objects_method_is_called_with_its_arguments_by_name(client, session):
    on = client.post(
        '/api/v1/scope/illumination/led_on',
        json={'channel': LED2, 'illumination_ma': 10.0},
    )
    assert on.status_code == 200
    assert on.json() == 10.0
    assert led_reading(session.scope, 2) == LedReading(2, LED2, LedState.LIT, 10.0)

    states = client.get('/api/v1/scope/illumination/led_states')
    assert {'address': 2, 'channel': LED2, 'state': 'lit', 'illumination_ma': 10.0} in states.json()


def test_readings_read_over_the_wire_are_taken_back_by_restore(client, session):
    # The readings are records inside an array; the wire answers them as
    # JSON and restore_led_state decodes them back.
    session.scope.illumination.led_on(LED2, 10.0)
    readings = client.get('/api/v1/scope/illumination/led_states')
    assert readings.status_code == 200
    assert {
        'address': 2,
        'channel': LED2,
        'state': 'lit',
        'illumination_ma': 10.0,
    } in readings.json()
    session.scope.illumination.leds_off()

    restored = client.post(
        '/api/v1/scope/illumination/restore_led_state', json={'readings': readings.json()}
    )

    assert restored.status_code == 200
    assert led_reading(session.scope, 2) == LedReading(2, LED2, LedState.LIT, 10.0)


@pytest.mark.parametrize('body', [None, {}])
def test_a_method_with_no_arguments_takes_an_empty_body_or_an_empty_object(client, session, body):
    session.scope.illumination.led_on(LED2, 10.0)

    answer = client.post('/api/v1/scope/illumination/leds_off', json=body)

    assert answer.status_code == 200
    assert led_reading(session.scope, 2).state is LedState.DARK


@pytest.mark.parametrize(
    'body',
    [
        {},
        {'channel': LED2},
        {'channel': LED2, 'illumination_ma': '10'},
        {'channel': LED2, 'illumination_ma': 10.0, 'brightness': 3},
    ],
    ids=[
        'empty',
        'missing',
        'a string for a number',
        'an unknown key',
    ],
)
def test_a_body_that_does_not_fit_is_422_and_reaches_nothing(client, session, body):
    answer = client.post('/api/v1/scope/illumination/led_on', json=body)

    assert answer.status_code == 422
    assert led_reading(session.scope, 2).state is LedState.DARK


def test_an_led_is_lit_over_the_wire_by_its_channels_name_and_no_address(client, session):
    """C11: a board address is the in-process engineering members', so a
    number for ``channel`` is refused and the name-to-address seam
    (``led_address_of``) has no route."""
    answer = client.post(
        '/api/v1/scope/illumination/led_on', json={'channel': 3, 'illumination_ma': 10.0}
    )

    assert answer.status_code == 422, answer.text
    assert [r for r in session.scope.illumination.led_states if r.state != LedState.DARK] == []
    for ask in (client.get, client.post):
        assert ask('/api/v1/scope/illumination/led_address_of').status_code == 404


@pytest.mark.parametrize(
    'path, body',
    [
        ('start_move_z', lambda limits: {'z_um': limits['Z'].max_um + 100.0}),
        ('start_move_xy', lambda limits: {'y_um': limits['Y'].max_um + 100.0}),
    ],
    ids=['start_move_z', 'start_move_xy'],
)
def test_a_wire_move_that_sends_ignore_limits_is_422_and_drives_nothing(
    client, session, path, body
):
    """``ignore_limits`` is in-process only, so a wire client cannot drive
    an axis past its travel: sent, it is a key the body does not take."""
    motion = session.scope.motion
    # Homed, so the axes know where they are and travel is the only gate left.
    motion.home()
    limits = {axis: motion.axis_limits(axis) for axis in ('Y', 'Z')}
    before = {axis: motion.get_current_position(axis) for axis in ('Y', 'Z')}

    answer = client.post(
        f'/api/v1/scope/motion/{path}', json={**body(limits), 'ignore_limits': True}
    )

    assert answer.status_code == 422, answer.text
    assert answer.json()['reason'] == 'invalid_request'
    assert {axis: motion.get_current_position(axis) for axis in ('Y', 'Z')} == before


def test_no_wire_move_takes_ignore_limits(client):
    schemas = client.get('/api/v1/openapi.json').json()['components']['schemas']
    moves = ('start_move_xy', 'start_move_z')

    assert {m: sorted(schemas[f'MotionAPI_{m}']['properties']) for m in moves} == {
        'start_move_xy': ['x_um', 'y_um'],
        'start_move_z': ['approach_from_below', 'z_um'],
    }


def test_an_in_process_argument_must_be_a_parameter_with_a_default():
    def no_such(self, a: int = 0) -> None: ...

    def no_default(self, a: int) -> None: ...

    refused = []
    for member, name in ((no_such, 'b'), (no_default, 'a')):
        try:
            api(in_process_arguments=(name,))(member)
        except TypeError as e:
            refused.append(f'{name!r} is not a parameter with a default' in str(e))
    assert refused == [True, True]


def test_a_number_for_a_bool_is_422_and_reaches_nothing(client, session):
    motion = session.scope.motion
    before = motion.get_current_position('Z')

    answer = client.post(
        '/api/v1/scope/motion/start_move_z',
        json={'z_um': before + 50.0, 'approach_from_below': 1},
    )

    assert answer.status_code == 422
    assert motion.get_current_position('Z') == before


@pytest.mark.parametrize('number', ['NaN', 'Infinity', '1e400'])
def test_a_number_that_is_not_finite_is_422_and_reaches_nothing(client, session, number):
    # Python's JSON reader takes these tokens, though JSON has none of them.
    answer = client.post(
        '/api/v1/scope/illumination/led_on',
        content=f'{{"channel": "{LED2}", "illumination_ma": {number}}}',
        headers={'content-type': 'application/json'},
    )

    assert answer.status_code == 422
    assert led_reading(session.scope, 2).state is LedState.DARK


@pytest.mark.parametrize('number', ['nan', 'inf'])
def test_a_number_that_is_not_finite_in_a_query_string_is_422(client, number):
    answer = client.get(
        '/api/v1/scope/camera/applied_gain_db_for', params={'stored_gain_db': number}
    )

    assert answer.status_code == 422, answer.text
    assert answer.json()['reason'] == 'invalid_request'


@pytest.mark.parametrize('number', ['NaN', 'Infinity'])
def test_a_number_that_is_not_finite_put_to_a_setting_is_422_and_writes_nothing(
    client, session, number
):
    before = session.scope.camera.gain_db

    answer = client.put(
        '/api/v1/scope/camera/gain_db',
        content=f'{{"gain_db": {number}}}',
        headers={'content-type': 'application/json'},
    )

    assert answer.status_code == 422, answer.text
    assert answer.json()['reason'] == 'invalid_request'
    assert session.scope.camera.gain_db == before


@pytest.mark.slow
def test_a_member_route_takes_no_query_string(client):
    assert client.get('/api/v1/status?verbose=1').status_code == 422


def test_a_path_outside_the_live_folder_is_refused_before_the_member_runs(client, tmp_path):
    refused = client.post('/api/v1/start_make_logs_zip', json={'output_dir': '../outside'})

    assert refused.status_code == 422
    assert refused.json()['reason'] == 'outside_live_folder'
    assert not (tmp_path / 'outside').exists()


def test_a_call_that_ends_its_thread_is_answered_as_a_fault(session, monkeypatch):
    def leaves(*_args, **_kwargs):
        raise SystemExit(3)

    monkeypatch.setattr(session.scope.illumination, 'leds_off', leaves)
    with TestClient(build_app(session)) as client:
        answer = client.post('/api/v1/scope/illumination/leds_off')

    assert answer.status_code == 500
    assert answer.headers['content-type'] == 'application/problem+json'
    assert (answer.json()['kind'], answer.json()['title']) == ('fault', UNTYPED_FAULT_TITLE)


def test_a_session_member_named_as_a_server_route_fails_the_build(session, monkeypatch):
    """A Session member the server's own route would shadow is a program defect, found when the server is built."""
    # ScopeSession.app_version is served at /api/v1/app_version.
    monkeypatch.setattr(_lumascope.rest.app, 'SERVER_SEGMENTS', SERVER_SEGMENTS | {'app_version'})
    with pytest.raises(ConfigurationDefectError) as refused:
        build_app(session)
    assert refused.value.reason == 'route_shadowed'
    assert "['app_version']" in str(refused.value)


def _z_saved_then_moved_away(session) -> float:
    """Z at a height a go-to move returns to, then moved off it; the height."""
    motion = session.scope.motion
    limits = motion.axis_limits('Z')
    saved = limits.min_um + (limits.max_um - limits.min_um) / 3
    motion.start_move_z(saved).result()
    session.save_bookmark(['Z'])
    session.save_channel_focus('BF')
    motion.start_move_z(saved + (limits.max_um - limits.min_um) / 3).result()
    return motion.get_current_position('Z')


def _ended(client, answer) -> dict:
    """The job a started move answers, read once it has ended."""
    assert answer.status_code in (200, 202), answer.text
    job = client.get(f'/api/v1/jobs/{answer.json()["id"]}', headers={'Prefer': 'wait=10'})
    assert job.status_code == 200, job.text
    return job.json()


def test_a_wire_client_moves_to_the_bookmark_as_the_buttons_do(client, session):
    """``start_go_to_bookmark`` is a route: the move the go-to-bookmark buttons
    make, composed by the API, so a client is handed the axis split and its
    one stop rather than composing them."""
    away = _z_saved_then_moved_away(session)
    bookmark = session.bookmark.z_um

    ended = _ended(client, client.post('/api/v1/start_go_to_bookmark', json={'axes': ['Z']}))

    assert ended['status'] == 'completed', ended
    assert session.scope.motion.get_current_position('Z') == pytest.approx(bookmark)
    assert bookmark != pytest.approx(away)


def test_a_wire_client_moves_to_a_channels_focus_as_the_button_does(client, session):
    """``start_go_to_channel_focus`` is a route: Z to the channel's saved focus."""
    away = _z_saved_then_moved_away(session)
    focus = session.channel_settings('BF').focus_z_um

    ended = _ended(client, client.post('/api/v1/start_go_to_channel_focus', json={'channel': 'BF'}))

    assert ended['status'] == 'completed', ended
    assert session.scope.motion.get_current_position('Z') == pytest.approx(focus)
    assert focus != pytest.approx(away)


def test_a_body_record_left_without_a_field_its_record_defaults_takes_the_records_default(
    client, session
):
    # AutoGainSettings defaults both exposure bounds, as a Python maker leaves them out.
    answer = client.post(
        '/api/v1/scope/camera/set_auto_gain',
        json={
            'mode': 'continuous',
            'settings': {'target_brightness': 0.5, 'min_gain_db': 0.0, 'max_gain_db': 10.0},
        },
    )

    assert answer.status_code == 200, answer.text
    assert session.scope.camera.lock_auto_gain().settings == AutoGainSettings(
        target_brightness=0.5, min_gain_db=0.0, max_gain_db=10.0
    )


def test_a_body_record_left_without_a_field_its_record_requires_is_refused(client, session):
    answer = client.post(
        '/api/v1/scope/camera/set_auto_gain',
        json={'mode': 'continuous', 'settings': {'min_gain_db': 0.0, 'max_gain_db': 10.0}},
    )

    assert answer.status_code == 422, answer.text
    assert answer.json()['reason'] == 'invalid_request'
    assert session.scope.camera.auto_gain is not CameraAutoMode.CONTINUOUS
