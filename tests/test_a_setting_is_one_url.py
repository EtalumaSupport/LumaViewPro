# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A setting is one URL, its read's: GET reads it, PUT writes it and answers the read.

A setter marked ``sets`` names the read whose setting it writes, and the
server serves the pair as one resource: ``PUT`` on the read's path calls the
setter with the JSON body and answers the read after the write, the value the
scope took. The setter has no route of its own, and a setter that does not
pair with its read is refused when the routes are built, so it is never
served.
"""

from __future__ import annotations

import logging
import threading

import pytest
from fastapi.testclient import TestClient

from _lumascope.modules.api_surface import api
from _lumascope.modules.scope_capabilities import FieldOfView, FrameSize
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.app import SERVER_SEGMENTS, build_app
from _lumascope.rest.routes import routes
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings
from tests.stock_channels import LED0


class _RecordWith(dict):
    """A record answered whole, of which these fields are the ones written."""


# Each setting with a URL on a simulated LS850: the body its PUT is sent, the
# key its GET is asked with, and what both then answer (for a record, the
# fields written in it); or the reason the simulated scope refuses it -- its
# camera lacks the feature, the LS850 has no turret, its field-firmware motor
# board drives no fan -- which leaves the read
# answering as it did.
_WRITES = {
    'selected_model': ({'model': 'LS560'}, None, 'LS560'),
    'labware_id': ({'labware_id': '384 well microplate'}, None, '384 well microplate'),
    'scale_bar_enabled': ({'enabled': True}, None, True),
    'engineering_mode': ({'enabled': True}, None, True),
    'channel_settings': (
        {'channel': LED0, 'acquire': 'video', 'gain_db': 5.0, 'focus_z_um': None},
        {'channel': LED0},
        _RecordWith(acquire='video', gain_db=5.0, focus_z_um=None),
    ),
    'scope/camera/image_mode': ({'mode': '12bit_scientific'}, None, '12bit_scientific'),
    'scope/camera/binning': ({'binning': 2}, None, 2),
    'scope/camera/frame_size': ({'width': 600, 'height': 400}, None, {'width': 600, 'height': 400}),
    'scope/camera/gain_db': ({'gain_db': 5.0}, None, 5.0),
    'scope/camera/exposure_ms': ({'exposure_ms': 20.0}, None, 20.0),
    'scope/camera/black_level': ({'level': 4.0}, None, 4.0),
    'scope/camera/auto_exposure': ({'mode': 'continuous'}, None, 'continuous'),
    'setting': ({'path': 'video.max_fps', 'value': 30}, {'path': 'video.max_fps'}, 30),
}
_REFUSED = {
    'turret_objective': (
        {'slot': 2, 'objective_id': '10x Oly'},
        {'slot': 2},
        'axis_absent',
    ),
    'scope/camera/high_conversion_gain': (
        {'enabled': True},
        None,
        'high_conversion_gain_unsupported',
    ),
    'scope/camera/line_noise_reduction': (
        {'enabled': True},
        None,
        'line_noise_reduction_unsupported',
    ),
    'scope/motion/on_off_fan': ({'speed': 'low'}, None, 'not_on_this_scope'),
    'scope/motion/pwm_fan_pct': ({'pct': 40}, None, 'not_on_this_scope'),
}


def _shutdown(session):
    try:
        session.shutdown()
    except Exception:
        logging.getLogger(__name__).debug('teardown noise is not the measurement', exc_info=True)


@pytest.fixture
def session(tmp_path):
    built = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path), microscope='LS850'), simulate=True
    )
    home_sim_scope(built.scope)
    yield built
    _shutdown(built)


@pytest.fixture
def client(session):
    with TestClient(build_app(session)) as client:
        yield client


def _put_paths(client) -> set[str]:
    """The members' PUT paths; the server's own routes (a file's upload) are no setting."""
    paths = client.get('/api/v1/openapi.json').json()['paths']
    return {
        path.removeprefix('/api/v1/')
        for path, ops in paths.items()
        if 'put' in ops and path.removeprefix('/api/v1/').split('/')[0] not in SERVER_SEGMENTS
    }


def _read_of(answer) -> tuple[int, object]:
    """A read's status and value, or its refusal's reason: a problem's instance is new each time."""
    body = answer.json()
    return answer.status_code, body if answer.status_code == 200 else body.get('reason')


@pytest.mark.slow
def test_each_setting_is_written_by_put_and_answered_its_read(client):
    assert _put_paths(client) == set(_WRITES) | set(_REFUSED)
    wrong = {}
    for path, (body, key, expected) in _WRITES.items():
        put = client.put(f'/api/v1/{path}', json=body)
        read = client.get(f'/api/v1/{path}', params=key)
        answers = (put.status_code, put.json(), read.status_code, read.json())
        if isinstance(expected, _RecordWith) and put.status_code == 200:
            expected = {**put.json(), **expected}
        if answers != (200, expected, 200, expected):
            wrong[path] = answers
    for path, (body, key, reason) in _REFUSED.items():
        before = client.get(f'/api/v1/{path}', params=key)
        put = client.put(f'/api/v1/{path}', json=body)
        after = client.get(f'/api/v1/{path}', params=key)
        answers = (put.json().get('reason'), _read_of(after))
        if answers != (reason, _read_of(before)):
            wrong[path] = answers
    assert wrong == {}


def test_a_channel_write_naming_stimulation_is_refused_and_stores_nothing(client):
    # Stimulation is not published: a client holding the old argument name
    # is told so, rather than the value being dropped or stored.
    before = client.get('/api/v1/channel_settings', params={'channel': LED0}).json()

    put = client.put('/api/v1/channel_settings', json={'channel': LED0, 'stim_enabled': True})

    after = client.get('/api/v1/channel_settings', params={'channel': LED0}).json()
    assert (put.status_code, put.json().get('reason'), after) == (422, 'invalid_request', before)


@pytest.mark.slow
def test_a_setter_has_no_route_of_its_own(client):
    documented = client.get('/api/v1/openapi.json').json()['paths']
    # A member's PUT, named for its setter; the server's own (a file's
    # upload) is no setting.
    setters = {
        f'/api/v1/{ops["put"]["operationId"].replace(".", "/")}'
        for path, ops in documented.items()
        if 'put' in ops and path.split('/')[3] not in SERVER_SEGMENTS
    }
    assert '/api/v1/scope/camera/set_binning' in setters
    served = {path: client.post(path, json={}).status_code for path in sorted(setters)}
    assert served == dict.fromkeys(sorted(setters), 404)
    assert client.post('/api/v1/scope/camera/binning', json={'binning': 1}).status_code == 405


def test_a_put_that_outlives_its_wait_is_a_job_whose_result_is_the_read(
    client, session, monkeypatch
):
    released = threading.Event()
    real = session.select_labware

    def set_once_released(*args, **kwargs):
        assert released.wait(10)
        return real(*args, **kwargs)

    # a stand-in by design: holds the write until the client's wait has
    # passed; no setting's write outlives a wait on the simulator.
    monkeypatch.setattr(session, 'select_labware', set_once_released)
    asked = client.put(
        '/api/v1/labware_id',
        json={'labware_id': '384 well microplate'},
        headers={'Prefer': 'respond-async'},
    )
    assert asked.status_code == 202
    released.set()
    ended = client.get(asked.headers['Location'], headers={'Prefer': 'wait=30'}).json()

    assert (ended['status'], ended['result']) == ('completed', '384 well microplate')
    assert client.get('/api/v1/labware_id').json() == '384 well microplate'


class _NoSuchRead:
    @api(sets='level')
    def set_level(self, value: int) -> None:
        """A fixture member.

        Args:
            value: The value set.
        """
        pass


class _NotARead:
    @api
    def level(self) -> int:
        return 0

    @api(sets='level')
    def set_level(self, value: int) -> None:
        """A fixture member.

        Args:
            value: The value set.
        """
        pass


class _AnotherKind:
    @api
    @property
    def level(self) -> int:
        return 0

    @api(sets='level')
    def set_level(self, value: str) -> None:
        """A fixture member.

        Args:
            value: The value set.
        """
        pass


class _AnotherKey:
    @api(reads=True)
    def level(self, channel: str) -> int:
        """A fixture member.

        Args:
            channel: The channel read or set.
        """
        return 0

    @api(sets='level')
    def set_level(self, layer: str, value: int) -> None:
        """A fixture member.

        Args:
            layer: The channel set, under another key.
            value: The value set.
        """
        pass


class _NotTheRecordsFields:
    @api
    @property
    def frame(self) -> FrameSize:
        return FrameSize(0, 0)

    @api(sets='frame')
    def set_frame(self, height: int, width: int) -> None:
        """A fixture member.

        Args:
            height: The frame height, in pixels.
            width: The frame width, in pixels.
        """
        pass


class _TwoRecords:
    @api
    @property
    def frame(self) -> FrameSize | FieldOfView:
        return FrameSize(0, 0)

    @api(sets='frame')
    def set_frame(self, width: int, height: int) -> None:
        """A fixture member.

        Args:
            width: The frame width, in pixels.
            height: The frame height, in pixels.
        """
        pass


class _Pairs:
    @api(reads=True)
    def level(self, channel: str) -> int | None:
        """A fixture member.

        Args:
            channel: The channel read or set.
        """
        return 0

    @api(sets='level')
    def set_level(self, channel: str, value: int) -> None:
        """A fixture member.

        Args:
            channel: The channel read or set.
            value: The value set.
        """
        pass

    @api
    @property
    def frame(self) -> FrameSize:
        return FrameSize(0, 0)

    @api(sets='frame')
    def set_frame(self, width: int, height: int) -> None:
        """A fixture member.

        Args:
            width: The frame width, in pixels.
            height: The frame height, in pixels.
        """
        pass


def test_a_setter_that_does_not_pair_with_its_read_is_refused_when_built():
    """Each refusal is the routes' build's, so no such setter is ever served:
    its read is missing or is not a read, writes another kind than the read
    answers, takes another key, sets a record's fields under other names, or
    answers one of two records."""
    unpaired = (
        _NoSuchRead,
        _NotARead,
        _AnotherKind,
        _AnotherKey,
        _NotTheRecordsFields,
        _TwoRecords,
    )
    wrong = []
    for cls in unpaired:
        try:
            routes(cls, handed_out=frozenset())
        except TypeError as e:
            if f'{cls.__name__}.set_' not in str(e):
                wrong.append(f'{cls.__name__}: refused for another reason: {e}')
            continue
        wrong.append(f'{cls.__name__}: built')
    assert wrong == []
    built = {(r.method, r.path, r.name) for r in routes(_Pairs, handed_out=frozenset())}
    assert {('put', 'level', 'set_level'), ('put', 'frame', 'set_frame')} <= built
