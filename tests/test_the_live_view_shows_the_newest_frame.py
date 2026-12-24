# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The live view shows the camera's newest frame, to every client watching (``_lumascope.rest.live``).

``GET /api/v1/live`` is MJPEG and ``GET /api/v1/live.jpg`` one JPEG, each
half the frame's width unless ``max_width`` says otherwise; each frame
carries its ordinal, and a client ready for a frame gets the newest,
skipping the ones it was not ready for rather than falling behind. The frame listener is attached only while someone
watches. A snapshot the camera sends no frame for is answered 503
``no_frame_yet``; a camera that is not connected is refused before
anything is sent; the server's close refuses a new watch and ends the
open ones.

Read from a real uvicorn server on the simulator: an MJPEG response never
ends, and only a socket lets a client stop reading one.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import datetime
import threading

import cv2
import httpx
import numpy as np
import pytest
import uvicorn
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.app import build_app
from _lumascope.rest.live import LiveView, Watching
from tests.settings_fixtures import complete_settings
from tests.test_a_camera_command_with_no_camera_is_refused import _camera_less
from tests.test_a_command_for_absent_motion_hardware_is_refused import (
    make_session,  # noqa: F401 -- the fixture the camera-less test takes
)


@pytest.fixture
def session(tmp_path):
    live = tmp_path / 'live'
    live.mkdir()
    s = ScopeSession.create(complete_settings(live_folder=str(live)), simulate=True)
    yield s
    s.shutdown()


@contextlib.contextmanager
def _serving(session):
    app = build_app(session)
    server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=0, log_level='warning'))
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        while not server.started:
            assert thread.is_alive(), 'the server ended before it started'
            thread.join(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        with httpx.Client(base_url=f'http://127.0.0.1:{port}', timeout=10) as client:
            yield app, server, client
    finally:
        server.should_exit = True
        thread.join(10)
        assert not thread.is_alive()


class _Parts:
    """An MJPEG response's parts, read one at a time: ``(headers, jpeg bytes)``."""

    def __init__(self, response: httpx.Response) -> None:
        self._bytes = response.iter_raw()
        self._buffer = b''

    def _fill(self) -> None:
        chunk = next(self._bytes, None)
        if chunk is None:
            raise AssertionError('the stream ended')
        self._buffer += chunk

    def next(self) -> tuple[dict[str, str], bytes]:
        while b'\r\n\r\n' not in self._buffer:
            self._fill()
        head, self._buffer = self._buffer.split(b'\r\n\r\n', 1)
        lines = head.decode().split('\r\n')
        assert lines[0] == '--frame', lines[0]
        headers = dict(line.split(': ', 1) for line in lines[1:])
        length = int(headers['Content-Length'])
        while len(self._buffer) < length + 2:
            self._fill()
        jpeg, self._buffer = self._buffer[:length], self._buffer[length + 2 :]
        return headers, jpeg


def _decoded(jpeg: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_UNCHANGED)
    assert image is not None, 'not a JPEG'
    return image


def _frame_width(session) -> int:
    # A capture returns once the camera has delivered a frame; the live buffer
    # read straight after bring-up can still be empty on a loaded host.
    return session.scope.imaging.capture_still().image.shape[1]


_LET_GO_S = 10.0


def test_a_snapshot_is_the_newest_frame_at_half_its_width(session):
    width = _frame_width(session)
    with _serving(session) as (_app, _server, client):
        shot = client.get('/api/v1/live.jpg')
        narrow = client.get('/api/v1/live.jpg', params={'max_width': 64})

    assert shot.status_code == 200
    assert shot.headers['content-type'] == 'image/jpeg'
    assert int(shot.headers['x-frame-ordinal']) >= 1
    image = _decoded(shot.content)
    assert image.ndim == 2  # grey, as the screen shows it
    assert image.shape[1] == width // 2
    assert _decoded(narrow.content).shape[1] == 64


def test_a_frames_time_states_its_offset(session):
    """``X-Frame-Timestamp`` is the frame's arrival, host local with its UTC
    offset, so a client can compare it with any other time LVP states."""
    _frame_width(session)
    with _serving(session) as (_app, _server, client):
        shot = client.get('/api/v1/live.jpg')

    assert shot.status_code == 200
    arrived = datetime.datetime.fromisoformat(shot.headers['x-frame-timestamp'])
    assert arrived.utcoffset() is not None, shot.headers['x-frame-timestamp']


@pytest.mark.slow
def test_a_snapshot_with_no_frame_is_refused_until_one_comes(session):
    session.scope.imaging.disable_streaming()
    with _serving(session) as (app, _server, client):
        refused = client.get('/api/v1/live.jpg')
        session.scope.imaging.enable_streaming()
        shot = client.get('/api/v1/live.jpg')
        watchers = app.state.live.watchers

    assert refused.status_code == 503
    assert refused.json()['reason'] == 'no_frame_yet'
    assert refused.headers['retry-after'] == '1'
    assert shot.status_code == 200
    _decoded(shot.content)
    assert watchers == 0


def test_a_second_client_on_one_application_gets_frames_as_the_first_did(session):
    """Each ``with TestClient(app)`` serves the application on a loop of its
    own, as the guide's way to test a client does; a snapshot is one
    response, so no socket is needed to stop reading it."""
    app = build_app(session)
    shots = []
    for _client in range(2):
        with TestClient(app) as client:
            shots.append(client.get('/api/v1/live.jpg'))

    assert [(s.status_code, s.headers['content-type']) for s in shots] == [
        (200, 'image/jpeg'),
        (200, 'image/jpeg'),
    ], [s.text[:200] for s in shots]
    _decoded(shots[1].content)


def test_a_watcher_joining_while_the_last_one_leaves_gets_frames(session, monkeypatch):
    """A stream joining on the same loop while the last snapshot's leave
    removes the listener waits for that leave, then attaches it again."""
    removing, removed = threading.Event(), threading.Event()
    real_remove = session.scope.imaging.remove_frame_listener

    def held_remove(listener):
        removing.set()
        assert removed.wait(10)
        return real_remove(listener)

    # a stand-in by design: holds the listener's removal open so a watcher
    # can join during it; the simulator's removal returns at once.
    monkeypatch.setattr(session.scope.imaging, 'remove_frame_listener', held_remove)
    view = LiveView(session)

    async def join_during_the_leave() -> list[bytes]:
        snapshot = asyncio.ensure_future(view.snapshot(None))
        assert await asyncio.to_thread(removing.wait, 10)
        joining = asyncio.ensure_future(view.watch())
        await asyncio.sleep(0)  # the joiner reaches the attach lock the leave holds
        removed.set()
        await snapshot
        await joining
        # Two parts: a frame already held is sent at once, and only the
        # second needs the listener's wake.
        stream = view.parts(None)
        try:
            return [await asyncio.wait_for(anext(stream), 5) for _part in range(2)]
        finally:
            await stream.aclose()
            await view.leave()

    parts = asyncio.run(join_during_the_leave())

    assert [part[: len(b'--frame')] for part in parts] == [b'--frame'] * 2


@pytest.mark.parametrize(
    'query', [{'max_width': '0'}, {'max_width': 'wide'}, {'width': '64'}], ids=str
)
def test_a_width_that_is_not_a_positive_number_is_refused(session, query):
    with _serving(session) as (_app, _server, client):
        refused = [client.get(path, params=query) for path in ('/api/v1/live', '/api/v1/live.jpg')]

    assert [(r.status_code, r.json()['reason']) for r in refused] == [(422, 'invalid_request')] * 2


def test_the_listener_is_attached_only_while_someone_watches(session):
    with _serving(session) as (app, _server, client):
        live = app.state.live
        before = live.watchers
        with client.stream('GET', '/api/v1/live') as response:
            assert response.headers['content-type'] == 'multipart/x-mixed-replace; boundary=frame'
            # Held while the count is read: a reader let go closes the
            # stream, and the server would count the watcher gone.
            parts = _Parts(response)
            parts.next()
            watching = live.watchers
            unwatched_while_held = live.wait_unwatched(0.1)
        # The server sees the client go on its own loop; the view says when.
        let_go = live.wait_unwatched(_LET_GO_S)

    assert (before, watching) == (0, 1)
    assert not unwatched_while_held, 'the view said nobody watched while a stream was open'
    assert let_go, 'never let go of the listener'
    assert live.watchers == 0


def test_a_client_ready_for_a_frame_gets_the_newest_skipping_the_rest(session):
    # The view's own stream, read without a socket: a socket's buffers
    # would hold parts the client has not read yet, which hides the skip.
    skipped_by = 10
    delivered = threading.Semaphore(0)

    def counted(frame):
        delivered.release()

    async def watch() -> tuple[int, int]:
        live = LiveView(session)
        await live.watch()
        parts = live.parts(None)
        first = _ordinal(await anext(parts))
        session.scope.imaging.add_frame_listener(counted, 'test frame count')
        try:
            # The camera's own frames, counted as they are delivered.
            for _ in range(skipped_by + 1):
                assert await asyncio.to_thread(delivered.acquire, timeout=10)
        finally:
            session.scope.imaging.remove_frame_listener(counted)
        then = _ordinal(await anext(parts))
        await parts.aclose()
        await live.leave()
        return first, then

    first, then = asyncio.run(watch())

    assert then >= first + skipped_by


def test_watchers_of_one_frame_at_one_width_share_one_encode(session, monkeypatch):
    # Driven through the view's own streams, as above. A spy on the real
    # encode, by design: how many encodes a frame costs is the contract.
    from _lumascope.rest import live as live_module

    real_encode = live_module.encode
    encodes: list[tuple[int, int | None]] = []
    counting = threading.Lock()

    def counted_encode(frame, max_width):
        with counting:
            encodes.append((frame.ordinal, max_width))
        return real_encode(frame, max_width)

    monkeypatch.setattr(live_module, 'encode', counted_encode)

    async def watch() -> list[tuple[int, int | None]]:
        live = LiveView(session)
        streams = {'browser': None, 'script': None, 'thumbnail': 64}
        for _ in streams:
            await live.watch()
        parts = {name: live.parts(width) for name, width in streams.items()}
        shown = []
        for _ in range(3):
            sent = await asyncio.gather(*(anext(p) for p in parts.values()))
            shown += [
                (_ordinal(part), width) for part, width in zip(sent, streams.values(), strict=True)
            ]
        for p in parts.values():
            await p.aclose()
        for _ in streams:
            await live.leave()
        return shown

    shown = asyncio.run(watch())

    assert len(set(shown)) < len(shown), 'no two watchers were shown one frame at one width'
    assert collections.Counter(encodes) == collections.Counter(set(shown))


def _ordinal(part: bytes) -> int:
    head = part.split(b'\r\n\r\n', 1)[0].decode().split('\r\n')
    return int(dict(line.split(': ', 1) for line in head[1:])['X-Frame-Ordinal'])


def test_a_camera_that_is_not_connected_is_refused_before_any_frame(make_session, monkeypatch):
    session = _camera_less(make_session, 'LS850')
    with _serving(session) as (app, _server, client):
        watched = client.get('/api/v1/live')
        shot = client.get('/api/v1/live.jpg')
        watchers = app.state.live.watchers
        unwatched = app.state.live.wait_unwatched(0)

    for refused in (watched, shot):
        assert refused.headers['content-type'] == 'application/problem+json'
        assert refused.json()['reason'] == 'not_connected'
    assert watchers == 0
    assert unwatched, 'a refused watch left the view marked watched'


def test_the_close_refuses_a_new_watch_and_ends_the_open_ones(session):
    with _serving(session) as (app, server, client):
        with client.stream('GET', '/api/v1/live') as response:
            parts = _Parts(response)
            parts.next()
            app.state.closing.begin()
            refused = [client.get(path) for path in ('/api/v1/live', '/api/v1/live.jpg')]
            # The open stream keeps showing frames until the close finishes.
            parts.next()
            server.servers[0].get_loop().call_soon_threadsafe(app.state.closing.finish)
            with pytest.raises(AssertionError, match='the stream ended'):
                while True:
                    parts.next()
        let_go = app.state.live.wait_unwatched(_LET_GO_S)

    assert let_go, 'never let go of the listener'
    assert [(r.status_code, r.json()['reason']) for r in refused] == [(503, 'session_closing')] * 2


def test_a_client_gone_before_its_first_byte_leaves_no_watcher(session):
    # A stream whose client is gone before the response starts is never
    # iterated, so nothing inside it runs; the response itself must leave.
    async def send(message):
        raise OSError('the client has gone')

    async def watch_and_lose() -> tuple[int, int]:
        live = LiveView(session)
        await live.watch()
        joined = live.watchers
        with pytest.raises(ClientDisconnect):
            await Watching(live, None)(
                {'type': 'http', 'asgi': {'spec_version': '2.4'}}, None, send
            )
        return joined, live.watchers

    assert asyncio.run(watch_and_lose()) == (1, 0)
