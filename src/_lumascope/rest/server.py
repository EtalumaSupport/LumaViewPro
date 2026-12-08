# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The server's close, with clients connected.

uvicorn's own close re-raises the signal once serving stops, so the process
dies by it and nothing after the serve runs; and it waits for every open
connection, which an event stream never ends. ``Server`` closes in the
session's order instead, on SIGINT or SIGTERM or its host's ``close()``:

1. the listening sockets close, so a new connection is refused, and a
   member asked on an open connection is refused ``session_closing``; jobs,
   handles, files and the stream are still served;
2. the host's shutdown -- ``session.shutdown`` headless, the GUI's own
   in the GUI -- runs on a thread while the stream stays open, so it
   carries the run's end and the outcomes the close reports;
3. when it returns, ``closing`` goes to every stream and each one ends,
   the live views end, and every client still waiting is answered;
4. the calls' threads are joined, for up to ``JOIN_S``; a call still
   running then ends when it ends, and tells no one;
5. uvicorn stops, finding no long-lived connection.

The close runs once. A later signal while it runs is logged with what it
is waiting on, and changes nothing: the session's close has no time limit,
so forcing an exit could leave a file half-written. A server that is not
serving closes nothing: its host shuts its session down itself.
"""

from __future__ import annotations

import asyncio
import enum
import logging
import signal
import socket
import threading
from collections.abc import Callable
from types import FrameType

import uvicorn
from uvicorn.protocols.http.h11_impl import H11Protocol

from _lumascope.modules.api_surface import api, api_fields
from _lumascope.modules.exceptions import RestServerNotStartedError
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.app import Closing, build_app
from _lumascope.rest.served import Reach, judged, turned_on

_log = logging.getLogger('LVP.rest')

# Seconds the close waits for the calls' threads once the session has shut
# down; a call still running then is logged by name and the server stops,
# and the call, when it ends, tells no one.
JOIN_S = 10.0

# Seconds a connection has for a request's headers: from its opening, and
# from each answer to the next request's.
HEADER_DEADLINE_S = 20.0


class _HeadersInTime(H11Protocol):
    """uvicorn's HTTP/1.1 connection, closed when its next request's headers do not arrive in time.

    uvicorn waits for headers without end, and any byte cancels its
    keep-alive, so a client gone silent -- its link dropped -- or one
    sending slowly would hold its connection for ever. The deadline runs
    from the connection's opening, and from each answer when no next
    request has begun, until a new request's headers arrive: so it runs on
    over what is left of a body its answer did not read, and never ends a
    request that has arrived, however long its answer takes. A body the
    application reads has its own deadline, the body reader's.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._headers_due: asyncio.TimerHandle | None = None
        # The request answered when the deadline was set: a cycle other than
        # it is a new request whose headers have arrived.
        self._waiting_after: object = None

    def connection_made(self, transport: asyncio.Transport) -> None:  # type: ignore[override]
        super().connection_made(transport)
        self._set_deadline(None)

    def connection_lost(self, exc: Exception | None) -> None:
        self._clear_deadline()
        super().connection_lost(exc)

    def data_received(self, data: bytes) -> None:
        super().data_received(data)
        if self.cycle is not self._waiting_after:
            self._clear_deadline()

    def on_response_complete(self) -> None:
        answered = self.cycle
        super().on_response_complete()
        # uvicorn starts a pipelined request already received inside its own
        # completion: one has begun, and is not waited for again.
        if not self.transport.is_closing() and self.cycle is answered:
            self._set_deadline(answered)

    def _set_deadline(self, answered: object) -> None:
        self._clear_deadline()
        self._waiting_after = answered
        self._headers_due = self.loop.call_later(HEADER_DEADLINE_S, self._headers_late)

    def _clear_deadline(self) -> None:
        if self._headers_due is not None:
            self._headers_due.cancel()
            self._headers_due = None

    def _headers_late(self) -> None:
        self._headers_due = None
        # uvicorn's own close of a connection left idle. Nothing is logged:
        # no request has an id yet, and how often it fires is the peer's.
        self.timeout_keep_alive_handler()


class _Serving(enum.Enum):
    NOT_STARTED = 'not started'
    # Between run() and the loop's startup: a close here stops it unserved.
    STARTING = 'starting'
    SERVING = 'serving'
    # A close is running, through the host's shutdown.
    CLOSING = 'closing'
    # Told to stop before it served, or run() has returned.
    ENDED = 'ended'


@api_fields('close_begun', 'close_error')
class Server(uvicorn.Server):
    """A uvicorn server that closes its host's session before it stops.

    ``build_server`` makes it, bound and configured, not yet serving, with
    the host's close of the session to run inside the server's close; the
    server never closes the session any other way. When
    ``run()`` returns with ``close_begun`` false, the server stopped before
    it served and the host shuts its session down itself.

    Attributes:
        close_begun: Whether a close began: SIGINT, SIGTERM or ``close()``
            while it served.
        close_error: What the host's shutdown raised, or None.
    """

    close_begun: bool
    close_error: BaseException | None

    def __init__(
        self,
        config: uvicorn.Config,
        session: ScopeSession,
        closing: Closing,
        *,
        shut_down: Callable[[], None],
        sockets: list[socket.socket] | None = None,
    ) -> None:
        super().__init__(config)
        # Bound by the builder on its caller's thread; None binds from the
        # configuration as uvicorn does, on the server's thread.
        self._sockets = sockets
        self._session = session
        self._closing = closing
        self._shut_down = shut_down
        self._lock = threading.Lock()
        self._state = _Serving.NOT_STARTED
        self._loop: asyncio.AbstractEventLoop | None = None
        self._close_task: asyncio.Task | None = None
        # Set when run() returns.
        self._ended = threading.Event()
        self.close_begun = False
        # What the host's shutdown raised, if it did.
        self.close_error: BaseException | None = None

    @api(in_process=True)
    def run(self) -> None:
        """Serve on this thread until the close: SIGINT, SIGTERM or ``close()``, on the sockets ``build_server`` bound.

        Raises:
            Nothing.
        """
        super().run(self._sockets)

    @property
    def serving(self) -> bool:
        """Whether its loop is up and no close has begun."""
        return self._state is _Serving.SERVING

    @api(in_process=True)
    @property
    def reach(self) -> Reach:
        """How a client reaches it: the address and port it is bound on, and whom it admits.

        Raises:
            Nothing.
        """
        served = self.config.app.state.served
        return Reach(str(served.address), self.config.port, 'http', len(served.allowed_clients))

    async def serve(self, sockets: list[socket.socket] | None = None) -> None:
        with self._lock:
            if self._state is not _Serving.NOT_STARTED:
                # Closed before it ran: it serves nothing.
                self._ended.set()
                return
            self._state = _Serving.STARTING
        try:
            await super().serve(sockets)
        finally:
            # Ended as run() returns, so a later close hands off to no loop
            # and the host shuts its session down itself.
            with self._lock:
                self._state = _Serving.ENDED
                self._loop = None
            self._ended.set()

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets)
        with self._lock:
            if self._state is _Serving.STARTING:
                self._loop = asyncio.get_running_loop()
                self._state = _Serving.SERVING

    @api(in_process=True)
    def refuse_calls(self) -> None:
        """Refuse every member asked from now on (``session_closing``); the host's close follows.

        A host that acts before its close begins -- the GUI takes back
        control first -- calls this before it does, so no client's call
        lands in between.

        Raises:
            Nothing.
        """
        self._closing.begin()

    @api(in_process=True)
    def close(self) -> bool:
        """Close the server and, through the host's shutdown, the session; return once it has stopped.

        Called from any thread but the server's own.

        Returns:
            True to the call that closed the session this way. False when
            this call closed nothing, and the host shuts its session down
            itself: the server is not serving (not started, its start
            failed, or it has stopped), it was still starting -- it is then
            told to stop, serves nothing, and is waited for -- or another
            close was running, which this call waited for.

        Raises:
            ScopeDisconnectFailedError: The host's close is ``session.shutdown``
                and a part of the scope did not shut down cleanly; raised
                once the server has stopped, and ``close_error`` holds it
                too. A host's own close raises what it raises.
        """
        with self._lock:
            state = self._state
            if state is _Serving.SERVING:
                self._begin_close_locked()
            elif state is _Serving.STARTING:
                self.should_exit = True
                self._state = _Serving.ENDED
            elif state is _Serving.NOT_STARTED:
                self._state = _Serving.ENDED
        if state is _Serving.SERVING:
            self._ended.wait()
            if self.close_error is not None:
                raise self.close_error
            return True
        if state in (_Serving.STARTING, _Serving.CLOSING):
            # Waited for, so nothing serves while the host shuts down.
            self._ended.wait()
        return False

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        """Begin the close; a later signal is logged. The signal is never re-raised."""
        with self._lock:
            state = self._state
            if state is _Serving.SERVING:
                self._begin_close_locked()
            elif state in (_Serving.NOT_STARTED, _Serving.STARTING):
                # Nothing is served yet: there is nothing to finish.
                self.should_exit = True
                self._state = _Serving.ENDED
        if state is _Serving.SERVING:
            _log.info(f'[REST     ] {signal.Signals(sig).name}: closing')
        elif state is _Serving.CLOSING:
            _log.warning(
                f'[REST     ] {signal.Signals(sig).name} while closing: the close is still '
                f'waiting on {self._session.live_work}'
            )

    def _begin_close_locked(self) -> None:
        self._state = _Serving.CLOSING
        self.close_begun = True
        self._loop.call_soon_threadsafe(self._begin_close)

    def _begin_close(self) -> None:
        # Held: the loop keeps only a weak reference to a task.
        self._close_task = asyncio.get_running_loop().create_task(self._close())

    async def _close(self) -> None:
        for server in self.servers:
            server.close()
        self._closing.begin()
        try:
            await asyncio.to_thread(self._shut_down)
        except Exception as e:
            # Reported where it is read: raised to the host's close(), or
            # by the headless launcher.
            self.close_error = e
        self._closing.finish()
        running = await asyncio.to_thread(self._closing.join_jobs, JOIN_S)
        if running:
            _log.error(f'[REST     ] Closing with calls still running: {running}')
        self.should_exit = True


@api(in_process=True)
def build_server(session: ScopeSession, *, shut_down: Callable[[], None]) -> Server:
    """The server for ``session``'s API, bound and configured; its ``run()`` serves it.

    Every host serves through it: the window, ``python -m lumascope.rest``,
    and a program serving a session it brought up itself. Where it serves
    and whom it admits are ``session``'s ``rest_api`` settings, judged
    first: one address of this computer, and when ``allowed_clients``
    lists any, only a client at an address in it. The port is bound and
    the configuration loaded by this call, so a failure is raised here and
    nothing serves.

    Args:
        session: The session served, whose ``rest_api`` settings say where
            and to whom.
        shut_down: The host's close of ``session``, run inside the server's
            close; the server never closes the session any other way. When
            ``run()`` returns with ``close_begun`` false, the server
            stopped before it served and the host shuts ``session`` down
            itself.

    Returns:
        Server: The server, not yet serving: its ``run()`` serves it, its
            ``close()`` closes it and, through ``shut_down``, the session,
            and its ``reach`` is how a client reaches it.

    Raises:
        RestServerNotStartedError: A ``rest_api`` setting cannot be used, or
            the address and port could not be taken: another program on the
            port, or an address that is not this computer's (a network
            cable not yet plugged in withdraws its address).
    """
    served = judged(session.setting('rest_api'))
    try:
        sock = socket.create_server((str(served.address), served.port), family=served.family)
    except OSError as e:
        raise RestServerNotStartedError(str(served.address), served.port, e) from e
    try:
        app = build_app(session, bound=True)
        config = uvicorn.Config(
            app,
            host=str(served.address),
            port=served.port,
            # No logging configuration of uvicorn's own: its records reach the
            # host's log at their own level. Its stderr handler would put them
            # in a GUI's stderr capture, which records every line as a warning.
            log_config=None,
            # The peer is the client: no header names another.
            proxy_headers=False,
            # Each connection's headers arrive in time, or it is closed. Named,
            # it is also the one HTTP implementation, whatever else is installed.
            http=_HeadersInTime,
            # No connection upgrades past that deadline's protocol.
            ws='none',
        )
        config.load()
    except BaseException:
        sock.close()
        raise
    return Server(config, session, app.state.closing, shut_down=shut_down, sockets=[sock])


class BesideState(enum.Enum):
    """Where the server beside a window stands, from before its start to the close."""

    # Its start has not run yet.
    NOT_STARTED = 'not_started'
    # ``rest_api.enabled`` is false: nothing serves.
    OFF = 'off'
    # Serving on its own thread.
    SERVING = 'serving'
    # Its start was refused (``RestServerNotStartedError``): nothing serves.
    REFUSED = 'refused'


class ServedBeside:
    """The API served beside a window, on a thread of its own, when ``rest_api.enabled`` is true.

    For a host that keeps the main thread -- the GUI. The window makes it
    at its own construction, so every close finds it, a close during
    bring-up included, and holds it to the close: ``start`` serves,
    ``refuse_calls`` stops the clients before the window acts on the
    session, and ``end_session`` closes the session inside the server's
    close while it serves, else directly. One field holds where it stands
    (``state``), so no two answers are held at once; ``line`` is the words
    a window shows for it.

    Args:
        shut_down: The host's close of a session, called with it: inside
            the server's close while it serves, else by ``end_session``
            itself.
    """

    def __init__(self, shut_down: Callable[[ScopeSession], None]) -> None:
        self._shut_down = shut_down
        self._state = BesideState.NOT_STARTED
        self._server: Server | None = None
        self._refusal: RestServerNotStartedError | None = None

    @property
    def state(self) -> BesideState:
        """Where it stands."""
        return self._state

    @property
    def reach(self) -> Reach | None:
        """How a client reaches it while it serves; None otherwise."""
        return None if self._server is None else self._server.reach

    @property
    def refusal(self) -> RestServerNotStartedError | None:
        """Why its start was refused; None unless it was."""
        return self._refusal

    @property
    def line(self) -> str:
        """What a window shows of it: where it serves and whom it admits, or that it does not serve."""
        if self._state is BesideState.SERVING:
            return f'Serving {self._server.reach}'
        if self._state is BesideState.OFF:
            return 'Off'
        if self._state is BesideState.REFUSED:
            return f'Not started ({self._refusal.brief})'
        return 'Not started'

    def start(self, session: ScopeSession) -> None:
        """Serve *session*'s API when ``rest_api.enabled`` is true; false serves nothing.

        Only true serves (``served.turned_on``). Built by ``build_server``,
        so a failure is raised here, on the caller's thread, kept for
        ``line``, and nothing serves.

        Raises:
            RestServerNotStartedError: ``rest_api.enabled`` is neither true
                nor false; or as ``build_server`` raises it.
        """
        try:
            if not turned_on(session.setting('rest_api')):
                self._state = BesideState.OFF
                return
            server = build_server(session, shut_down=lambda: self._shut_down(session))
        except RestServerNotStartedError as refused:
            self._refusal = refused
            self._state = BesideState.REFUSED
            raise
        threading.Thread(target=server.run, name='rest-server', daemon=True).start()
        self._server = server
        self._state = BesideState.SERVING
        _log.info(f'[REST     ] Serving {server.reach} beside the window')

    def refuse_calls(self) -> None:
        """Refuse every member a client asks from now on, while it serves; nothing otherwise.

        A window that acts on the session before its close -- it takes back
        control -- calls this first, so no client's call lands in between.
        """
        if self._server is not None:
            self._server.refuse_calls()

    def end_session(self, session: ScopeSession) -> None:
        """Close *session*: inside the server's close while it serves, so its clients are answered, else directly.

        Raises:
            ScopeDisconnectFailedError: As ``Server.close`` raises it, when
                the host's close is ``session.shutdown``; a host's own close
                raises what it raises.
        """
        if self._server is None or not self._server.close():
            self._shut_down(session)
