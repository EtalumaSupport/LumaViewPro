# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What a host serves, as the one judge of the ``rest_api`` settings reads it, and the server a window keeps beside it.

The load leaves ``rest_api`` as the user wrote it, since the shipped value
is not always the narrower one (an empty client list admits every client),
and only a host that serves can answer a value it cannot use by not
serving. The server's builder and the application both read the section
here, so a host that builds the application itself gets the same reading.

Importing this module imports no third-party package and not the server:
a window imports ``ServedBeside`` at every launch, and the server (uvicorn,
FastAPI and the API's class table) is imported only when it serves, on the
thread that serves it.
"""

from __future__ import annotations

import dataclasses
import enum
import ipaddress
import logging
import socket
import threading
import typing
import urllib.parse
from collections.abc import Callable

from _lumascope.lib.real_numbers import is_integer_number
from _lumascope.modules import gui_request
from _lumascope.modules.api_surface import api, api_fields
from _lumascope.modules.exceptions import RestServerNotStartedError

if typing.TYPE_CHECKING:
    from _lumascope.modules.scope_session import ScopeSession
    from _lumascope.rest.server import Server

_log = logging.getLogger('LVP.rest')

START_REST_SERVER: typing.Final = 'START_REST_SERVER'
"""The label a start is reported under, by the window that asks for it and by the thread that builds and serves."""

_PORT_RANGE = (1024, 65535)
"""The REST server's port, inclusive: above the ones the system reserves."""

WIRE_SWITCHES: typing.Final[tuple[str, ...]] = ('allow_firmware_update',)
"""The ``rest_api`` keys a member's ``wire_allowed_by`` mark may name: each true or false, and while false the server refuses that member's route.

The installation decides them, never a client: every ``rest_api`` value is
set only in the settings file.
"""

TAKES: typing.Final[dict[str, str]] = {
    'rest_api.enabled': 'true or false',
    'rest_api.port': f'a whole number from {_PORT_RANGE[0]} to {_PORT_RANGE[1]}',
    'rest_api.address': (
        'one IP address of this computer: not a name such as localhost, not 0.0.0.0 or ::, '
        'not a link-local address with a zone'
    ),
    'rest_api.allowed_clients': (
        "addresses, and networks such as 192.168.10.0/24, of the address's IP family; "
        'empty on a loopback address'
    ),
    **{f'rest_api.{key}': 'true or false' for key in WIRE_SWITCHES},
}
"""What each ``rest_api`` value takes, in words, as ``judged`` reads it."""

_Address = ipaddress.IPv4Address | ipaddress.IPv6Address
_Network = ipaddress.IPv4Network | ipaddress.IPv6Network

# The port a ``Host`` or an ``Origin`` that names none means: the server
# speaks HTTP alone.
_HTTP_PORT = 80


def _named_in_a_url(address: object) -> str:
    """*address* as a URL names it beside a port: an IPv6 address bracketed."""
    text = str(address)
    return f'[{text}]' if ':' in text else text


@dataclasses.dataclass(frozen=True)
class Served:
    """Where a host serves and whom it admits, as the judge read it from ``rest_api``."""

    address: _Address
    port: int
    # Empty admits every client that can reach the address.
    allowed_clients: tuple[_Network, ...]
    # The ``WIRE_SWITCHES`` that are true: a member marked with any other is
    # refused on the wire.
    switched_on: frozenset[str]

    @property
    def family(self) -> socket.AddressFamily:
        """The socket family the address is bound with."""
        return socket.AF_INET6 if self.address.version == 6 else socket.AF_INET

    @property
    def reach(self) -> Reach:
        """How a client reaches a server on it."""
        return Reach(str(self.address), self.port, 'http', len(self.allowed_clients))

    def admits(self, peer: str | None) -> bool:
        """Whether a client at *peer* is served: every client without an allowlist, else one in it.

        A peer that is no address -- none, or a name -- is in no entry.
        """
        if not self.allowed_clients:
            return True
        try:
            client = ipaddress.ip_address(peer)
        except ValueError:
            return False
        return any(client in entry for entry in self.allowed_clients)

    @property
    def authority(self) -> str:
        """The address and port a client names the server by, an IPv6 address bracketed."""
        return f'{_named_in_a_url(self.address)}:{self.port}'

    def is_named_by_host(self, host: str | None) -> bool:
        """Whether a request's ``Host`` names this server: its address and port, in any spelling of it.

        ``localhost`` names it too when it serves on a loopback address. A
        DNS name never does, since any site can point one at the address:
        a page loaded from that name would then read and drive the scope.
        None, a request with no ``Host``, names nothing.
        """
        if host is None:
            return False
        return self._names_this_server(urllib.parse.urlsplit(f'//{host}'))

    def is_own_origin(self, origin: str) -> bool:
        """Whether a request's ``Origin`` is this server's own, as ``is_named_by_host`` judges a ``Host``.

        A page the server itself serves (``/docs``) sends its own; a page
        from any other site, or one with no site (``null``), is not this
        server's.
        """
        parts = urllib.parse.urlsplit(origin)
        return parts.scheme == 'http' and parts.path == '' and self._names_this_server(parts)

    def _names_this_server(self, parts: urllib.parse.SplitResult) -> bool:
        """Whether *parts*' host and port are this server's."""
        try:
            port = parts.port
        except ValueError:
            return False
        if (port or _HTTP_PORT) != self.port or parts.hostname is None:
            return False
        if parts.hostname == 'localhost':
            return self.address.is_loopback
        try:
            return ipaddress.ip_address(parts.hostname) == self.address
        except ValueError:
            return False


@api_fields('address', 'port', 'allowed_clients')
@dataclasses.dataclass(frozen=True)
class Reach:
    """How a client reaches a server: what the scope PC shows while it serves.

    Attributes:
        address: The address of this computer it is bound on.
        port: The port it is bound on.
        allowed_clients: How many entries the allowlist holds; 0 admits
            every client.
    """

    address: str
    port: int
    # 'http'.
    scheme: str
    allowed_clients: int

    @api(in_process=True)
    @property
    def url(self) -> str:
        """The address a client calls the API at: it ends in the ``/api/v1/`` the routes are under, without the slash.

        Raises:
            Nothing.
        """
        return f'{self.scheme}://{self._host}:{self.port}/api/v1'

    @property
    def _host(self) -> str:
        return _named_in_a_url(self.address)

    def __str__(self) -> str:
        if self.allowed_clients:
            plural = '' if self.allowed_clients == 1 else 's'
            guard = f'{self.allowed_clients} allowed client{plural}'
        elif ipaddress.ip_address(self.address).is_loopback:
            guard = 'this computer only'
        else:
            guard = 'any client on the network'
        return f'{self._host}:{self.port}, {self.scheme.upper()}, {guard}'


def turned_on(section: object) -> bool:
    """Whether a host with a window serves the API beside it: only when ``enabled`` is true.

    Off unless turned on: the shipped value is false, and nothing but true
    serves, since a server answers whoever reaches it. A value neither true
    nor false is refused rather than read as on or off, so a person who
    mistyped the switch is told.

    Raises:
        RestServerNotStartedError: ``enabled`` is neither true nor false, or
            the section is not a block of settings, naming each value that
            cannot be used, as ``judged`` names them.
    """
    enabled = section.get('enabled') if type(section) is dict else None
    if type(enabled) is not bool:
        # Refuses every section whose enabled is not a bool, naming the
        # section's other unusable values with it.
        judged(section)
    return enabled is True


def judged(section: object) -> Served:
    """What to serve, read from the ``rest_api`` settings, or the refusal of every value that cannot be used.

    A host serves no section it cannot read in full: ``enabled`` is judged
    though only the GUI acts on it. The address is one address of this
    computer, never a wildcard, which would serve every network it is on;
    an address that is not this computer's is refused by the bind. Each
    allowlist entry is an address or a network of the address's family,
    and a loopback address takes none, since no other computer reaches it.
    Each of ``WIRE_SWITCHES`` is true or false.

    Raises:
        RestServerNotStartedError: Naming each value that cannot be used.
    """
    if type(section) is not dict:
        raise RestServerNotStartedError(
            None, None, (('rest_api', f'it must be a block of settings, not {section!r}'),)
        )
    refused = []
    enabled = section.get('enabled')
    if type(enabled) is not bool:
        refused.append(('rest_api.enabled', f'it must be true or false, not {enabled!r}'))
    port = section.get('port')
    low, high = _PORT_RANGE
    # A socket takes a whole port.
    if not is_integer_number(port) or not low <= port <= high:
        refused.append(
            ('rest_api.port', f'it must be a whole number from {low} to {high}, not {port!r}')
        )
    address, why = _address(section.get('address'))
    if why:
        refused.append(('rest_api.address', why))
    clients, why = _clients(section.get('allowed_clients'), address)
    refused.extend(('rest_api.allowed_clients', w) for w in why)
    switched_on = set()
    for key in WIRE_SWITCHES:
        switch = section.get(key)
        if type(switch) is not bool:
            refused.append((f'rest_api.{key}', f'it must be true or false, not {switch!r}'))
        elif switch:
            switched_on.add(key)
    if refused:
        raise RestServerNotStartedError(section.get('address'), port, tuple(refused))
    return Served(address, port, clients, frozenset(switched_on))


def bound(served: Served) -> socket.socket:
    """The listening socket *served* names, taken on the caller's thread; a client may connect from here on.

    Raises:
        RestServerNotStartedError: The address and port could not be taken.
    """
    try:
        return socket.create_server((str(served.address), served.port), family=served.family)
    except OSError as e:
        raise RestServerNotStartedError(str(served.address), served.port, e) from e


def _address(written: object) -> tuple[_Address | None, str | None]:
    """The address to serve on, or why *written* cannot be one."""
    try:
        if type(written) is not str:
            raise ValueError
        address = ipaddress.ip_address(written)
    except ValueError:
        # A name such as localhost is refused too: it can resolve to more
        # than one address, and the user names the one served.
        return None, (
            'it must be one IP address of this computer, such as 127.0.0.1 or 192.168.10.2, '
            f'not {written!r}'
        )
    # An IPv4 address written in IPv6 (``::ffff:192.168.10.2``) is that IPv4
    # address: some Pythons do not judge the written form as the address it
    # stands for, and a socket of IPv6 alone cannot serve it.
    address = getattr(address, 'ipv4_mapped', None) or address
    if address.is_unspecified:
        return None, (
            f'{written!r} would serve every network this computer is on; name the one '
            "address of this computer's that clients reach it at"
        )
    if getattr(address, 'scope_id', None):
        # A zoned link-local address is not bound by its spelling alone.
        return None, (
            f'{written!r} is a link-local address with a zone, which is not served; '
            "name this computer's IPv4 address on the link"
        )
    return address, None


def _clients(written: list, address: _Address | None) -> tuple[tuple[_Network, ...], list[str]]:
    """The allowlist's entries, or why each one written cannot be used.

    A list: the load refuses a settings file whose ``allowed_clients`` is
    not one, as it does any setting of the wrong shape.
    """
    entries = []
    why = []
    for entry in written:
        try:
            if type(entry) is not str:
                raise TypeError
            # strict: an address with host bits under its prefix is refused,
            # never widened to the network it is in.
            network = ipaddress.ip_network(entry, strict=True)
        except (TypeError, ValueError):
            why.append(
                f'{entry!r} is not an address or a network, such as 192.168.10.5 or 192.168.10.0/24'
            )
            continue
        if address is not None and network.version != address.version:
            why.append(
                f'{entry!r} is IPv{network.version}, and the server is reached at the '
                f'IPv{address.version} address {str(address)!r}, so it could never be served'
            )
            continue
        entries.append(network)
    if entries and address is not None and address.is_loopback:
        why.append(
            f'the server is reached at the loopback address {str(address)!r}, which no other '
            'computer reaches; name the address clients reach it at, or leave the list empty'
        )
    return tuple(entries), why


class BesideState(enum.Enum):
    """Where the server beside a window stands, from before its start to the close."""

    # Its start has not run yet, or the server failed after it.
    NOT_STARTED = 'not_started'
    # ``rest_api.enabled`` is false: nothing serves.
    OFF = 'off'
    # Its port is bound: serving on its own thread, or being built there.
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
        self._reach: Reach | None = None
        self._refusal: RestServerNotStartedError | None = None
        # Holds the server's hand-over from its thread together with the
        # refusal kept for it, so no refusal falls between the two.
        self._lock = threading.Lock()
        self._server: Server | None = None
        self._refusing_calls = False
        # Set once the build has ended, however it ended.
        self._build_ended = threading.Event()

    @property
    def state(self) -> BesideState:
        """Where it stands."""
        return self._state

    @property
    def reach(self) -> Reach | None:
        """How a client reaches it, from the moment its port is bound; None when nothing serves."""
        return self._reach

    @property
    def refusal(self) -> RestServerNotStartedError | None:
        """Why its start was refused; None unless it was."""
        return self._refusal

    @property
    def line(self) -> str:
        """What a window shows of it: where it serves and whom it admits, or that it does not serve."""
        # Read once: the server's thread takes it away when the server fails.
        reach = self._reach
        if reach is not None:
            return f'Serving {reach}'
        if self._state is BesideState.OFF:
            return 'Off'
        if self._state is BesideState.REFUSED:
            return f'Not started ({self._refusal.brief})'
        return 'Not started'

    def start(self, session: ScopeSession) -> None:
        """Serve *session*'s API when ``rest_api.enabled`` is true; false serves nothing.

        Only true serves (``turned_on``). The settings are judged and the
        port bound here, on the caller's thread, so a refusal is raised
        here, kept for ``line``, and nothing serves. The server is then
        imported and built on the thread that serves it, since the caller's
        is a window's, which the build would hold for seconds; a client that
        connects meanwhile waits and is answered. A failure past the bind is
        reported once, and nothing serves.

        Raises:
            RestServerNotStartedError: ``rest_api.enabled`` is neither true
                nor false; a ``rest_api`` setting cannot be used; or the
                address and port could not be taken.
        """
        try:
            section = session.setting('rest_api')
            if not turned_on(section):
                self._state = BesideState.OFF
                return
            served = judged(section)
            sock = bound(served)
        except RestServerNotStartedError as refused:
            self._refusal = refused
            self._state = BesideState.REFUSED
            raise
        self._reach = served.reach
        self._state = BesideState.SERVING
        try:
            threading.Thread(
                target=lambda: gui_request.run_unasked(
                    lambda: self._build_and_serve(sock, served, session), START_REST_SERVER
                ),
                name='rest-server',
                daemon=True,
            ).start()
        except BaseException:
            self._let_go(sock)
            raise

    def _build_and_serve(self, sock: socket.socket, served: Served, session: ScopeSession) -> None:
        """Build the server on *sock* and serve until the close; the server's own thread.

        Whatever it raises, the port is let go and nothing stands started
        before the raise goes on to be reported.
        """
        try:
            from _lumascope.rest.server import server_on

            server = server_on(sock, served, session, shut_down=lambda: self._shut_down(session))
            with self._lock:
                if self._refusing_calls:
                    server.refuse_calls()
                self._server = server
            self._build_ended.set()
            _log.info(f'[REST     ] Serving {served.reach} beside the window')
            server.run()
        except BaseException:
            self._let_go(sock)
            raise
        finally:
            self._build_ended.set()

    def _let_go(self, sock: socket.socket) -> None:
        """Free the port and stand not started: what was to serve on it failed."""
        sock.close()
        self._reach = None
        self._state = BesideState.NOT_STARTED

    def refuse_calls(self) -> None:
        """Refuse every member a client asks from now on, while it serves; nothing otherwise.

        A window that acts on the session before its close -- it takes back
        control -- calls this first, so no client's call lands in between.
        It never waits: during the build it is kept, and the server refuses
        from its first client on.
        """
        with self._lock:
            self._refusing_calls = True
            if self._server is not None:
                self._server.refuse_calls()

    def end_session(self, session: ScopeSession) -> None:
        """Close *session*: inside the server's close while it serves, so its clients are answered, else directly.

        A build under way is waited for, so the session is not closed under
        it and no open port outlives the session.

        Raises:
            ScopeDisconnectFailedError: As ``Server.close`` raises it, when
                the host's close is ``session.shutdown``; a host's own close
                raises what it raises.
        """
        if self._state is BesideState.SERVING:
            self._build_ended.wait()
        if self._server is None or not self._server.close():
            self._shut_down(session)
