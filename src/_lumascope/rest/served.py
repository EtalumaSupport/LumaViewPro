# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What a host serves, as the one judge of the ``rest_api`` settings reads it.

The load leaves ``rest_api`` as the user wrote it, since the shipped value
is not always the narrower one (an empty client list admits every client),
and only a host that serves can answer a value it cannot use by not
serving. The server's builder and the application both read the section
here, so a host that builds the application itself gets the same reading.
"""

from __future__ import annotations

import dataclasses
import ipaddress
import socket
import typing
import urllib.parse

from _lumascope.lib.real_numbers import is_integer_number
from _lumascope.modules.api_surface import api, api_fields
from _lumascope.modules.exceptions import RestServerNotStartedError

_PORT_RANGE = (1024, 65535)
"""The REST server's port, inclusive: above the ones the system reserves."""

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

    @property
    def family(self) -> socket.AddressFamily:
        """The socket family the address is bound with."""
        return socket.AF_INET6 if self.address.version == 6 else socket.AF_INET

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
    if refused:
        raise RestServerNotStartedError(section.get('address'), port, tuple(refused))
    return Served(address, port, clients)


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
