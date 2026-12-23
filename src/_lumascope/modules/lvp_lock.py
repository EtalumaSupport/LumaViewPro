# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

import logging
import os
import pathlib
import socket
import threading
from typing import TYPE_CHECKING

import psutil

if TYPE_CHECKING:
    from _lumascope.modules.exceptions import HoldingProcess

logger = logging.getLogger('LVP.modules.lvp_lock')

# What a person is told when a launch's take is refused, by every host and
# whatever refused it: the one thing they need is that this copy closes. The
# port, the system's error and the holder are the log's (take_instance_lock).
ALREADY_RUNNING_TITLE = 'LumaViewPro: already running'
ALREADY_RUNNING = (
    'Another copy of LumaViewPro is already running.\n\n'
    'This copy will now close. Please switch to the existing window,\n'
    'or close the other instance first before launching again.'
)

# The addresses whose holder refuses a bind on 127.0.0.1 at the same port, as
# psutil names them: the address itself, the wildcards (a bind on '' is read
# back as one), and a dual-stack IPv6 socket's mapped loopback, which macOS
# writes '::127.0.0.1' and Linux '::ffff:127.0.0.1'.
_ADDRESSES_OVER_LOOPBACK = frozenset(
    {'127.0.0.1', '0.0.0.0', '::', '::127.0.0.1', '::ffff:127.0.0.1'}
)


class LvpLock:
    def __init__(self, lock_port: int = 0):
        """Create an instance lock.

        Args:
            lock_port: TCP port to bind for the lock. Pass 0 to let the OS
                       assign an ephemeral port (more secure -- avoids predictable
                       port that could be targeted for local DoS).
        """
        self._lock_port = lock_port
        self._lock_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        # Do NOT set SO_REUSEADDR: on Windows this has SO_REUSEPORT semantics
        # (allows live double-bind), which defeats the single-instance guard.
        # Two LVPs would both succeed here, then trample each other's serial
        # ports. See issue #559. The socket listens but never accepts, so it
        # holds no connection and releases the port immediately on process
        # exit, with no TIME_WAIT.

    def lock(self) -> None:
        """Bind and listen on the port.

        Raises:
            OSError: the system refused the bind, as it said: the port held,
                reserved or refused to this account.
        """
        self._lock_socket.bind(('127.0.0.1', self._lock_port))
        # Listening puts the socket in the socket table every system lists,
        # which a refused second start reads to name the holder
        # (_holding_process): Linux's table lists no socket that is only
        # bound.
        self._lock_socket.listen(1)

    @property
    def port(self) -> int:
        """Return the actual bound port (useful when lock_port=0)."""
        try:
            return self._lock_socket.getsockname()[1]
        except Exception:
            return self._lock_port

    def close(self):
        try:
            self._lock_socket.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def __del__(self):
        self.close()


class _HeldPort:
    """A port's lock as this process holds it: the one bound socket, and the takes on it."""

    def __init__(self, socket_lock: LvpLock, key: int | None):
        self.socket_lock = socket_lock
        # The configured port it is recorded under; None for port 0, whose
        # every take binds an ephemeral port of its own and is shared by none.
        self.key = key
        self.takes = 0


# This process's held ports by configured port, and the one real scope's
# take. Two threads may build scopes at once, so both change under a lock.
_record_lock = threading.Lock()
_held: dict[int, _HeldPort] = {}
_scope_take: 'InstanceLock | None' = None


class InstanceLock:
    """One take of an installation's instance lock; ``close()`` gives it back.

    The port's socket is bound once per process, and each take is a handle
    on it, released when the last handle closes. A handle gives back its
    own take once: closing it again does nothing, so a teardown that runs
    twice cannot give back another holder's take. There is no finalizer:
    every take is given back by the ``close()`` of whoever took it.
    """

    def __init__(self, held: _HeldPort):
        self._held = held
        self._closed = False

    @property
    def port(self) -> int:
        """The bound port: the configured one, or the one the OS gave for port 0."""
        return self._held.socket_lock.port

    def close(self) -> None:
        global _scope_take
        with _record_lock:
            if self._closed:
                return
            self._closed = True
            if _scope_take is self:
                _scope_take = None
            self._held.takes -= 1
            if self._held.takes == 0:
                if self._held.key is not None:
                    del _held[self._held.key]
                self._held.socket_lock.close()


def _take(port: int) -> InstanceLock:
    """A handle on ``port``'s lock, bound now when this process does not hold it.

    Called under ``_record_lock``.

    Raises:
        OSError: the system refused the bind; nothing was taken.
    """
    held = _held.get(port) if port != 0 else None
    if held is None:
        socket_lock = LvpLock(lock_port=port)
        try:
            socket_lock.lock()
        except OSError:
            socket_lock.close()
            raise
        held = _HeldPort(socket_lock, port if port != 0 else None)
        if held.key is not None:
            _held[port] = held
    held.takes += 1
    return InstanceLock(held)


def take_instance_lock(installation_path: str | pathlib.Path | None) -> InstanceLock | None:
    """A host's take of this installation's single-instance lock; None when the system refuses it.

    The GUI and the REST server take it before they load anything that
    opens the scope, so a second launch exits before it opens a window or
    a port: two processes on one scope trample each other's serial ports.
    The scope the host then builds takes the lock too, as a second handle
    in the host's process (``take_scope_lock``). The returned lock is held
    until its ``close()``.

    A refused take is logged here, once, with what the person is not told:
    the port, the system's error and the program found holding it. The host
    shows ``ALREADY_RUNNING`` alone.
    """
    from _lumascope.modules.app_config import get_lvp_lock_port

    port = get_lvp_lock_port(installation_path)
    try:
        with _record_lock:
            return _take(port)
    except OSError as error:
        # Searched outside the record lock: the search walks every process,
        # and another thread's take need not wait on it.
        holder = _holding_process(port)
        held_by = 'no process found holding it' if holder is None else f'held by {holder}'
        logger.error(
            f'[LVP Lock ] Port {port} was refused ({error}); {held_by}. This launch closes.'
        )
        return None


def held_by_this_process() -> bool:
    """Whether this process still holds a take of a configured lock port.

    A take of port 0 binds an ephemeral port of its own, which no other
    process asks for, so it is not counted.
    """
    with _record_lock:
        return bool(_held)


def take_scope_lock(installation_path: str | pathlib.Path | None) -> InstanceLock:
    """A real scope's take of its installation's instance lock.

    Every real scope takes it where its hardware opens, however it is built,
    so no scope drives the microscope beside the GUI, the REST server or a
    script, and a process drives one real scope. A host's own take in this
    process is no refusal: the scope's is a second handle on it.

    Raises:
        ScopeInUseError: another process holds the lock, or another real
            scope in this process holds a scope's take. Nothing was taken.
    """
    global _scope_take
    from _lumascope.modules.app_config import get_lvp_lock_port
    from _lumascope.modules.exceptions import ScopeInUseError

    port = get_lvp_lock_port(installation_path)
    try:
        with _record_lock:
            if _scope_take is not None:
                raise ScopeInUseError()
            _scope_take = _take(port)
            return _scope_take
    except OSError as error:
        raise ScopeInUseError(_holding_process(port)) from error


def _holding_process(port: int) -> 'HoldingProcess | None':
    """The other process listening on ``port`` where a bind on 127.0.0.1 meets it; None when none is found.

    Read process by process: macOS refuses the system-wide socket table
    (``psutil.net_connections``) without root, and a process's own sockets
    are readable when it is the same user's, as a second launch's holder is.
    A process whose sockets cannot be read is passed over; one whose command
    line cannot be read is named by its program's name; one that has exited
    since the refusal finds none.
    """
    from _lumascope.modules.exceptions import HoldingProcess

    for process in psutil.process_iter():
        if process.pid == os.getpid():
            continue
        try:
            bound = any(
                c.laddr and c.laddr.ip in _ADDRESSES_OVER_LOOPBACK and c.laddr.port == port
                for c in process.net_connections('tcp')
            )
            if not bound:
                continue
            try:
                command = ' '.join(process.cmdline())
            except psutil.AccessDenied:
                command = ''
            return HoldingProcess(process.pid, command or process.name())
        except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
    return None
