# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The production board drivers over the firmware-backed simulator.

The one place a test builds a `MotorBoard`, an `El0940MotorBoard`, an
`LEDBoard` or an `El0940LedBoard` on the wire emulation: the shipped firmware behind an emulated port, reached through
the driver's own ``backend=`` seam, so what the board answers is the
firmware's reply rather than a hand-written one. Each builder returns the
driver and the simulated board behind it, through which a test reaches
the board's faults (``drop_next_reply``, ``delay_next_reply``,
``unplug``), its chips (``state``, ``take_writes`` with the oracle on)
and its link. The driver's open port is a `WatchedPort`, which a test
that holds a reply back, or writes without reading, waits on rather than
on the clock.

A connect costs about 1.2 s: the driver resets the firmware and drains
its boot output, as it does on a real board. The test's teardown
disconnects what it built; a module-scoped fixture's board is built
before the test begins and is disconnected at the module's end.

The tests that use these carry the ``firmware_tier`` mark: the firmware
runs on macOS and Linux only.
"""

from __future__ import annotations

import threading

from serial import SerialBase
from serial.serialutil import SerialException

from _lumascope.drivers.el0940_ledboard import El0940LedBoard
from _lumascope.drivers.el0940_motorboard import El0940MotorBoard
from _lumascope.drivers.ledboard import LEDBoard
from _lumascope.drivers.motorboard import MotorBoard
from _lumascope.drivers.registry import led_registry, motor_registry
from _lumascope.drivers.firmware_packages import FIELD_LED_BUILD
from _lumascope.drivers.sim_wire.backend import (
    LED_DEVICE,
    MOTOR_DEVICE,
    LedBoardSpec,
    MotorBoardSpec,
    SimWireBackend,
)
from _lumascope.drivers.sim_wire.port import EmulatedPort
from tests.motorconfig_fixtures import SHIPPED_MOTOR_DEFAULTS
from tests.scope_fakes import _TEARDOWNS


class WatchedPort(EmulatedPort):
    """The emulated port, telling a test when the driver has written and how
    many lines of the board's output have landed in it.

    ``wrote`` is set by every write, and ``written`` holds each write's
    bytes in order. A held reply lands all at once when its delay ends, and
    a write-only command's reply lands with no read waiting for it;
    `wait_for_lines` is how a test knows it has.

    ``timeout_writes`` holds every write of the port's read or write
    timeout, the open's among them, as (``'timeout'`` or
    ``'write_timeout'``, the value, how many writes had gone out). On
    Windows each reconfigures the port, which changes bytes the board is
    still sending; the emulated port changes none, so the write is what is
    observed.
    """

    def __init__(self, *args, **kwargs):
        self.wrote = threading.Event()
        self.written: list[bytes] = []
        self.timeout_writes: list[tuple[str, float | None, int]] = []
        self._landed = threading.Condition()
        self._lines = 0
        super().__init__(*args, **kwargs)

    @SerialBase.timeout.setter
    def timeout(self, value):
        self.timeout_writes.append(('timeout', value, len(self.written)))
        SerialBase.timeout.fset(self, value)

    @SerialBase.write_timeout.setter
    def write_timeout(self, value):
        self.timeout_writes.append(('write_timeout', value, len(self.written)))
        SerialBase.write_timeout.fset(self, value)

    def write(self, data):
        written = super().write(data)
        self.written.append(bytes(data))
        self.wrote.set()
        return written

    def _deliver(self, data: bytes) -> None:
        super()._deliver(data)
        with self._landed:
            self._lines += data.count(b'\n')
            self._landed.notify_all()

    def lines_landed(self) -> int:
        with self._landed:
            return self._lines

    def wait_for_lines(self, count: int, timeout: float = 5.0) -> bool:
        """Whether ``count`` lines have landed since the port opened, waiting
        up to ``timeout`` seconds for them."""
        with self._landed:
            return self._landed.wait_for(lambda: self._lines >= count, timeout)


class WatchedBackend(SimWireBackend):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Every port a driver opened, oldest first.
        self.opened: list[WatchedPort] = []

    def open(self, **kwargs) -> WatchedPort:
        port = kwargs.get('port')
        board = {MOTOR_DEVICE: self.motor_board, LED_DEVICE: self.led_board}.get(port)
        if board is None:
            raise SerialException(f'no simulated board at {port!r}')
        self.opened.append(WatchedPort(board, **kwargs))
        return self.opened[-1]


def motor_on_the_wire(
    model: str = 'LS850T', axes: str = 'XYZT', first_reply_late_s: float | None = None, **spec
):
    """(MotorBoard, the simulated motor board) on *model*'s firmware.

    *spec* goes to `MotorBoardSpec`: ``dialect`` ('field', the default
    firmware, or '3.0'), ``timing``, ``oracle``. ``first_reply_late_s``
    holds the board's first reply, its answer to the connect's wake, that
    long: a board still booting when the driver opens its port.
    """
    backend = WatchedBackend(MotorBoardSpec(model, frozenset(axes), **spec))
    if first_reply_late_s is not None:
        backend.motor_board.delay_next_reply(first_reply_late_s)
    board = MotorBoard(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=backend)
    _TEARDOWNS.append(board.disconnect)
    return board, backend.motor_board


def motor_5_0_on_the_wire(
    model: str = 'LS850T', axes: str = 'XYZT', backend: WatchedBackend | None = None, **spec
):
    """(El0940MotorBoard, its backend) on the 5.0 firmware's motor build.

    The backend holds the simulated board (``motor_board``) and every port
    a driver opened to it (``opened``, the newest last). *spec* goes to
    `MotorBoardSpec`: ``timing``, ``oracle``. Given the ``backend`` of an
    earlier call, the driver is a second one started on that same board,
    which has gone on running. This connect resets nothing and costs a few
    milliseconds.
    """
    if backend is None:
        backend = WatchedBackend(MotorBoardSpec(model, frozenset(axes), dialect='5.0', **spec))
    board = El0940MotorBoard(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=backend)
    _TEARDOWNS.append(board.disconnect)
    return board, backend


def motor_by_auto_on_the_wire(board):
    """(the driver the registry's auto path chose, its fallback, the backend)
    for a host whose motor port holds *board*, a `MotorBoardSpec` or an
    `EmulatedBoard`.

    The backend holds every port a driver opened (``opened``, oldest first),
    each with what was ``written`` to it.
    """
    if isinstance(board, MotorBoardSpec):
        backend = WatchedBackend(board)
    else:
        backend = WatchedBackend(None)
        backend.motor_board = board
    driver, fallback = motor_registry.create_with_fallback(
        'auto', backend=backend, motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS
    )
    _TEARDOWNS.append(driver.disconnect)
    return driver, fallback, backend


def led_on_the_wire(model: str = 'LS850T', **spec):
    """(LEDBoard, the simulated LED board) on the field LED firmware.

    *spec* goes to `LedBoardSpec`: ``timing``, ``oracle``.
    """
    backend = WatchedBackend(None, led=LedBoardSpec(model, **spec))
    board = LEDBoard(backend=backend)
    _TEARDOWNS.append(board.disconnect)
    return board, backend.led_board


def led_5_0_on_the_wire(build: str = FIELD_LED_BUILD, **spec):
    """(El0940LedBoard, its backend) on one of the 5.0 firmware's LED builds.

    The backend holds the simulated board (``led_board``) and every port
    the driver opened to it (``opened``). *spec* goes to `LedBoardSpec`:
    ``timing``, ``oracle``.
    """
    backend = WatchedBackend(None, led=LedBoardSpec('LS850T', firmware='5.0', build=build, **spec))
    board = El0940LedBoard(backend=backend)
    _TEARDOWNS.append(board.disconnect)
    return board, backend


def led_by_auto_on_the_wire(board):
    """(the driver the registry's auto path chose, its fallback, the backend)
    for a host whose LED port holds *board*, a `LedBoardSpec` or an
    `EmulatedBoard`. Only the drivers that take a serial port are tried: the
    Classic's is a board on USB and takes no backend.

    The backend holds every port a driver opened (``opened``, oldest first),
    each with what was ``written`` to it.
    """
    if isinstance(board, LedBoardSpec):
        backend = WatchedBackend(None, led=board)
    else:
        backend = WatchedBackend(None)
        backend.led_board = board
    driver, fallback = led_registry.create_with_fallback(
        'auto', among=('rp2040', 'el0940'), backend=backend
    )
    _TEARDOWNS.append(driver.disconnect)
    return driver, fallback, backend


def field_led_driver_over(board):
    """(LEDBoard, its backend) for an LED port holding *board*, an
    `EmulatedBoard` on any firmware: the field driver alone, with no
    registry choosing after it.

    The backend holds every port the driver opened (``opened``), each with
    what was ``written`` to it.
    """
    backend = WatchedBackend(None)
    backend.led_board = board
    driver = LEDBoard(backend=backend)
    _TEARDOWNS.append(driver.disconnect)
    return driver, backend
