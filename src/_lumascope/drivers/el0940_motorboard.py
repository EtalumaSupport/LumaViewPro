# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""El0940MotorBoard -- an EL-0940 motor board running the 5.0 firmware.

The board speaks the 5.0 language through `board_link`; the field and 3.0
firmwares on the same hardware speak another through `motorboard`. A board
is this driver's when its ``INFO`` says ``board=motor`` in a version of the
language known here.

The board is the one store of everything it states. Where each axis is,
where it is going, whether it is at rest, its switches and whether it is
homed are asked with ``POS`` each time and never remembered. What the
unit is built from (its axes, each part's scale, travel and ramp) is asked
once, with ``CONFIG`` at connect: the board reads its unit file at boot and
it cannot change while the board runs.

A home is the board's. ``HOME`` is answered as soon as the home has started
and states the longest it can run; this driver then asks ``POS`` until the
board says the home has ended, one exchange at a time, so a ``STOP`` from
another thread reaches the board between two of them.

Positions are microsteps on the board, zero where the home sets it, as on
the field firmware: the API's microsteps are the board's.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from typing import ClassVar, NamedTuple

import serial

from _lumascope.drivers import motion_units
from _lumascope.drivers.board_link import BoardLink
from _lumascope.drivers.exceptions import (
    BoardNoReplyError,
    BoardPortFailedError,
    BoardReplyUnreadableError,
    HardwareError,
    MotionNotCompletedError,
    _PartAbsentError,
)
from _lumascope.drivers.motorconfig import (
    AFTER_HOME,
    MICROSTEPS,
    TRAVEL,
    MotorConfig,
    read_only_axes_config,
)
from _lumascope.drivers.registry import motor_registry
from _lumascope.drivers.serial_backend import PYSERIAL, SerialBackend

logger = logging.getLogger('LVP.drivers.el0940_motorboard')

_LABEL = '[Motor 5.0 ]'

# The USB identity of the Pico the motor board carries, on either firmware.
USB_ID = (0x2E8A, 0x0005)

# The versions of the language this driver speaks (``INFO``'s ``proto``).
PROTOCOL_VERSIONS = frozenset({'1'})

# How long one reply may take. An exchange as built is a few milliseconds on
# a bare Pico; the bound is for a board that has stopped answering.
REPLY_TIMEOUT_S = 1.0

# How often a home asks the board whether it has ended.
HOME_POLL_S = 0.05

# ``POS``'s flag bits.
AT_REST = 0x01
AT_TARGET = 0x02
LEFT_SWITCH = 0x04
RIGHT_SWITCH = 0x08
HOMED = 0x10
IN_A_HOME = 0x20

# What ``POS`` states for every axis of a home a ``STOP`` ended.
ENDED_BY_STOP = 'stopped'

# The stop velocity autofocus's coarse passes run Z at: a faster stop whose
# final position drifts. The resting value is the part's, which ``CONFIG``
# states.
_VSTOP_COARSE = 1000

_ACCELERATION_AXES = ('X', 'Y')


class AxisNow(NamedTuple):
    """One axis as ``POS`` states it.

    Attributes:
        count: Where it is, in microsteps.
        target: Where it is going, in microsteps.
        flags: The flag bits (``AT_REST`` ... ``IN_A_HOME``).
        ended_short: Why its last home ended short, None when it did not.
    """

    count: int
    target: int
    flags: int
    ended_short: str | None


class AxisPart(NamedTuple):
    """What ``CONFIG`` states of the part behind one axis the unit has.

    Attributes:
        usteps_per_mm: Its scale; for the turret, microsteps a slot.
        travel: Its travel in mm; for the turret, degrees.
        after_home: Where a full home leaves it, in microsteps; None for
            the turret, which is left at its zero.
        amax: Its full acceleration, as the driver's register holds it.
        dmax: Its full deceleration, as the driver's register holds it.
        vstop: Its resting stop velocity, as the driver's register holds it.
    """

    usteps_per_mm: int
    travel: int
    after_home: int | None
    amax: int
    dmax: int
    vstop: int


def _stated(words: str) -> dict[str, str]:
    """``key=value`` words by key."""
    return dict(word.split('=', 1) for word in words.split())


def read_positions(values: str) -> dict[str, AxisNow]:
    """``POS``'s status line as each stated axis's `AxisNow`.

    Raises:
        BoardReplyUnreadableError: the line is not ``POS``'s shape.
    """
    try:
        axes = {}
        for axis, stated in _stated(values).items():
            count, target, flags, *ended = stated.split(',')
            (ended_short,) = ended or (None,)
            axes[axis] = AxisNow(int(count), int(target), int(flags, 16), ended_short)
        return axes
    except ValueError as ex:
        raise BoardReplyUnreadableError(f'POS: the board answered {values!r}') from ex


def read_parts(data: tuple[str, ...]) -> dict[str, AxisPart]:
    """``CONFIG``'s data lines as the `AxisPart` of each axis the unit has.

    Raises:
        BoardReplyUnreadableError: a line is not ``CONFIG``'s shape.
    """
    try:
        parts = {}
        for line in data:
            axis, _, words = line.partition(' ')
            stated = _stated(words)
            if stated['present'] != '1':
                continue
            parts[axis] = AxisPart(
                usteps_per_mm=int(stated['usteps_per_mm']),
                travel=int(stated['travel']),
                after_home=int(stated['after_home']) if 'after_home' in stated else None,
                amax=int(stated['amax']),
                dmax=int(stated['dmax']),
                vstop=int(stated['vstop']),
            )
        return parts
    except (KeyError, ValueError) as ex:
        raise BoardReplyUnreadableError(f'CONFIG: the board answered {data!r}') from ex


# Tried after the field driver, which meets every EL-0940 motor board first,
# and before the TMCM-6110's.
@motor_registry.register('el0940', priority=90)
class El0940MotorBoard:
    """The motor board of an EL-0940 running the 5.0 firmware.

    Constructed on every host the registry tries it on, so it opens only a
    port with the motor board's USB identity, closes one whose ``INFO`` is
    not a 5.0 motor board's, and never raises for finding none: it answers
    ``found = False``, and names in ``another_drivers_board`` a 5.0 board
    that is not a motor board in a language version known here.

    Raises:
        HardwareError: a 5.0 motor board was found and did not state its
            unit (``BoardReportedError`` with code ``SAFETY`` when it has
            no usable unit file, carrying the board's words); its port is
            closed first.
    """

    # The text-command door speaks the field firmware's verbs.
    takes_text_commands: ClassVar[bool] = False

    def __init__(self, *, motorconfig_defaults: Mapping, backend: SerialBackend = PYSERIAL):
        self._backend = backend
        self._port: serial.SerialBase | None = None
        self._link: BoardLink | None = None
        self.port: str | None = None
        self.firmware_version: str | None = None
        self.firmware_date: str | None = None
        self.motorconfig = MotorConfig(motorconfig_defaults)
        self._parts: dict[str, AxisPart] = {}
        self.axes_config = read_only_axes_config({})
        # What a 5.0 board met here is when it is not a motor board in a
        # language version known here: the registry passes it on.
        self.another_drivers_board: str | None = None

        self.found = self._open_identified()
        self.firmware_responding = self.found
        if not self.found:
            return
        try:
            self._parts = read_parts(self._ask('CONFIG').data)
        except HardwareError:
            self.disconnect()
            raise
        self.motorconfig.update_from_board(
            {
                MICROSTEPS: {axis: part.usteps_per_mm for axis, part in self._parts.items()},
                TRAVEL: {axis: part.travel for axis, part in self._parts.items()},
                AFTER_HOME: {
                    axis: part.after_home
                    for axis, part in self._parts.items()
                    if part.after_home is not None
                },
            }
        )
        self.axes_config = read_only_axes_config(
            {
                axis: {'limits': self.motorconfig.limits_um(axis)}
                if axis in motion_units.LINEAR_AXES
                else {}
                for axis in self._parts
            }
        )
        logger.info(
            f'{_LABEL} Connected on {self.port}: firmware {self.firmware_version}, '
            f'axes {"".join(self._parts)}'
        )

    # ------------------------------------------------------------------
    # The port
    # ------------------------------------------------------------------

    def _open_identified(self) -> bool:
        """Open the first port with the motor board's USB identity whose
        ``INFO`` is a 5.0 motor board's; whether one was found."""
        for info in self._backend.comports():
            if (info.vid, info.pid) != USB_ID:
                continue
            try:
                port = self._backend.open(
                    port=info.device,
                    baudrate=115200,
                    timeout=REPLY_TIMEOUT_S,
                    write_timeout=REPLY_TIMEOUT_S,
                )
            except serial.SerialException as ex:
                logger.warning(f'{_LABEL} {info.device} could not be opened: {ex}')
                continue
            link = BoardLink(port, _LABEL)
            try:
                stated = _stated(link.ask('INFO', timeout_s=REPLY_TIMEOUT_S).values)
            except (BoardNoReplyError, BoardReplyUnreadableError) as ex:
                # Not this language: a field board, or a board answering
                # nothing. The field driver is the one that judges those.
                port.close()
                logger.info(f'{_LABEL} {info.device} is not a 5.0 board; closed ({ex})')
                continue
            except HardwareError:
                port.close()
                raise
            if stated.get('board') != 'motor' or stated.get('proto') not in PROTOCOL_VERSIONS:
                port.close()
                self.another_drivers_board = (
                    f'a 5.0 board stating board={stated.get("board")} proto={stated.get("proto")}'
                )
                logger.info(
                    f'{_LABEL} {info.device} is a 5.0 board and not a motor board in a '
                    f'language version known here ({stated}); closed'
                )
                continue
            self._port, self._link, self.port = port, link, info.device
            self.firmware_version = stated.get('fw')
            logger.info(f'{_LABEL} {info.device} answered INFO: {stated}')
            return True
        logger.info(f'{_LABEL} No 5.0 motor board found')
        return False

    def _ask(self, verb: str, *arguments: str):
        """One exchange with the board; `BoardLink.ask`'s reply.

        A port that fails is dropped and stays gone: nothing reopens a
        board during a session, and ``is_connected`` then says so.

        Raises:
            BoardPortFailedError: no board is connected, or the port failed.
            HardwareError: as `BoardLink.ask` raises.
        """
        link = self._link
        if link is None:
            raise BoardPortFailedError(f'{verb}: the 5.0 motor board is not connected')
        try:
            return link.ask(verb, *arguments, timeout_s=REPLY_TIMEOUT_S)
        except BoardPortFailedError:
            self.disconnect()
            raise

    def disconnect(self) -> None:
        port, self._port, self._link = self._port, None, None
        if port is not None:
            try:
                port.close()
            except serial.SerialException as ex:
                logger.warning(f'{_LABEL} Closing {self.port} failed: {ex}')

    def is_connected(self) -> bool:
        return self._port is not None

    # ------------------------------------------------------------------
    # The unit
    # ------------------------------------------------------------------

    def get_microscope_model(self) -> None:
        """None: the board's unit file states its parts, not a model name."""
        return None

    def get_serial_number(self) -> None:
        """None: the board's unit file states no serial number."""
        return None

    def detect_present_axes(self) -> list:
        """The axes the board's unit file says the unit has."""
        return list(self._parts)

    def detect_homed_axes(self) -> list:
        """The axes the board says a home has set the zero of since it booted.

        Raises:
            HardwareError: the board did not answer.
        """
        return [axis for axis, now in self._positions().items() if now.flags & HOMED]

    def axis_limits(self, axis: str) -> Mapping[str, float] | None:
        """The travel a move of ``axis`` is held to, in um; None for the turret.

        Raises:
            HardwareError: the unit has no such axis.
        """
        if axis not in self.axes_config:
            raise _PartAbsentError(f'Unsupported axis ({axis})')
        return self.axes_config[axis].get('limits')

    def floor_focus_z_um(self) -> float:
        """The Z, in um, at which the optics focus on the stage floor."""
        return self.motorconfig.floor_focus_z_um()

    def backlash_um(self) -> float:
        """Z antibacklash, um: how far below its target a downward Z move
        approaches from."""
        return self.motorconfig.antibacklash_um('Z')

    def interlocks(self) -> frozenset[str]:
        """The EL-0940 has no interlock inputs, so none is ever open."""
        return frozenset()

    # ------------------------------------------------------------------
    # Positions
    # ------------------------------------------------------------------

    def _positions(self) -> dict[str, AxisNow]:
        return read_positions(self._ask('POS').values)

    def _now(self, axis: str) -> AxisNow:
        """``axis`` as the board states it now.

        Raises:
            HardwareError: the board did not answer, or states no such axis.
        """
        positions = self._positions()
        if axis not in positions:
            raise _PartAbsentError(f'Unsupported axis ({axis})')
        return positions[axis]

    def steps_to_position(self, axis: str, steps: int) -> float | int:
        """Microsteps to microns for X/Y/Z, to the 1-based slot for T.

        Raises:
            HardwareError: ``axis`` is no axis of a motor board.
        """
        return motion_units.steps_to_position(self.motorconfig, axis, steps)

    def position_to_steps(self, axis: str, position: float) -> int:
        """Microns for X/Y/Z, the 1-based slot for T, to microsteps.

        Raises:
            HardwareError: ``axis`` is no axis of a motor board, or the
                config lists no such turret slot.
        """
        return motion_units.position_to_steps(self.motorconfig, axis, position)

    def current_pos_steps(self, axis: str) -> int:
        """Where ``axis`` is, in microsteps.

        Raises:
            HardwareError: as `_now`.
        """
        return self._now(axis).count

    def current_pos(self, axis: str) -> float | int:
        """Where ``axis`` is: microns for X/Y/Z, the 1-based slot for T.

        Raises:
            HardwareError: as `_now`.
        """
        return self.steps_to_position(axis, self._now(axis).count)

    def target_pos(self, axis: str) -> float | int:
        """Where ``axis`` is going: microns for X/Y/Z, the 1-based slot for T.

        Raises:
            HardwareError: as `_now`.
        """
        return self.steps_to_position(axis, self._now(axis).target)

    def target_status(self, axis: str) -> bool:
        """True when ``axis`` is at rest at its target.

        Straight after a move is written the axis may not have started, and
        after a stop its count passes its target while it slows, so neither
        being at rest nor being at the target is arrival alone.

        Raises:
            HardwareError: as `_now`.
        """
        arrived = AT_REST | AT_TARGET
        return self._now(axis).flags & arrived == arrived

    def limit_switch_status(self, axis: str) -> tuple[int, int]:
        """``(left, right)``: 1 made, 0 clear, as the driver reads them.

        Raises:
            HardwareError: as `_now`.
        """
        flags = self._now(axis).flags
        return int(bool(flags & LEFT_SWITCH)), int(bool(flags & RIGHT_SWITCH))

    # ------------------------------------------------------------------
    # Movement
    # ------------------------------------------------------------------

    def move_abs_pos(self, axis: str, pos: float) -> None:
        """Set ``axis``'s target to ``pos``, in one leg; returns once the
        board holds it.

        Travel is not checked here: the motion API refuses a target outside
        travel before it calls this.

        Raises:
            HardwareError: ``axis`` is no axis of a motor board, or the
                board did not take the target (``BoardReportedError`` with
                the board's code when it refused it).
        """
        self._ask('MOVE', axis, str(self.position_to_steps(axis, pos)))

    def motor_stop(self) -> bool:
        """Stop every axis and end a home that is running.

        Returns:
            bool: True once the board has answered the stop.

        Raises:
            HardwareError: the board did not answer; it may or may not
                have stopped.
        """
        self._ask('STOP')
        return True

    def set_precision_mode(self, axis: str, enabled: bool) -> None:
        """Write ``axis``'s stop velocity: its part's resting value when
        ``enabled``, the coarse one autofocus searches at when not.

        Raises:
            HardwareError: the unit has no such axis, or the board did not
                take the write.
        """
        if axis not in self._parts:
            raise _PartAbsentError(f'Unsupported axis ({axis})')
        vstop = self._parts[axis].vstop if enabled else _VSTOP_COARSE
        self._ask('PARAM', axis, 'VSTOP', str(vstop))

    def set_acceleration_limits(self, val_pct: int) -> None:
        """Write X's and Y's acceleration and deceleration as ``val_pct`` of
        the part's, for each of the two the unit has.

        The base is the part's value ``CONFIG`` stated, never what the
        board was last told, so the same percentage writes the same figure
        whatever was written before. The range is the API's: it refuses a
        value outside it before any board is commanded.

        Raises:
            HardwareError: the board did not take a write.
        """
        for axis in _ACCELERATION_AXES:
            if axis not in self._parts:
                continue
            part = self._parts[axis]
            self._ask('PARAM', axis, 'AMAX', str(round(part.amax * val_pct / 100)))
            self._ask('PARAM', axis, 'DMAX', str(round(part.dmax * val_pct / 100)))

    # ------------------------------------------------------------------
    # Homing
    # ------------------------------------------------------------------

    def home(self) -> None:
        """Home every axis the unit has; returns once each is homed and at
        rest at its position after home.

        Raises:
            MotionNotCompletedError: the home ended short, naming each axis
                and why as the board states it; a ``STOP`` ended it; or it
                was still running past the bound the board stated, and was
                stopped.
            HardwareError: the board refused the home or did not answer.
        """
        self._home(())

    def zhome(self) -> None:
        """Home Z alone, as `home`."""
        self._home(('Z',))

    def thome(self) -> None:
        """Home the turret alone, as `home`. Parking Z first is the caller's."""
        self._home(('T',))

    def supports_stopping_a_home(self) -> bool:
        """True: the board answers ``STOP`` while it homes, and this driver
        holds no lock across the home."""
        return True

    def _home(self, axes: tuple[str, ...]) -> None:
        """Start a home of ``axes``, every axis the unit has when none is
        named, and wait for the board to say how it ended."""
        what = f'HOME {" ".join(axes)}'.rstrip()
        try:
            bound_s = int(_stated(self._ask('HOME', *axes).values)['bound_ms']) / 1000
        except (KeyError, ValueError) as ex:
            raise BoardReplyUnreadableError(f'{what}: the board stated no bound') from ex
        deadline = time.monotonic() + bound_s
        homing = axes or tuple(self._parts)
        while True:
            positions = self._positions()
            now = {axis: positions[axis] for axis in homing}
            if all(axis.flags & (AT_REST | IN_A_HOME) == AT_REST for axis in now.values()):
                break
            if time.monotonic() >= deadline:
                self._ask('STOP')
                raise MotionNotCompletedError(
                    f'{what}: not ended {bound_s:g} s after it started, the bound the '
                    f'board stated; stopped. The board last stated {positions}'
                )
            time.sleep(HOME_POLL_S)
        short = {axis: state.ended_short for axis, state in now.items() if state.ended_short}
        if short and set(short.values()) == {ENDED_BY_STOP}:
            raise MotionNotCompletedError(f'{what}: the home was stopped')
        not_homed = [axis for axis, state in now.items() if not state.flags & HOMED]
        if short or not_homed:
            ended = ', '.join(f'{axis} {why}' for axis, why in short.items())
            raise MotionNotCompletedError(
                f'{what}: the home ended short ({ended or "no reason stated"}); '
                f'not homed: {", ".join(not_homed) or "none"}'
            )
        logger.info(f'{_LABEL} {what}: homed {"".join(now)}')

    # ------------------------------------------------------------------
    # What goes with a capability the board does not have here
    # ------------------------------------------------------------------

    def supports_fan(self) -> bool:
        return False
