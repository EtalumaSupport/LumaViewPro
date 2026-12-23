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
it cannot change while the board runs. What else that file states (the
unit's serial number and model, its optics, its turret's slots, a filterset
of its own) is read once too, with ``UNIT`` before ``CONFIG``, whose figures
stand over it. Each axis's run current is written
back to its part's normal at connect, unless its motor driver failed the board's
check, which the board then refuses to drive: a level set lower lasts on the board
until it boots, and a session that died inside a measurement would otherwise
leave the next one moving at it. Which fans the unit has is asked
once too, with ``FAN`` beside ``CONFIG``; what each fan is set to is the
board's, asked each time.

The board homes the axes it is given, together, and leaves each at its zero;
which home first, and where each goes afterwards, are the API's. ``HOME`` is
answered as soon as the home has started
and states the longest it can run; this driver then asks ``POS`` until the
board says the home has ended, one exchange at a time, so a ``STOP`` from
another thread reaches the board between two of them.

Positions are microsteps on the board, zero where the home sets it, as on
the field firmware: the API's microsteps are the board's.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping
from typing import ClassVar, NamedTuple

from _lumascope.drivers import motion_units
from _lumascope.drivers.board_link import LinkedBoard, key_values
from _lumascope.drivers.exceptions import (
    AxesNotHomedError,
    BoardReplyUnreadableError,
    BoardReportedError,
    HardwareError,
    _PartAbsentError,
)
from _lumascope.drivers.motorconfig import (
    AFTER_HOME,
    MICROSTEPS,
    TRAVEL,
    MotorConfig,
    read_only_axes_config,
)
from _lumascope.drivers.protocols import (
    AxisPositionNow,
    FansNow,
    HomeShiftNow,
    MotorDriverNow,
)
from _lumascope.drivers.registry import motor_registry
from _lumascope.drivers.serial_backend import EL0940_MOTOR_USB_ID, PYSERIAL, SerialBackend
from _lumascope.lib.fans import FanSpeed
from _lumascope.lib.motor_drivers import MotorDriverFault
from _lumascope.lib.real_numbers import whole_number_in

logger = logging.getLogger('LVP.drivers.el0940_motorboard')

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

# The on/off fan's speeds by ``FAN``'s word for each.
_SPEEDS = {speed.value: speed for speed in FanSpeed}

# The stop velocity autofocus's coarse passes run Z at: a faster stop whose
# final position drifts. The resting value is the part's, which ``CONFIG``
# states.
_VSTOP_COARSE = 1000

_ACCELERATION_AXES = ('X', 'Y')

# The axes a motor board drives, in the order it states them.
_BOARD_AXES = ('X', 'Y', 'Z', 'T')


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
        after_home: Where the API leaves it after a full home, in microsteps; None for
            the turret, which is left at its zero.
        amax: Its full acceleration, as the driver's register holds it.
        dmax: Its full deceleration, as the driver's register holds it.
        vstop: Its resting stop velocity, as the driver's register holds it.
        irun: Its normal run current, the level (0 to 31) the board writes
            at boot.
    """

    usteps_per_mm: int
    travel: int
    after_home: int | None
    amax: int
    dmax: int
    vstop: int
    irun: int


def read_positions(values: str) -> dict[str, AxisNow]:
    """``POS``'s status line as each stated axis's `AxisNow`.

    Raises:
        BoardReplyUnreadableError: the line is not ``POS``'s shape.
    """
    try:
        axes = {}
        for axis, stated in key_values(values).items():
            count, target, flags, *ended = stated.split(',')
            (ended_short,) = ended or (None,)
            axes[axis] = AxisNow(int(count), int(target), int(flags, 16), ended_short)
        return axes
    except ValueError as ex:
        raise BoardReplyUnreadableError(
            f'POS: the board answered {values!r}', in_the_language=True
        ) from ex


def read_parts(data: tuple[str, ...]) -> dict[str, AxisPart]:
    """``CONFIG``'s data lines as the `AxisPart` of each axis the unit has.

    Raises:
        BoardReplyUnreadableError: a line is not ``CONFIG``'s shape.
    """
    try:
        parts = {}
        for line in data:
            axis, _, words = line.partition(' ')
            stated = key_values(words)
            if stated['present'] != '1':
                continue
            parts[axis] = AxisPart(
                usteps_per_mm=int(stated['usteps_per_mm']),
                travel=int(stated['travel']),
                after_home=int(stated['after_home']) if 'after_home' in stated else None,
                amax=int(stated['amax']),
                dmax=int(stated['dmax']),
                vstop=int(stated['vstop']),
                irun=int(stated['irun']),
            )
        return parts
    except (KeyError, ValueError) as ex:
        raise BoardReplyUnreadableError(
            f'CONFIG: the board answered {data!r}', in_the_language=True
        ) from ex


def read_drivers(
    stated: Mapping[str, str], versions: Mapping[str, int]
) -> dict[str, MotorDriverNow]:
    """The board's check of its motor drivers, for every axis, from the
    ``drivers=`` of ``stated``, a status line's values; ``versions`` is the
    chip version of each axis the same answer stated one for.

    Raises:
        BoardReplyUnreadableError: the line states no ``drivers=``, as a
            motor build older than this driver does, or one this driver
            cannot read.
    """
    try:
        words = stated['drivers']
        faults = {}
        if words != 'ok':
            for word in words.split(','):
                axis, found = word.split(':')
                faults[axis] = tuple(MotorDriverFault(fault) for fault in found.split('+'))
        if not faults.keys() <= set(_BOARD_AXES):
            raise ValueError(words)
    except (KeyError, ValueError) as ex:
        raise BoardReplyUnreadableError(
            f'drivers=: the board answered {dict(stated)!r}', in_the_language=True
        ) from ex
    return {axis: MotorDriverNow(faults.get(axis, ()), versions.get(axis)) for axis in _BOARD_AXES}


# Tried after the field driver, which meets every EL-0940 motor board first,
# and before the TMCM-6110's.
@motor_registry.register('el0940', priority=90)
class El0940MotorBoard(LinkedBoard):
    """The motor board of an EL-0940 running the 5.0 firmware.

    Found, asked and closed as `LinkedBoard` says: it never raises for
    finding none.

    A board that states its unit and refuses to state its fans (its unit
    file's ``Fan`` unusable) is connected, its axes up, the refusal kept as
    ``fans_at_connect``. One whose unit file it cannot take its axes from is
    connected with none, the refusal kept as ``unit_fault``: its fans, its
    identity and its diagnostics work, and nothing moves.

    Raises:
        HardwareError: a 5.0 motor board was found and its ``CONFIG`` could
            not be read (a ``BoardReplyUnreadableError`` when a part states
            no ``irun``, or its ``INFO`` no ``drivers``: a build older than
            this driver) or was refused for
            anything but its unit file, or it refused an axis's normal run
            current (``BUSY`` while a home it was already running goes on),
            or stopped answering before it stated its fans; its port is
            closed first.
    """

    # The text-command door speaks the field firmware's verbs.
    takes_text_commands: ClassVar[bool] = False

    USB_ID = EL0940_MOTOR_USB_ID
    BOARD_WORD = 'motor'
    LABEL = '[Motor 5.0 ]'

    def __init__(self, *, motorconfig_defaults: Mapping, backend: SerialBackend = PYSERIAL):
        self.firmware_date: str | None = None
        self.motorconfig = MotorConfig(motorconfig_defaults)
        self._parts: dict[str, AxisPart] = {}
        self.axes_config = read_only_axes_config({})
        self.fans_at_connect: FansNow | HardwareError = FansNow(None, None, None)
        self.unit_fault: BoardReportedError | None = None
        self.drivers: dict[str, MotorDriverNow] = {}

        super().__init__(backend)
        if not self.found:
            return
        try:
            self.drivers = read_drivers(self.info, {})
            for axis in _BOARD_AXES:
                if self._driver_failed(axis):
                    logger.warning(
                        f'{self.LABEL} {axis} cannot be driven: its motor driver failed the '
                        f"board's check: {'+'.join(self.drivers[axis].faults)}"
                    )
            self._read_unit_file()
            self._parts = self._parts_at_connect()
            for axis, part in self._parts.items():
                if not self._driver_failed(axis):
                    self.set_run_current(axis, part.irun)
            self.fans_at_connect = self._fans_at_connect()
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
            f'{self.LABEL} Connected on {self.port}: firmware {self.firmware_version}, '
            f'model={self.get_microscope_model()}, SN={self.get_serial_number()}, '
            f'axes {"".join(self._parts) or "none"}, fans {self.fans_at_connect}'
        )

    def _read_unit_file(self) -> None:
        """Merge what the unit's file states into ``motorconfig``.

        A board whose build has no ``UNIT``, or that refuses it or answers
        what is no JSON object, leaves the shipped figures standing, recorded
        as a unit whose config was not read (``mark_board_read_failed``).

        Raises:
            HardwareError: the board did not answer, or its port failed.
        """
        if 'UNIT' not in self.verbs:
            self._unit_file_unread('its firmware does not relay it')
            return
        try:
            unit = json.loads('\n'.join(self._ask('UNIT').data))
        except (BoardReportedError, BoardReplyUnreadableError, ValueError) as unread:
            self._unit_file_unread(unread)
            return
        if not isinstance(unit, dict):
            self._unit_file_unread(f'it states {type(unit).__name__}, not an object')
            return
        self.motorconfig.update_from_unit_file(unit)

    def _unit_file_unread(self, why: object) -> None:
        self.motorconfig.mark_board_read_failed()
        logger.warning(f'{self.LABEL} Unit file unread (using defaults): {why}')

    def _parts_at_connect(self) -> dict[str, AxisPart]:
        """The part behind each axis the unit has; none, the refusal kept as
        ``unit_fault``, when the board cannot take its axes from its unit file.

        On a motor board ``SAFETY`` says that of the file and nothing else.

        Raises:
            HardwareError: the board refused ``CONFIG`` for another reason,
                answered what cannot be read, or did not answer.
        """
        try:
            return read_parts(self._ask('CONFIG').data)
        except BoardReportedError as refused:
            if refused.code != 'SAFETY':
                raise
            logger.warning(f'{self.LABEL} No axis can move: {refused}')
            self.unit_fault = refused
            return {}

    def _fans_at_connect(self) -> FansNow | HardwareError:
        """The fans as the board states them, or its refusal or an answer
        that cannot be read, which are the fans' alone: the axes are up.

        Raises:
            HardwareError: the board did not answer, or its port failed: a
                board that answered ``CONFIG`` and then not ``FAN`` has lost
                its link, not its fans.
        """
        try:
            return self.read_fans()
        except (BoardReportedError, BoardReplyUnreadableError) as refused:
            logger.warning(f'{self.LABEL} FAN at connect: {refused}')
            return refused

    # ------------------------------------------------------------------
    # The unit
    # ------------------------------------------------------------------

    def get_microscope_model(self) -> str | None:
        """The unit's model as its file states it, None when it states none."""
        return self.motorconfig.microscope_model()

    def get_serial_number(self) -> str | None:
        """The unit's serial number as its file states it, None when it states none."""
        return self.motorconfig.serial_number()

    @property
    def firmware_build(self) -> str | None:
        """The commit the board's files were compiled from, as ``INFO`` stated it."""
        return self.info.get('build')

    @property
    def chip_uid(self) -> str | None:
        """The board's microcontroller's unique id, in hex, as ``INFO`` stated it."""
        return self.info.get('uid')

    @property
    def reset_cause(self) -> str | None:
        """Why the chip last started, as ``INFO`` stated it at connect."""
        return self.info.get('reset')

    def _driver_failed(self, axis: str) -> bool:
        """Whether the board refuses to drive ``axis``, by its last check."""
        return bool(self.drivers[axis].faults)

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

    def position_after_home_um(self, axis: str) -> float | None:
        """Where a full home leaves ``axis``, in um; None where its own home ends."""
        return self.motorconfig.position_after_home_um(axis)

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

    def read_register(self, chip: str, address: int) -> int:
        """One TMC5072 register of ``chip`` ('XY' or 'ZT'), at ``address`` (0 to 127), unsigned.

        Raises:
            BoardReportedError: the board refused the read (``BAD_PARAM``,
                ``RANGE``), carrying its words.
            BoardReplyUnreadableError: the reply states no whole number.
            HardwareError: the board did not answer.
        """
        values = self._ask('REG', chip, str(address)).values
        word = whole_number_in(key_values(values).get('value', ''))
        if word is None:
            raise BoardReplyUnreadableError(
                f'REG: the board answered {values!r}', in_the_language=True
            )
        return word

    def read_drv_status(self, axis: str) -> int:
        """The DRV_STATUS word of ``axis``'s motor on its TMC5072, unsigned.

        The board checks every motor driver to answer it, so ``drivers`` is
        that check's from then on.

        Raises:
            BoardReportedError: the board refused the read (``NOT_PRESENT``
                for an axis the unit lacks, ``SAFETY`` with no usable unit
                file), carrying its words.
            BoardReplyUnreadableError: the reply does not carry this axis's word.
            HardwareError: the board did not answer.
        """
        words = self._run_the_driver_check(axis)
        if set(words) != {axis}:
            raise BoardReplyUnreadableError(
                f'DRV {axis}: the board answered for {", ".join(words) or "no axis"}',
                in_the_language=True,
            )
        return words[axis]

    def check_drivers(self) -> dict[str, MotorDriverNow]:
        """Have the board check every axis's motor driver now; what it found.

        The board states a chip version for the axes the unit has.

        Raises:
            BoardReportedError: the board refused the check (``SAFETY`` with
                no usable unit file), carrying its words.
            BoardReplyUnreadableError: the reply is not ``DRV``'s shape.
            HardwareError: the board did not answer.
        """
        self._run_the_driver_check()
        return self.drivers

    def _run_the_driver_check(self, *axis: str) -> dict[str, int]:
        """Ask ``DRV``, of one axis or of every one the unit has, and keep
        what the check found as ``drivers``; each stated axis's DRV_STATUS word.

        A data line is the axis, its word, the word's fields, its chip's
        version and what the check found: ``Z raw=0x80040000 sg=0 ...
        version=0x10 driver=ok``. The status line states ``drivers=`` as
        ``INFO`` does.
        """
        reply = self._ask('DRV', *axis)
        words, versions = {}, {}
        try:
            for line in reply.data:
                name, _, said = line.partition(' ')
                stated = key_values(said)
                words[name] = int(stated['raw'], 16)
                versions[name] = int(stated['version'], 16)
        except (KeyError, ValueError) as ex:
            raise BoardReplyUnreadableError(
                f'DRV: the board answered {reply.data!r}', in_the_language=True
            ) from ex
        self.drivers = read_drivers(key_values(reply.values), versions)
        return words

    def limit_switch_status(self, axis: str) -> tuple[int, int]:
        """``(left, right)``: 1 made, 0 clear, as the driver reads them.

        Raises:
            HardwareError: as `_now`.
        """
        flags = self._now(axis).flags
        return int(bool(flags & LEFT_SWITCH)), int(bool(flags & RIGHT_SWITCH))

    def positions_now(self) -> dict[str, AxisPositionNow]:
        """Every axis the unit has, its count, target and limit switches, from one ``POS``.

        Raises:
            BoardReplyUnreadableError: the reply is not ``POS``'s shape.
            HardwareError: the board did not answer.
        """
        return {
            axis: AxisPositionNow(
                now.count,
                now.target,
                bool(now.flags & LEFT_SWITCH),
                bool(now.flags & RIGHT_SWITCH),
            )
            for axis, now in self._positions().items()
        }

    def home_shifts_now(self) -> dict[str, HomeShiftNow]:
        """How far the last home of each of X, Y and Z put its zero from the
        zero before it, for each the board states a shift for, from one ``SHIFT``.

        Raises:
            BoardReplyUnreadableError: the reply is not ``SHIFT``'s shape.
            HardwareError: the board did not answer.
        """
        values = self._ask('SHIFT').values
        try:
            shifts = {axis: int(usteps) for axis, usteps in key_values(values).items()}
        except ValueError as ex:
            raise BoardReplyUnreadableError(
                f'SHIFT: the board answered {values!r}', in_the_language=True
            ) from ex
        return {
            axis: HomeShiftNow(usteps, self.steps_to_position(axis, usteps))
            for axis, usteps in shifts.items()
            if axis in motion_units.LINEAR_AXES
        }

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
        value outside it before any board is commanded. An axis whose motor
        driver failed is not written: the board refuses to drive it.

        Raises:
            HardwareError: the board did not take a write.
        """
        for axis in _ACCELERATION_AXES:
            if axis not in self._parts or self._driver_failed(axis):
                continue
            part = self._parts[axis]
            self._ask('PARAM', axis, 'AMAX', str(round(part.amax * val_pct / 100)))
            self._ask('PARAM', axis, 'DMAX', str(round(part.dmax * val_pct / 100)))

    def run_current_normal(self, axis: str) -> int:
        """``axis``'s normal run current, the level (0 to 31) ``CONFIG`` stated.

        Raises:
            HardwareError: the unit has no such axis.
        """
        if axis not in self._parts:
            raise _PartAbsentError(f'Unsupported axis ({axis})')
        return self._parts[axis].irun

    def set_run_current(self, axis: str, level: int) -> None:
        """Write ``axis``'s run current as ``level``, 0 to 31; the board
        keeps the part's hold current and its delay.

        The level lasts until another is written or the board boots. The
        range is the API's: it refuses a level outside it before any board
        is commanded.

        Raises:
            HardwareError: the unit has no such axis, or the board did not
                take the write (``BoardReportedError`` with ``RANGE``, or
                ``BUSY`` during a home).
        """
        if axis not in self._parts:
            raise _PartAbsentError(f'Unsupported axis ({axis})')
        self._ask('PARAM', axis, 'IRUN', str(level))

    # ------------------------------------------------------------------
    # Homing
    # ------------------------------------------------------------------

    def zhome(self) -> None:
        """Home Z alone, as `home_axes`."""
        self.home_axes(('Z',))

    def thome(self) -> None:
        """Home the turret alone, as `home_axes`. Parking Z first is the caller's."""
        self.home_axes(('T',))

    def supports_stopping_a_home(self) -> bool:
        """True: the board answers ``STOP`` while it homes, and this driver
        holds no lock across the home."""
        return True

    def home_axes(self, axes: tuple[str, ...]) -> None:
        """Home ``axes`` together; returns once each is homed and at rest at
        its zero.

        Raises:
            AxesNotHomedError: the home ended short, naming each axis that did
                not home and why as the board states it: a move that ran out
                its time, a ``STOP``; or it was still running past the bound
                the board stated, and was stopped.
            HardwareError: the board refused the home or did not answer.
        """
        what = f'HOME {" ".join(axes)}'
        try:
            bound_s = int(key_values(self._ask('HOME', *axes).values)['bound_ms']) / 1000
        except (KeyError, ValueError) as ex:
            raise BoardReplyUnreadableError(
                f'{what}: the board stated no bound', in_the_language=True
            ) from ex
        deadline = time.monotonic() + bound_s
        while True:
            positions = self._positions()
            now = {axis: positions[axis] for axis in axes}
            ended = all(axis.flags & (AT_REST | IN_A_HOME) == AT_REST for axis in now.values())
            if ended or time.monotonic() >= deadline:
                break
            time.sleep(HOME_POLL_S)
        if not ended:
            self._ask('STOP')
        no_reason = 'no reason stated' if ended else 'the bound passed'
        not_homed = {
            axis: state.ended_short or no_reason
            for axis, state in now.items()
            if state.ended_short or not state.flags & HOMED
        }
        if not ended:
            raise AxesNotHomedError(
                f'{what}: not ended {bound_s:g} s after it started, the bound the '
                f'board stated; stopped. The board last stated {positions}',
                not_homed,
            )
        if not_homed:
            if set(not_homed.values()) == {ENDED_BY_STOP}:
                raise AxesNotHomedError(f'{what}: the home was stopped', not_homed)
            raise AxesNotHomedError(
                f'{what}: the home ended short '
                f'({", ".join(f"{axis} {why}" for axis, why in not_homed.items())}); '
                f'not homed: {", ".join(not_homed)}',
                not_homed,
            )
        logger.info(f'{self.LABEL} {what}: homed')

    # ------------------------------------------------------------------
    # The fans
    # ------------------------------------------------------------------

    def read_fans(self) -> FansNow:
        """The fans as the board's pins drive them now, and the tachometer's count.

        Raises:
            BoardReportedError: the board refused (``SAFETY``: its unit file
                states no usable ``Fan``), carrying its words.
            BoardReplyUnreadableError: the answer does not state both fans
                in ``FAN``'s words, or states an ``rpm`` that is no whole
                number.
            HardwareError: the board did not answer.
        """
        values = self._ask('FAN').values
        stated = key_values(values)
        hilo, pwm = stated.get('hilo'), stated.get('pwm')
        on_off = None if hilo == 'none' else _SPEEDS.get(hilo)
        percent = None if pwm == 'none' else whole_number_in(pwm or '')
        rpm = whole_number_in(stated['rpm']) if 'rpm' in stated else None
        fitted = hilo != 'none' or pwm != 'none'
        if (
            (on_off is None and hilo != 'none')
            or (percent is None and pwm != 'none')
            or ('rpm' in stated) != fitted
            or ('rpm' in stated and rpm is None)
        ):
            raise BoardReplyUnreadableError(
                f'FAN: the board answered {values!r}', in_the_language=True
            )
        return FansNow(on_off, percent, rpm)

    def set_fan(self, setting: FanSpeed | int) -> None:
        """Set the on/off fan to a speed, or the PWM fan to a whole percent
        (0 to 100): ``FAN``'s one argument, whose kind names the fan.

        Raises:
            BoardReportedError: the board refused (``NOT_PRESENT`` with that
                fan not fitted, ``RANGE`` for a percent past 0 to 100,
                ``SAFETY`` with no usable unit file), carrying its words.
            HardwareError: the board did not answer.
        """
        self._ask('FAN', str(setting))
