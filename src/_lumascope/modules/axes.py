# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""The axis names and states: the closed sets a motion member, a position and a capability name an axis by.

A leaf module, importing nothing of the project's, so a protocol, a
recording and the capabilities name an axis without importing the scope's
API package, which imports them.
"""

import enum
from collections.abc import Mapping


class StageAxis(enum.StrEnum):
    """A stage axis, X, Y or Z: an axis with a position in um.

    The axes a position, a jog, a bookmark and a position event name. A
    name's spelling is exact: ``'x'`` is not ``'X'``, so each axis has one
    spelling in every log and on every wire. Whether this scope has the
    axis is ``ScopeCapabilities.axes``.
    """

    X = 'X'
    Y = 'Y'
    Z = 'Z'


class PlateAxis(enum.StrEnum):
    """An axis a plate coordinate is stated on, X or Y.

    Z has a position but no plate coordinate: a ``PlateLocation``'s
    ``z_um`` is the stage's own.
    """

    X = StageAxis.X.value
    Y = StageAxis.Y.value


class Axis(enum.StrEnum):
    """An axis a motion member names: a stage axis, or the turret, T.

    The turret has a slot, not a position (``TurretStatus``), so a member
    that answers a position takes a ``StageAxis``.
    """

    X = StageAxis.X.value
    Y = StageAxis.Y.value
    Z = StageAxis.Z.value
    T = 'T'


class MotorDriverChip(enum.StrEnum):
    """One of an EL-0940 motor board's two TMC5072 driver chips, named by the axes it drives.

    A register is the chip's, not an axis's: one address can name either of
    the chip's two motors.
    """

    XY = 'XY'
    ZT = 'ZT'


class HomeTarget(enum.StrEnum):
    """What a home takes: Z, the turret, or every axis the board has.

    X and Y home only with the rest.
    """

    Z = Axis.Z.value
    T = Axis.T.value
    ALL = 'ALL'


class AxisState(enum.StrEnum):
    """What a motion axis is doing, and whether its position is known.

    Attributes:
        UNKNOWN: Its position is not known: it has not been homed, or lost
            its position since. A move is refused while any axis is.
        IDLE: At a known position, not moving.
        MOVING: A move was commanded and has not yet arrived.
        HOMING: A home is in progress.
    """

    UNKNOWN = 'unknown'
    IDLE = 'idle'
    MOVING = 'moving'
    HOMING = 'homing'


def axis_states(states: Mapping[str, str] | None) -> dict[Axis, AxisState]:
    """Each axis named in *states* as its ``Axis``, with its state as its ``AxisState``.

    The one build of an axis-to-state map a refusal or an ending carries,
    so each names the axes as ``MotionAPI.axes_without_position`` answers
    them, in the order given. None is no axes.

    Raises:
        ValueError: a name that is no ``Axis``, or a state that is no
            ``AxisState``.
    """
    return {Axis(axis): AxisState(state) for axis, state in (states or {}).items()}
