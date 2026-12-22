# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Shared constants for the lumascope_api package.

Module-level home for values that both `_lumascope.Lumascope` and the
sub-API modules (motion.py, etc.) need to read. Lifting them here
breaks the import cycle that would otherwise force lazy imports in
the sub-API files.
"""

import dataclasses
import enum

from _lumascope.lib.fans import PWM_PERCENT_RANGE
from _lumascope.lib.real_numbers import is_integer_number
from _lumascope.modules.finite_number import refuse_unless_finite_number
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    Limits,
    PositionOutOfRangeError,
)
from _lumascope.modules.api_surface import api_fields
from _lumascope.modules.axes import AxisState


# The simulated boards a simulated scope can be built on: a Python
# stand-in with no timing; the production driver against the real firmware
# in a MicroPython process, its motors moving at once; and the same
# firmware with its motors moving at the ramp fitted to bench moves, so a
# move or a home takes seconds rather than none. A home starts with the
# axes mid-travel, so it is shorter than a stage's (an LS850's 5 s against
# under 20 s). The setting is judged against this set and the constructor
# dispatches on it.
class SimulatorTier(enum.StrEnum):
    """How a simulated scope is built: how much of the real scope it runs, and its timing.

    A Classic model is simulated as its own devices, the same on every
    tier.

    Attributes:
        FAST: A stand-in for each board, with no timing: a move or a home
            ends at once.
        FIRMWARE: The driver a real scope runs on, talking to the boards'
            own firmware; the motors move at once.
        REALISTIC: The same firmware, its motors moving at the speed
            measured on a stage, so a move or a home takes seconds.
    """

    FAST = 'fast'
    FIRMWARE = 'firmware'
    REALISTIC = 'realistic'


class SimulatorFirmware(enum.StrEnum):
    """The firmware a simulated EL-0940 board runs on the firmware and
    realistic tiers: the one in the field, or the 5.0 firmware. The motor
    board and the LED board each have their own."""

    FIELD = 'field'
    V5_0 = '5.0'


# Absolute position bounds in um -- generous outer limits. Per-axis
# travel is the API's to refuse (MotionAPI.axis_limits).
MOTOR_POSITION_LIMIT = 1_000_000  # 1 meter in um

# The turret's four positions. Unlike X/Y/Z this is not travel and not um:
# the T axis publishes no limits, so the um-based range check cannot refuse
# anything for it and the motor's answer to a nonsense slot is to drive
# there -- 99 is 24.5 revolutions. Both refusal sites in motion.py read this
# rather than spelling the range twice: they guard the same illegal state at
# two depths of one call chain, and drifting apart would leave one door open.
TURRET_SLOT_MIN = 1
TURRET_SLOT_MAX = 4

# The acceleration limit a caller may ask for, as a percentage of the
# firmware's own maximum. The API refuses outside it before any board is
# commanded: held in the real motor driver alone, the simulated and absent
# boards took any number and the Session stored it.
ACCELERATION_PCT_MIN = 1
ACCELERATION_PCT_MAX = 100

# A motor's run current, as the TMC5072 steps it: level n is (n + 1) / 32
# of the driver's full scale, so 0 is the lowest step, not none.
RUN_CURRENT_LEVEL_MIN = 0
RUN_CURRENT_LEVEL_MAX = 31


def refuse_run_current_level(level: int) -> None:
    """Refuse a run current no motor driver steps to.

    A level that is no whole number never reaches here: the member's
    argument door refuses it by its type.

    Raises:
        ArgumentRefusedError: ``'out_of_range'``, ``level`` is outside
            ``RUN_CURRENT_LEVEL_MIN`` to ``RUN_CURRENT_LEVEL_MAX`` (``limits``).
    """
    if not RUN_CURRENT_LEVEL_MIN <= level <= RUN_CURRENT_LEVEL_MAX:
        raise ArgumentRefusedError(
            'out_of_range',
            argument='level',
            value=level,
            limits=Limits(RUN_CURRENT_LEVEL_MIN, RUN_CURRENT_LEVEL_MAX),
            takes=f'a whole number from {RUN_CURRENT_LEVEL_MIN} to {RUN_CURRENT_LEVEL_MAX}',
        )


def refuse_acceleration_pct(val_pct: object) -> None:
    """Refuse an acceleration limit no board may be given.

    The one check of the range, for every place a limit enters: the motion
    API's setter, a stored value at load and a settings dict handed to a
    session.

    Raises:
        ArgumentRefusedError: ``'not_a_number'``, ``val_pct`` is not a
            finite number; ``'wrong_kind'``, it has a fraction;
            ``'out_of_range'``, it is outside ``ACCELERATION_PCT_MIN`` to
            ``ACCELERATION_PCT_MAX`` (``limits``). A ValueError, so a caller
            catching a bad argument keeps working.
    """
    refuse_unless_finite_number(val_pct, 'limit_pct')
    # A fraction is refused: every board takes a whole percent.
    takes = f'a whole number from {ACCELERATION_PCT_MIN} to {ACCELERATION_PCT_MAX}'
    if not is_integer_number(val_pct):
        raise ArgumentRefusedError('wrong_kind', argument='limit_pct', value=val_pct, takes=takes)
    if not ACCELERATION_PCT_MIN <= val_pct <= ACCELERATION_PCT_MAX:
        raise ArgumentRefusedError(
            'out_of_range',
            argument='limit_pct',
            value=val_pct,
            limits=Limits(ACCELERATION_PCT_MIN, ACCELERATION_PCT_MAX),
            takes=takes,
        )


def refuse_pwm_fan_pct(pct: object) -> int:
    """``pct`` as the whole percent the PWM fan is set to, refused unless it is one.

    The one check of the range, for the motion API's setter and a stored
    value at load.

    Raises:
        ArgumentRefusedError: ``'not_a_number'``, ``pct`` is not a
            finite number; ``'wrong_kind'``, it has a fraction;
            ``'out_of_range'``, it is outside 0 to 100 (``limits``).
    """
    refuse_unless_finite_number(pct, 'pct')
    low, high = PWM_PERCENT_RANGE
    takes = f'a whole number from {low} to {high}'
    if not is_integer_number(pct):
        raise ArgumentRefusedError('wrong_kind', argument='pct', value=pct, takes=takes)
    if not low <= pct <= high:
        raise ArgumentRefusedError(
            'out_of_range',
            argument='pct',
            value=pct,
            limits=Limits(low, high),
            takes=takes,
        )
    return int(pct)


def refuse_inverted_gain_range(settings: dict, argument: str) -> None:
    """Refuse an auto-gain range whose minimum gain is above its maximum.

    The one check of the pair, for every place it is judged: an arm of
    auto-gain, a stored pair at load and a settings dict handed to a
    session whole. Not at the settings write: each
    bound is written alone, so a write judging the pair would make a client
    order its two writes.

    Raises:
        ArgumentRefusedError: ``'gain_range_inverted'``, naming both bounds.
    """
    if settings['min_gain_db'] > settings['max_gain_db']:
        raise ArgumentRefusedError(
            'gain_range_inverted',
            argument=argument,
            value={key: settings[key] for key in ('min_gain_db', 'max_gain_db')},
        )


def is_turret_slot(slot: object) -> bool:
    """Whether ``slot`` is a turret slot.

    A bool is excluded explicitly: it is an int in Python, so ``True``
    would otherwise pass as slot 1.
    """
    return is_integer_number(slot) and TURRET_SLOT_MIN <= slot <= TURRET_SLOT_MAX


def refuse_unless_turret_slot(slot: object) -> None:
    """Refuse ``slot`` unless it is a turret slot.

    The one refusal of a slot, for every member that takes one, so a bad
    slot reads the same whether it was sent to move the turret, to assign
    an objective, or as the preferred slot at bring-up.

    Raises:
        PositionOutOfRangeError: ``slot`` is not a whole number 1-4.
    """
    if not is_turret_slot(slot):
        raise PositionOutOfRangeError(
            'T',
            slot,
            TURRET_SLOT_MIN,
            TURRET_SLOT_MAX,
            bound='turret slots',
            quantity='slot',
        )


@api_fields('position_um', 'state')
@dataclasses.dataclass(frozen=True)
class AxisPosition:
    """One stage axis's state and its position, read together: X, Y or Z.

    The turret has a slot, not a position: ``TurretStatus``.

    Attributes:
        state: The axis's ``AxisState``.
        position_um: The axis's last reported position, in um. None unless
            the axis is IDLE or MOVING: an axis whose reference is lost or
            still being established keeps answering the last number it
            reported, and a caller writing a position into a file must not
            be handed it.
    """

    state: AxisState
    position_um: float | None


@api_fields('state', 'slot')
@dataclasses.dataclass(frozen=True)
class TurretStatus:
    """The turret's state and the slot in the light path, read together.

    Attributes:
        state: The turret's ``AxisState``, which the slot alone cannot say:
            homing, moving or unknown. Moving from the start of a turret
            change to its end, Z's moves included.
        slot: The slot the last turret command left the turret in. None
            before the first, while one is in flight, after one failed, and
            whenever the turret's position is lost
            (``MotionAPI.turret_status``).
    """

    state: AxisState
    slot: int | None
