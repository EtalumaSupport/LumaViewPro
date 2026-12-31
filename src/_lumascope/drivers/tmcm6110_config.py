# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""Tmcm6110Config -- the LS720 stage's constants, read from the "TMCM-6110"
section of the shipped motor defaults.

The values are LumaView Classic's production LS720 build (StageController.cs,
PRODUCTION_720). The TMCM-6110 speaks TMCL's own units, not the TMC5072's
that MotorConfig converts, so it has its own config; it answers the members
the API asks of every motor driver's config the same way MotorConfig does.

The board holds no per-unit config, so nothing here is read from the board
and nothing is merged over the defaults. The one value that is a unit's own
is where X and Y's index sits against the plate: the shipped figure stands
until the unit is calibrated (``place_xy_index``).
"""

import types
from collections.abc import Mapping
from typing import ClassVar

from _lumascope.drivers import motion_units
from _lumascope.drivers.motorconfig import FLOOR
from _lumascope.lib.real_numbers import is_finite_number, is_integer_number

SECTION = 'TMCM-6110'
AFTER_HOME = 'Position after Home'
AXES = ('X', 'Y', 'Z')

# The TMC429's clock on the TMCM-6110 (TMCM-6110 TMCL firmware manual,
# section 6.4, which also gives the two conversions below).
_F_CLK_HZ = 16_000_000


def usteps_per_s(speed: int, pulse_div: int) -> float:
    """A TMCL speed (axis parameters 2-4) in microsteps/s."""
    return _F_CLK_HZ * speed / (2**pulse_div * 2048 * 32)


def usteps_per_s2(accel: int, pulse_div: int, ramp_div: int) -> float:
    """A TMCL acceleration (axis parameter 5) in microsteps/s^2."""
    return _F_CLK_HZ**2 * accel / 2 ** (pulse_div + ramp_div + 29)


def _frozen(value):
    """A read-only copy of a JSON value: mappings proxied, lists made tuples."""
    if isinstance(value, Mapping):
        return types.MappingProxyType({k: _frozen(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_frozen(v) for v in value)
    return value


class Tmcm6110Config:
    """The LS720 stage's constants, refused whole if any is missing or out of range.

    The travel of each axis is its far limit switch as the bench measured
    it, distance from the index; the travel margin is how far inside that
    switch the limit sits, for the units not measured. Both are per model,
    as the EL-0940's are.

    Each axis's index position is where the API places the board's 0: its
    registration against the plate, measured on the bench (X and Y; Z's is
    0), and replaced for X and Y by a unit's own calibration. X and Y's board 0 is their index pulse. Z's is its switch backed off
    upward: a move back down meets the switch a few micrometers above the 0
    its search sets (1.04 um and 9.39 um on two bench LS720s), so a 0 at
    the switch itself could not be reached. Some Z actuators shipped
    without an index pulse, so Z cannot home to one. The direction is the
    sign from the board's position to the API's, so
    ``API = index position + direction * board position``.
    The board's travel runs negative from its 0 on every axis, so X, whose
    sign is +1, runs down from its index toward the plate's column-12 end,
    and Y and Z run up from theirs.

    The homing phases are checked with the rest: every value a phase
    writes to the board is present and in range at load, never found
    missing in the middle of a home.
    """

    # The TMCL axis parameters each axis is initialised with, by the name the
    # section uses, and the range the TMCM-6110 firmware manual gives each.
    _AXIS_PARAMETER_RANGES: ClassVar[dict] = {
        'Max Current': (0, 255),
        'Standby Current': (0, 255),
        'Microstep Resolution': (0, 8),
        'Ramp Divisor': (0, 13),
        'Pulse Divisor': (0, 13),
        'Max Positioning Speed': (0, 2047),
        'Max Acceleration': (0, 2047),
        'Soft Stop Flag': (0, 1),
        'Right Limit Switch Disable': (0, 1),
        'Left Limit Switch Disable': (0, 1),
    }

    _DRIVE_KEYS = (
        'Full Steps per Motor Revolution',
        'Motor Revolutions per Drive Revolution',
        'mm per Drive Revolution',
    )

    # The smallest X/Y Max Acceleration a 1 % limit does not round to 0:
    # the API's limit is a percentage from 1 to 100 of the full value, and
    # round(50 * 1 / 100) is 0 under half-to-even.
    MIN_LIMITABLE_ACCELERATION: ClassVar[int] = 51
    _LIMITED_AXES: ClassVar[tuple] = ('X', 'Y')

    # The homing phases each axis runs (Classic's sequence, as the driver
    # sends it) and the TMCL values each phase writes, with the range the
    # firmware manual gives the parameter: speeds and accelerations 0..2047,
    # the reference search mode a byte (Classic uses 5 and 65).
    _SPEED = (0, 2047)
    _MODE = (0, 255)
    _HOMING_PHASES: ClassVar[dict] = {
        'X': ('Switch Pre-move', 'Index Search'),
        'Y': ('Index Search',),
        'Z': ('Switch Search',),
    }
    _PHASE_VALUES: ClassVar[dict] = {
        'Switch Search': {
            'Reference Search Mode': _MODE,
            'Reference Search Speed': _SPEED,
            'Back-off Microsteps': (1, 2**31 - 1),
        },
        'Switch Pre-move': {
            'Max Positioning Speed': _SPEED,
            'Reference Search Mode': _MODE,
            'Reference Search Speed': _SPEED,
            'Reference Switch Speed': _SPEED,
        },
        'Index Search': {
            'Back-off Microsteps': (1, 2**31 - 1),
            'Max Acceleration': (0, 2047),
            'Reference Search Mode': _MODE,
            'Reference Search Speed': _SPEED,
            'Reference Switch Speed': _SPEED,
        },
    }

    # The 6110 has no per-unit config to fail to read.
    board_config_read_ok: bool = True

    def __init__(self, defaults: Mapping):
        """Read and check the section.

        Raises:
            ValueError: the section, or a value in it, is missing, not a
                number where one is needed, or outside its range; the
                message names the key.
        """
        section = defaults.get(SECTION)
        if not isinstance(section, Mapping):
            raise ValueError(f'motor defaults have no {SECTION!r} section')
        self._section = section

        self._axis_parameters = {}
        self._usteps_per_mm = {}
        self._direction = {}
        self._shipped_index_um = {}
        self._travel_limit_mm = {}
        self._homing = {}
        for axis in AXES:
            params = {
                name: self._integer(low, high, 'Axis Parameters', axis, name)
                for name, (low, high) in self._AXIS_PARAMETER_RANGES.items()
            }
            if (
                axis in self._LIMITED_AXES
                and params['Max Acceleration'] < self.MIN_LIMITABLE_ACCELERATION
            ):
                raise ValueError(
                    f'{SECTION}.Axis Parameters.{axis}.Max Acceleration = '
                    f'{params["Max Acceleration"]} is below {self.MIN_LIMITABLE_ACCELERATION}, '
                    f'the smallest a 1 % acceleration limit does not round to 0'
                )
            self._axis_parameters[axis] = _frozen(params)

            steps, reduction, mm_per_rev = (
                self._positive('Axis Drive', axis, key) for key in self._DRIVE_KEYS
            )
            # The microsteps per full step are what the board is told to use,
            # so the conversion follows them rather than being a second copy.
            microsteps = 2 ** params['Microstep Resolution']
            self._usteps_per_mm[axis] = microsteps * steps * reduction / mm_per_rev

            direction = self._value('Axis Direction', axis)
            if not is_integer_number(direction) or abs(direction) != 1:
                raise ValueError(f'{SECTION}.Axis Direction.{axis} = {direction!r} is not 1 or -1')
            self._direction[axis] = direction

            index = self._value('Index Position', axis)
            if not is_finite_number(index):
                raise ValueError(f'{SECTION}.Index Position.{axis} = {index!r} is not a number')
            self._shipped_index_um[axis] = float(index) * 1000.0

            self._travel_limit_mm[axis] = self._positive('Axis Travel Limit', axis)

            self._homing[axis] = _frozen(self._checked_homing(axis))

        self._index_um = dict(self._shipped_index_um)

        self._floor_focus_z_mm = self._positive(FLOOR, 'Z')
        self._position_after_home_mm = {'Z': self._positive(AFTER_HOME, 'Z')}

        self._travel_margin_mm = self._positive('Travel Margin')
        for axis in AXES:
            if self._travel_margin_mm >= self._travel_limit_mm[axis]:
                raise ValueError(
                    f'{SECTION}.Travel Margin = {self._travel_margin_mm:g} is not below '
                    f'the {axis} travel ({self._travel_limit_mm[axis]:g} mm)'
                )

    def _value(self, *path: str):
        node = self._section
        for i, key in enumerate(path):
            if not isinstance(node, Mapping) or key not in node:
                raise ValueError(f'{SECTION}.{".".join(path[: i + 1])} is missing')
            node = node[key]
        return node

    def _positive(self, *path: str) -> float:
        value = self._value(*path)
        if not is_finite_number(value) or value <= 0:
            raise ValueError(f'{SECTION}.{".".join(path)} = {value!r} is not a positive number')
        return float(value)

    def _integer(self, low: int, high: int, *path: str) -> int:
        value = self._value(*path)
        if not is_integer_number(value):
            raise ValueError(f'{SECTION}.{".".join(path)} is not an integer')
        if not low <= value <= high:
            raise ValueError(f'{SECTION}.{".".join(path)} = {value} is outside {low}..{high}')
        return value

    def _checked_homing(self, axis: str) -> dict:
        """The axis's homing phases, every value the driver writes checked."""
        phases = {}
        for phase in self._HOMING_PHASES[axis]:
            values = {
                name: self._integer(low, high, 'Homing', axis, phase, name)
                for name, (low, high) in self._PHASE_VALUES[phase].items()
            }
            if phase == 'Index Search':
                speeds = self._value('Homing', axis, phase, 'Approach Speeds')
                if not isinstance(speeds, list) or len(speeds) != 2:
                    raise ValueError(
                        f'{SECTION}.Homing.{axis}.{phase}.Approach Speeds is not two speeds'
                    )
                low, high = self._SPEED
                for speed in speeds:
                    if not is_integer_number(speed) or not low <= speed <= high:
                        raise ValueError(
                            f'{SECTION}.Homing.{axis}.{phase}.Approach Speeds = {speeds!r} '
                            f'has a speed outside {low}..{high}'
                        )
                values['Approach Speeds'] = list(speeds)
            phases[phase] = values
        return phases

    # --- Axis properties ---

    def usteps_per_mm(self, axis: str) -> float:
        """Microsteps per mm, from the drive train and the microstep resolution."""
        return self._usteps_per_mm[axis.upper()]

    def direction(self, axis: str) -> int:
        """+1 or -1: the sign from the board's position to the API's."""
        return self._direction[axis.upper()]

    def position_after_home_um(self, axis: str) -> float | None:
        """Where a full home leaves ``axis``, in um: Z alone has one; X and Y
        stay at their index positions."""
        position_mm = self._position_after_home_mm.get(axis)
        return None if position_mm is None else position_mm * 1000.0

    def floor_focus_z_um(self) -> float:
        """The Z, in um, at which the optics focus on the stage floor (as
        `MotorConfig.floor_focus_z_um`)."""
        return self._floor_focus_z_mm * 1000.0

    def index_position_um(self, axis: str) -> float:
        """Where the API places the board's 0: X and Y's index, Z's switch
        backed off."""
        return self._index_um[axis.upper()]

    def shipped_xy_index_um(self) -> tuple[float, float]:
        """X and Y's index positions as shipped, whatever the unit's calibration."""
        return self._shipped_index_um['X'], self._shipped_index_um['Y']

    def place_xy_index(self, x_um: float, y_um: float) -> None:
        """Use this unit's own index positions for X and Y from here on."""
        self._index_um = {**self._index_um, 'X': float(x_um), 'Y': float(y_um)}

    def travel_limit_um(self, axis: str) -> float:
        """The axis's far limit switch, measured as distance from the
        reference: X and Y's index, Z's switch."""
        return self._travel_limit_mm[axis.upper()] * 1000.0

    def zero_above_reference_um(self, axis: str) -> float:
        """How far the board's 0 sits from the reference the travel is
        measured from: Z's back-off off its switch; X and Y's 0 is their
        index itself."""
        search = self.homing(axis).get('Switch Search')
        if search is None:
            return 0.0
        return motion_units.steps_to_position(self, axis, search['Back-off Microsteps'])

    def travel_margin_um(self) -> float:
        """How far inside each far switch the travel limit sits."""
        return self._travel_margin_mm * 1000.0

    def limits_um(self, axis: str) -> dict[str, float]:
        """The axis's travel in the API's frame: from its index position to
        the margin inside its far switch, on the side its direction puts
        the far switch."""
        index = self.index_position_um(axis)
        span = (
            self.travel_limit_um(axis)
            - self.zero_above_reference_um(axis)
            - self.travel_margin_um()
        )
        far = index - self.direction(axis) * span
        return {'min': min(index, far), 'max': max(index, far)}

    def axis_parameters(self, axis: str) -> Mapping:
        """The TMCL axis parameters the axis is initialized with, by name."""
        return self._axis_parameters[axis.upper()]

    def homing(self, axis: str) -> Mapping:
        """The axis's homing phases and their parameters, as the section holds them."""
        return self._homing[axis.upper()]

    # --- What the API asks of every motor driver's config ---

    def led_block(self) -> None:
        """None: the 6110 carries no LED/filterset block; the model's row does."""
        return None

    def pixel_size(self) -> None:
        """None: the 6110 carries no optics; the model's catalog row does."""
        return None

    def image_center(self) -> None:
        """None: the 6110 carries no optics, and no Classic's center was measured."""
        return None

    def lens_focal_length(self) -> None:
        """None: the 6110 carries no optics; the model's catalog row does."""
        return None
