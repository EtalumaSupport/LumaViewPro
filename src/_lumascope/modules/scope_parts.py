# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The names of a scope's parts: the boards it is brought up from, and every part a refusal names.

A leaf module beside ``axes``, so the refusals (``exceptions``) and the
bring-up record name a part without importing each other. One table holds
each part's words -- how a sentence names it, what its absence is refused
as and what the person at the scope is told -- and one each board's label,
so a part is worded the same in a refusal, a run's ending, bring-up's
progress and its record.
"""

import enum
from dataclasses import dataclass

from _lumascope.modules.axes import Axis, StageAxis


class Board(enum.StrEnum):
    """A board a scope is brought up from, in the order bring-up connects them.

    The parts that connect, and so the ones that can be not connected: the
    bring-up record's parts, ``Lumascope.unconnected_parts``, and the
    boards a simulated fault targets. Each is also a ``Part``, by the same
    value, so ``Part(board)`` is the board's part.
    """

    MOTOR = 'motor'
    LED = 'led'
    CAMERA = 'camera'

    @property
    def noun(self) -> str:
        """The board as a sentence names it: the LED controller is not connected."""
        return _WORDS[Part(self)].noun

    @property
    def label(self) -> str:
        """The board as a list labels it: ``Connecting the LED Controller``."""
        return _LABELS[self]


class Part(enum.StrEnum):
    """A part of a scope that a command can need and the scope can lack.

    A board, by its board's value; a motion part: the motors, a stage
    axis's motor (``AXIS``, its axis beside it), the turret, the XY stage;
    a channel and a channel's LED (their channel beside them); an LED board
    address (its address beside it); and the features a board may not
    have: the motor drivers' status, registers and check, the axes' positions
    read from the board, how far a home moved an axis's zero, a motor's run current set, each fan, LED engineering mode, the LED
    selftest, what the LED board counts as lit,
    a scan of its I2C bus, text commands. A refusal names the one it lacked as a
    ``MissingPart``.
    """

    MOTOR = Board.MOTOR.value
    LED = Board.LED.value
    CAMERA = Board.CAMERA.value
    MOTORS = 'motors'
    AXIS = 'axis'
    TURRET = 'turret'
    XY_STAGE = 'xy_stage'
    CHANNEL = 'channel'
    CHANNEL_LED = 'channel_led'
    LED_ADDRESS = 'led_address'
    MOTOR_DRIVER_STATUS = 'motor_driver_status'
    MOTOR_REGISTERS = 'motor_registers'
    MOTOR_DRIVER_CHECK = 'motor_driver_check'
    MOTOR_POSITIONS = 'motor_positions'
    MOTOR_HOME_SHIFTS = 'motor_home_shifts'
    MOTOR_RUN_CURRENT = 'motor_run_current'
    ON_OFF_FAN = 'on_off_fan'
    PWM_FAN = 'pwm_fan'
    LED_ENGINEERING_MODE = 'led_engineering_mode'
    LED_SELFTEST = 'led_selftest'
    LED_STATE = 'led_state'
    LED_I2C_SCAN = 'led_i2c_scan'
    TEXT_COMMANDS = 'text_commands'


@dataclass(frozen=True)
class _Words:
    """A part's words: ``noun`` and ``sentence`` name the ``axis``, ``channel`` or ``address`` the part ``takes``."""

    noun: str
    reason: str
    sentence: str
    takes: str | None = None


# A part that is not connected stays so until LumaViewPro restarts: nothing
# reconnects a board or a camera during a session, so each sentence names the
# restart, as the bring-up words for the same parts do.
_WORDS: dict[Part, _Words] = {
    Part.MOTOR: _Words(
        'motor controller',
        'not_connected',
        'The motor controller is not connected. Please check the USB cable and that '
        'no other program is holding the port, then restart LumaViewPro.',
    ),
    Part.LED: _Words(
        'LED controller',
        'not_connected',
        'The LED controller is not connected. Please check the USB cable and 24V power, '
        'then restart LumaViewPro.',
    ),
    Part.CAMERA: _Words(
        'camera',
        'not_connected',
        'The camera is not connected. Please check its cable, then restart LumaViewPro.',
    ),
    Part.MOTORS: _Words('motors', 'axis_absent', 'This microscope has no motors.'),
    Part.AXIS: _Words(
        '{axis} motor', 'axis_absent', 'This microscope has no {axis} motor.', takes='axis'
    ),
    Part.TURRET: _Words('turret', 'axis_absent', 'This microscope has no turret.'),
    Part.XY_STAGE: _Words(
        'XY stage',
        'axis_absent',
        'This microscope has no XY stage, so it has one field and no wells to move '
        'between: its plate is Center Plate.',
    ),
    # A channel, not its LED, for a command that takes a channel rather than
    # lights one: a channel's settings, its focus, a still named for it. Lumi
    # has no LED, so "no Lumi LED" would be true and beside the point.
    Part.CHANNEL: _Words(
        '{channel} channel',
        'not_on_this_scope',
        'This microscope has no {channel} channel.',
        takes='channel',
    ),
    Part.CHANNEL_LED: _Words(
        '{channel} LED',
        'not_on_this_scope',
        'This microscope has no {channel} LED.',
        takes='channel',
    ),
    Part.LED_ADDRESS: _Words(
        'LED address {address}',
        'not_on_this_scope',
        'This microscope has no LED at address {address}.',
        takes='address',
    ),
    Part.MOTOR_DRIVER_STATUS: _Words(
        'motor driver status',
        'not_on_this_scope',
        "This microscope's motor controller does not report its motor drivers' status.",
    ),
    Part.MOTOR_REGISTERS: _Words(
        'motor driver registers',
        'not_on_this_scope',
        "This microscope's motor controller does not read its motor drivers' registers.",
    ),
    Part.MOTOR_DRIVER_CHECK: _Words(
        'motor driver check',
        'not_on_this_scope',
        "This microscope's motor controller does not check its motor drivers.",
    ),
    Part.MOTOR_POSITIONS: _Words(
        'motor positions',
        'not_on_this_scope',
        "This microscope's motor controller does not report its axes' positions when asked.",
    ),
    Part.MOTOR_HOME_SHIFTS: _Words(
        'home shifts',
        'not_on_this_scope',
        "This microscope's motor controller does not report how far a home moved an axis's zero.",
    ),
    Part.MOTOR_RUN_CURRENT: _Words(
        'motor run current',
        'not_on_this_scope',
        "This microscope's motor controller does not set its motors' run current.",
    ),
    # Not fitted on this unit, or a controller whose firmware drives no fan.
    Part.ON_OFF_FAN: _Words(
        'on/off fan',
        'not_on_this_scope',
        "This microscope's motor controller does not drive an on/off fan.",
    ),
    Part.PWM_FAN: _Words(
        'PWM fan',
        'not_on_this_scope',
        "This microscope's motor controller does not drive a PWM fan.",
    ),
    Part.LED_ENGINEERING_MODE: _Words(
        'LED engineering mode',
        'not_on_this_scope',
        "This microscope's LED controller has no engineering mode.",
    ),
    # The selftest came with the LED firmware's v2 update; INFO predates it.
    Part.LED_SELFTEST: _Words(
        'LED selftest',
        'not_on_this_scope',
        "This microscope's LED controller firmware has no selftest (it needs v2 or later).",
    ),
    Part.LED_STATE: _Words(
        'LED state',
        'not_on_this_scope',
        "This microscope's LED controller does not report its LEDs' state when asked.",
    ),
    Part.LED_I2C_SCAN: _Words(
        'LED controller I2C scan',
        'not_on_this_scope',
        "This microscope's LED controller does not scan its I2C bus.",
    ),
    Part.TEXT_COMMANDS: _Words(
        'text commands',
        'not_on_this_scope',
        "This microscope's controller takes no text commands.",
    ),
}

# A board's label, as its noun capitalised for a list.
_LABELS: dict[Board, str] = {
    Board.MOTOR: 'Motor Controller',
    Board.LED: 'LED Controller',
    Board.CAMERA: 'Camera',
}

# Every reason a missing part is refused as.
MISSING_PART_REASONS = frozenset(words.reason for words in _WORDS.values())


def words_of(part: Part) -> _Words:
    """The table's row for ``part``."""
    return _WORDS[part]


def axis_part(axis: Axis) -> tuple[Part, StageAxis | None]:
    """The part a motion axis names, and the stage axis beside it: T is the turret.

    Raises:
        ValueError: ``axis`` is not ``'X'``, ``'Y'``, ``'Z'`` or ``'T'``.
    """
    if axis == 'T':
        return Part.TURRET, None
    try:
        return Part.AXIS, StageAxis(axis)
    except ValueError:
        raise ValueError(f'{axis!r} is not a motion axis') from None
