# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The fans a motor board may drive, and the speeds of the on/off fan.

Here, not in a driver or in ``src/_lumascope/modules/``, because both name
them: the 5.0 motor driver reads and sets the fans in these words, and the
API answers and takes them, and a driver may not import
``src/_lumascope/modules/``. Standard library only, so every layer may import it.
"""

import enum

# The PWM fan's percent, inclusive: the board's range for ``FAN <percent>``.
PWM_PERCENT_RANGE = (0, 100)

# How often the 5.0 board turns its tachometer's edges into rpm, in seconds:
# a read sooner than this after the last returns the same count, so the
# session's fan watch reads at this interval and no faster.
TACHOMETER_COUNT_S = 1.0


class Fan(enum.StrEnum):
    """A fan circuit of the motor board.

    An EL-0940 board has two: the on/off fan, which every shipped unit has,
    and the PWM fan, whose speed is a percent. Both pulse one tachometer
    line.
    """

    ON_OFF = 'on_off'
    PWM = 'pwm'


class FanSpeed(enum.StrEnum):
    """What the on/off fan is set to: high, low, or off."""

    HIGH = 'high'
    LOW = 'low'
    OFF = 'off'
