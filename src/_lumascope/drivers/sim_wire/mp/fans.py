# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
# The motor board's two fan circuits as its firmware sees them: the pins that
# drive the on/off fan and the PWM fan, and the one tachometer line both
# pulse. Runs INSIDE the MicroPython child behind the `machine` stub, and
# imports under CPython too. A fan is turning from the moment its pins say
# so; a real one takes about 3 s to reach its speed, which is not modelled.

try:
    from collections.abc import Callable
except ImportError:
    # MicroPython has no collections.abc and never evaluates annotations, so
    # the name only has to exist for the annotations to parse.
    Callable = None

HILO = 'HiLo'
PWM = 'PWM'
FANS = (HILO, PWM)
# A fan driven and not turning: unplugged, jammed or dead.
STOPPED = 'stopped'
FAN_FAULTS = (STOPPED,)

# The motor board's wiring. The on/off fan's enable runs it when low, and its
# speed pin is high for high speed.
HILO_ENABLE_PIN = 25
HILO_SPEED_PIN = 24
PWM_PIN = 20
TACH_PIN = 19

# Read on the bench: the on/off fan at high, 3240 rpm; the PWM fan at 0, 30
# and 80 %, 0, 1410 and 3870 rpm, so near a straight line through zero. The
# on/off fan at low was never read, and is given two thirds of its high.
HILO_HIGH_RPM = 3240
HILO_LOW_RPM = 2160
PWM_RPM_PER_PCT = 48

# A fan pulses the tachometer line twice a revolution.
PULSES_PER_REVOLUTION = 2


class Fans:
    """The fans, each turning as its pins drive it."""

    NAMES = FANS
    # The pins whose change changes the speed.
    pins = (HILO_ENABLE_PIN, HILO_SPEED_PIN, PWM_PIN)

    def __init__(self) -> None:
        self._stopped = set()

    def set_fault(self, fan: str, name: str, on: bool) -> None:
        if name not in FAN_FAULTS:
            raise ValueError(f'unknown fan fault {repr(name)}; fan faults are {FAN_FAULTS}')
        if on:
            self._stopped.add(fan)
        else:
            self._stopped.discard(fan)

    def _hilo_rpm(self, enable: int | None, speed: int | None) -> int:
        if HILO in self._stopped or enable != 0:
            return 0
        return HILO_HIGH_RPM if speed else HILO_LOW_RPM

    def _pwm_rpm(self, duty: int | None) -> int:
        if PWM in self._stopped or duty is None:
            return 0
        return (duty * 100 + 0x7FFF) // 0xFFFF * PWM_RPM_PER_PCT

    def pulses(
        self,
        pin_id: int,
        period_ms: int,
        level: 'Callable[[int], int | None]',
        duty: 'Callable[[int], int | None]',
    ) -> int:
        """The rising edges on an input pin over a period at the speed now.

        With both fans turning a board's merged count is neither's speed nor
        their sum; it is the faster one's here.

        Args:
            pin_id: The input pin.
            period_ms: How long the edges are counted.
            level: A pin's level, or None for a pin the firmware never set up.
            duty: A PWM pin's 16-bit duty, or None for one never set up.
        """
        if pin_id != TACH_PIN:
            return 0
        rpm = max(
            self._hilo_rpm(level(HILO_ENABLE_PIN), level(HILO_SPEED_PIN)),
            self._pwm_rpm(duty(PWM_PIN)),
        )
        return rpm * PULSES_PER_REVOLUTION * period_ms // 60000
