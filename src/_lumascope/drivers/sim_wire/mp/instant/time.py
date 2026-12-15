# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
# The clock for the instant timing mode. Runs INSIDE the MicroPython child and
# shadows the built-in `time`: a sleep adds its length to the clock and
# returns at once, so a board boots in milliseconds and a firmware timeout
# expires as soon as the firmware has slept through it. Anything else that
# must move with the firmware's sense of time (a chip model's ramps) reads
# this clock too.
#
# The clock also runs on its own, at the runtime's rate, from the process's
# start. A firmware that waits by looking for input and reading the clock,
# never sleeping, would otherwise read one time forever: its rests would not
# end and none of its timeouts would come.

import utime as _runtime

_slept_us = 0
_started_us = _runtime.ticks_us()


def advance_us(us: int) -> None:
    global _slept_us
    _slept_us += int(us)


def slept_us() -> int:
    """Every sleep's length so far: the clock without the host's time, which
    the bus's clock (`machine`) is built on."""
    return _slept_us


def ticks_us() -> int:
    return _slept_us + _runtime.ticks_diff(_runtime.ticks_us(), _started_us)


def ticks_ms() -> int:
    return ticks_us() // 1000


def ticks_cpu() -> int:
    return ticks_us()


def ticks_diff(a: int, b: int) -> int:
    return a - b


def ticks_add(a: int, b: int) -> int:
    return a + b


def sleep_us(us: int) -> None:
    advance_us(us)


def sleep_ms(ms: int) -> None:
    advance_us(ms * 1000)


def sleep(s: float) -> None:
    advance_us(s * 1_000_000)


def time() -> int:
    return ticks_us() // 1_000_000


def time_ns() -> int:
    return ticks_us() * 1000


def localtime(*a: int) -> tuple:
    return (2026, 1, 1, 0, 0, 0, 3, 1)
