# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
# The RP2040 `machine` module, as much of it as a 5.0 build's command loop
# reads: why the board last reset and its unique id. It runs inside the
# `mpy://` port's MicroPython, which has no board under it.

PWRON_RESET = 1
WDT_RESET = 3

UNIQUE_ID = b'\xe6\x61\x41\x03\x53\x49\x4d\x01'


def reset_cause():
    return PWRON_RESET


def unique_id():
    return UNIQUE_ID
