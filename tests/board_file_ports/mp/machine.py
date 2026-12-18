# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
# The RP2040 `machine` module, as much of it as a 5.0 build's command loop
# reads (why the board last reset and its unique id) and a bring-up calls
# (its bootloader). It runs inside the `mpy://` port's MicroPython, which
# has no board under it.

PWRON_RESET = 1
WDT_RESET = 3

UNIQUE_ID = b'\xe6\x61\x41\x03\x53\x49\x4d\x01'


def reset_cause():
    return PWRON_RESET


def unique_id():
    return UNIQUE_ID


# Where the port's board is taken to its bootloader: the folder beside the
# board's own, as a test's bootloader drive stands for it.
BOOTLOADER_MARK = '../bootloader'


def bootloader():
    # The board leaves for its bootloader: it says so where the test's drive
    # reads it, and its program ends.
    with open(BOOTLOADER_MARK, 'wb') as f:
        f.write(b'')
    raise SystemExit
