# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What a motor board's check of an axis's motor driver can find.

Here, not in a driver or in ``src/_lumascope/modules/``, because both name
it: the 5.0 motor driver reads the board's words as these, and the API
answers them, and a driver may not import ``src/_lumascope/modules/``.
Standard library only, so every layer may import it.
"""

import enum


class MotorDriverFault(enum.StrEnum):
    """Why an axis's motor driver failed its board's check, in the board's words.

    ``no_answer``: nothing answered on the axis's driver chip. ``uv_cp``:
    the chip's charge pump is under voltage, which disables every axis the
    chip drives. ``drv_err``: the driver shut that axis's motor down, for a
    short or over-temperature.
    """

    NO_ANSWER = 'no_answer'
    UV_CP = 'uv_cp'
    DRV_ERR = 'drv_err'
