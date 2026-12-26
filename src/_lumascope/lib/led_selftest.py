# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What an LED board's self test can find of a channel.

Here, not in a driver or in ``src/_lumascope/modules/``, because both name
it: the 5.0 LED driver reads the board's words as these, and the API answers
them, and a driver may not import ``src/_lumascope/modules/``. Standard
library only, so every layer may import it.
"""

import enum


class LedSelftestFinding(enum.StrEnum):
    """What the self test found of one channel, in the board's words.

    ``fitted``: it has an LED, and was read at each level. ``absent``: its
    current did not rise when it was lit, so it has none. ``misread``: the
    ADC gave no trustworthy reading of it at the board's start, or its
    calibration is judged wrong, so it was not lit. ``untested``: the self
    test ended before it.
    """

    FITTED = 'fitted'
    ABSENT = 'absent'
    MISREAD = 'misread'
    UNTESTED = 'untested'
