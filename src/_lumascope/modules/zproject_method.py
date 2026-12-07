# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""How a z-stack is projected to one image: the closed set ``zproject(method=)`` and ``ZProject.method`` take.

A leaf module, importing nothing of the project's, so the post-processing
API names the set without importing the projection backend and its image
library.
"""

from __future__ import annotations

import enum


class ZProjectMethod(enum.StrEnum):
    """How a z-stack's slices are reduced to one image, pixel by pixel.

    Each value is the word a caller sends (``'max'``); the member is its
    UPPER_CASE spelling in Python (``ZProjectMethod.MAX``). A projection's
    file name and derivation record carry the value (``zproj_max``). Each
    method carries ``label``, the word a window shows for it.
    """

    label: str

    def __new__(cls, value: str, label: str) -> ZProjectMethod:
        member = str.__new__(cls, value)
        member._value_ = value
        member.label = label
        return member

    MIN = 'min', 'Min'
    MAX = 'max', 'Max'
    AVERAGE = 'average', 'Average'
    MEDIAN = 'median', 'Median'
    SUM = 'sum', 'Sum'
    STD_DEV = 'stddev', 'StdDev'
