# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A cell count accounts for every object it finds, however many there are.

Each object the count finds is either kept or rejected by a filter with its
reason: the kept count plus the rejections is the number of objects found.
An image of more objects than a 16-bit label holds (65,535) is counted the
same way as any other.
"""

from __future__ import annotations

import numpy as np
import pytest

from _lumascope.modules.cell_count_method import CellCountMethod
from _lumascope.modules.channel_record import release_colors
from _lumascope.modules.post_processing import CellCountImage, PostProcessing

_SIDE = 265  # 70,225 objects, past the 65,535 a 16-bit label holds
_PITCH = 5


def _grid_of_objects() -> np.ndarray:
    image = np.zeros((_SIDE * _PITCH, _SIDE * _PITCH), dtype=np.uint8)
    for row in range(_SIDE):
        for col in range(_SIDE):
            top, left = row * _PITCH + 1, col * _PITCH + 1
            image[top : top + 3, left : left + 3] = 255
    return image


@pytest.mark.slow
def test_a_count_past_65535_objects_accounts_for_every_one():
    _, stats = PostProcessing().preview_cell_count(
        image=CellCountImage(_grid_of_objects(), 8, None, None),
        method=CellCountMethod(),
        pixels_per_um=None,
        channel_colors=release_colors(),
    )

    found = stats['summary_unfiltered']['num_regions']
    accounted = stats['summary']['num_regions'] + sum(stats['filter_reasons'].values())
    assert found == _SIDE * _SIDE
    assert accounted == found, (
        f'{found - accounted} of {found} objects are neither kept nor rejected'
    )
