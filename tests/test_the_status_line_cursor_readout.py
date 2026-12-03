# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The status line's cursor part: the pixel under the pointer and its plate position, unpadded.

Each number is written at its own length: the status line's Roboto draws
every digit at one width, so a number changing its digits moves nothing, and
padding to the largest value only showed as gaps ("Pixel: (  87,    5)").
The plate position is to a hundredth of a mm, and a value that rounds to
zero carries no sign.
"""

from _lumascope.modules.coord_transformations import PlateLocation
from _lumascope.modules.exceptions import AxisStateUnknownError
from ui.shader import cursor_title


def test_the_pixel_and_the_plate_position_are_written_at_their_own_length():
    assert cursor_title((87, 5), PlateLocation(x_mm=-0.5, y_mm=3.0, z_um=None)) == (
        ' | Pixel: (87, 5) | Plate: (-0.50, 3.00) mm'
    )
    assert cursor_title((1203, 1877), PlateLocation(x_mm=-12.34, y_mm=127.76, z_um=None)) == (
        ' | Pixel: (1203, 1877) | Plate: (-12.34, 127.76) mm'
    )


def test_a_plate_position_that_rounds_to_zero_carries_no_sign():
    assert cursor_title((0, 0), PlateLocation(x_mm=-0.001, y_mm=-0.004, z_um=None)) == (
        ' | Pixel: (0, 0) | Plate: (0.00, 0.00) mm'
    )


def test_the_cursor_part_is_gone_off_the_image():
    assert cursor_title(None, None) == ''


def test_a_plate_position_the_api_refuses_shows_the_pixel_alone():
    unknown = AxisStateUnknownError({'X': 'unknown'}, then='read the plate position of the point')
    assert cursor_title((10, 10), unknown) == ' | Pixel: (10, 10)'
