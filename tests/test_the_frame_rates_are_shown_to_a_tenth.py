# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The status line opens with the camera's and the display's frame rates, each to a tenth.

Whole numbers hid the difference a bench is looking for (4.3 against 4.5
on a Classic camera), and the rate was labelled "Capture", the word on the
Capture button. Engineering mode adds the camera's data rate to the
camera's part.
"""

import ast

from tests.ast_seams import find_def
from ui.shader import frame_rate_title
from ui.ui_helpers import FIGURE_SPACE as FS


def test_the_rates_are_shown_to_a_tenth_for_the_camera_and_the_display():
    # Each rate is padded to the width of 99.9 so the work after it holds still.
    assert frame_rate_title(4.26, 4.31) == f'Camera: {FS}4.3 fps | Display: {FS}4.3 fps'
    assert frame_rate_title(29.7, 30.0) == 'Camera: 29.7 fps | Display: 30.0 fps'


def test_the_cameras_data_rate_is_said_in_the_cameras_part_when_given():
    assert (
        frame_rate_title(29.7, 30.0, megabytes_per_s=123.4)
        == 'Camera: 29.7 fps, 123.4 MB/s | Display: 30.0 fps'
    )


def test_the_status_line_gives_the_data_rate_in_engineering_mode_only():
    update = find_def('ui/shader.py', '_update_status_bar', class_name='ShaderViewer')
    calls = [
        node
        for node in ast.walk(update)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == 'frame_rate_title'
    ]
    assert len(calls) == 1
    rate = next(kw.value for kw in calls[0].keywords if kw.arg == 'megabytes_per_s')
    assert ast.unparse(rate) == (
        'delivered.megabytes_per_s if ctx.session.engineering_mode else None'
    )
