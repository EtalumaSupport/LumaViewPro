# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A save path is a Path whether or not the name collided.

`generate_image_save_path` is annotated to return a Path, and does on a
fresh name. On a collision in 'increment' mode it handed back whatever the
collision helper returned, which was a str -- so a caller's `.name` or `/`
worked on the first capture of a session and failed on the second.
"""

import pathlib

import pytest
from tests.stock_channels import LED0


@pytest.mark.parametrize('output_format', ['TIFF', 'OME-TIFF', 'JPG'])
def test_increment_collision_returns_a_path(tmp_path, output_format):
    from _lumascope.modules.image_save import generate_image_save_path

    kwargs = {
        'save_folder': tmp_path,
        'file_root': 'live_',
        'append': f'A1_{LED0}',
        'tail_id_mode': 'increment',
        'output_format': output_format,
    }
    first = generate_image_save_path(**kwargs)
    first.write_bytes(b'')
    second = generate_image_save_path(**kwargs)

    assert isinstance(second, pathlib.Path), type(second)
    assert second.parent == tmp_path
    assert second.name.startswith(f'live_A1_{LED0}_000002')


def test_next_save_path_returns_a_path(tmp_path):
    from _lumascope.modules.image_save import get_next_save_path

    nxt = get_next_save_path(tmp_path / f'live_A1_{LED0}_000001.ome.tiff')

    assert nxt == tmp_path / f'live_A1_{LED0}_000002.ome.tiff'


def test_a_dotted_name_steps_its_own_number_and_keeps_its_extension(tmp_path):
    # A dot inside the name is the name's: only the format's suffix is the
    # extension, as image_utils.name_without_format reads it.
    from _lumascope.modules.image_save import get_next_save_path

    assert get_next_save_path(tmp_path / 'B2_2.5x_BF_000001.tiff') == (
        tmp_path / 'B2_2.5x_BF_000002.tiff'
    )
    assert get_next_save_path(tmp_path / 'B2_2.5x_BF_000001.ome.tiff') == (
        tmp_path / 'B2_2.5x_BF_000002.ome.tiff'
    )
