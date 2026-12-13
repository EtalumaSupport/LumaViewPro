# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The firmware tool's bring-up refuses what it cannot finish before it
touches a board (`tools.firmware_tools.bring_up`)."""

import pytest

from _lumascope.drivers.exceptions import FirmwareUpdateFailedError
from tools import firmware_tools


class _Untouched:
    """A backend that fails the test on any listing or open: a stand-in by
    design, the claim being that nothing reaches a port."""

    def comports(self):
        raise AssertionError('a port was listed')

    def open(self, **kwargs):
        raise AssertionError('a port was opened')

    def open_file_transport(self, port):
        raise AssertionError('a port was opened')


def test_a_unit_folder_without_its_unit_file_is_refused_before_any_board_is_touched(tmp_path):
    (tmp_path / 'unit').mkdir()
    (tmp_path / 'unit' / 'motorconfig.json').write_text('{}')
    said = []

    with pytest.raises(FirmwareUpdateFailedError) as told:
        firmware_tools.bring_up(
            _Untouched(),
            tmp_path / 'unit',
            tmp_path / 'erase.uf2',
            tmp_path / 'runtime.uf2',
            tmp_path / 'b',
            said.append,
        )

    assert told.value.reason == 'no_unit_file'
    assert said == []
    assert not (tmp_path / 'b').exists()
