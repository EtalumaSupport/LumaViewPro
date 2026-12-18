# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A run folder's file the system will not open is told in the system's words.

Post-processing reads a run folder's run record, its protocol and its
post-processing record. One the system refuses is refused naming the file
and saying "Permission denied", as every other refusal does, never Python's
``[Errno 13] Permission denied: '<full path>'``; and a post-processing
record that can be neither read nor moved aside says both in those words.
"""

import os
import sys

import pytest

from _lumascope.modules.protocol_post_record import ProtocolPostRecord
from _lumascope.modules.protocol_post_processing_helper import ProtocolPostProcessingHelper
from tests.installation_fixtures import shipped_grids
from tests.test_a_group_whose_frames_cannot_be_used_fails_alone import _z_stacks


def _read_run(folder):
    try:
        ProtocolPostProcessingHelper().read_run(folder, shipped_grids())
    except ValueError as refused:
        return str(refused)
    return 'read it'


def _post_rows(folder):
    run = ProtocolPostProcessingHelper().read_run(folder, shipped_grids())
    try:
        run.post_rows()
    except ValueError as refused:
        return str(refused)
    return 'read it'


def _load_folder(folder):
    return ProtocolPostProcessingHelper().load_folder(path=folder, tiling_grids=shipped_grids())[
        'message'
    ]


def _shut_folder_holding_a_shut_post_record(folder):
    # Neither read nor moved aside: the file has no mode, and the folder
    # holding it may be read but not written.
    _shut_post_record(folder)
    folder.chmod(0o500)


def _shut_post_record(folder):
    record = folder / ProtocolPostRecord.DEFAULT_FILENAME
    record.write_text('not read\n')
    record.chmod(0)


# Each file of the run folder the system will not open: how the folder is
# damaged, the reader a caller asks, and what its refusal must name.
_EACH_FILE = {
    'run record': (lambda f: (f / 'protocol_record.tsv').chmod(0), _read_run, 'protocol_record.tsv'),
    'protocol': (lambda f: (f / 'run.tsv').chmod(0), _read_run, 'protocol file'),
    'post-processing record': (_shut_post_record, _post_rows, 'protocol_post_record.tsv'),
    'post-processing record kept': (
        _shut_folder_holding_a_shut_post_record,
        _load_folder,
        'moved aside (Permission denied)',
    ),
}  # fmt: skip


@pytest.mark.skipif(
    sys.platform == 'win32' or os.geteuid() == 0,
    reason='a file mode binds neither on Windows nor for root',
)
def test_every_file_of_a_run_folder_the_system_will_not_open_is_told_in_its_words(tmp_path):
    misread = []
    for case, (damage, read, names) in _EACH_FILE.items():
        folder = _z_stacks(tmp_path / case.replace(' ', '_'))
        damage(folder)
        try:
            said = read(folder)
        finally:
            folder.chmod(0o700)
            for each in folder.iterdir():
                each.chmod(0o700 if each.is_dir() else 0o600)
        if names not in said or 'Permission denied' not in said or '[Errno' in said:
            misread.append(f'{case}: {said}')

    assert misread == []
