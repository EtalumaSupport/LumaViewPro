# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A post-processing record holds one row per output file, found by its path.

The owner is ``ProtocolPostRecord``: an output built again replaces its row,
which then stands last, as the file is rewritten; a file whose rows repeat a
path cannot be read, so the loader moves it aside as it moves any unreadable
record; and recording an output costs the same however many rows the record
already holds, so a build of thousands of outputs records each in constant
time.
"""

import datetime
import pathlib
import time

import pytest

from _lumascope.modules import post_derivation
from _lumascope.modules.common_utils import PostFunction
from _lumascope.modules.protocol_post_record import ProtocolPostRecord

_STITCHED = post_derivation.Step(PostFunction.STITCHED, (('mode', 'quality'),)).text()


def _record_output(record: ProtocolPostRecord, root: pathlib.Path, name: str, scan: int = 0):
    record.add_record(
        root_path=root,
        file_path=pathlib.Path(f'{name}.tiff'),
        timestamp=datetime.datetime(2026, 12, 20, 9, 30, 0),
        name=name,
        label='',
        scan_count=scan,
        x=1.0,
        y=2.0,
        z=3.0,
        z_slice=-1,
        well='A1',
        color='BF',
        objective='10x',
        tile_group_id=-1,
        tile='',
        custom_step=False,
        channel_group_id=-1,
        derivation=_STITCHED,
    )


def _record_file_of(folder: pathlib.Path, names: list[str]) -> pathlib.Path:
    """A record file whose rows are one output each, for ``names`` in order, written in one go."""
    record_loc = folder / ProtocolPostRecord.DEFAULT_FILENAME
    _record_output(ProtocolPostRecord(file_loc=record_loc), folder, 'template')
    header, row = record_loc.read_text(encoding='utf-8').rsplit('\n', 2)[:2]
    _, rest = row.split('\t', 1)
    record_loc.write_text(
        header + '\n' + ''.join(f'{name}.tiff\t{rest}\n' for name in names), encoding='utf-8'
    )
    return record_loc


def test_an_output_built_again_replaces_its_row_which_then_stands_last(tmp_path):
    record_loc = tmp_path / ProtocolPostRecord.DEFAULT_FILENAME
    record = ProtocolPostRecord(file_loc=record_loc)
    for name in ('a', 'b', 'c'):
        _record_output(record, tmp_path, name)

    _record_output(record, tmp_path, 'b', scan=7)
    in_memory = record.records()
    record.complete()
    read = ProtocolPostRecord.read_rows(record_loc)

    for rows in (in_memory, read):
        assert [(str(row['Filepath']), row['Scan Count']) for _, row in rows.iterrows()] == [
            ('a.tiff', 0),
            ('c.tiff', 0),
            ('b.tiff', 7),
        ]
    assert ProtocolPostRecord.from_file(record_loc).file_exists_in_records(pathlib.Path('b.tiff'))


def test_a_file_whose_rows_repeat_a_path_cannot_be_read(tmp_path):
    record_loc = _record_file_of(tmp_path, ['a', 'b', 'a'])

    with pytest.raises(ValueError, match=r'a\.tiff more than once'):
        ProtocolPostRecord.from_file(record_loc)


def _adds_take(record: ProtocolPostRecord, root: pathlib.Path, adds: range) -> float:
    start = time.perf_counter()
    for n in adds:
        _record_output(record, root, f'new_{n:05d}')
    return time.perf_counter() - start


@pytest.mark.slow
def test_recording_an_output_costs_the_same_however_many_rows_the_record_holds(tmp_path):
    """100 adds to a record already holding 20,000 rows take under 3 times as
    long as 100 adds to an empty one (a scan of every row per add took far
    longer).

    Five rounds of each, taken in turn, and the quickest of each compared: a
    busy host can only slow a round, so the quickest is nearest the cost."""
    (tmp_path / 'empty').mkdir()
    (tmp_path / 'full').mkdir()
    empty = ProtocolPostRecord(file_loc=tmp_path / 'empty' / ProtocolPostRecord.DEFAULT_FILENAME)
    full = ProtocolPostRecord.from_file(
        _record_file_of(tmp_path / 'full', [f'old_{n:05d}' for n in range(20_000)])
    )

    beside_many, alone = [], []
    for first in range(0, 500, 100):
        adds = range(first, first + 100)
        beside_many.append(_adds_take(full, tmp_path / 'full', adds))
        alone.append(_adds_take(empty, tmp_path / 'empty', adds))
    ratio = min(beside_many) / min(alone)

    assert ratio < 3, f'100 adds took {ratio:.1f} times as long beside 20,000 rows'
    assert len(full.records()) == 20_500
