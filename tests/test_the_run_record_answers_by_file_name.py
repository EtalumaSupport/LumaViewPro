# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A run record read from its file answers a frame's row by the frame's name.

The owner is ``ProtocolExecutionRecord`` as ``from_file`` reads it:
``get_data_from_filename`` answers the one row a name has, None for a name
no row or two rows carry, and None for every name of a record with no rows;
``saved_entries`` still answers every row in record order, the rows that
share a reason word in place of a file among them. A lookup costs the same
however long the record is, so loading a run folder takes time in proportion
to its images. A run folder's raw rows take their steps from the run's
protocol, and a row naming a step the protocol lacks is refused as the
protocol refuses it.
"""

import datetime
import pathlib
import time

import pytest

from _lumascope.modules.protocol import StepNotFoundError
from _lumascope.modules.protocol_execution_record import ProtocolExecutionRecord
from _lumascope.modules.protocol_post_processing_helper import ProtocolPostProcessingHelper
from tests.installation_fixtures import shipped_grids
from tests.recorded_run_folders import Still, run_folder

_AT = datetime.datetime(2026, 12, 20, 9, 30, 0, 125000)


def _written(tmp_path: pathlib.Path, rows: list[tuple[str, int, int, int]]) -> pathlib.Path:
    """A run record file with ``rows`` of (file name, step index, scan, frame count), as a run writes it."""
    outfile = tmp_path / ProtocolExecutionRecord.DEFAULT_FILENAME
    record = ProtocolExecutionRecord(protocol_file_loc=tmp_path / 'protocol.tsv', outfile=outfile)
    for name, step_index, scan, frames in rows:
        record.add_step(
            capture_result_file_name=pathlib.Path(name),
            step_name=f'S{step_index}',
            step_index=step_index,
            scan_count=scan,
            timestamp=_AT,
            frame_count=frames,
        )
    return outfile


def _of_size(tmp_path: pathlib.Path, rows: int) -> ProtocolExecutionRecord:
    """A read record of ``rows`` saved frames, written whole in one go: a row a step would take too long."""
    outfile = _written(tmp_path, [])
    stamp = _AT.strftime(ProtocolExecutionRecord.TIMESTAMP_FORMAT)
    with open(outfile, 'a', encoding='utf-8') as fp:
        fp.writelines(f'frame_{n:06d}.tiff\tS0\t0\t{n}\t{stamp}\t1\t0.0\n' for n in range(rows))
    return ProtocolExecutionRecord.from_file(outfile)


def test_every_file_answers_its_own_row_and_a_name_two_rows_share_answers_none(tmp_path):
    read = ProtocolExecutionRecord.from_file(
        _written(
            tmp_path,
            [
                ('A1_BF_0000.tiff', 0, 0, 1),
                ('capture_failed', 1, 0, 0),
                ('A1_BF_0001.tiff', 0, 1, 1),
                ('capture_failed', 1, 1, 0),
            ],
        )
    )

    assert read.get_data_from_filename('A1_BF_0000.tiff') == {
        'Step Index': 0,
        'Scan Count': 0,
        'Timestamp': _AT,
    }
    assert read.get_data_from_filename(pathlib.Path('A1_BF_0001.tiff'))['Scan Count'] == 1
    assert read.get_data_from_filename('capture_failed') is None
    assert read.get_data_from_filename('never_written.tiff') is None
    # Both reason-word rows are still the record's, in record order.
    assert [(e['Filename'], e['Scan Count'], e['No File']) for e in read.saved_entries()] == [
        ('A1_BF_0000.tiff', 0, None),
        ('capture_failed', 0, 'capture_failed'),
        ('A1_BF_0001.tiff', 1, None),
        ('capture_failed', 1, 'capture_failed'),
    ]
    assert read.num_records() == 4


def test_a_record_with_no_rows_answers_none_for_every_name(tmp_path):
    read = ProtocolExecutionRecord.from_file(_written(tmp_path, []))

    assert read.get_data_from_filename('A1_BF_0000.tiff') is None
    assert read.saved_entries() == []
    assert read.num_records() == 0


def _best_of_five(record: ProtocolExecutionRecord, names: list[str]) -> float:
    best = float('inf')
    for _ in range(5):
        start = time.perf_counter()
        for name in names:
            record.get_data_from_filename(name)
        best = min(best, time.perf_counter() - start)
    return best


def test_a_lookup_costs_the_same_however_long_the_record_is(tmp_path):
    """The same 1,000 lookups against 100 times the rows take under 3 times as
    long (a whole-column compare per lookup took about 17 times as long)."""
    (tmp_path / 'small').mkdir()
    (tmp_path / 'large').mkdir()
    small = _of_size(tmp_path / 'small', 1_000)
    large = _of_size(tmp_path / 'large', 100_000)
    names = [f'frame_{n:06d}.tiff' for n in range(1_000)]

    assert large.get_data_from_filename(names[-1])['Scan Count'] == 999
    ratio = _best_of_five(large, names) / _best_of_five(small, names)
    assert ratio < 3, f'1,000 lookups took {ratio:.1f} times as long against 100 times the rows'


def test_a_row_naming_a_step_the_protocol_lacks_is_refused_as_the_protocol_refuses_it(
    sim_scope, tmp_path
):
    folder = run_folder(sim_scope, tmp_path, [Still('A1_BF', 0)])
    with open(folder / 'protocol_record.tsv', 'a', encoding='utf-8') as fp:
        fp.write('A1_GFP_0000.tiff\tA1_GFP\t5\t0\t2026-10-07 12:00:00.000001\t1\t0.0\n')
    run = ProtocolPostProcessingHelper().read_run(folder, shipped_grids())

    assert run.raw_row(pathlib.Path('A1_BF_0000.tiff'))['channel'] == 'BF'
    with pytest.raises(StepNotFoundError) as refused:
        run.raw_row(pathlib.Path('A1_GFP_0000.tiff'))
    assert (refused.value.reason, refused.value.index) == ('no_such_step', 5)
