# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Support-bundle video receipts: what a future bundle can PROVE.

The customer's truncated-recordings defect arrived via a support bundle
that carried no video artifacts at all -- no manifest, no frame census,
no execution record -- so the truncation was invisible until the
customer described it. These tests pin the receipts step: every recent
recording folder yields its manifests, a frames inventory whose
count/min/max expose truncation and gaps, and the owning run's
execution record, with no pixel data shipped.
"""

import json
import os
import time

import pytest

from _lumascope.modules import recording_frames
from _lumascope.modules.image_mode import OutputFormat
from _lumascope.modules.protocol_execution_record import ProtocolExecutionRecord
from _lumascope.modules.tech_support_report import (
    TechSupportReport,
    find_execution_record,
    search_folder,
    video_recording_inventory,
)
from _lumascope.modules.video_recording import MANIFEST_FILENAME
from tests.installation_fixtures import process_logs_at
from tests.stock_channels import LED1


def _make_protocol_recording(
    run_root, well='A1', color='BF', scan=0, frame_numbers=range(5), manifest=True
):
    step_name = f'{well}_{color}_{scan:04}_video'
    rec = run_root / color / step_name
    rec.mkdir(parents=True)
    template = recording_frames.protocol_frame_filename_template(step_name, OutputFormat.TIFF)
    for n in frame_numbers:
        (rec / template.format(n=n)).write_bytes(b'x' * 10)
    if manifest:
        (rec / MANIFEST_FILENAME).write_text('{}')
    return rec


def _make_manual_recording(manual_root, ts='20260810_120000', frames=3):
    rec = manual_root / f'Video_{ts}'
    rec.mkdir(parents=True)
    template = recording_frames.manual_frame_filename_template(OutputFormat.TIFF)
    for n in range(frames):
        (rec / template.format(n=n, ts=ts)).write_bytes(b'x' * 10)
    (rec / MANIFEST_FILENAME).write_text('{}')
    return rec


def test_finds_protocol_manual_and_manifestless_recordings(tmp_path):
    run = tmp_path / 'run_A'
    with_manifest = _make_protocol_recording(run, color='BF')
    manifestless = _make_protocol_recording(run, color=LED1, manifest=False)
    manual = _make_manual_recording(tmp_path / 'Manual')
    (tmp_path / 'unrelated').mkdir()

    found = search_folder(tmp_path).recordings

    assert with_manifest in found
    assert manifestless in found, 'a manifest-lost folder is exactly the interesting case'
    assert manual in found
    assert tmp_path / 'unrelated' not in found


def test_newest_first(tmp_path):
    run = tmp_path / 'run_A'
    old = _make_protocol_recording(run, well='A1')
    new = _make_protocol_recording(run, well='B2')
    past = time.time() - 1000
    os.utime(old, (past, past))

    found = search_folder(tmp_path).recordings

    assert found == (new, old)


def test_inventory_exposes_truncation_and_gaps(tmp_path):
    run = tmp_path / 'run_A'
    rec = _make_protocol_recording(run, frame_numbers=[0, 1, 3, 4])
    (rec / 'clip.mp4').write_bytes(b'm' * 44)
    (rec / 'notes.txt').write_text('x')

    inventory = video_recording_inventory(rec)

    assert inventory['frame_count'] == 4
    assert (inventory['frame_number_min'], inventory['frame_number_max']) == (0, 4)
    assert inventory['frame_count'] < inventory['frame_number_max'] + 1, (
        'count below the number span is how a gap shows in the receipt'
    )
    assert inventory['frame_total_bytes'] == 40
    assert inventory['manifests'] == [MANIFEST_FILENAME]
    assert inventory['mp4s'] == [{'name': 'clip.mp4', 'bytes': 44}]
    assert inventory['other_file_count'] == 1


def _receipts(session, capture, tmp_path):
    """The receipts step's index text and metadata rows over ``capture``."""
    session.set_live_folder(str(capture))
    report = TechSupportReport(session)
    out = tmp_path / 'bundle'
    out.mkdir()
    report._step_captures(out)
    index = out / 'video_receipts' / '_index.txt'
    return index.read_text() if index.exists() else '', report._meta.get('video_receipts', [])


def test_an_mp4_recording_is_described_by_its_mp4s_never_as_no_frames(sim_session, tmp_path):
    """Finished with its manifest, still being written without one, and its MP4 moved away."""
    manual = tmp_path / 'capture' / 'Manual'
    manual.mkdir(parents=True)
    (manual / 'Video_2026-12-22_10.00.00.mp4').write_bytes(b'm' * 44)
    (manual / 'Video_2026-12-22_10.00.00_manifest.json').write_text('{}')
    (manual / 'Video_2026-12-22_11.00.00.mp4').write_bytes(b'm' * 7)
    (manual / 'Video_2026-12-22_09.00.00_manifest.json').write_text('{}')

    index, rows = _receipts(sim_session, tmp_path / 'capture', tmp_path)

    assert 'Frames:' not in index, index
    assert 'Video_2026-12-22_10.00.00.mp4 (44 bytes)' in index
    assert 'Video_2026-12-22_11.00.00.mp4 (7 bytes)' in index
    assert 'Video_2026-12-22_09.00.00.mp4: its manifest is here, the MP4 is not' in index
    assert [(row['folder'], row['frame_count']) for row in rows] == [('Manual', None)]


def test_an_mp4_with_no_manifest_is_a_recording_and_a_built_video_is_not(sim_session, tmp_path):
    capture = tmp_path / 'capture'
    (capture / 'Manual').mkdir(parents=True)
    (capture / 'Manual' / 'Video_2026-12-22_11.00.00.mp4').write_bytes(b'm')
    (capture / 'run_A' / 'BF').mkdir(parents=True)
    (capture / 'run_A' / 'BF' / 'A1_BF_0000_video.mp4').write_bytes(b'm')

    index, rows = _receipts(sim_session, capture, tmp_path)

    assert [(row['folder'], row['frame_count']) for row in rows] == [('Manual', None)]
    assert 'Frames:' not in index


def test_a_frames_recording_with_none_left_still_says_no_frames(sim_session, tmp_path):
    """Its frames deleted, and a video built from them left behind: a real loss, said as one."""
    rec = _make_protocol_recording(tmp_path / 'capture' / 'run_A', frame_numbers=())
    (rec / f'{rec.name}.mp4').write_bytes(b'm')

    index, rows = _receipts(sim_session, tmp_path / 'capture', tmp_path)

    assert 'Frames:    0 (' in index
    assert [row['frame_count'] for row in rows] == [0]


def test_a_receipt_that_failed_is_listed_as_failed(sim_session, tmp_path, monkeypatch):
    # a stand-in by design: a drive that fails a read, which the simulator
    # cannot produce.
    from _lumascope.modules import tech_support_report

    rec = _make_protocol_recording(tmp_path / 'capture' / 'run_A')

    def _fails(path):
        raise OSError('the drive did not answer')

    monkeypatch.setattr(tech_support_report, 'video_recording_inventory', _fails)
    index, _rows = _receipts(sim_session, tmp_path / 'capture', tmp_path)
    assert rec.name in index and 'Receipt failed: the drive did not answer' in index


def test_a_folder_gone_during_the_search_leaves_the_rest_in_a_saved_bundle(
    sim_session_on_its_own_installation, tmp_path, monkeypatch
):
    """A run writing beside Zip Logs Only moves and removes folders under the walk."""
    import shutil
    import zipfile

    session = sim_session_on_its_own_installation
    process_logs_at(monkeypatch, tmp_path / 'process')
    capture = tmp_path / 'capture'
    gone = _make_protocol_recording(capture / 'run_A', well='A1')
    kept = _make_protocol_recording(capture / 'run_A', well='B2')
    named_as_one = recording_frames.is_video_recording_dir_name

    def _removes_it(name):
        if name == gone.name:
            shutil.rmtree(gone, ignore_errors=True)
        return named_as_one(name)

    monkeypatch.setattr(recording_frames, 'is_video_recording_dir_name', _removes_it)
    session.set_live_folder(str(capture))

    saved = session.make_logs_zip(output_dir=tmp_path / 'out')

    index = zipfile.ZipFile(saved.path).read('video_receipts/_index.txt').decode()
    assert kept.name in index and gone.name not in index


@pytest.mark.skipif(os.name == 'nt', reason='a link needs a privilege on Windows')
def test_a_linked_recording_folder_is_listed(tmp_path):
    elsewhere = _make_protocol_recording(tmp_path / 'elsewhere')
    capture = tmp_path / 'capture'
    capture.mkdir()
    linked = capture / 'linked'
    linked.symlink_to(elsewhere, target_is_directory=True)

    assert search_folder(capture).recordings == (linked,)


def test_execution_record_found_walking_up_and_absent_for_manual(tmp_path):
    run = tmp_path / 'run_A'
    rec = _make_protocol_recording(run)
    record_path = run / ProtocolExecutionRecord.DEFAULT_FILENAME
    record_path.write_text('rows')
    manual = _make_manual_recording(tmp_path / 'Manual')

    assert find_execution_record(rec) == record_path
    assert find_execution_record(manual) is None


def test_step_writes_receipt_bundles(sim_session, tmp_path):
    capture = tmp_path / 'capture'
    run = capture / 'run_A'
    rec = _make_protocol_recording(run)
    (run / ProtocolExecutionRecord.DEFAULT_FILENAME).write_text('rows')
    sim_session.set_live_folder(str(capture))
    report = TechSupportReport(sim_session)
    out = tmp_path / 'bundle'
    out.mkdir()

    report._step_captures(out)

    receipts = out / 'video_receipts'
    bundle = receipts / f'01_{rec.name}'
    inventory = json.loads((bundle / 'inventory.json').read_text())
    assert inventory['frame_count'] == 5
    assert (bundle / MANIFEST_FILENAME).is_file()
    assert (bundle / ProtocolExecutionRecord.DEFAULT_FILENAME).is_file()
    assert (receipts / '_index.txt').is_file()
    assert report._meta['video_receipts'] == [
        {
            'folder': rec.name,
            'frame_count': 5,
            'manifest_count': 1,
            'has_execution_record': True,
        }
    ]
    frame_copies = [p for p in bundle.iterdir() if recording_frames.is_video_frame(p.name)]
    assert frame_copies == [], 'receipts must not ship pixel data'


def test_step_records_none_found(sim_session, tmp_path):
    capture = tmp_path / 'capture'
    capture.mkdir()
    sim_session.set_live_folder(str(capture))
    report = TechSupportReport(sim_session)
    out = tmp_path / 'bundle'
    out.mkdir()

    report._step_captures(out)

    assert (out / 'video_receipts' / 'none_found.txt').is_file()


def test_logs_only_bundle_carries_video_receipts(
    sim_session_on_its_own_installation, tmp_path, monkeypatch
):
    """A video complaint usually arrives via the quick 'zip logs' bundle,
    not the full report -- the receipts must ride BOTH."""
    import zipfile

    session = sim_session_on_its_own_installation
    capture = tmp_path / 'capture'
    rec = _make_protocol_recording(capture / 'run_A')
    logs = process_logs_at(monkeypatch, tmp_path / 'process')
    (logs / 'lumaviewpro.log').write_text('log line\n')
    session.set_live_folder(str(capture))
    report = TechSupportReport(session)

    zip_path = report.generate_logs_only(output_dir=tmp_path / 'out')

    assert zip_path is not None
    names = zipfile.ZipFile(zip_path).namelist()
    assert any(f'video_receipts/01_{rec.name}/inventory.json' in n for n in names)
    assert any('lumaviewpro.log' in n for n in names)
