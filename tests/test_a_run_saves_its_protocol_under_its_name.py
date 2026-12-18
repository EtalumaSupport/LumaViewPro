# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A run saves its protocol in its folder under the protocol's file's name.

A run of a protocol loaded from or saved to a file is named for that file,
whoever starts it: the name was once each caller's to pass, and only the
GUIs passed the file's, so a script or REST client that loaded
``plate1.tsv`` and ran it found ``protocol.tsv`` or ``scan.tsv`` in its run
folder. A protocol with no file is named by what it is: ``unsaved_protocol``
for one a person built, the run's kind for one the API builds itself. A
name ending in ``.tsv`` in any case is kept as it is; ``.tsv`` is added to
one without it.
"""

from __future__ import annotations

from tests.test_composite_run_e2e import headless_settings, open_composite_session
from tests.test_the_session_hosts_the_plugins import _one_scan_protocol

WAIT_S = 60


def _saved_files(runs):
    """The protocol files saved in each run folder under ``runs``: every
    ``.tsv`` but the run's own records."""
    records = {'protocol_record.tsv', 'protocol_post_record.tsv'}
    saved = (p for p in runs.glob('*/*') if p.name.lower().endswith('.tsv'))
    return sorted(p.name for p in saved if p.name not in records)


def _run_each(tmp_path, file_name):
    """Save a one-scan protocol as ``file_name`` (None: never saved), load it,
    and run it as a scan and as a protocol, each into its own parent folder;
    the protocol files each run saved."""
    saved = {}
    with open_composite_session(headless_settings(tmp_path)) as (session, runner):
        if file_name is None:
            protocol = _one_scan_protocol()
        else:
            path = session.save_protocol(_one_scan_protocol(), tmp_path / file_name)
            protocol = session.load_protocol(path)
        for kind, start in (
            ('scan', runner.start_single_scan),
            ('protocol', runner.start_protocol),
        ):
            runs = tmp_path / kind
            _completed_and_written(
                start(protocol=protocol, parent_dir=str(runs), enable_image_saving=False)
            )
            saved[kind] = _saved_files(runs)
    return saved


def _completed_and_written(run):
    """Wait for ``run`` to complete and for its files to be written.

    A run's result comes once it lets go of the scope; its files are written
    after that, and the next run is refused until they are.
    """
    outcome = run.result(timeout=WAIT_S)
    assert outcome.status == 'completed', outcome
    run.files.result(timeout=WAIT_S)


def test_a_loaded_protocol_runs_under_its_files_name(tmp_path):
    assert _run_each(tmp_path, 'plate1.tsv') == {'scan': ['plate1.tsv'], 'protocol': ['plate1.tsv']}


def test_a_name_ending_in_tsv_in_any_case_is_kept(tmp_path):
    assert _run_each(tmp_path, 'plate1.TSV') == {'scan': ['plate1.TSV'], 'protocol': ['plate1.TSV']}


def test_a_protocol_with_no_file_runs_as_unsaved_protocol(tmp_path):
    assert _run_each(tmp_path, None) == {
        'scan': ['unsaved_protocol.tsv'],
        'protocol': ['unsaved_protocol.tsv'],
    }


def test_a_run_the_api_builds_is_named_for_its_kind(tmp_path):
    settings = headless_settings(tmp_path)
    settings['zstack'] = {'step_size_um': 2, 'range_um': 4, 'position': 'center'}
    with open_composite_session(settings) as (_session, runner):
        _completed_and_written(
            runner.start_zstack(
                'BF', parent_dir=str(tmp_path / 'zstack'), enable_image_saving=False
            )
        )
        _completed_and_written(runner.start_composite(parent_dir=str(tmp_path / 'composite')))
    assert _saved_files(tmp_path / 'composite') == ['composite.tsv']
    assert _saved_files(tmp_path / 'zstack') == ['zstack.tsv']
