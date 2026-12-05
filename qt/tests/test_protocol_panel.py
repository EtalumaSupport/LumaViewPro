# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Protocol panel: edits, file, z-stack and runs go through the session and are drawn back from it.

One pass over a simulated LS850 in an installation of its own, the panel
worked offscreen by ``protocol_panel_drive`` in a process of its own (the API
must be imported from the installation's folder). Its live view is a
recorder, so what is pinned is what the session built, saved, ran and
refused, and what the panel drew from it, never pixels on a screen.
"""

import json
import os
import subprocess
import sys

import pytest

from qt.testing import make_installation

pytestmark = pytest.mark.slow

REPORT_MARK = 'PROTOCOL_PANEL_REPORT '


def _drive(installation) -> dict:
    environment = dict(os.environ)
    environment.pop('PYTHONPATH', None)
    done = subprocess.run(
        [
            sys.executable,
            '-m',
            'qt.tests.protocol_panel_drive',
            str(installation.root),
            str(installation.root),
        ],
        cwd=installation.root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    line = next(line for line in done.stdout.splitlines() if line.startswith(REPORT_MARK))
    return json.loads(line[len(REPORT_MARK) :])


def test_the_protocol_panel_edits_saves_runs_and_stops_through_the_session():
    """Add is refused with no channel acquiring and adds with BF; a refused duration and z-stack step are
    reported and the boxes show what is stored; Save writes the file and remembers it; Run One Scan saves a
    frame per step, holds them on the live view and shows its outcome; Apply Z-Stacking stacks each step;
    Run Full Protocol counts its scans down and its Stop aborts it; Load and New replace the protocol.
    """
    installation = make_installation(prefix='lvp_qt_protocol_test_')
    try:
        report = _drive(installation)
        titles = [outcome['title'] for outcome in report['outcomes']]

        # The start opens the remembered (template, empty) protocol.
        assert report['started_settled']
        assert report['file_after_start'] == 'new_default_protocol.tsv'
        assert report['steps_after_start'] == 0

        # Add: refused with no channel acquiring, then two BF steps, the pointer on the last.
        assert [o['title'] for o in report['add_refused']] == ['No Channel Set to Acquire']
        assert report['steps_after_add'] == 2
        assert report['table_rows'] == 2
        assert report['pointer_after_add'] == 1
        assert report['pointer_after_prev'] == 0
        # A person's go-to opens the channel panel, as Kivy's (P41).
        assert report['channel_panel_opened_by_prev']
        assert report['label_after_rename'] == 'first_well'

        # The schedule: the period taken in minutes; a duration that is no number refused and put back.
        assert report['period_s'] == 3.0
        assert [o['title'] for o in report['duration_refused']] == ['Protocol Refused']
        assert report['duration_box_after_refusal'] == '48.0'
        assert report['duration_s'] == 7.2

        # Save: the file, its name on the panel, and the next start's protocol.
        assert report['saved_exists']
        assert report['file_after_save'] == 'qt_protocol.tsv'
        assert report['remembered_after_save'].endswith('capture/qt_protocol.tsv')

        # Run One Scan: its button is its Abort while live, the rest locked; a file and a held frame per step.
        assert report['scan_went_live']
        assert report['scan_text_while_live'].startswith('Abort One Scan')
        assert report['editing_locked_while_live']
        assert not report['protocol_button_while_scan']
        assert report['scan_outcome'].startswith('Run One Scan: Protocol Complete')
        assert report['scan_text_after'] == 'Run One Scan'
        assert len(report['scan_files']) == 2
        assert report['held_frames'] and all(
            held['channel'] == 'BF' for held in report['held_frames']
        )

        # The z-stack: 20 um at 10 um is 3 slices; a negative step refused and the stored 10 shown.
        assert report['zstack_slices'] == '3'
        assert [o['title'] for o in report['zstack_negative_refused']] == ['Value Out of Range']
        assert report['zstack_step_box_after_refusal'] == '10'
        assert report['steps_after_zstacking'] == 6
        assert report['unsaved_after_zstacking'].endswith('(unsaved changes)')

        # Run Full Protocol: the scans counted down, the wait to the next one, then its Stop aborts it.
        assert report['protocol_went_live']
        assert report['protocol_text_while_live'].startswith('2 scans remaining')
        assert 'Next scan in' in report['protocol_text_between_scans']
        assert report['protocol_stopped']
        assert report['protocol_outcome'].startswith('Run Full Protocol: Stopped')

        # Load brings the saved two steps back; New builds one BF step per well of the 96-well plate.
        assert report['steps_after_load'] == 2
        assert report['file_after_load'] == 'qt_protocol.tsv'
        assert report['steps_after_new'] == 96
        assert report['table_rows_after_new'] == 96
        assert report['file_after_new'] == '(new protocol, not saved)'

        # Nothing was refused but what the pass asked to be.
        assert sorted(titles) == sorted(
            ['No Channel Set to Acquire', 'Protocol Refused', 'Value Out of Range']
        ), report['outcomes']
        assert installation.errors_log().count('[ERROR]') == 0, installation.errors_log()[-4000:]
    finally:
        installation.remove()
