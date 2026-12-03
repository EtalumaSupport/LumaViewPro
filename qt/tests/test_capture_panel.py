# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Capture panel: each button is a request to the session, drawn back from the API's answer.

One pass over a simulated LS850 in an installation of its own, the panel
pressed offscreen by ``capture_panel_drive`` in a process of its own (the
API must be imported from the installation's folder). Its live view is a
recorder, so what is pinned is what the panel hands the live view and what
the API saved and refused, never pixels on a screen.
"""

import json
import os
import subprocess
import sys

import pytest

from qt.testing import make_installation

pytestmark = pytest.mark.slow

REPORT_MARK = 'CAPTURE_PANEL_REPORT '


def _drive(installation) -> dict:
    environment = dict(os.environ)
    environment.pop('PYTHONPATH', None)
    done = subprocess.run(
        [
            sys.executable,
            '-m',
            'qt.tests.capture_panel_drive',
            str(installation.root),
            str(installation.root / 'capture_panel.png'),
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


def test_the_capture_panels_buttons_save_record_focus_and_compose_through_the_session():
    """Capture saves a still of the shown channel and holds it; Record starts and its Stop ends a recording;
    Autofocus runs once and is drawn back; Composite is refused by the engine with too few channels and
    runs with two; a refused save folder is reported and the stored folder stays shown.
    """
    installation = make_installation(prefix='lvp_qt_capture_test_')
    try:
        report = _drive(installation)

        # The still: one file, named for the shown channel, held for capture_shown_s in its colour.
        assert report['still_files'] == ['Manual/live_D6_BF_000001.tiff']
        assert report['held'][0]['channel'] == 'BF'
        assert report['held'][0]['seconds'] == 2.0
        assert report['last_save_folder'].endswith('capture/Manual')

        # The recording: drawn as its Stop while it records, as Record once it has ended, its file written.
        assert report['recording_started'] and report['record_checked_while_recording']
        assert report['record_text_while_recording'].startswith('Stop (')
        assert report['stop_lit_while_recording']
        assert report['recording_ended'] and report['record_text_after'] == 'Record'
        assert len(report['recording_files']) == 1

        # The autofocus: Focusing... while its run is live, Autofocus once it has completed.
        assert report['autofocus_text_while_live'] == 'Focusing...'
        assert report['autofocus_text_after'] == 'Autofocus'
        assert 'RunStatus.COMPLETED' in report['autofocus_outcome']

        # The composite with no channel set to acquire: the engine's refusal, shown once, as the person's answer.
        assert [o['title'] for o in report['composite_refusal']] == ['Not Enough Channels']
        assert report['composite_refusal'][0]['solicited']
        assert not report['composite_run_after_refusal']

        # The composite with two channels: its Stop while live, each frame held briefly in its channel,
        # then the merge held as the colour image it is.
        assert report['composite_text_while_live'] == 'Stop Composite'
        assert report['composite_text_after'] == 'Composite'
        assert 'RunStatus.COMPLETED' in report['composite_outcome']
        held = report['composite_held']
        assert [(h['channel'], h['seconds']) for h in held[:2]] == [('BF', 1.0), ('Ex488', 1.0)]
        assert held[2]['channel'] is None and held[2]['shape'][2] == 3 and held[2]['seconds'] == 2.0
        assert any('/Composite/' in f for f in report['composite_files'])

        # The refused folder: reported, and the folder shown is the stored one.
        assert report['outcomes'][-1]['title'] == 'Value Out of Range'
        assert report['folder_shown'] == str(installation.live_folder)

        assert report['fits'] == 1
        errors = [
            line
            for line in installation.errors_log().splitlines()
            if '[ERROR]' in line or '[CRITICAL]' in line
        ]
        assert errors == []
    finally:
        installation.remove()
