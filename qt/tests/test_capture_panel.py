# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Capture panel: each button is a request to the session, drawn back from the API's answer.

One pass over a simulated LS850 in an installation of its own, the panel
pressed offscreen by ``capture_panel_drive`` in a process of its own (the
API must be imported from the installation's folder). Its live view is a
recorder, so what is pinned is what the panel hands the live view and what
the API saved and refused, never pixels on a screen.
"""

import pathlib

import pytest

from qt.testing import drive_report, make_installation

pytestmark = pytest.mark.slow

REPORT_MARK = 'CAPTURE_PANEL_REPORT '


def _drive(installation) -> dict:
    done = installation.run_drive(
        'capture_panel_drive', str(installation.root), str(installation.root / 'capture_panel.png')
    )
    return drive_report(done, REPORT_MARK)


def test_the_capture_panels_buttons_save_record_focus_and_compose_through_the_session():
    """Capture saves a still of the shown channel and holds it, and with the crosshairs drawn saves its marked
    copy beside it, as with the bullseye map drawn; Record starts and its Stop ends a recording;
    Objective Control's Autofocus runs once and is drawn back; Composite is refused by the engine with too
    few channels and runs with two; a refused save folder is reported and the stored folder kept; Open Last Save Folder opens the live folder before a save and the save's folder after, and reports the API's refusal of one gone; Freeze
    holds the picture and lets it go; the zoom keys fit, show 1:1 and step the zoom; the row is Kivy's icons in Kivy's order, with Kivy's tooltips.
    """
    installation = make_installation(prefix='lvp_qt_capture_test_')
    try:
        report = _drive(installation)

        # Open Last Save Folder opens the folder the session names (folder_to_open): the
        # live folder before anything is saved, the last save's folder after.
        assert report['opened_before_a_save'] == report['folder_to_open_before_a_save']
        assert report['opened_before_a_save'] == str(installation.live_folder.resolve())
        assert report['opened_after_a_save'] == report['folder_to_open_after_a_save']
        assert report['opened_after_a_save'] == str(
            pathlib.Path(report['last_save_folder']).resolve()
        )

        # The still: one file, named for the shown channel, held for capture_shown_s in its color,
        # named on the status line as Kivy's.
        assert report['still_files'] == ['Manual/live_D6_BF_000001.tiff']
        assert report['held'][0]['channel'] == 'BF'
        assert report['held'][0]['seconds'] == 2.0
        assert report['held'][0]['label'] == 'the captured still'
        assert report['last_save_folder'].endswith('capture/Manual')
        # With the crosshairs drawn, the next still is saved with its marked copy, as Kivy's is.
        assert report['crosshair_still_files'] == [
            'Manual/live_D6_BF_000001.tiff',
            'Manual/live_D6_BF_000002.tiff',
            'Manual/live_D6_BF_000002_overlay.tiff',
        ]
        # With the bullseye map drawn, the same.
        assert report['crosshair_still_ended']
        assert report['bullseye_still_files'][-2:] == [
            'Manual/live_D6_BF_000003.tiff',
            'Manual/live_D6_BF_000003_overlay.tiff',
        ]

        # The recording: drawn as its Stop while it records, as Record once it has ended, its file written.
        assert report['recording_started'] and report['record_checked_while_recording']
        assert report['stop_lit_while_recording']
        assert report['recording_ended'] and not report['record_checked_after']
        assert len(report['recording_files']) == 1
        # STOP alone is live behind a question that holds the window: Freeze
        # is not pressed, and STOP's press ends the recording under it.
        assert report['behind_a_question'] == {
            'freeze_unchanged': True,
            'presses': ['STOP'],
            'question_open': True,
            'recording_ended_by_stop': True,
        }

        # Objective Control's autofocus: Focusing... while its run is live, Autofocus once it has completed.
        assert report['autofocus_text_while_live'] == 'Focusing...'
        assert report['autofocus_text_after'] == 'Autofocus'
        assert 'RunStatus.COMPLETED' in report['autofocus_outcome']

        # The composite with no channel set to acquire: the engine's refusal, shown once, as the person's answer.
        assert [o['title'] for o in report['composite_refusal']] == ['Not Enough Channels']
        assert report['composite_refusal'][0]['solicited']
        assert not report['composite_run_after_refusal']

        # The composite with two channels: on while live, each frame held briefly in its channel,
        # then the merge held as the color image it is.
        assert report['composite_live'] and not report['composite_checked_after']
        assert 'RunStatus.COMPLETED' in report['composite_outcome']
        held = report['composite_held']
        assert [(h['channel'], h['seconds'], h['label']) for h in held[:2]] == [
            ('BF', 1.0, None),
            ('Ex488', 1.0, None),
        ]
        assert held[2]['channel'] is None and held[2]['shape'][2] == 3 and held[2]['seconds'] == 2.0
        assert held[2]['label'] == 'the composite'
        assert any('/Composite/' in f for f in report['composite_files'])

        # The refused folder, a path no file system can name, chosen through the
        # panel's button: reported once, as the person's request, as the wrong
        # kind of value; the press recorded; and the stored folder kept.
        refused = report['folder_refused']
        assert [(o['category'], o['title']) for o in refused['outcomes']] == [
            ('UI:FOLDER_CHOOSE', 'Wrong Kind of Value')
        ]
        assert refused['records'] == ['FOLDER_CHOOSE_OPEN', 'FOLDER_CHOOSE']
        assert report['folder_stored'] == str(installation.live_folder)

        # Open Last Save Folder with the saves' folder gone (a drive unplugged since
        # the save): refused by the API, reported once as the person's request under
        # the refusal's own title, and nothing handed to the desktop.
        gone = report['open_folder_gone']
        assert [(o['category'], o['title']) for o in gone['outcomes']] == [
            ('UI:OPEN_SAVE_FOLDER', 'Save Location Unusable')
        ]
        assert gone['opened'] == []

        # Kivy's camera row: its order, its words, a 30 dp gap before STOP; Autofocus is not on it.
        assert report['row'] == [
            'open_folder',
            'choose_folder',
            'freeze',
            'capture',
            'composite',
            'record',
            'fit',
            'one_to_one',
            'stop',
        ]
        tooltips = {name: b['tooltip'] for name, b in report['buttons'].items()}
        assert tooltips['open_folder'] == 'Open Last Save Folder'
        assert tooltips['choose_folder'] == 'Set destination folder for image & video files'
        assert tooltips['freeze'] == 'Freeze live image'
        assert tooltips['capture'] == 'Snap live image'
        assert tooltips['fit'] == 'Fit live image to window'
        assert tooltips['one_to_one'] == 'Show live image as\n1 camera pixel to 1 screen pixel'
        assert tooltips['record'].endswith('(time limit set in Advanced Settings)')

        assert report['fits'] == 1
        assert report['one_to_ones'] == 1
        # The zoom keys, Ctrl on Windows and Cmd on macOS: Fit, 1:1, zoom in
        # by = or +, zoom out; the window's own, so each press is one call.
        assert report['shortcuts'] == [['Ctrl+-'], ['Ctrl+0'], ['Ctrl+1'], ['Ctrl+=', 'Ctrl++']]
        assert report['keys_active'] is True
        assert report['keyed'] == {
            'fits': 2,
            'one_to_ones': 2,
            'zoom_steps': [True, True, False],
        }
        # Freeze, pressed twice: the picture frozen then let go, the button shown so,
        # each press recorded as Kivy's, with whether it was frozen as pressed (W19).
        assert report['freeze'] == [[True, True], [False, False]]
        assert report['freeze_records'] == [['CAM_PLAY', False], ['CAM_PLAY', True]]
        # A busy host can make the camera lose frames of the recording, and the
        # recording says so: the report is the recording's, not the panel's fault
        # (tests/test_a_recording_outcome_is_reported_once.py).
        errors = [
            line
            for line in installation.errors_log().splitlines()
            if ('[ERROR]' in line or '[CRITICAL]' in line)
            and 'VideoFramesDroppedError (video_frames_dropped)' not in line
        ]
        assert errors == []
    finally:
        installation.remove()
