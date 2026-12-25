# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Protocol panel: edits, file, z-stack and runs go through the session and are drawn back from it.

One pass over a simulated LS850 in an installation of its own, the panel
worked offscreen by ``protocol_panel_drive`` in a process of its own (the API
must be imported from the installation's folder). Its live view is a
recorder, so what is pinned is what the session built, saved, ran and
refused, and what the panel drew from it, never pixels on a screen.
"""

import pytest

from qt.testing import drive_report, make_installation

# The title a refused path is shown under, the refusal's type's.
PATH_REFUSED_TITLE = 'Path Not Available'

pytestmark = pytest.mark.slow

REPORT_MARK = 'PROTOCOL_PANEL_REPORT '


def _drive(installation) -> dict:
    done = installation.run_drive(
        'protocol_panel_drive', str(installation.root), str(installation.root)
    )
    return drive_report(done, REPORT_MARK)


def test_the_protocol_panel_edits_saves_runs_and_stops_through_the_session():
    """Add is refused with no channel acquiring and adds with BF; a row click goes to its step; Change takes the
    live Z; Autofocus All Steps writes each step's focus, shown in the table; Apply Tiling tiles the untiled
    steps; a labware pick is the scope's plate and the protocol's; a refused duration and z-stack step are
    reported and the boxes show what is stored; Save writes the file and remembers it; Run One Scan saves a
    frame per step, holds them on the live view and shows its outcome, and counts its own files still being written after it; Apply Z-Stacking stacks each step;
    Run Full Protocol says Abort while it runs, counts its scans down under it, and its Stop aborts it; Load and New replace the protocol;
    a Delete after the Session's protocol is replaced, before the panel draws it, names no step and is refused.
    """
    installation = make_installation(prefix='lvp_qt_protocol_test_')
    try:
        report = _drive(installation)
        titles = [outcome['title'] for outcome in report['outcomes']]

        # The start opens the remembered (template, empty) protocol.
        assert report['started_settled']
        # Kivy's section, top to bottom (the step table, Eric's one chosen departure, above Step Name),
        # and its run footer, pinned under the scroll.
        words = [tuple(row) for row in report['section_controls'] if row[1] or row[2]]
        assert words == [
            ('QLabel', 'Time Settings', 'Set Interval and Duration for time lapse'),
            ('QLabel', 'Interval', 'Interval between acquisitions'),
            ('QLabel', 'h', ''),
            ('QLabel', 'm', ''),
            ('QLabel', 's', ''),
            ('QLabel', 'Duration', 'Total length of Protocol'),
            ('QLabel', 'h', ''),
            ('QLabel', 'm', ''),
            ('QLabel', 's', ''),
            (
                'QPushButton',
                'New',
                'Create a New Protocol with the existing current Labware, Objective, and '
                'Channels set to acquire',
            ),
            ('QPushButton', 'Load', 'Load saved Protocol'),
            ('QPushButton', 'Save', 'Save Protocol'),
            ('QPushButton', 'Save As', 'Save Protocol with a new filename'),
            ('QLabel', 'Protocol', 'Current Protocol loaded'),
            ('QLabel', 'Root', 'Prefix of saved files'),
            ('QLabel', 'Step Name', 'Label and Image filename for current Step'),
            ('QLabel', 'Step', 'Step ID number in Protocol'),
            ('QToolButton', '', 'Move to previous Step'),
            ('QLabel', 'of', ''),
            ('QToolButton', '', 'Move to next Step'),
            (
                'QLabel',
                'Focus',
                'Z position for this step. To set it, select the step, focus, and click '
                'Change; Save Focus changes no step.',
            ),
            ('QPushButton', 'Delete', 'Delete current Step'),
            (
                'QPushButton',
                'Change',
                'Update settings for current Step including XYZ location,AF,AG/AE,Channel,'
                'turret position, and Step label',
            ),
            ('QPushButton', 'Add', 'Add Step after current Step'),
            ('QLabel', 'Tiling', 'The tile grid New and Apply use'),
            ('QPushButton', 'Apply', 'Tile the steps not yet tiled'),
            ('QLabel', 'Z-Stacking', 'Use the Z-stack settings in Objective Control'),
            ('QPushButton', 'Apply', 'Create Z-stack around unstacked Steps'),
            (
                'QCheckBox',
                'Enable Z-Stack',
                'Use the Z-stack settings in Objective Control\nwhen New or Add makes steps',
            ),
            # Engineering mode's switch, at the section's foot.
            ('QCheckBox', 'Disable image saving', ''),
        ]
        assert [tuple(row) for row in report['footer_controls']] == [
            (
                'WordsButton',
                'Autofocus All Steps',
                'Perform autofocus on all Steps\nand save focus for each Step\nno images are saved ',
            ),
            ('QLabel', 'Execute Protocol', ''),
            ('WordsButton', 'Run One Scan', 'Acquire one Interval of data'),
            (
                'WordsButton',
                'Run Full Protocol',
                'Initiate complete Protocol for the full Duration',
            ),
        ]

        # One height for every run button, and Execute Protocol in the section's heading style.
        assert len(report['run_button_heights']) == 1, report['run_button_heights']
        assert report['execute_heading_as_time_settings'] is True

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
        # The pointer is recorded as a person's go-to moves it, not only as a run does (P47).
        assert report['pointer_records_by_prev'][-1].startswith('1/2 ')
        # A step number that is no number moves nothing and goes back, as Kivy's typed_number.
        unread = report['unread_step_number']
        assert unread['pointer'] == 0 and unread['box'] == '1'
        assert unread['records'] == [
            ['text_input', 'STEP_NUMBER', '-'],
            ['text_input', 'STEP_NUMBER_APPLIED', '1'],
        ]
        # A step on its auto name shows the protocol's name for it as the hint, the box blank;
        # a labelled step shows its label.
        box, hint, name = report['name_box_on_auto']
        assert box == '' and name != '' and hint == name
        # A click on a row goes to its step.
        assert report['row_click'] == [1, '2']
        # Change takes the Z the stage was moved to, and the table shows it.
        change = report['change']
        assert change['live'] == pytest.approx(change['before'] + 30.0, abs=0.5)
        assert change['after'] == pytest.approx(change['live'], abs=0.5)
        assert float(change['table']) == pytest.approx(change['after'], abs=0.05)
        assert report['label_after_rename'] == 'first_well'
        assert report['name_box_after_rename'] == 'first_well'

        # The schedule, a box each for hours, minutes and seconds: each edit keeps the other two,
        # an empty box is 0, and an entry that is no number is refused and the boxes put back.
        assert report['period_as_typed'] == [
            ['1', '30', '0'],
            ['2', '30', '0'],
            ['2', '30', '3'],
            ['2', '0', '3'],
            ['0', '0', '3'],
        ]
        assert report['period_s'] == 3.0
        assert report['duration_typed'] == '2,5'
        assert [o['title'] for o in report['duration_refused']] == ['Protocol Refused']
        assert report['duration_box_after_refusal'] == ['48', '0', '0']
        assert report['duration_s'] == 7.0

        # Save: the file, its name on the panel, and the next start's protocol.
        assert report['saved_exists']
        assert report['file_after_save'] == 'qt_protocol.tsv'
        assert report['remembered_after_save'].endswith('capture/qt_protocol.tsv')
        assert report['save_as_offered'] == [report['remembered_after_save']]

        # Run One Scan: its button is its Abort while live, the rest locked; a file and a held frame per step.
        assert report['scan_went_live']
        assert report['scan_text_while_live'].startswith('Abort One Scan')
        assert report['editing_locked_while_live']
        assert not report['protocol_button_while_scan']
        # A running scan's button is drawn red, Kivy's abort texture (P61); an idle one is not.
        red, green, blue = report['scan_edge_while_live']
        assert red > 150 and red > 2 * green and red > 2 * blue
        red, green, blue = report['autofocus_edge_idle']
        assert not (red > 150 and red > 2 * green and red > 2 * blue)
        assert report['scan_ended']
        # The run's end is the engine's to tell; one that ended as asked is told nothing.
        assert report['scan_status'] == 'completed' and report['scan_outcomes'] == []
        assert len(report['scan_files']) == 2
        # With Disable image saving ticked, a scan runs to its end and writes nothing (P57).
        assert report['unsaved_scan_status'] == 'completed'
        assert report['files_after_unsaved_scan'] == 2
        # A scan whose saves are held counts its own files left after it ends,
        # read from its run's progress, then names the writer stalled once a
        # write is stuck, and is idle when they land; the person is told of the stall once.
        assert report['draining_text'].startswith('Writing Files... (')
        assert report['stalled_text'] == 'File writer stalled'
        assert report['stall_told'] == ['File Writer Stalled']
        assert report['drained_text'] == 'Run One Scan'
        # Autofocus All Steps: each step's Z is the focus found, near the sample's
        # plane and away from where it was, and the table shows the Z written.
        autofocus = report['autofocus_all']
        assert autofocus['went_live']
        assert autofocus['status'] == 'completed' and autofocus['focus_written'] is True
        assert autofocus['outcomes'] == []
        for before, after in zip(autofocus['before'], autofocus['after'], strict=True):
            assert after != before, autofocus
            assert abs(after - autofocus['focal_z']) < abs(before - autofocus['focal_z']), autofocus
        assert [float(z) for z in autofocus['table']] == pytest.approx(autofocus['after'], abs=0.05)
        assert report['held_frames'] and all(
            held['channel'] == 'BF' for held in report['held_frames']
        )

        # Apply Z-Stacking with the stored 20 um stack at 10 um: each of the two steps is 3 slices.
        assert report['steps_after_zstacking'] == 6
        # Then the stage goes to the current step, as Kivy's Apply does (P50).
        assert report['apply_went_to_step']

        # Run Full Protocol: the scans counted down, the wait to the next one, then its Stop aborts it.
        # The button says what a press does; the count and the wait are the status line under it.
        assert report['protocol_went_live']
        assert report['protocol_text_while_live'] == 'Abort Full Protocol'
        words, shown = report['protocol_status_while_live']
        assert words.startswith('2 scans remaining') and shown
        assert 'Next scan in' in report['protocol_status_between_scans']
        # The countdown changes the words each second; the record names each wait once. A first
        # scan slower than the 3 s period (a loaded host) ends in no wait, so a second is named.
        assert report['countdown_words_shown'] >= 2
        lines = report['countdown_lines']
        waits = {line.split(',')[0] for line in lines}
        assert lines and len(lines) == len(waits), lines
        assert report['protocol_stopped']
        assert report['protocol_status'] == 'aborted'
        assert report['protocol_status_after_stop'] == ['', False]

        # A 4.0.0 file's rounded 20 minutes is shown whole, and Enter on it changes nothing.
        assert report['rounded_file'] == {
            'boxes': [['0', '5', '0'], ['0', '20', '0']],
            'duration_kept': True,
            'file': 'rounded.tsv',
        }

        # Load brings the saved two steps back; New builds one BF step per well of the 96-well plate.
        assert report['steps_after_load'] == 2
        assert report['file_after_load'] == 'qt_protocol.tsv'
        # The pointer names its protocol: once the Session's is replaced and
        # before the panel draws it, a Delete names no step and is refused.
        assert report['pointer_before_swap'] == 1
        assert report['pointer_after_swap'] == -1
        assert report['delete_in_swap'] == ['No Such Step']
        assert report['steps_after_delete_in_swap'] == 2
        # An edit marks the name unsaved; the save above cleared it (P20).
        assert report['file_after_edit'] == 'qt_protocol.tsv (unsaved changes)'
        # New over unsaved changes asks Save, Don't Save or Cancel first,
        # holding the window, the answer recorded in Kivy's words (P23).
        # The buttons in the platform's order, which Qt sets by their roles.
        assert report['new_question'] == {
            'title': 'Unsaved Changes',
            'buttons': sorted(['Save', "Don't Save", 'Cancel']),
            'holds': True,
        }
        # A Save the API refuses is shown, and the protocol stays: no New ran.
        assert report['refused_save_outcomes'] == [PATH_REFUSED_TITLE]
        assert report['steps_after_refused_save'] == 2
        assert report['file_after_refused_save'] == 'qt_protocol.tsv (unsaved changes)'
        # Saved, the New then ran (the steps below).
        assert report['saved_before_new'] is True
        assert report['new_responses'] == [
            'Unsaved Changes=CONFIRM:Save',
            'Unsaved Changes=CONFIRM:Save',
        ]
        assert report['steps_after_new'] == 96
        assert report['table_rows_after_new'] == 96
        # A new protocol's name box is blank, under Kivy's hint.
        assert report['file_after_new'] == ''

        # The tiling picker shows the grid a loaded protocol's steps carry; a Mixed
        # protocol's steps carry none it offers, so it shows no grid, its words Mixed,
        # and Apply has none to send. New then builds with the Session's own default,
        # not the grid the last protocol carried.
        after_tiled = report['picker_after_tiled']
        assert after_tiled['index'] >= 0 and after_tiled['shown'] == after_tiled['grid']
        assert after_tiled['apply_enabled']
        assert report['mixed_tiling'] == 'Mixed'
        assert report['picker_after_mixed'] == {
            'index': -1,
            'shown': 'Mixed',
            'apply_enabled': False,
        }
        assert report['new_after_mixed'] == {'outcomes': [], 'tiling': '1x1'}
        # Apply with the grid picked tiles the Mixed protocol's one untiled step; the tiled keep theirs.
        applied = report['apply_tiling']
        rows, columns = (int(n) for n in applied['grid'].split('x'))
        assert applied['after'] == applied['before'] - 1 + rows * columns
        assert applied['table_rows'] == applied['after']
        assert applied['tiling'] == applied['grid']

        # The arrows stop at the list's ends; New on the Blank plate builds no step and is
        # refused nothing; a step typed then gets the Session's answer, not silence.
        assert report['arrows_on_last'] == [True, False]
        # The labware picked is the scope's plate and the protocol's, and the picker shows it.
        assert report['labware_chosen'] == {'protocol': 'Blank', 'scope': 'Blank', 'shown': 'Blank'}
        assert report['new_on_blank'] == {'steps': 0, 'outcomes': []}
        assert report['typed_on_empty'] == ['No Such Step']

        # Nothing was refused or told but what the pass asked to be.
        assert sorted(titles) == sorted(
            [
                'No Channel Set to Acquire',
                'Protocol Refused',
                'File Writer Stalled',
                'No Such Step',
                PATH_REFUSED_TITLE,
                'No Such Step',
            ]
        ), report['outcomes']
        # The one fault logged is the stall the pass made, told by the writer's watch.
        errors = [line for line in installation.errors_log().splitlines() if '[ERROR]' in line]
        assert len(errors) == 1 and 'FileWriterStalledError' in errors[0], errors
    finally:
        installation.remove()
