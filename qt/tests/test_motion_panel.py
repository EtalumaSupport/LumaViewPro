# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Motion panel drives the simulated stage as a person does, and shows where the API says it is.

Each case runs ``motion_panel_drive.py`` in a process of its own, from an
installation of its own (``qt.testing``), offscreen: the drive presses the
panel's controls and reports what the API then says and what the panel
shows. One scope without a turret (LS850) and one with (LS850T), because
the objective section is built differently for each and a jog needs a known
objective, which the turret scope only has once a slot is assigned.
"""

from __future__ import annotations

import functools
import itertools

import pytest

from qt.testing import drive_report, make_installation

# Each microscope's tests run on one worker, so its one cached drive is built once a run, not once
# on every worker that draws one of its tests (`--dist loadgroup`, in the pytest addopts).
pytestmark = [pytest.mark.slow, pytest.mark.xdist_group('qt_motion_panel')]


@functools.cache
def _drive(microscope: str) -> tuple[dict, str]:
    installation = make_installation(microscope=microscope, prefix='lvp_qt_motion_test_')
    try:
        # The drive's picture goes into the installation, removed with it.
        shot = installation.root / 'motion_panel.png'
        done = installation.run_drive(
            'motion_panel_drive', str(installation.root), str(shot), timeout_s=400
        )
        return drive_report(done, 'MOTION_PANEL_REPORT '), installation.errors_log()
    finally:
        installation.remove()


def _common(report: dict, errors: str) -> None:
    # Kivy's two left sections, recorded under Kivy's items.
    assert report['sections'] == [
        ['Objective Control', 'OBJECTIVE'],
        ['XY Stage Control', 'XY_STAGE'],
    ]
    # A fine X jog and a coarse Z jog move by the active objective's steps.
    jog = report['jog_x']
    assert jog['after'] - jog['before'] == pytest.approx(jog['step'], abs=0.5)
    jog = report['jog_z']
    assert jog['after'] - jog['before'] == pytest.approx(jog['step'], abs=0.5)
    # Ten quick fine Z clicks move ten steps, each recorded as the press it is.
    quick = report['jog_z_quick']
    assert quick['after'] - quick['before'] == pytest.approx(10 * quick['step'], abs=0.05)
    assert quick['records'] == [['button', 'Z_FINE_UP']] * 10
    assert quick['outcomes'] == []
    # A typed Z goes there; the box and the slider show it.
    typed = report['typed_z']
    assert typed['after'] == pytest.approx(1234.5, abs=0.5)
    # The slider counts Kivy's 0.1 um steps, so it shows the half um.
    assert typed['box'] == '1234.50' and typed['slider'] == 12345
    # A Z past the travel is the API's refusal, reported once, as asked for;
    # Z stays and the box shows where it is.
    refused = report['refused_z']
    assert [o['title'] for o in refused['outcomes']] == ['Position Out of Range']
    assert refused['outcomes'][0]['solicited'] is True
    # Nothing moved, and the box shows where Z is.
    assert refused['after'] == pytest.approx(refused['before'], abs=0.01)
    assert refused['box'] == format(refused['after'], '.2f')
    # Set Z, away, Go to Set Z: back.
    bookmark = report['bookmark_z']
    assert bookmark['away'] != pytest.approx(bookmark['set'], abs=1)
    assert bookmark['back'] == pytest.approx(bookmark['set'], abs=0.5)
    # Set All Z: the live Z is the Z bookmark and every channel's focus.
    set_all = report['set_all_z']
    assert set_all['bookmark'] == pytest.approx(set_all['z'], abs=0.5)
    assert set_all['foci'] and all(
        f == pytest.approx(set_all['z'], abs=0.5) for f in set_all['foci'].values()
    ), set_all
    # A click on the map at C4 moves the stage to C4, and the panel names it.
    assert report['map_click_arrived'] is True
    assert report['map_click']['well_label'] == 'C4'
    assert report['map_click']['boxes'] == ['41.38', '29.24']
    # Set X and Set Y store where the stage is; Go to X moves X alone back, then Go to Y moves Y.
    xy_mark = report['bookmark_xy']
    assert xy_mark['stored'] == pytest.approx(xy_mark['set'], abs=0.01)
    assert xy_mark['away'][0] != pytest.approx(xy_mark['set'][0], abs=0.05)
    assert xy_mark['away'][1] != pytest.approx(xy_mark['set'][1], abs=0.05)
    assert xy_mark['after_go_x'][0] == pytest.approx(xy_mark['set'][0], abs=0.05)
    assert xy_mark['after_go_x'][1] == pytest.approx(xy_mark['away'][1], abs=0.05)
    assert xy_mark['after_go_y'] == pytest.approx(xy_mark['set'], abs=0.05)
    # XY Stage Control, as Kivy's: Home Stage, then the X and the Y column side by side.
    xy = report['xy_control']
    assert [tuple(row[:3]) for row in xy if row[1] == 'Home Stage'] == [
        ('QPushButton', 'Home Stage', 'Home every axis,\nthen center the stage')
    ]
    left = [row for row in xy if row[1] != 'Home Stage' and row[3] < xy_middle(xy)]
    right = [row for row in xy if row[1] != 'Home Stage' and row[3] >= xy_middle(xy)]
    assert _column(left) == [
        ('QLabel', 'X: (mm)', 'Current X value'),
        ('QPushButton', 'Set X', 'Save current X position'),
        ('QPushButton', 'Go to X', 'Return to saved X position'),
        ('QToolButton', '', 'Coarse Left'),
        ('QToolButton', '', 'Fine Left'),
        ('QToolButton', '', 'Fine Right'),
        ('QToolButton', '', 'Coarse Right'),
    ]
    assert _column(right) == [
        ('QLabel', 'Y: (mm)', ''),
        ('QPushButton', 'Set Y', 'Save current Y position'),
        ('QPushButton', 'Go to Y', 'Return to saved Y position'),
        ('QToolButton', '', 'Coarse upward'),
        ('QToolButton', '', 'Fine upward'),
        ('QToolButton', '', 'Fine downward'),
        ('QToolButton', '', 'Coarse downward'),
    ]
    assert report['typed_x']['at'] == pytest.approx(30, abs=0.05)
    assert report['typed_x']['box'] == '30.00'
    # The homes end with nothing reported; the whole-scope home grays the
    # stage and Z controls while the lock holds, and frees them after.
    assert report['home_z']['after'] == pytest.approx(0, abs=1)
    assert report['home_z']['outcomes'] == []
    # A double press of Home Z is one home: the button is gray by the second.
    assert report['home_z']['grayed_while_homing'] is True
    assert report['home_z']['records'] == [['button', 'HOME_Z']]
    stage = report['home_stage']
    assert stage['grayed_while_homing'] and stage['z_grayed_too'] and stage['lock_named']
    assert stage['freed_after'] and stage['outcomes'] == []
    assert stage['positions_known'] == [True, True, True]
    assert '[ERROR]' not in errors and 'Traceback' not in errors


def xy_middle(rows) -> float:
    """Where XY Stage Control's two columns meet: halfway across what it holds."""
    return (min(row[3] for row in rows) + max(row[3] for row in rows)) / 2


def _column(rows) -> list[tuple[str, str, str]]:
    """A column read down, a row in it left to right."""
    return [tuple(row[:3]) for row in sorted(rows, key=lambda row: (row[4], row[3]))]


def _objective_control(report) -> tuple[list[str], list[tuple[str, str, str]]]:
    """Objective Control as read from the top: the jog column's tooltips, then the rest by row and place.

    The focus block is three columns side by side, so the jogs are read down
    their own column and everything else down the section, left to right in
    a row.
    """
    rows = report['objective_control']
    jogs = sorted((row for row in rows if row[0] == 'QToolButton'), key=lambda row: row[4])
    rest = sorted(
        (row for row in rows if row[0] != 'QToolButton'), key=lambda row: (row[4], row[3])
    )
    return [row[2] for row in jogs], [tuple(row[:3]) for row in rest]


def test_on_a_scope_without_a_turret_every_stage_control_moves_the_stage_and_shows_it():
    report, errors = _drive('LS850')
    assert report['has_turret'] is False
    start = report['shown_at_start']
    # The active objective is Assign Objective's name, and recorded as Kivy records it.
    assert start['turret_buttons'] == [] and start['objective'] == '20x Oly'
    assert start['assign'] == '20x Oly'
    jogs, rest = _objective_control(report)
    assert jogs == ['Coarse Up', 'Fine Up', 'Fine Down', 'Coarse Down']
    assert rest == [
        ('QLabel', 'Adjust Focus', ''),
        ('QLabel', 'Z-Position (um)', ''),
        ('QPushButton', 'Home', 'Lower focus completely'),
        ('QPushButton', 'Set Z', 'Store this Z;\none stored Z is shared\nby every channel'),
        ('QPushButton', 'Set All Z', 'Store Z-value\nfor all channels'),
        ('QPushButton', 'Go to Set Z', 'Go to stored Z-value'),
        (
            'FocusButton',
            'Autofocus',
            'Autofocus live image, make sure objective is set correctly and the starting focus '
            'is within a reasonable range of the true focus',
        ),
        (
            'FocusButton',
            'Find Focus',
            "Find focus from the stage floor up\nto the objective's safe height,\nthen autofocus there",
        ),
        # What the name beside it is; a turret's slots name theirs, so that scope has no such label.
        ('QLabel', 'Objective', ''),
        ('QPushButton', '20x Oly', ''),
        ('QLabel', 'Acquire Z Stack', 'Acquire and save Z-stack images'),
        ('QLabel', 'Step size (um)', ''),
        ('QLabel', 'Range (um)', ''),
        ('QLabel', '# of Steps', ''),
        ('WordsButton', 'Acquire', 'Acquire Z-stack'),
    ]
    _common(report, errors)


# The turret scope's drive runs on a worker of its own, beside the LS850 drive rather than after
# it: a test's group is its group names joined, so this one's is `qt_motion_panel_turret`.
@pytest.mark.xdist_group('turret')
def test_on_a_turret_scope_a_slot_press_turns_it_and_asks_for_its_objective():
    report, errors = _drive('LS850T')
    assert report['has_turret'] is True
    start = report['shown_at_start']
    assert start['turret_buttons'] == ['< 1 >', '< 2 >', '< 3 >', '< 4 >']
    # Not known: recorded with the refusal's reason, as Kivy's record.
    # Assign Objective on every model, plainly labelled on a turret scope.
    assert start['objective'].startswith('Unknown (') and start['assign'] == 'Assign Objective'
    _jogs, rest = _objective_control(report)
    assert [row[1] for row in rest if row[0] == 'QLabel'] == [
        'Adjust Focus',
        'Z-Position (um)',
        'Turret Selection',
        'Acquire Z Stack',
        'Step size (um)',
        'Range (um)',
        '# of Steps',
    ]
    # The turret's rows and Assign Objective, then Acquire Z Stack at the section's foot.
    assert rest[-1] == ('WordsButton', 'Acquire', 'Acquire Z-stack')
    assert [row[1:] for row in rest[-11:-5]] == [
        ('< 1 >', 'Select turret position 1'),
        ('< 2 >', 'Select turret position 2'),
        ('< 3 >', 'Select turret position 3'),
        ('< 4 >', 'Select turret position 4'),
        ('Reset Turret Objective', ''),
        ('Assign Objective', ''),
    ]
    # The start's unassigned slot is told as the window starts asking;
    # then slot 2 pressed: the turret turns there, its unassigned slot owes
    # the question, and the answer assigns the proposed objective to slot 2.
    assert report['asked_at_start']
    assert report['turret_moved'] and report['question_opened']
    after = report['after_turret']
    assert after['checked'] == [2]
    assert after['assigned']['2'] == report['question_proposed']
    # On two lines, as Kivy wraps it: four names side by side are wider than the panel.
    assert report['question_proposed'] == '20x w/collar'
    assert after['texts'][1].split('\n') == ['20x', 'w/collar']
    # The start's slot was answered too, so slot 2's name is read from the record's slot list.
    assert after['objective'].startswith(f'{report["question_proposed"]} slot=2 turret=[')
    assert f' 2={report["question_proposed"]} ' in after['objective']
    # Turned to a slot assigned another objective, a turn that writes no
    # setting: the settings panel's field of view follows the optics event.
    fov = report['fov_after_a_turn']
    assert fov['optics'] != fov['before']
    assert fov['shown'] == fov['optics']
    # A slot double-clicked turns the turret there once: the slot is unknown (None)
    # while the turret turns, so each turn is one run of None.
    double = report['turret_double_press']
    assert double['slot'] == 2
    slots_in_turn = [slot for slot, _ in itertools.groupby(double['heard'], key=lambda h: h[1])]
    assert slots_in_turn.count(None) == 1, double['heard']
    _common(report, errors)


def test_a_position_box_commits_and_records_as_kivys():
    """Kivy's CommitInput: Enter commits whatever the box holds and leaves it; an entry that is no
    number moves nothing, puts the box back at once, and records what was typed and what it went back to."""
    report, _errors = _drive('LS850')
    unedited = report['enter_unedited_z']
    assert unedited['focus_left']
    assert unedited['records'] == [['text_input', 'Z_POSITION', unedited['shown']]]
    unread = report['unread_z']
    assert not unread['moved']
    assert unread['box_at_once'] not in ('-', '')
    assert unread['records'] == [
        ['text_input', 'Z_POSITION', '-'],
        ['text_input', 'Z_POSITION_APPLIED', unread['box_at_once']],
    ]
    # A typed X is recorded as the press alone, the plate mm it asked for.
    assert report['typed_x']['records'] == [['button', 'SET_X_POSITION', 'plate_mm=30.000']]
    unread_x = report['unread_x']
    assert unread_x['box_at_once'] not in ('-', '')
    assert unread_x['records'] == [
        ['button', 'SET_X_POSITION', "refused: '-'"],
        ['text_input', 'SET_X_POSITION_APPLIED', unread_x['box_at_once']],
    ]


def test_a_wheel_notch_on_the_armed_z_slider_moves_z_kivys_tenth_of_a_um():
    report, _errors = _drive('LS850')
    wheel = report['wheel_z']
    assert wheel['armed']
    assert wheel['after'] - wheel['before'] == pytest.approx(0.1, abs=0.03)


def test_home_on_the_clicked_z_slider_moves_nothing_and_an_arrow_moves_z_a_tenth_of_a_um():
    """The Z slider takes the arrows alone: Home would drive the objective to the floor of its travel."""
    report, _errors = _drive('LS850')
    keys = report['keys_z']
    assert keys['focused']
    assert keys['after_home'] == pytest.approx(keys['before'], abs=0.03)
    assert keys['after_up'] - keys['after_home'] == pytest.approx(0.1, abs=0.03)


def test_find_focus_sweeps_from_the_floor_holds_autofocus_and_stops_on_a_second_press():
    """Kivy's Find Focus: the same run as Autofocus started from the stage floor, wherever Z stands."""
    report, _errors = _drive('LS850')
    find = report['find_focus']
    assert find['live']
    # Z stood far from the floor focus, and the sweep went to it.
    assert abs(find['before'] - find['floor']) > 100
    assert find['reached'] == pytest.approx(find['floor'], abs=1)
    assert find['autofocus_enabled_while_live'] is False
    assert find['stopped'] and find['text_after'] == 'Find Focus'
    assert find['autofocus_enabled_after'] is True
    assert find['records'] == [['button', 'FIND_FOCUS'], ['button', 'FIND_FOCUS']]


def test_the_plate_map_is_kivys_marks_the_steps_and_a_right_click_goes_to_the_nearest():
    """Kivy's map: two thirds as tall as wide; the green ring around the well the stage is going
    to (RuntimeState.target_well) and no other; yellow crosses at the protocol's steps with
    show_step_locations on, following a step Change moves; a right click goes to the nearest step,
    or nowhere with none placed."""
    report, _errors = _drive('LS850')
    width, height = report['map_size']
    assert height == pytest.approx(width * 2 / 3, abs=1)
    assert report['target_ring'] == {'around_the_target': True, 'around_another_well': False}
    steps = report['map_steps']
    assert len(steps['no_step_records']) == 1
    assert steps['no_step_records'][0][2].endswith('step=none')
    assert steps['markers_off'] == [False, False]
    assert steps['markers_on'] == [True, True]
    second_x, second_y = steps['steps_at'][1]
    assert steps['after_right_click'] == pytest.approx([second_x, second_y], abs=0.05)
    [(kind, name, value)] = steps['records']
    assert (kind, name) == ('button', 'STAGE_CLICK')
    assert value.startswith('right plate=(') and value.endswith('step=1')
    assert steps['pointer'] == 1
    # A step moved by Change is marked where it now is, and not where it was.
    assert steps['after_change'] == {'at_the_new_place': True, 'at_the_old_place': False}


def test_acquire_z_stack_writes_the_stored_stack_and_records_as_kivys():
    """At Objective Control's foot: a typed step and range set the stored stack and its slice count; a
    refused or unread entry puts the box back with its _APPLIED record; a pick is recorded by its words,
    and a pick of the stored reference writes nothing."""
    report, _errors = _drive('LS850')
    zstack = report['zstack']
    assert zstack['slices'] == '3'
    assert [o['title'] for o in zstack['refused_outcomes']] == ['Value Out of Range']
    assert zstack['refused_box'] == '10.0' and zstack['unread_box'] == '20.0'
    assert zstack['position'] == 'top' and zstack['repick_wrote'] == 0
    assert zstack['records'] == [
        ['text_input', 'ZSTACK_STEP_SIZE', '10'],
        ['text_input', 'ZSTACK_RANGE', '20'],
        ['text_input', 'ZSTACK_STEP_SIZE', '-5'],
        ['text_input', 'ZSTACK_STEP_SIZE_APPLIED', '10.0'],
        ['text_input', 'ZSTACK_RANGE', '-'],
        ['text_input', 'ZSTACK_RANGE_APPLIED', '20.0'],
        ['select', 'ZSTACK_REFERENCE_POSITION', 'Current Position at Top'],
        ['select', 'ZSTACK_REFERENCE_POSITION', 'Current Position at Top'],
    ]
