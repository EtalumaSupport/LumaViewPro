# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What the window shows is in the GUI record, as it changes.

The GUI record held what a person did -- presses, picks, popup answers -- but
not what the window then showed: the controls greyed for a home, the homing
banner, the status line's "A home". Whether they appeared could
only be asked of whoever was watching. Each is now a line when it changes,
and only then, so a writer that runs on every edge does not repeat it.
"""

from __future__ import annotations

import logging

import pytest

from _lumascope.modules import gui_logger


@pytest.fixture
def record(caplog):
    gui_logger._shown.clear()
    caplog.set_level(logging.DEBUG, logger='LVP.gui_interactions')

    def lines():
        return [r.getMessage() for r in caplog.records if r.name == 'LVP.gui_interactions']

    yield lines
    gui_logger._shown.clear()


def test_a_change_is_recorded_once(record):
    gui_logger.display('HOMING_BANNER', True)
    gui_logger.display('HOMING_BANNER', True)
    gui_logger.display('HOMING_BANNER', False)

    assert record() == ['DISPLAY HOMING_BANNER True', 'DISPLAY HOMING_BANNER False']


def test_each_name_is_its_own_record(record):
    gui_logger.display('CONTROLS_LOCKED', 'True by=A home is in progress. recording=False')
    gui_logger.display('STATUS_WORK', 'Homing', stage='Homing')
    gui_logger.display('CONTROLS_LOCKED', 'True by=A home is in progress. recording=False')

    assert record() == [
        'DISPLAY CONTROLS_LOCKED True by=A home is in progress. recording=False',
        'DISPLAY STATUS_WORK Homing',
    ]


def test_a_number_that_names_what_is_shown_is_recorded_each_time_it_changes(record):
    # A step pointer and a well are numbers that ARE what is shown: a run's
    # walk through its steps, or the stage along a row, is a change each time.
    for step in range(1, 4):
        gui_logger.display('STEP_POINTER', f'{step}/3')
    for well in ('B3', 'B4'):
        gui_logger.display('TARGET_WELL', well)

    assert record() == [
        'DISPLAY STEP_POINTER 1/3',
        'DISPLAY STEP_POINTER 2/3',
        'DISPLAY STEP_POINTER 3/3',
        'DISPLAY TARGET_WELL B3',
        'DISPLAY TARGET_WELL B4',
    ]


def test_progress_is_recorded_once_per_stage_its_caller_names(record):
    # The status line names its stage by what is being done, so a recording's
    # counting seconds are one line, and what follows it another.
    for elapsed in range(1, 4):
        gui_logger.display('STATUS_WORK', f'Recording ({elapsed}.0s)', stage='Recording')
    gui_logger.display('STATUS_WORK', None, stage=None)

    assert record() == [
        'DISPLAY STATUS_WORK Recording (1.0s)',
        'DISPLAY STATUS_WORK None',
    ]


def test_the_window_is_recorded_once_per_place_and_size_it_settles_at(record):
    """A display rate is read against the window and live view it was drawn into.

    A settle where the window already was adds nothing; a new size or a new
    place is a line.
    """
    gui_logger.window_geometry((0, 25), (3840, 2054), 1.0, (2000, 1880))
    gui_logger.window_geometry((0, 25), (3840, 2054), 1.0, (2000, 1880))
    gui_logger.window_geometry((0, 25), (1920, 1017), 1.0, (1000, 940))
    gui_logger.window_geometry((300, 200), (1920, 1017), 1.0, (1000, 940))

    assert record() == [
        'WINDOW geometry pos=0,25 size=3840x2054px density=1.00 live_view=2000x1880px',
        'WINDOW geometry pos=0,25 size=1920x1017px density=1.00 live_view=1000x940px',
        'WINDOW geometry pos=300,200 size=1920x1017px density=1.00 live_view=1000x940px',
    ]


def test_where_the_live_image_is_drawn_is_recorded_once_per_place_it_settles_at(record):
    """An image off center is read from the record: its zoom and its rectangle in the window."""
    gui_logger.view(1.0, (502, 0, 1458, 1458))
    gui_logger.view(1.0, (502, 0, 1458, 1458))
    gui_logger.view(1.0, (686, 0, 1458, 1458))
    gui_logger.view(2.5, (686, 0, 1458, 1458))

    assert record() == [
        'VIEW zoom=1.00 image=502,0 1458x1458px',
        'VIEW zoom=1.00 image=686,0 1458x1458px',
        'VIEW zoom=2.50 image=686,0 1458x1458px',
    ]
