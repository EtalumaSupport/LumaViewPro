# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The plate reach is the band a plate move takes, in-process and over REST.

``MotionAPI.plate_reach(axis)`` answers the plate coordinates on X or Y
whose stage target lies within travel, rounded inward to two decimals,
so a caller drawing the reach on a plate map, or checking a point before
a move, reads the band the move's refusal states instead of working it
out from the travel and the plate transform, as both GUIs did. The
refusal reads the same answer. The absence refusals (no motors, no such
axis, no controller) are ``axis_limits``'s and are pinned with every
motion command's in ``tests/test_a_command_for_absent_motion_hardware_is_refused.py``.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from _lumascope.modules.exceptions import ArgumentRefusedError, Limits, PositionOutOfRangeError
from _lumascope.rest.app import build_app
from lumascope import PlateLocation, PlateReach, StageOffset
from tests.scope_fakes import home_sim_scope

# An offset off whole tens of um, where an end rounded to nearest converts
# back a few um outside travel.
_OFFSET = StageOffset(x_um=5503.7, y_um=4002.3)
_PLATE = '6 well microplate'


@pytest.fixture
def homed(sim_session):
    sim_session.set_setting('stage_offset.x', _OFFSET.x_um)
    sim_session.set_setting('stage_offset.y', _OFFSET.y_um)
    home_sim_scope(sim_session.scope)
    return sim_session


def _at(axis: str, mm: float) -> PlateLocation:
    return PlateLocation(
        x_mm=mm if axis == 'X' else None, y_mm=mm if axis == 'Y' else None, z_um=None
    )


def test_each_end_of_the_reach_is_taken_and_a_step_past_it_is_refused(homed):
    motion = homed.scope.motion
    wrong = []
    for axis in ('X', 'Y'):
        reach = motion.plate_reach(axis)
        for end in (reach.min_mm, reach.max_mm):
            motion.start_move_to_plate(_at(axis, end)).result(timeout=30)
        for past in (round(reach.min_mm - 0.01, 2), round(reach.max_mm + 0.01, 2)):
            with pytest.raises(PositionOutOfRangeError) as refusal:
                motion.start_move_to_plate(_at(axis, past))
            stated = (refusal.value.reason, refusal.value.limits)
            if stated != ('position_out_of_range', Limits(reach.min_mm, reach.max_mm)):
                wrong.append((axis, past, stated))

    assert not wrong, f'refused past the reach with another band or reason: {wrong}'


def test_the_reach_on_a_plate_and_offset_given_is_the_reach_once_they_are_selected(sim_session):
    motion = sim_session.scope.motion
    given = {
        axis: motion.plate_reach(axis, labware_id=_PLATE, stage_offset=_OFFSET)
        for axis in ('X', 'Y')
    }

    sim_session.select_labware(_PLATE)
    sim_session.set_setting('stage_offset.x', _OFFSET.x_um)
    sim_session.set_setting('stage_offset.y', _OFFSET.y_um)

    assert given == {axis: motion.plate_reach(axis) for axis in ('X', 'Y')}


def test_rest_serves_the_reach(homed):
    python = homed.scope.motion.plate_reach('Y')

    with TestClient(build_app(homed)) as client:
        answer = client.get('/api/v1/scope/motion/plate_reach', params={'axis': 'Y'})

    assert answer.status_code == 200
    assert PlateReach(**answer.json()) == python


def test_z_has_no_plate_coordinate_and_is_not_offered(sim_session):
    with pytest.raises(ArgumentRefusedError) as refusal:
        sim_session.scope.motion.plate_reach('Z')
    assert refusal.value.reason == 'not_offered'
