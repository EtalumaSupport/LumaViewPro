# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``RuntimeState.target_well``: the well under where X and Y are going, or why there is none.

The read a plate map draws its ring from, in Python and over REST: a well
is its column, row and label; no well is ``NoWell`` with its reason, never
a bare None. A window drawing one plate passes it, so the well is on that
plate though the selection changes between the window's reads. The reasons of a scope
with no stage and of an unhomed one are pinned beside the captures they
keep from naming a well (``test_a_scope_with_no_stage_names_no_well.py``,
``test_an_unknown_position_is_refused_in_a_users_words.py``).
"""

import pytest
from fastapi.testclient import TestClient

from _lumascope.modules.lumascope_api.runtime_state import NoWell, NoWellReason, PlateWell
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.app import build_app
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings

_96 = '96 well microplate'
_6 = '6 well microplate'
_ROUTE = '/api/v1/scope/runtime_state/target_well'


@pytest.fixture
def homed_session(tmp_path):
    session = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path), labware=_96), simulate=True
    )
    try:
        home_sim_scope(session.scope)
        yield session
    finally:
        session.shutdown()


def _move_over(scope, labware_id, column, row):
    """Send X and Y to the centre of ``labware_id``'s well at ``column``, ``row``."""
    x_mm, y_mm = scope.labware(labware_id).well_position(column, row)
    stage = scope.runtime_state.plate_to_stage(x_mm, y_mm, labware_id=labware_id)
    scope.motion.move_xy(x_um=stage.x_um)
    scope.motion.move_xy(y_um=stage.y_um)


def test_over_a_well_the_read_is_that_well(homed_session):
    scope = homed_session.scope
    _move_over(scope, _96, 2, 1)

    assert scope.runtime_state.target_well().well == PlateWell(column=2, row=1, label='B3')


def test_a_target_past_the_outer_wells_is_off_plate(homed_session):
    # 6 mm from the plate's left edge on row A is past half a pitch left of
    # A1, and still inside the stage's travel.
    scope = homed_session.scope
    _, row_a_y_mm = scope.labware(_96).well_position(0, 0)
    stage = scope.runtime_state.plate_to_stage(6.0, row_a_y_mm, labware_id=_96)
    scope.motion.move_xy(x_um=stage.x_um)
    scope.motion.move_xy(y_um=stage.y_um)

    assert scope.runtime_state.target_well().well == NoWell(NoWellReason.OFF_PLATE)


def test_a_plate_with_no_wells_is_no_wells(homed_session):
    scope = homed_session.scope
    _move_over(scope, _96, 2, 1)

    assert scope.runtime_state.target_well(labware_id='Blank').well == NoWell(NoWellReason.NO_WELLS)


def test_the_well_is_on_the_plate_passed_though_another_is_selected(homed_session):
    scope = homed_session.scope
    _move_over(scope, _96, 2, 1)
    homed_session.select_labware(_6)

    assert scope.runtime_state.target_well(labware_id=_96).well == PlateWell(2, 1, 'B3')
    assert scope.runtime_state.target_well().well != PlateWell(2, 1, 'B3')


def test_over_rest_a_well_is_its_record_and_no_well_its_reason(homed_session):
    scope = homed_session.scope
    _move_over(scope, _96, 2, 1)

    with TestClient(build_app(homed_session)) as client:
        over = client.get(_ROUTE, params={'labware_id': _96})
        blank = client.get(_ROUTE, params={'labware_id': 'Blank'})

    assert over.status_code == 200, over.text
    assert over.json() == {'well': {'column': 2, 'row': 1, 'label': 'B3'}}
    assert blank.status_code == 200, blank.text
    assert blank.json() == {'well': {'reason': 'no_wells'}}
