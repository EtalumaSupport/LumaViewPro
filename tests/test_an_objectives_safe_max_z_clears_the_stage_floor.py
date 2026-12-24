# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An objective's safe maximum Z keeps its top 1 mm below the stage floor.

`MotionAPI.max_safe_z_um` is the highest Z LVP drives to on its own with an
objective mounted (the bound a focus scan climbs to): the stage floor's
focus, from the unit's motor config (4 mm on the EL-0940 scopes, 2 mm on
the LS720), plus the objective's working distance, less 1 mm, and never
past Z's travel limit (EL-0940 14 mm; LS720 12.03 mm less its 0.2 mm
switch back-off and 1 mm margin, 10.83 mm). `MotionAPI.floor_focus_z_um`
answers the floor it counts from, where a focus search starts.

The values are written out, not computed, so a change to the floor, the
margin, the cap or a working distance fails here by name. On the
simulated scope, through the API an integrator calls.
"""

import pytest

from _lumascope.drivers.exceptions import HardwareError
from _lumascope.drivers.null_motorboard import NullMotionBoard
from _lumascope.modules.exceptions import CatalogNameRefusedError, HardwareCommandRefusedError
from _lumascope.modules.scope_session import ScopeSession
from tests.installation_fixtures import write_installation
from tests.settings_fixtures import complete_settings
from tests.wire_boards import motor_on_the_wire

# (model, objective): um. The LS720's cap is 10830 um to within its step
# conversion: its switch back-off is a whole number of microsteps.
SAFE_MAX_Z_UM = {
    ('LS850T', '4x Meiji'): 14000.0,  # WD 17.5: the cap on both
    ('LS720', '4x Meiji'): 10830.0,
    ('LS850T', '10x Oly'): 13000.0,  # WD 10: under the EL-0940's cap, at the LS720's
    ('LS720', '10x Oly'): 10830.0,
    ('LS850T', '40x Meiji'): 5800.0,  # WD 2.8
    ('LS720', '40x Meiji'): 3800.0,
    ('LS850T', '100x Meiji'): 3200.0,  # WD 0.2
    ('LS720', '100x Meiji'): 1200.0,
}


@pytest.fixture
def make_session(tmp_path):
    sessions = []

    def _make(model, *, board_block=None):
        root = write_installation(tmp_path / f'{model}-{len(sessions)}', board_block=board_block)
        session = ScopeSession.create(
            complete_settings(microscope=model),
            simulate=True,
            installation_path=str(root),
        )
        sessions.append(session)
        return session

    yield _make
    for session in sessions:
        session.shutdown()


@pytest.mark.slow
def test_each_objectives_safe_max_z_on_each_board(make_session):
    motion = {model: make_session(model).scope.motion for model in ('LS850T', 'LS720')}

    answered = {
        (model, objective): motion[model].max_safe_z_um(objective)
        for model, objective in SAFE_MAX_Z_UM
    }

    assert answered == pytest.approx(SAFE_MAX_Z_UM, abs=0.01)


@pytest.mark.slow
def test_the_floor_focus_is_the_units_own_on_each_board(make_session):
    floors = {
        model: make_session(model).scope.motion.floor_focus_z_um for model in ('LS850T', 'LS720')
    }

    assert floors == {'LS850T': 4000.0, 'LS720': 2000.0}


def test_the_units_floor_moves_every_safe_max_z_with_it(make_session):
    motion = make_session('LS850T', board_block={'Z Focus on Stage Floor': {'Z': 5.0}}).scope.motion

    assert motion.max_safe_z_um('40x Meiji') == pytest.approx(6800.0)


def test_an_objective_the_catalogue_lacks_is_refused(make_session):
    motion = make_session('LS850T').scope.motion

    with pytest.raises(CatalogNameRefusedError) as refused:
        motion.max_safe_z_um('7x Imaginary')

    assert refused.value.reason == 'objective_not_in_catalog'


@pytest.mark.slow
def test_the_el0940_driver_on_its_firmware_and_the_null_board_answer_the_floor():
    """The simulated scope above runs the simulated EL-0940 board; the
    production driver answers the same floor over the shipped firmware, and
    a scope with no motor board has none to answer."""
    board, _sim = motor_on_the_wire(dialect='3.0')

    assert board.floor_focus_z_um() == 4000.0
    with pytest.raises(HardwareError, match='no stage floor'):
        NullMotionBoard().floor_focus_z_um()


@pytest.mark.slow
def test_a_scope_with_no_z_has_no_safe_max_z_and_no_floor(make_session):
    motion = make_session('LS620').scope.motion

    with pytest.raises(HardwareCommandRefusedError) as refused:
        motion.max_safe_z_um('10x Oly')
    with pytest.raises(HardwareCommandRefusedError) as no_floor:
        _ = motion.floor_focus_z_um

    assert (refused.value.reason, no_floor.value.reason) == ('axis_absent', 'axis_absent')
