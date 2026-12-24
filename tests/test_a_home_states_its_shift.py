# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``DiagnosticsAPI.read_motor_home_shifts``: how far a home moved an axis's zero.

Run on the simulated 5.0 motor firmware, whose board keeps the shift. The
simulated switch makes at one place every time, so a home there shifts
nothing but what the motor lost; how a real switch scatters is the bench's.
"""

import pytest

from _lumascope.modules.exceptions import HardwareCommandRefusedError, MissingPart
from _lumascope.modules.scope_parts import Part
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings


@pytest.fixture
def scope_on(tmp_path):
    """A simulated LS850 (X, Y and Z, no turret) on the motor firmware named."""
    sessions = []

    def make(firmware: str):
        session = ScopeSession.create(
            complete_settings(
                microscope='LS850',
                live_folder=str(tmp_path),
                simulator_tier='firmware',
                simulator_firmware=firmware,
            ),
            simulate=True,
        )
        sessions.append(session)
        return session.scope

    yield make
    for session in sessions:
        session.shutdown()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_second_home_states_the_steps_z_lost_in_microns_and_microsteps(scope_on):
    """No axis has a shift after its first home. Z's motor then stalls over a
    100 um move, the count going on without the stage, and the next home
    states 100 um for Z and nothing for the axes it did not home."""
    scope = scope_on('5.0')
    scope.motion.home(restore=False)
    first = scope.diagnostics.read_motor_home_shifts()
    scope.motion.move_z(3000.0, approach_from_below=False)
    scope.simulation.fail_home('Z', 'stall')
    scope.motion.move_z(3100.0, approach_from_below=False)
    scope.simulation.clear()
    scope.motion.home('Z', restore=False)
    shifts = scope.diagnostics.read_motor_home_shifts()

    assert first == {}
    assert set(shifts) == {'Z'}
    assert shifts['Z'].shift_um == pytest.approx(100.0, abs=0.05)
    assert shifts['Z'].shift_usteps == pytest.approx(17067, abs=8)


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_the_field_firmware_is_refused_the_read_naming_the_part(scope_on):
    with pytest.raises(HardwareCommandRefusedError) as refused:
        scope_on('field').diagnostics.read_motor_home_shifts()
    assert (refused.value.reason, refused.value.missing) == (
        'not_on_this_scope',
        MissingPart(Part.MOTOR_HOME_SHIFTS),
    )
