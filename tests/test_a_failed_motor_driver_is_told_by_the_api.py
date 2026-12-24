# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A motor driver that failed its board's check, as the API tells it.

Run on the simulated 5.0 motor firmware, which checks its two driver chips at
its start and at each ``DiagnosticsAPI.read_motor_drivers``. The simulated
chip's faults show in its registers, as a bench board's failed charge pump
did; what a real chip does with its motor is the bench's.
"""

import pytest

from _lumascope.lib.motor_drivers import MotorDriverFault
from _lumascope.modules.axes import AxisState
from _lumascope.modules.exceptions import HomingFaultError, MoveFaultError
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings


@pytest.fixture
def scope(tmp_path):
    """A simulated LS850T (X, Y, Z and the turret) on the 5.0 motor firmware."""
    session = ScopeSession.create(
        complete_settings(
            microscope='LS850T',
            live_folder=str(tmp_path),
            simulator_tier='firmware',
            simulator_firmware='5.0',
        ),
        simulate=True,
    )
    yield session.scope
    session.shutdown()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_home_with_a_failed_xy_chip_names_it_and_keeps_z_and_the_turret_homed(scope):
    scope.simulation.fail_motor_driver('X', 'uv_cp')
    checked = scope.diagnostics.read_motor_drivers()

    with pytest.raises(HomingFaultError) as raised:
        scope.motion.home(restore=False)

    assert (raised.value.reason, raised.value.axes, raised.value.homed) == (
        'driver_fault',
        ('X', 'Y'),
        ('Z', 'T'),
    )
    assert scope.motion.axes_without_position == dict.fromkeys('XY', AxisState.UNKNOWN)
    assert {axis: driver.faults for axis, driver in checked.items()} == {
        'X': (MotorDriverFault.UV_CP,),
        'Y': (MotorDriverFault.UV_CP,),
        'Z': (),
        'T': (),
    }
    assert scope.diagnostics.motor_info.drivers == checked


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_move_on_a_driver_that_failed_ends_naming_it_and_a_healthy_check_drives_again(scope):
    scope.motion.home(restore=False)
    scope.simulation.fail_motor_driver('Z', 'drv_err')
    scope.diagnostics.read_motor_drivers()
    with pytest.raises(MoveFaultError) as raised:
        scope.motion.move_z(3000.0)
    scope.simulation.clear()
    scope.diagnostics.read_motor_drivers()
    scope.motion.home(restore=False)
    scope.motion.move_z(3000.0)

    assert (raised.value.reason, raised.value.axis) == ('driver_fault', 'Z')
    assert scope.motion.axes_without_position == {}
