# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Which firmware a simulated EL-0940 motor board runs (``simulator_firmware``).

The setting sits beside ``simulator_tier``: on the firmware and realistic
tiers it chooses the field firmware behind `MotorBoard`, as shipped, or the
5.0 firmware's motor build behind `El0940MotorBoard`. The fast tier runs no
firmware and does not read it. A unit's own ``motorconfig.json`` reaches a
5.0 board as the unit file made from it. Everything here is the
simulator's; nothing has run on a board.
"""

import json
import pathlib

import pytest

from _lumascope.drivers.el0940_motorboard import El0940MotorBoard
from _lumascope.drivers.sim_wire.backend import MotorBoardSpec
from _lumascope.drivers.simulated_motorboard import SimulatedMotorBoard
from _lumascope.modules.exceptions import ArgumentRefusedError, HardwareCommandRefusedError
from _lumascope.modules.lumascope_api.simulation import SimulatedScope
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings
from tests.test_a_run_needs_every_axis_position import COMPLETION_TIMEOUT
from tests.test_a_simulated_scope_comes_up_as_a_units_own_config import OEM_NAME, unit_config


def _session(tmp_path, **settings) -> ScopeSession:
    return ScopeSession.create(
        complete_settings(microscope='LS850', live_folder=str(tmp_path), **settings),
        simulate=True,
    )


def test_the_template_ships_the_field_firmware():
    template = json.loads(pathlib.Path('data/settings.json').read_text(encoding='utf-8'))
    assert template['simulator_firmware'] == 'field'


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_scope_on_the_5_0_firmware_starts_up_homes_and_runs_a_z_stack(tmp_path):
    """The whole path on the 5.0 driver: the startup motion, which homes
    every axis, then a move, a home asked through the API, and a run that
    steps Z and captures at each slice."""
    settings = {'simulator_tier': 'firmware', 'simulator_firmware': '5.0'}
    settings['BF'] = {**complete_settings()['BF'], 'acquire': 'image'}
    settings['zstack'] = {'range_um': 20.0, 'step_size_um': 5.0, 'position': 'center'}
    session = _session(tmp_path, **settings)
    try:
        scope = session.scope
        assert type(scope._motion_driver) is El0940MotorBoard
        assert set(scope.capabilities.axes) == {'X', 'Y', 'Z'}

        session.startup_motion()
        scope.motion.move_z(5000.0)
        scope.motion.home()
        scope.motion.move_z(5000.0)
        outcome = session.protocol_runner.start_zstack('BF').result(timeout=COMPLETION_TIMEOUT)

        assert outcome.status == 'completed', outcome
        assert scope.motion.get_current_position('Z') == pytest.approx(5000.0, abs=1.0)
    finally:
        session.shutdown()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_stop_at_a_lowered_acceleration_is_taken_on_the_5_0_firmware(tmp_path):
    """Acceleration Max at 25 %: X at speed would take about 0.9 s to slow
    at that ramp on the simulated drivers' clock, past the 389 ms the board
    waits for a stop. The 5.0 board stops it at its part's ramp, so the
    stop is taken, and X rests short of where it was sent."""
    session = _session(tmp_path, simulator_tier='realistic', simulator_firmware='5.0')
    try:
        scope = session.scope
        session.startup_motion()
        session.set_acceleration_limit_pct(25)
        start_um = scope.motion.get_current_position('X')
        target_um = scope.motion.axis_limits('X').max_um
        moving = scope.motion.start_move_xy(x_um=target_um)
        # At speed past 20 mm: the ramp to full speed is about 16.5 mm.
        while scope.motion.get_current_position('X') < start_um + 20000.0:
            assert not moving.done(), 'X arrived before it was at speed'

        scope.motion.stop_motion()

        assert scope.motion.get_current_position('X') < target_um
    finally:
        session.shutdown()


def test_the_fast_tier_runs_no_firmware_whatever_the_setting_names(tmp_path):
    session = _session(tmp_path, simulator_tier='fast', simulator_firmware='5.0')
    try:
        assert isinstance(session.scope._motion_driver, SimulatedMotorBoard)
    finally:
        session.shutdown()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_unit_moved_to_the_5_0_firmware_comes_up_as_itself(tmp_path):
    """The board holds the unit file made from the unit's field one: the
    scope has the unit's name, axes and optics, and the board's own travel."""
    unit = unit_config('Z')
    unit['Serial Number'] = 'SN12074'
    session = ScopeSession.create(
        complete_settings(
            simulator_tier='firmware', simulator_firmware='5.0', live_folder=str(tmp_path)
        ),
        simulate=True,
        simulated_scope=SimulatedScope(unit_config=unit),
    )
    try:
        scope = session.scope
        assert set(scope.capabilities.axes) == {'Z'}
        assert scope.channel_identity.model == OEM_NAME
        assert scope.capabilities.lens_focal_length_mm == 61.5
        assert scope.diagnostics.motor_info.serial_number == '12074'
        assert scope.motion.axis_limits('Z').max_um == 14000.0
    finally:
        session.shutdown()


def test_a_unit_config_no_unit_file_can_be_made_from_is_refused(tmp_path):
    unit = unit_config('Z')
    unit['Axis Microsteps per mm / Objective'] = {'Z': 12345}
    with pytest.raises(ArgumentRefusedError) as refused:
        ScopeSession.create(
            complete_settings(
                simulator_tier='firmware', simulator_firmware='5.0', live_folder=str(tmp_path)
            ),
            simulate=True,
            simulated_scope=SimulatedScope(unit_config=unit),
        )
    assert (refused.value.reason, refused.value.argument) == ('wrong_kind', 'sim_unit_config')
    assert '12345' in refused.value.takes


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_unit_file_the_board_cannot_use_is_told_once_with_the_boards_words(
    tmp_path, monkeypatch, center_posts
):
    """The scope comes up with no axis: the motor part is up, its reason the
    unit file, told once though the fans are refused for the same file, and
    with nothing to home no home is driven at startup or when asked."""
    whole = MotorBoardSpec.image

    # a stand-in by design: only the file's bytes; the refusal is the firmware's.
    def damaged(spec):
        image = whole(spec)
        image.files['motorconfig2.json'] = b'{"Serial Number": '
        return image

    monkeypatch.setattr(MotorBoardSpec, 'image', damaged)
    session = _session(tmp_path, simulator_tier='firmware', simulator_firmware='5.0')
    try:
        (motor,) = [p for p in session.bring_up_record.parts if p.board == Board.MOTOR]
        assert (motor.up, motor.reason) == (True, 'unit_file_unusable')
        assert not session.scope.capabilities.axes
        session.startup_motion()
        with pytest.raises(HardwareCommandRefusedError) as refused:
            session.scope.motion.home()
        assert refused.value.reason == 'axis_absent'
        told = [p for p in center_posts if p.category == 'Motion']
        assert [p.reason for p in told] == ['unit_file_unusable']
        assert 'motorconfig2.json does not parse' in told[0].detail
    finally:
        session.shutdown()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_board_whose_unit_file_states_no_axis_comes_up_and_moves_nothing(tmp_path, center_posts):
    """A board that left its test stand waiting for a unit: the motor part is
    up with no fault to tell, no axis and no fan, so the startup motion homes
    nothing and a home or a move is refused."""
    session = ScopeSession.create(
        complete_settings(
            simulator_tier='firmware', simulator_firmware='5.0', live_folder=str(tmp_path)
        ),
        simulate=True,
        simulated_scope=SimulatedScope(
            unit_config=unit_config(''), motor_fan={'HiLo': 'none', 'PWM': 'none'}
        ),
    )
    try:
        scope = session.scope
        (motor,) = [p for p in session.bring_up_record.parts if p.board == Board.MOTOR]
        assert (motor.up, motor.reason) == (True, None)
        assert not scope.capabilities.axes
        assert scope.capabilities.fans == ()
        session.startup_motion()
        for asked in (scope.motion.home, lambda: scope.motion.move_z(100.0)):
            with pytest.raises(HardwareCommandRefusedError) as refused:
                asked()
            assert refused.value.reason == 'axis_absent'
        assert [p for p in center_posts if p.category == 'Motion'] == []
    finally:
        session.shutdown()
