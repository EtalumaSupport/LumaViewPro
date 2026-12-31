# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Which firmware a simulated EL-0940 LED board runs (``simulator_led_firmware``).

The setting sits beside ``simulator_firmware``, the motor board's, and is
chosen apart from it: on the firmware and realistic tiers it chooses the
field firmware behind `LEDBoard`, as shipped, or the 5.0 firmware's LED
build for the boards in the field behind `El0940LedBoard`. The fast tier
runs no firmware and does not read it.

A scope on the 5.0 LED board is the first whose board states a total, so
the API's refusal of a light past it is pinned here on that board, through
Python and through REST. Everything here is the simulator's; nothing has
run on a board.
"""

import json
import pathlib

import pytest
from fastapi.testclient import TestClient

from _lumascope.drivers.el0940_ledboard import El0940LedBoard
from _lumascope.drivers.ledboard import LEDBoard
from _lumascope.drivers.simulated_ledboard import SimulatedLEDBoard
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    HardwareCommandRefusedError,
    MissingPart,
)
from _lumascope.lib.led_selftest import LedSelftestFinding
from _lumascope.modules.lumascope_api.illumination import LedState
from _lumascope.modules.lumascope_api.simulation import SimulatedScope
from _lumascope.modules.scope_parts import Board, Part
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.app import build_app
from tests.settings_fixtures import complete_settings
from tests.stock_channels import LED0, LED1, LED2
from tests.test_a_run_needs_every_axis_position import COMPLETION_TIMEOUT


def _session(tmp_path, **settings) -> ScopeSession:
    return ScopeSession.create(
        complete_settings(microscope='LS850', live_folder=str(tmp_path), **settings),
        simulate=True,
    )


@pytest.fixture
def on_5_0(tmp_path):
    """A session whose LED board runs the 5.0 build and whose motor board
    runs the field firmware."""
    session = _session(tmp_path, simulator_tier='firmware', simulator_led_firmware='5.0')
    yield session
    session.shutdown()


def _lit(scope) -> dict[int, float]:
    return {
        r.address: r.illumination_ma
        for r in scope.illumination.led_states
        if r.state is LedState.LIT
    }


def test_the_template_ships_the_field_firmware():
    template = json.loads(pathlib.Path('data/settings.json').read_text(encoding='utf-8'))
    assert template['simulator_led_firmware'] == 'field'


def test_the_fast_tier_runs_no_firmware_whatever_the_setting_names(tmp_path):
    session = _session(tmp_path, simulator_tier='fast', simulator_led_firmware='5.0')
    try:
        assert isinstance(session.scope._led_driver, SimulatedLEDBoard)
    finally:
        session.shutdown()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_each_board_runs_the_firmware_its_own_setting_names(tmp_path):
    """One board on each firmware: the state of a unit between the two
    boards' updates."""
    session = _session(
        tmp_path,
        simulator_tier='firmware',
        simulator_firmware='5.0',
        simulator_led_firmware='field',
    )
    try:
        assert type(session.scope._led_driver) is LEDBoard
        assert session.scope.capabilities.max_led_total_ma is None
    finally:
        session.shutdown()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_scope_on_the_5_0_led_board_measures_its_currents_and_states_its_facts(on_5_0):
    """With no engineering mode entered; the board has no calibration file,
    so it drives by the default figures."""
    scope = on_5_0.scope
    address = scope.illumination.led_address_of('BF')
    scope.illumination.led_on('BF', 100)
    currents = scope.diagnostics.measure_led_currents_ma()
    assert set(currents) == set(range(8))
    assert {a for a, read in currents.items() if read.current_ma > 1} == {address}
    assert currents[address].current_ma == pytest.approx(99.8, abs=0.1)

    info = scope.diagnostics.led_info
    assert (info.command_set, info.reset_cause, info.calibrated) == (None, 'power', False)
    assert info.build and info.uid


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_scope_on_the_5_0_led_board_reads_what_the_board_counts_as_lit(on_5_0):
    scope = on_5_0.scope
    address = scope.illumination.led_address_of('BF')
    scope.illumination.led_on('BF', 100)
    state = scope.diagnostics.read_led_state()
    assert state.commanded_ma == {**dict.fromkeys(range(8), 0.0), address: 100.0}
    assert (state.wrong_adc_id, state.misread_channels, state.job) == (None, (), None)
    assert state.off_nominal_channels == ()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_scope_on_the_5_0_led_board_with_nothing_on_its_i2c_bus_scans_no_address(on_5_0):
    assert on_5_0.scope.diagnostics.scan_led_i2c() == ()


def test_an_led_board_without_the_state_or_the_scan_is_refused_each_naming_the_part(tmp_path):
    session = _session(tmp_path, simulator_tier='fast')
    diagnostics = session.scope.diagnostics
    refusals = {}
    try:
        for read, part in (
            (diagnostics.read_led_state, Part.LED_STATE),
            (diagnostics.scan_led_i2c, Part.LED_I2C_SCAN),
        ):
            with pytest.raises(HardwareCommandRefusedError) as refused:
                read()
            refusals[part] = (refused.value.reason, refused.value.missing)
    finally:
        session.shutdown()
    assert refusals == {
        part: ('not_on_this_scope', MissingPart(part))
        for part in (Part.LED_STATE, Part.LED_I2C_SCAN)
    }


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_scope_on_the_5_0_led_board_publishes_the_limits_the_board_states(on_5_0):
    scope = on_5_0.scope
    assert type(scope._led_driver) is El0940LedBoard
    assert (scope.capabilities.max_led_ma, scope.capabilities.max_led_total_ma) == (1000, 3000)


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_light_is_lit_on_the_boards_step_darkened_and_all_darkened(on_5_0):
    """``led_on``, ``led_off`` and ``leds_off`` through the API: a request
    is commanded and recorded on the 5.0 board's step of 0.1 mA."""
    illumination = on_5_0.scope.illumination
    address = {
        name: on_5_0.scope.channel_identity.find(name).led_addresses[0] for name in (LED0, LED1)
    }

    assert illumination.led_on(LED0, 100.26) == pytest.approx(100.3)
    assert illumination.led_on(LED1, 0.04) == pytest.approx(0.1)
    assert _lit(on_5_0.scope) == pytest.approx({address[LED0]: 100.3, address[LED1]: 0.1})

    illumination.led_off(LED0)
    assert _lit(on_5_0.scope) == pytest.approx({address[LED1]: 0.1})

    illumination.leds_off()
    assert _lit(on_5_0.scope) == {}


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_light_past_the_boards_total_is_refused_by_the_api_through_python_and_rest(on_5_0):
    """Three channels at the channel's limit are the board's total. A
    fourth is refused before anything is written, the same to a wire
    client, and every LED is as it was."""
    illumination = on_5_0.scope.illumination
    for channel in (LED0, LED1, LED2):
        illumination.led_on(channel, 1000)
    lit = _lit(on_5_0.scope)

    with pytest.raises(ArgumentRefusedError) as python:
        illumination.led_on('BF', 1)
    with TestClient(build_app(on_5_0)) as client:
        answer = client.post(
            '/api/v1/scope/illumination/led_on', json={'channel': 'BF', 'illumination_ma': 1}
        )

    assert (python.value.reason, python.value.value, python.value.takes) == (
        'led_total_exceeded',
        3001,
        '3000 mA',
    )
    assert (answer.status_code, answer.json()['reason']) == (409, 'led_total_exceeded')
    assert _lit(on_5_0.scope) == lit
    # The board agrees the three are lit and takes a fourth once one is dark:
    # had a refused light reached it, its own count would refuse this one.
    illumination.led_off(LED0)
    assert illumination.led_on('BF', 1000) == pytest.approx(1000)


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_scope_on_the_5_0_led_board_shows_a_channel_takes_a_still_and_runs_a_protocol(tmp_path):
    """The whole path on the 5.0 LED driver: a channel shown and lit, a
    still of it, and a run that lights its channel at each slice."""
    settings = {'simulator_tier': 'firmware', 'simulator_led_firmware': '5.0'}
    settings['BF'] = {**complete_settings()['BF'], 'acquire': 'image'}
    settings['zstack'] = {'range_um': 20.0, 'step_size_um': 5.0, 'position': 'center'}
    session = _session(tmp_path, **settings)
    try:
        session.startup_motion()
        session.scope.motion.move_z(5000.0)

        session.show_channel('BF')
        session.light_shown_channel(True)
        lit = _lit(session.scope)
        still = session.capture_still()
        outcome = session.protocol_runner.start_zstack('BF').result(timeout=COMPLETION_TIMEOUT)

        bf = session.scope.channel_identity.find('BF').led_addresses[0]
        assert lit[bf] > 0
        assert still.record.illumination_by_address_ma[bf] == pytest.approx(lit[bf])
        assert outcome.status == 'completed', outcome
    finally:
        session.shutdown()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_channel_with_no_led_is_found_absent_and_the_others_fitted(tmp_path):
    session = ScopeSession.create(
        complete_settings(
            microscope='LS850',
            live_folder=str(tmp_path),
            simulator_tier='firmware',
            simulator_led_firmware='5.0',
        ),
        simulate=True,
        simulated_scope=SimulatedScope(empty_led_channels=(1, 7)),
    )
    try:
        found = {
            address: channel.found
            for address, channel in session.scope.diagnostics.run_led_selftest().channels.items()
        }
    finally:
        session.shutdown()
    fitted, absent = LedSelftestFinding.FITTED, LedSelftestFinding.ABSENT
    assert found == {**dict.fromkeys(range(8), fitted), 1: absent, 7: absent}


def test_channels_with_no_led_are_refused_where_no_led_firmware_would_read_them():
    """Each case, refused before anything starts, names the argument."""
    cases = {
        'the fast tier': ({'simulator_tier': 'fast'}, {}),
        'an FX2 LED board': ({'simulator_tier': 'firmware', 'microscope': 'LS620'}, {}),
        'an LED board running no firmware': (
            {'simulator_tier': 'firmware'},
            {'boards_without_firmware': frozenset({Board.LED})},
        ),
    }
    wrong = []
    for case, (settings, record) in cases.items():
        try:
            ScopeSession.create(
                complete_settings(**settings),
                simulate=True,
                simulated_scope=SimulatedScope(empty_led_channels=(1,), **record),
            ).shutdown()
        except ArgumentRefusedError as refused:
            if (refused.reason, refused.argument) != (
                'needs_simulated_firmware',
                'sim_empty_led_channels',
            ):
                wrong.append(f'{case}: {refused.reason} {refused.argument}')
        else:
            wrong.append(f'{case}: not refused')
    assert not wrong, wrong


def test_a_channel_the_led_board_does_not_have_cannot_be_empty():
    with pytest.raises(ArgumentRefusedError) as refused:
        SimulatedScope(empty_led_channels=(8,))
    assert (refused.value.reason, refused.value.argument) == ('fault_bound', 'empty_led_channels')
