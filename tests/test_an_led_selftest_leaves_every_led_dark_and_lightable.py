# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An LED selftest leaves every LED dark, able to light, and recorded so; a board without one is refused it.

The 5.0 LED board's selftest lights each channel in turn up to 500 mA and
darkens every one, a channel the API had lit included, so the API's record
would still call that one lit. ``DiagnosticsAPI.run_led_selftest`` writes the
all-off through the LED owner after it, however it ended. The field and 3.0
firmwares and the Classic's controller are refused it, and nothing is sent.
Everything here is the simulator's; nothing has run on a board.
"""

import functools

import pytest

import _lumascope.drivers.sim_wire.backend as sim_backend
from _lumascope.drivers.exceptions import BoardNoReplyError
from _lumascope.lib.led_selftest import LedSelftestFinding
from _lumascope.modules.exceptions import HardwareCommandRefusedError, MissingPart
from _lumascope.modules.lumascope_api.illumination import LedState
from _lumascope.modules.scope_parts import Part
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings


def _lit(illumination) -> list[int]:
    return [r.address for r in illumination.led_states if r.state is not LedState.DARK]


@pytest.fixture
def on_5_0(tmp_path):
    # The firmware tier by need: only it runs the 5.0 LED build.
    session = ScopeSession.create(
        complete_settings(
            live_folder=str(tmp_path / 'live'),
            microscope='LS850',
            simulator_tier='firmware',
            simulator_led_firmware='5.0',
        ),
        simulate=True,
    )
    yield session
    session.shutdown()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_selftest_states_what_it_found_and_leaves_every_led_dark_and_lightable(on_5_0):
    illumination, diagnostics = on_5_0.scope.illumination, on_5_0.scope.diagnostics
    illumination.led_on('BF', 100)
    assert _lit(illumination)

    selftest = diagnostics.run_led_selftest()

    assert selftest.ended_short is None
    assert {channel: tested.found for channel, tested in selftest.channels.items()} == (
        dict.fromkeys(range(8), LedSelftestFinding.FITTED)
    )
    at_100 = [level for level in selftest.channels[0].levels if level.commanded_ma == 100]
    assert [level.current_ma for level in at_100] == [pytest.approx(99.8, abs=0.1)]

    assert _lit(illumination) == []
    assert set(diagnostics.read_led_state().commanded_ma.values()) == {0}
    illumination.led_on('BF', 100)
    address = illumination.led_address_of('BF')
    assert diagnostics.measure_led_currents_ma()[address].current_ma == pytest.approx(99.8, abs=0.1)


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_selftest_the_board_stops_answering_is_ended_with_every_led_dark(on_5_0):
    """The board's answer to the start is lost and it goes on testing, so the
    all-off is what ends it."""
    illumination, diagnostics = on_5_0.scope.illumination, on_5_0.scope.diagnostics
    illumination.led_on('BF', 100)
    on_5_0.scope.simulation.drop_replies('led')

    with pytest.raises(BoardNoReplyError):
        diagnostics.run_led_selftest()

    assert _lit(illumination) == []
    state = diagnostics.read_led_state()
    assert (state.job, set(state.commanded_ma.values())) == (None, {0})


def test_a_board_that_takes_text_commands_is_refused_a_selftest(tmp_path):
    """The simulator's fast LED board speaks as the 3.0 firmware."""
    session = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path / 'live'), microscope='LS850'), simulate=True
    )
    try:
        with pytest.raises(HardwareCommandRefusedError) as refused:
            session.scope.diagnostics.run_led_selftest()
    finally:
        session.shutdown()
    assert (refused.value.reason, refused.value.missing) == (
        'not_on_this_scope',
        MissingPart(Part.LED_SELFTEST),
    )


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_firmware_without_a_selftest_is_refused_it_and_sent_nothing():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            sim_backend, 'LedBoardSpec', functools.partial(sim_backend.LedBoardSpec, oracle=True)
        )
        session = ScopeSession.create(
            complete_settings(simulator_tier='firmware', microscope='LS850T'),
            simulate=True,
        )
    try:
        illumination = session.scope.illumination
        illumination.led_on_by_address(0, 10)

        with pytest.raises(HardwareCommandRefusedError) as refused:
            session.scope.diagnostics.run_led_selftest()

        assert (refused.value.reason, refused.value.missing) == (
            'not_on_this_scope',
            MissingPart(Part.LED_SELFTEST),
        )
        # Nothing went to the board, the selftest's closing all-off included:
        # the light the API held is still lit, on the board as in the record.
        assert _lit(illumination) == [0]
        enabled, powered, code, _gain = session.scope._led_driver._backend.led_board.state('DAC')[0]
        assert enabled and powered and code > 0
    finally:
        session.shutdown()
