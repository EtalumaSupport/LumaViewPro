# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The support report's LED files state the LED board's firmware and what the board answers.

The version is the one the board stated at connect (``diagnostics.led_info``),
so a board the report cannot send ``INFO`` as text still has its firmware
named in the bundle. The 5.0 LED board is that board: it has no text command
channel, and its report said only that the section was not supported.
Everything here is the simulator's; nothing has run on a board.
"""

import pytest

from _lumascope.drivers.protocols import LedSelftestChannelNow, LedSelftestNow, LedStateNow
from _lumascope.lib.led_selftest import LedSelftestFinding
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.tech_support_report import TechSupportReport
from tests.settings_fixtures import complete_settings


def _session(tmp_path, **settings) -> ScopeSession:
    return ScopeSession.create(
        complete_settings(microscope='LS850', live_folder=str(tmp_path / 'live'), **settings),
        simulate=True,
    )


def _led_file(session, tmp_path) -> str:
    TechSupportReport(session)._step_firmware_info(tmp_path)
    return (tmp_path / 'firmware_info' / 'led_info.txt').read_text(encoding='utf-8')


@pytest.mark.parametrize(
    'settings',
    [
        # The firmware tier by need: only it runs the 5.0 LED build.
        {'simulator_tier': 'firmware', 'simulator_led_firmware': '5.0'},
        {'simulator_tier': 'fast'},
    ],
    ids=['a 5.0 board, which takes no text', 'a board asked INFO as text'],
)
def test_the_led_file_states_the_version_the_board_stated_at_connect(tmp_path, settings):
    session = _session(tmp_path, **settings)
    try:
        version = session.scope.diagnostics.led_info.firmware_version
        assert version is not None, 'the simulated LED board stated no firmware version'

        text = _led_file(session, tmp_path)
    finally:
        session.shutdown()

    assert f'Firmware version (read at connect): {version}\n' in text


@pytest.fixture
def on_5_0(tmp_path):
    session = _session(tmp_path, simulator_tier='firmware', simulator_led_firmware='5.0')
    yield session
    session.shutdown()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_5_0_boards_led_sections_are_what_the_board_answered(on_5_0, tmp_path):
    """Its record, each channel's measured current, its I2C bus and what it
    counts as lit; one channel is lit, so a section that read nothing, or
    another channel, shows."""
    scope = on_5_0.scope
    address = scope.illumination.led_address_of('BF')
    scope.illumination.led_on('BF', 100)

    led_file = _led_file(on_5_0, tmp_path)
    peripherals = (tmp_path / 'firmware_info' / 'peripherals.txt').read_text(encoding='utf-8')

    assert f'  build: {scope.diagnostics.led_info.build}\n' in led_file
    assert '  calibrated: False\n' in led_file
    assert 'I2C Scan: no device answered\n' in peripherals
    readings, state = peripherals.split('LED Board State')
    assert 'all off' not in readings
    assert readings.count(' mA, cathode ') == 8
    assert f'  CH{address}: 99.8 mA, cathode ' in readings
    assert f'  CH{address}: 100 mA\n' in state and state.count(': 0 mA\n') == 7
    assert '  ADC: ok\n' in state
    assert 'Not supported' not in led_file + peripherals


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_5_0_board_whose_adc_cannot_be_trusted_is_said_so_with_what_it_cannot_measure(
    on_5_0, tmp_path, monkeypatch
):
    """The wrong chip by the ID it gave, a chip that misread every dark
    channel, and one that misread some, each named."""
    said = {
        (0xFFFF, ()): 'ADC: missing or wrong, it gave ID 0xFFFF; no current is measured\n',
        (None, tuple(range(8))): 'ADC: bad, it gave no channel a dark reading with nothing lit; '
        'no current is measured\n',
        (None, (2, 5)): 'ADC: ok but for CH2, CH5: current while dark, or sense railed; '
        'no current is measured there\n',
    }
    unsaid = []
    for case, ((wrong_id, misread), words) in enumerate(said.items()):
        # a stand-in by design: no setting starts a simulated scope with a bad
        # ADC; the driver's read of each is pinned on the simulated board.
        state = LedStateNow((0.0,) * 8, wrong_id, misread, job=None)
        monkeypatch.setattr(on_5_0.scope._led_driver, 'led_state_now', lambda state=state: state)
        folder = tmp_path / str(case)
        folder.mkdir()
        _led_file(on_5_0, folder)
        peripherals = (folder / 'firmware_info' / 'peripherals.txt').read_text(encoding='utf-8')
        if words not in peripherals:
            unsaid.append(words)
    assert unsaid == []


def test_a_board_that_states_no_count_gets_no_state_section(tmp_path):
    session = _session(tmp_path, simulator_tier='fast')
    try:
        _led_file(session, tmp_path)
    finally:
        session.shutdown()
    peripherals = (tmp_path / 'firmware_info' / 'peripherals.txt').read_text(encoding='utf-8')
    assert 'LED Board State' not in peripherals


def _selftest_file(session, folder) -> str:
    folder.mkdir()
    TechSupportReport(session)._step_firmware_tests(folder)
    return (folder / 'firmware_tests' / 'led_selftest.txt').read_text(encoding='utf-8')


@pytest.mark.firmware_tier
def test_a_5_0_boards_selftest_is_written_channel_by_channel(on_5_0, tmp_path):
    text = _selftest_file(on_5_0, tmp_path / 'report')

    assert text.count(': LED fitted\n') == 8
    assert text.count('  at 100 mA: read 99.8 mA\n') == 8
    assert text.endswith('\nEnded: every channel was reached\n')


@pytest.mark.firmware_tier
def test_a_selftest_that_ended_early_says_why_and_what_it_did_not_test(
    on_5_0, tmp_path, monkeypatch
):
    # a stand-in by design: no setting starts a simulated scope with an empty
    # or misread channel; the driver's read of each is pinned on the board.
    found = (
        LedSelftestChannelNow(LedSelftestFinding.FITTED, ((0.1, 0.5), (500.0, None))),
        LedSelftestChannelNow(LedSelftestFinding.ABSENT, ()),
        LedSelftestChannelNow(LedSelftestFinding.MISREAD, ()),
        LedSelftestChannelNow(LedSelftestFinding.UNTESTED, ()),
    )
    monkeypatch.setattr(
        on_5_0.scope._led_driver, 'run_selftest', lambda: LedSelftestNow(found, 'stopped')
    )
    assert _selftest_file(on_5_0, tmp_path / 'report') == (
        'LED SELFTEST:\n\n'
        'CH0: LED fitted\n'
        '  at 0.1 mA: read 0.5 mA\n'
        '  at 500 mA: read past what the board measures\n'
        'CH1: no LED\n'
        'CH2: not tested: current while dark, or sense railed\n'
        'CH3: not tested: the selftest ended before it\n'
        '\nEnded early: stopped\n'
    )


@pytest.mark.firmware_tier
def test_a_selftest_the_board_did_not_answer_is_written_in_its_words(on_5_0, tmp_path):
    on_5_0.scope.simulation.drop_replies('led')
    assert 'not read: ' in _selftest_file(on_5_0, tmp_path / 'report')
