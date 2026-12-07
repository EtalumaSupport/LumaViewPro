# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The support report's LED file states the LED firmware's version, as the motor file states the motor's.

The version is the one the board stated at connect (``diagnostics.led_info``),
so a board the report cannot send ``INFO`` as text still has its firmware
named in the bundle. The 5.0 LED board is that board: it has no text command
channel, and its report said only that the section was not supported.
Everything here is the simulator's; nothing has run on a board.
"""

import pytest

from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.tech_support_report import TechSupportReport
from tests.settings_fixtures import complete_settings


def _session(tmp_path, **settings) -> ScopeSession:
    return ScopeSession.create(
        complete_settings(microscope='LS850', live_folder=str(tmp_path / 'live'), **settings),
        simulate=True,
        warn_pre_release=False,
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
