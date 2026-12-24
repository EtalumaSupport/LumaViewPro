# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Which serial LED board a scope came up with (`IlluminationAPI.board_identity`).

The port its driver holds, and for a board on the 5.0 firmware the build
and the chip its ``INFO`` stated: what a firmware update records, so that
the board it installs on is the one a person asked about. A board on no
serial port is named by nothing. Pinned on the simulated scope's boards,
behind the production drivers; nothing here has run on a board.
"""

import json

import pytest

from _lumascope.drivers import firmware_packages
from _lumascope.drivers.sim_wire.backend import LED_DEVICE
from _lumascope.modules.lumascope_api.illumination import LedBoardIdentity
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings

# The chip id every simulated board states, as its machine.unique_id() answers.
_SIMULATED_UID = 'e661410353494d01'


def _identity(tmp_path, **settings) -> LedBoardIdentity | None:
    session = ScopeSession.create(
        complete_settings(microscope='LS850', live_folder=str(tmp_path), **settings),
        simulate=True,
    )
    try:
        return session.scope.illumination.board_identity()
    finally:
        session.shutdown()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_5_0_led_board_is_named_by_its_port_its_build_and_its_chip(tmp_path):
    manifest = firmware_packages.BUILDS / firmware_packages.FIELD_LED_BUILD / 'MANIFEST.json'
    build = json.loads(manifest.read_text())['build']

    assert _identity(
        tmp_path, simulator_tier='firmware', simulator_led_firmware='5.0'
    ) == LedBoardIdentity(port=LED_DEVICE, build=build, uid=_SIMULATED_UID)


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_field_led_board_is_named_by_its_port_alone(tmp_path):
    """The field firmware states no build and no chip."""
    assert _identity(tmp_path, simulator_tier='firmware') == LedBoardIdentity(
        port=LED_DEVICE, build=None, uid=None
    )


def test_a_board_on_no_serial_port_is_named_by_nothing(tmp_path):
    """The fast tier's stand-in, as a Classic's LED on the camera's USB device."""
    assert _identity(tmp_path, simulator_tier='fast') is None
