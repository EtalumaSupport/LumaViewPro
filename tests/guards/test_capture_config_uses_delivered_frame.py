# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A capture config carries the frame size the settings hold.

``settings['frame']`` is written from the geometry the camera delivered,
never from a size a person has typed and not applied, so a config that took
its size from anywhere else would describe a geometry no camera is at.
"""

from _lumascope.modules.config_helpers import get_sequenced_capture_config_from_settings
from _lumascope.modules.labware_loader import WellPlateLoader
from _lumascope.modules.objectives_loader import ObjectiveLoader
from tests.settings_fixtures import shipped_template


def test_config_carries_the_frame_the_settings_hold():
    settings = shipped_template()
    frame = {'width': 1024, 'height': 768}
    assert settings['frame'] != frame
    settings['frame'] = dict(frame)

    config = get_sequenced_capture_config_from_settings(
        settings,
        objective_helper=ObjectiveLoader(),
        wellplate_loader=WellPlateLoader(),
        current_z=0.0,
    )

    assert config['frame_dimensions'] == frame
