# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Regression tests: tile overlap is a persisted system setting.

Tile overlap used to live only in the protocol panel's overlap spinner
and was read straight off the widget at scan time, so it reset to 0%
every launch. It is now promoted to settings['tiling_overlap_pct']:
the spinner is just the editor, and scan/apply read the persisted value (a scan
through the sequenced-capture config, Apply through
``ScopeSession.apply_tiling``).

These guard the two halves of that contract:
  - the key ships in the tracked settings.json schema default, so the
    settings_init default-merge backfills it into every user's
    current.json and the bare read never raises KeyError;
  - a scan config carries the setting, not the widget (Apply's read is
    pinned by test_a_protocol_is_tiled_and_stacked_through_the_api).

current.json is gitignored runtime state, not the schema source, so it
is intentionally not asserted here.
"""

from __future__ import annotations

import json
import pathlib
from tests.settings_fixtures import shipped_template


REPO = pathlib.Path(__file__).resolve().parent.parent


def test_tiling_overlap_percent_in_settings_schema():
    """The tracked settings.json default carries the key.

    settings_init merges missing settings.json keys into current.json at
    load, so shipping the default here backfills every existing user and
    the bare read in ScopeSession.apply_tiling never raises KeyError.
    """
    data = json.loads((REPO / 'data' / 'settings.json').read_text())
    assert 'tiling_overlap_pct' in data, (
        'data/settings.json must define tiling_overlap_pct so the '
        'default-merge backfills it and the persisted read does not KeyError'
    )


def test_scan_config_carries_the_persisted_overlap():
    """The overlap reaching a scan config is the persisted setting.

    The builder takes no overlap from its caller, so no panel can state one.
    """
    settings = shipped_template()
    settings['tiling_overlap_pct'] = 25.0

    from _lumascope.modules.config_helpers import get_sequenced_capture_config_from_settings
    from _lumascope.modules.labware_loader import WellPlateLoader
    from _lumascope.modules.objectives_loader import ObjectiveLoader

    config = get_sequenced_capture_config_from_settings(
        settings,
        objective_helper=ObjectiveLoader(),
        wellplate_loader=WellPlateLoader(),
        current_z=0.0,
    )

    assert config['tiling_overlap_pct'] == 25.0
