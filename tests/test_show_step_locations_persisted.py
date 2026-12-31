# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Show step locations is a persisted system setting.

The toggle once wrote no setting, so it reset to off at every launch. The
tracked ``data/settings.json`` carries the key, so the default merge backfills
every user's ``current.json``. The stage map's drawing of the setting is
pinned in ``qt/tests/test_motion_panel.py``.
"""

from __future__ import annotations

import json
import pathlib


REPO = pathlib.Path(__file__).resolve().parent.parent


def test_show_step_locations_in_settings_schema():
    """The tracked settings.json default carries the key for the merge to backfill."""
    data = json.loads((REPO / 'data' / 'settings.json').read_text())
    assert 'show_step_locations' in data, (
        'data/settings.json must define show_step_locations so the '
        'default-merge backfills it and the persisted read does not KeyError'
    )
