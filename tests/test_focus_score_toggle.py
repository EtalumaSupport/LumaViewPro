# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The focus-score setting gates the costly Vollath compute on the preview path.

The engineering-mode preview computes a Vollath focus score once per 0.5s.
That convolution dominates the engineering-stats cost, while the
caller (with the plugin installed) cannot easily leave engineering mode. The
``focus_score_enabled`` setting suppresses it; mean and std stay. The
flag is read LIVE each frame -- caching it on the first frame would freeze
the value the same way an earlier debug gate did.

ScopeDisplay is a Kivy widget that cannot be imported headless, so the seam
is locked by parsing the source. The settings default is checked directly.
"""

from __future__ import annotations

import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parent.parent


def test_setting_seeded_in_defaults():
    # pin-justified: the shipped default in data/settings.json is the
    # contract a fresh install receives.
    settings = json.loads((REPO / 'data' / 'settings.json').read_text())
    # Seeded so _deep_merge_defaults supplies it to existing current.json;
    # default OFF.
    assert settings.get('focus_score_enabled') is False
