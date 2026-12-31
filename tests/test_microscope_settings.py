# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A settings file never written and the image mode's own default name one mode."""

import _lumascope.modules.image_mode as image_mode
from tests.settings_fixtures import complete_settings


def test_the_default_image_mode_is_the_shipped_settings():
    # The template's mode, which every prepared store has, and the module's
    # default: were they to differ, a client reading the default and one
    # reading the store would start out disagreeing.
    assert complete_settings()['image_mode'] == image_mode.DEFAULT_IMAGE_MODE
