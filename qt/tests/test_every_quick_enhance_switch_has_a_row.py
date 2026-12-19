# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every Quick Enhance switch the recipe declares has its row in the Qt panel, in the recipe's order.

The switches are the recipe's (``QuickEnhanceSettings``' bool fields, each a
``quick_enhance.*`` setting); the panel holds only each row's words. A switch
added to the recipe without a row, or a row left for a switch it dropped,
fails here before the window ships without it.
"""

import dataclasses

from _lumascope.modules.quick_enhance import QuickEnhanceSettings
from qt.panels import post_processing


def test_every_quick_enhance_switch_has_a_row():
    switches = [
        field.name for field in dataclasses.fields(QuickEnhanceSettings) if field.type == 'bool'
    ]
    rows = [step for step, _words, _tip in post_processing._ENHANCE_SWITCHES]
    assert rows == switches
