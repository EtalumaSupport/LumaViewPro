# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The bench's installations: each condition's is built beside ``make_installation``'s links, never over them."""

import json

from qt.bench import bench


def test_every_conditions_installation_is_built_with_kivys_launch_and_its_settings():
    """Every condition the bench runs on the simulator gets its folder: what the
    Kivy window needs is there, and the condition's settings are the ones written.

    A name linked both by ``make_installation`` and by the bench raises at the
    second link, and the bench's simulator runs all stop there.
    """
    built = {}
    for condition, spec in bench.CONDITIONS.items():
        installation = bench.installation_for(condition)
        try:
            root = installation.root
            settings = json.loads((root / 'data' / 'settings.json').read_text(encoding='utf-8'))
            built[condition] = {
                'kivy_launch': (root / 'ui').is_dir() and (root / 'lumaviewpro.py').is_file(),
                'settings': {key: settings[key] for key in spec['settings']},
            }
        finally:
            installation.remove()
    assert built == {
        condition: {'kivy_launch': True, 'settings': spec['settings']}
        for condition, spec in bench.CONDITIONS.items()
    }
