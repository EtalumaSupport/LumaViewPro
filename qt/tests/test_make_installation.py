# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``qt.testing.make_installation``: the folder a Qt check runs in holds what an installed scope holds."""

import json

from qt.testing import make_installation
from tests.settings_fixtures import installed_confirmation


def test_an_installation_holds_the_objective_confirmation_an_installed_scope_of_its_model_holds():
    """A turret model holds the turret's confirmation, a turretless one the objective it confirmed.

    The suite's ``installed_confirmation`` is the value an installed scope
    holds; a retired spelling would come up only through the load's legacy
    migration, and with that migration gone every check would meet an owed
    objective question.
    """
    held = {}
    for model in ('LS850', 'LS850T'):
        installation = make_installation(microscope=model, prefix='lvp_qt_confirmed_')
        try:
            settings = json.loads((installation.root / 'data' / 'settings.json').read_text())
            held[model] = (settings['objective_confirmed'], installed_confirmation(settings))
        finally:
            installation.remove()
    assert {model: written for model, (written, _) in held.items()} == {
        model: installed for model, (_, installed) in held.items()
    }
