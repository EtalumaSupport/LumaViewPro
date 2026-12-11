# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A turret slot assigned an objective the catalogue lacks is refused with that fact's own reason.

``ObjectiveUnknownError`` names two different facts about the catalogue:
an objective a caller or a step named that it does not hold
(``'objective_not_in_catalog'``), and the slot in the light path assigned
one it does not hold (``'slot_objective_not_in_catalog'``), whose remedy is
to assign the objective installed there. A saved settings file that
assigns a slot a name the installation's catalogue no longer holds reaches
the second at the first read of the objective.
"""

import pytest

from _lumascope.modules.exceptions import ObjectiveUnknownError
from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import TEST_TURRET_OBJECTIVES, home_sim_scope
from tests.settings_fixtures import complete_settings
from tests.test_a_command_for_absent_motion_hardware_is_refused import _settings


def test_the_slot_in_the_light_path_names_an_objective_the_catalogue_lacks(tmp_path):
    settings = _settings(tmp_path, microscope='LS850T')
    settings['turret_objectives'] = {**TEST_TURRET_OBJECTIVES, 1: 'No Such Objective'}
    session = ScopeSession.create(complete_settings(**settings), simulate=True)
    try:
        home_sim_scope(session.scope)
        assert session.scope.motion.turret_status.slot == 1

        with pytest.raises(ObjectiveUnknownError) as refused:
            _ = session.objective_id
        assert refused.value.reason == 'slot_objective_not_in_catalog'
        assert refused.value.slot == 1
    finally:
        session.shutdown()
