# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A protocol naming an objective the catalogue lacks is refused alike at load, go-to-step and run.

2.3.0 named objectives by a bare label ("20x"), and its own shipped
``example_protocol.tsv`` does. 4.0's catalogue has no "20x", so a run refused
the file ``validation_failed``; but the load asked the turret's question
first and refused it ``objective_not_mounted`` ("Select the mounted
objective") on an LS850, or ``turret_objectives_unassigned`` ("Assign the
missing objectives") on an LS850T: words that send a person to glass that
does not exist, and not the reason a run gives for the same file, which the
load promises.

A catalogued objective this scope cannot put in the light path keeps its
turret or mounted reason: ``test_a_protocol_file_is_refused_at_load.py`` and
``test_going_to_a_step_is_the_sessions_move.py`` pin those.
"""

from __future__ import annotations

import pytest

from _lumascope.modules.exceptions import ProtocolRunRefusedError
from _lumascope.modules.protocol import Protocol
from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import TEST_TURRET_OBJECTIVES, home_sim_scope
from tests.settings_fixtures import complete_settings

# 2.3.0's data/example_protocol.tsv, its header whole and its first two steps.
_EXAMPLE_2_3_0 = (
    'LumaViewPro Protocol\n'
    'Version\t2\n'
    'Period\t20.0\n'
    'Duration\t48.0\n'
    'Labware\t96 well microplate\n'
    '\n'
    'Steps\n'
    'Name\tX\tY\tZ\tAuto_Focus\tColor\tFalse_Color\tIllumination\tGain\tAuto_Gain\t'
    'Exposure\tObjective\tWell\tTile\tZ-Slice\tCustom Step\tTile Group ID\tZ-Stack Group ID\n'
    '\t15.38\t11.24\t4950.0\tFalse\tBF\tFalse\t5.0\t1.0\tFalse\t2.0\t20x\tA1\t\t-1\tFalse\t-1\t-1\n'
    '\t24.38\t11.24\t4950.0\tFalse\tBF\tFalse\t5.0\t1.0\tFalse\t2.0\t20x\tA2\t\t-1\tFalse\t-1\t-1\n'
)


# parametrize-justified: each scope is its own session, and the two ask different turret questions.
@pytest.fixture(params=['LS850', 'LS850T'])
def homed_session(request, tmp_path):
    settings = complete_settings(microscope=request.param, live_folder=str(tmp_path))
    if request.param == 'LS850T':
        settings['turret_objectives'] = dict(TEST_TURRET_OBJECTIVES)
    built = ScopeSession.create(settings, simulate=True)
    home_sim_scope(built.scope)
    yield built
    built.shutdown()


def test_the_2_3_example_is_refused_with_the_runs_reason_and_words_at_each(homed_session, tmp_path):
    """Load, go-to-step and run start: ``validation_failed``, naming the label and where to change it."""
    path = tmp_path / 'example_protocol.tsv'
    path.write_text(_EXAMPLE_2_3_0)
    scope = homed_session.scope
    # The file as the load parses it, for the two callers that take a protocol.
    protocol = Protocol.from_file(
        file_path=path,
        tiling_grids=scope.protocols.tiling_grids(),
        unit=scope.channel_identity,
        wellplate_loader=scope.wellplate_loader,
    )

    with pytest.raises(ProtocolRunRefusedError) as at_load:
        homed_session.load_protocol(str(path))
    with pytest.raises(ProtocolRunRefusedError) as at_step:
        homed_session.go_to_step(protocol, 1, step_list_revision=protocol.step_list_revision)
    with pytest.raises(ProtocolRunRefusedError) as at_run:
        homed_session.protocol_runner.start_protocol(
            protocol=protocol, parent_dir=str(tmp_path / 'runs')
        )

    assert [at_load.value.reason, at_step.value.reason, at_run.value.reason] == [
        'validation_failed'
    ] * 3
    assert str(at_load.value) == str(at_run.value)
    not_listed = "Objective '20x' is not in this installation's Objective list"
    assert f'Step 1 (A1_BF): {not_listed}' in str(at_load.value)
    assert f'Step 2 (A2_BF): {not_listed}' in str(at_step.value)
    assert 'Step 1' not in str(at_step.value)
    for refusal in (at_load, at_step):
        assert 'Objective column to a name the Objective list shows' in str(refusal.value)
