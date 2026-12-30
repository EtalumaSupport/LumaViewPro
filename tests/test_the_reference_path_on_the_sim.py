# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A jog the API refuses is one warning under the API's title, and moves nothing, on a simulated scope.

Every jog, a button's or a wheel's, goes through ``qt.gestures.jog``, which
hands the API's member to the request routine; the turret's gestures are
``qt/tests/turret_refusals_in_process.py``'s.
"""

from __future__ import annotations

import pytest

from _lumascope.modules.notification_center import Severity
from _lumascope.modules.sequential_io_executor import IOTask
from qt import gestures
from tests.scope_fakes import home_sim_scope

_LS850T = {
    'microscope': 'LS850T',
    'objective_confirmed': True,
    'turret_objectives': {'1': '10x Oly', '2': '4x Oly', '3': None, '4': None},
}


def _jog(session, axis):
    """A fine jog of ``axis``, waited for until the lane has answered it."""
    gestures.jog(session, axis, 1, False)
    assert session.motion_executor.call(IOTask(action=lambda: None), 'settle', 30.0) is None


@pytest.mark.parametrize('sim_session', [_LS850T], indirect=True)
@pytest.mark.parametrize('axis', ['Z', 'X'])
def test_a_jog_with_the_objective_unknown_is_one_objective_unknown_warning(
    sim_session, axis, center_posts
):
    # Slot 3 has no objective assigned, so the step cannot be sized.
    motion = sim_session.scope.motion
    home_sim_scope(sim_session.scope)
    motion.move_turret(3)
    before = motion.target_positions
    center_posts.clear()

    _jog(sim_session, axis)

    assert motion.target_positions == before
    assert [(n.severity, n.title) for n in center_posts] == [
        (Severity.WARNING, 'Objective Unknown')
    ]
    assert 'turret slot 3 has no objective assigned' in center_posts[0].detail


@pytest.mark.parametrize('sim_session', [_LS850T], indirect=True)
@pytest.mark.parametrize('axis', ['Z', 'X'])
def test_a_jog_on_an_unhomed_scope_is_one_scope_not_homed_warning(sim_session, axis, center_posts):
    """The turret has no slot either, but the gate answers: a home is what helps."""
    before = sim_session.scope.motion.target_positions

    _jog(sim_session, axis)

    assert sim_session.scope.motion.target_positions == before
    assert [(n.severity, n.title) for n in center_posts] == [(Severity.WARNING, 'Scope Not Homed')]
