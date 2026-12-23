# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A home of a part the scope does not have is refused when it is asked.

Every motion command asks whether its hardware is there before it is put
on the io lane. ``start_home`` took the scope and put the home on the lane
first, and the home's body asked there: after the motor board was lost, or
for the turret of a scope without one, the caller got an operation (a 202
over REST) that then failed. The refusal now comes at the call, and the
scope is never taken for a home that cannot run.
"""

from __future__ import annotations

import pytest

from _lumascope.modules.exceptions import HardwareCommandRefusedError
from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings


@pytest.fixture
def session():
    """A homed LS850: a motorized scope with no turret."""
    s = ScopeSession.create(complete_settings(microscope='LS850'), simulate=True)
    try:
        home_sim_scope(s.scope)
        yield s
    finally:
        s.shutdown()


def test_a_home_after_the_motor_board_is_lost_is_refused_not_connected(session):
    scope = session.scope
    scope.simulation.unplug('motor')
    # The pulled cable is found by the next exchange with the board: a move
    # by a distance reads where Z is first.
    with pytest.raises(HardwareCommandRefusedError):
        scope.motion.move_z_by(10.0)
    assert not scope.motor_connected

    with pytest.raises(HardwareCommandRefusedError) as refused:
        scope.motion.start_home()
    assert refused.value.reason == 'not_connected'
    assert session._activity_claim.holder is None, 'the scope is not taken for the home'


def test_a_turret_home_on_a_scope_without_one_is_refused_axis_absent(session):
    with pytest.raises(HardwareCommandRefusedError) as refused:
        session.scope.motion.start_home('T')
    assert refused.value.reason == 'axis_absent'
    assert session._activity_claim.holder is None, 'the scope is not taken for the home'
