"""A relative move whose target is outside travel is refused, not clamped.

The absolute path refused an out-of-travel target, but the relative path
never looked at travel: it handed the offset to the driver, which turned
it into an absolute move and clamped it to the limit. A relative move past
the top of Z then reported success and left the stage at the limit,
somewhere nobody asked for -- the same wrong-place-with-a-clean-log the
absolute refusal exists to prevent. Click-to-center and autofocus steps
are relative moves. A jog is not: a person driving the stage by hand goes
to the end of travel (``tests/test_a_jog_past_travel_goes_to_the_end.py``).
"""

import pytest

from _lumascope.modules.exceptions import PositionOutOfRangeError
from tests.scope_fakes import build_scope, home_sim_scope


@pytest.fixture(scope='module')
def motion():
    """One homed simulated scope for the module: every test places its
    axis before it moves, and a refused move leaves the axis where it was."""
    scope = home_sim_scope(build_scope(simulate=True))
    scope._motion_driver.set_timing_mode('instant')
    yield scope.motion
    scope.disconnect()


def test_a_relative_move_past_the_top_of_travel_is_refused_and_nothing_moves(motion):
    motion.move_z(2000.0)
    z_max = motion.axis_limits('Z').max_um
    before = motion.get_current_position('Z')

    with pytest.raises(PositionOutOfRangeError):
        motion.move_z_by(z_max)

    assert motion.get_current_position('Z') == before


def test_a_relative_move_past_the_bottom_of_travel_is_refused_and_nothing_moves(motion):
    motion.move_xy(x_um=500.0)
    before = motion.get_current_position('X')

    with pytest.raises(PositionOutOfRangeError):
        motion.move_xy_by(dx_um=-1000.0)

    assert motion.get_current_position('X') == before


def test_a_relative_move_inside_travel_still_moves(motion):
    motion.move_z(2000.0)

    motion.move_z_by(1000.0)

    assert motion.get_current_position('Z') == pytest.approx(3000.0)


def test_a_relative_move_that_lands_exactly_on_the_limit_moves(motion):
    """The limit is inside travel, as the absolute refusal's bounds are."""
    z_max = motion.axis_limits('Z').max_um
    motion.move_z(z_max - 100.0)

    motion.move_z_by(100.0)

    assert motion.get_current_position('Z') == pytest.approx(z_max)
