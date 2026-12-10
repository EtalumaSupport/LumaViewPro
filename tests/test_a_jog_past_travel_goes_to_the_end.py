# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A jog that would pass either end of an axis's travel goes to that end, told quietly.

``start_jog``'s contract: a jog is a person driving the stage by hand -- the
wheel's focus, the jog buttons -- so a step past the end of travel goes as
far as it goes, and a jog asked at the end, toward it, stays there. A jog
used to share the relative move's refusal, so a wheel focusing down at 4x
was stopped short of the bottom by a "Position Out of Range" dialog on each
tick that overshot. A move by an exact distance still refuses
(``tests/test_relative_move_travel_bound.py``).
"""

import logging

import pytest

from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings

_CLAMPED = 'JogClampedToTravel'


@pytest.fixture(scope='module')
def motion(tmp_path_factory):
    """A homed simulated LS850T at its 4x: a coarse Z step of 277.5 um, the step #878 met."""
    session = ScopeSession.create(
        complete_settings(
            live_folder=str(tmp_path_factory.mktemp('live')),
            microscope='LS850T',
            turret_objectives={'1': '4x Oly', '2': None, '3': None, '4': None},
        ),
        simulate=True,
    )
    scope = session.scope
    home_sim_scope(scope)
    scope.motion.move_turret(1)
    scope._motion_driver.set_timing_mode('instant')
    yield scope.motion
    session.shutdown()


def _clamp_lines(caplog):
    return [r for r in caplog.records if r.name == 'LVP.outcomes' and _CLAMPED in r.getMessage()]


def test_a_z_jog_down_past_the_bottom_goes_to_the_bottom_and_is_told_once_quietly(motion, caplog):
    z_min = motion.axis_limits('Z').min_um
    motion.move_z(z_min + 100.0)
    caplog.set_level(logging.INFO, logger='LVP.outcomes')

    motion.start_jog('Z', -1, coarse=True).result()

    assert motion.get_current_position('Z') == pytest.approx(z_min)
    [line] = _clamp_lines(caplog)
    assert line.levelno == logging.INFO


def test_a_z_jog_up_past_the_top_goes_to_the_top(motion):
    z_max = motion.axis_limits('Z').max_um
    motion.move_z(z_max - 100.0)

    motion.start_jog('Z', 1, coarse=True).result()

    assert motion.get_current_position('Z') == pytest.approx(z_max)


@pytest.mark.parametrize('end', ['min_um', 'max_um'])
def test_an_x_jog_past_either_end_goes_to_that_end(motion, end):
    limits = motion.axis_limits('X')
    edge = getattr(limits, end)
    toward = -1 if end == 'min_um' else 1
    motion.move_xy(x_um=edge - toward * 10.0)

    motion.start_jog('X', toward, coarse=True).result()

    assert motion.get_current_position('X') == pytest.approx(edge)


def test_a_jog_at_the_end_toward_it_stays_there_and_tells_nothing(motion, caplog):
    z_min = motion.axis_limits('Z').min_um
    motion.move_z(z_min)
    caplog.set_level(logging.INFO, logger='LVP.outcomes')

    motion.start_jog('Z', -1, coarse=True).result()

    assert motion.get_current_position('Z') == pytest.approx(z_min)
    assert _clamp_lines(caplog) == []


def test_a_jog_inside_travel_moves_its_full_step_and_tells_nothing(motion, caplog):
    motion.move_z(2000.0)
    step = motion.jog_step_um('Z', coarse=True)
    caplog.set_level(logging.INFO, logger='LVP.outcomes')

    motion.start_jog('Z', -1, coarse=True).result()

    assert motion.get_current_position('Z') == pytest.approx(2000.0 - step)
    assert _clamp_lines(caplog) == []
