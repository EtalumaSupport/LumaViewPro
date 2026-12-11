# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Find focus finds a focal plane millimetres from the stage, and never climbs past the objective's safe maximum.

The contract (``ProtocolRunner.start_autofocus`` / ``run_autofocus``,
``from_the_floor=True``): the sweep's first pass steps by the objective's
autofocus half-range from the floor focus (``MotionAPI.floor_focus_z_um``)
up to the objective's safe maximum Z (``MotionAPI.max_safe_z_um``), the
safe maximum its last target, whatever Z the stage stands at; the usual
autofocus passes follow, centred on its best, the first of them twice the
half-range either side so a second surface the sweep merged with the first
is searched too, each window cut at the floor and the ceiling. No move
the sweep chooses goes above the safe maximum. A final pass scoring
highest at the safe maximum fails ``best_at_safe_max`` and the stage goes
back where the run found it. An objective whose safe
maximum is not above the floor (60x, 100x) is refused
``no_room_above_the_floor`` before anything moves.

On the simulated EL-0940 (floor 4 mm, travel to 14 mm), its camera's
cells in focus at a plane the test sets, BF lit at 1 mA at an exposure
that does not clip; on the simulated LS720 (floor 2 mm), whose camera has
no focus model, the sweep's moves alone, a score by Z standing in.

Before: the only focus search swept the objective's autofocus window about
the stage's Z, 75 um either side at 10x, so a plane millimetres away was
never found (#875).
"""

from __future__ import annotations

import contextlib
import math

import pytest

from _lumascope.modules.exceptions import AutofocusFailedError, ProtocolRunRefusedError
from _lumascope.modules.scope_session import ScopeSession
from tests.af_drives import park_z, settled_z, z_asked
from tests.settings_fixtures import complete_settings

# Where the stage stands when Find focus is pressed: millimetres from
# every plane below.
_START_Z_UM = 4500.0
# Each objective's BF exposure at 1 mA: its cells' frame unclipped at focus.
_EXPOSURE_MS = {'1.25x Oly': 0.1, '2x Oly': 0.2, '4x Oly': 0.8, '10x Oly': 4.0}
# The 10x Oly's safe maximum on the EL-0940: the 4 mm floor, its 10 mm
# working distance, less 1 mm.
_CEILING_10X_UM = 13000.0
_RESULT_TIMEOUT_S = 180.0


@contextlib.contextmanager
def _homed_session(model: str, objective: str, start_z_um: float):
    """A homed simulated ``model`` on ``objective``, BF lit at 1 mA, the stage at ``start_z_um``."""
    session = ScopeSession.create(
        complete_settings(
            microscope=model,
            objective_id=objective,
            BF={
                'illumination_ma': 1.0,
                'exposure_ms': _EXPOSURE_MS.get(objective, 4.0),
                'gain_db': 0.0,
            },
        ),
        simulate=True,
        warn_pre_release=False,
    )
    try:
        session.scope.motion.home()
        park_z(session.scope, start_z_um)
        yield session
    finally:
        session.shutdown()


@contextlib.contextmanager
def _scope_with_a_plane_at(objective: str, plane_um: float):
    """A homed simulated LS850 on ``objective``, its cells in focus at ``plane_um``, the stage at ``_START_Z_UM``."""
    with _homed_session('LS850', objective, _START_Z_UM) as session:
        camera = session.scope._camera_driver
        camera.set_test_pattern(enabled=True, pattern='specimen')
        camera.set_focal_z(plane_um)
        yield session


def _find_focus(session, from_the_floor: bool = True):
    return session.protocol_runner.run_autofocus(
        'BF', from_the_floor=from_the_floor, timeout_s=_RESULT_TIMEOUT_S
    )


# --- A plane millimetres away is found ---------------------------------------

# The 10x Oly's first pass targets 4000 + 75 k um: 7187.5 lies mid-gap
# between two of them, the farthest a plane can be from the sweep's points.
_MID_GAP_10X_UM = 4000.0 + 75.0 * 42 + 37.5


@pytest.mark.slow
@pytest.mark.parametrize(
    # parametrize-justified: each objective and plane is its own scope, and
    # each case is a different place a plane sits against the sweep's
    # targets and bounds.
    ('objective', 'plane_um'),
    [
        ('10x Oly', 7200.0),
        ('10x Oly', _MID_GAP_10X_UM),
        # Inside the top half-range, below the ceiling.
        ('10x Oly', 12950.0),
        # A coarse best at the ceiling aims a final pass that finds the
        # plane below it.
        ('1.25x Oly', 7600.0),
        ('2x Oly', 8000.0),
        # Inside the top of the window a whole number of steps would leave
        # unswept.
        ('4x Oly', 13800.0),
    ],
)
def test_find_focus_ends_at_a_plane_millimetres_away_and_saves_it(objective, plane_um, monkeypatch):
    """The run ends with the stage within the final pass's step of the
    plane, that Z saved as BF's focus; every Z the sweep sent the stage to
    is at or below the objective's safe maximum, the first pass's last
    target. Only the ceiling is asserted: the backlash leg of an approach
    dips below the floor on the way down."""
    with _scope_with_a_plane_at(objective, plane_um) as session:
        scope = session.scope
        final_step_um = scope.objective(objective).min_autofocus_step_um
        ceiling_um = scope.motion.max_safe_z_um(objective)
        asked = z_asked(scope, monkeypatch)

        outcome = _find_focus(session)

        assert outcome.status == 'completed', outcome
        assert settled_z(scope) == pytest.approx(plane_um, abs=final_step_um), outcome
        assert session.settings['BF']['focus_z_um'] == pytest.approx(settled_z(scope), abs=0.01)
        assert max(asked) == pytest.approx(ceiling_um, abs=0.01), (ceiling_um, max(asked))


# --- Two surfaces the long sweep merged ---------------------------------------

# The 10x Oly's long sweep targets 4000 + 75 k um. A broad lower-scoring
# surface on a target (7300) and a sharp higher-scoring one 110 um below
# it, between two targets (7150, 7225), as a coverslip's top and the sample
# under it: the sweep's best is the upper one's target.
_UPPER_SURFACE_UM = 7300.0
_LOWER_SURFACE_UM = 7190.0


@pytest.mark.slow
def test_a_higher_scoring_surface_the_long_sweep_merged_with_another_is_where_find_focus_ends(
    monkeypatch,
):
    """The first window after the long sweep reaches the surface 110 um
    from the sweep's best, a step and a half, so the passes after it end
    on the one that scores highest. With that window one half-range either
    side, the run ends on the upper surface. It rests on one of that
    window's 36 um targets landing near the sharp surface; a change to that
    pass's step can move it."""
    with _homed_session('LS850', '10x Oly', _START_Z_UM) as session:
        _score_by_z(
            session,
            monkeypatch,
            (_UPPER_SURFACE_UM, 1e6, 40.0),
            (_LOWER_SURFACE_UM, 2e6, 10.0),
        )
        final_step_um = session.scope.objective('10x Oly').min_autofocus_step_um

        outcome = _find_focus(session)

        assert outcome.status == 'completed', outcome
        assert settled_z(session.scope) == pytest.approx(_LOWER_SURFACE_UM, abs=final_step_um), (
            outcome
        )


# --- A best at the safe maximum fails ------------------------------------------


def _reported(monkeypatch):
    """Every outcome reported from here on, each still reported."""
    from _lumascope.modules.notification_center import notifications

    reported = []
    real = notifications.report_outcome

    def recorded(outcome, *args, **kwargs):
        reported.append(outcome)
        return real(outcome, *args, **kwargs)

    monkeypatch.setattr(notifications, 'report_outcome', recorded)
    return reported


@pytest.mark.slow
def test_a_plane_above_the_safe_maximum_fails_and_the_stage_goes_back(monkeypatch):
    """The 10x's cells in focus a depth of field above its safe maximum:
    the final pass scores highest at the ceiling, which a focus above it
    and a curve still climbing do alike, so the run fails
    ``best_at_safe_max``, never moves above the ceiling, and puts the stage
    back where it found it.

    A depth of field above, the ceiling's frame still sees the plane; a
    plane hundreds of um above leaves every frame of the sweep on the
    score's floor, a sweep with nothing to focus on, which the autofocus
    does not yet tell from a faint sample."""
    with _scope_with_a_plane_at('10x Oly', _CEILING_10X_UM + 8.5) as session:
        asked = z_asked(session.scope, monkeypatch)
        reported = _reported(monkeypatch)

        outcome = _find_focus(session)

        assert (outcome.status, outcome.reason) == ('failed', 'autofocus_failed'), outcome
        assert [r.reason for r in reported if isinstance(r, AutofocusFailedError)] == [
            'best_at_safe_max'
        ], reported
        assert max(asked) <= _CEILING_10X_UM + 0.01, max(asked)
        assert settled_z(session.scope) == pytest.approx(_START_Z_UM, abs=0.01)


# --- An objective with no room above the floor is refused ---------------------


def test_an_objective_whose_safe_maximum_is_below_the_floor_is_refused_before_anything_moves(
    monkeypatch,
):
    """The 100x Meiji's safe maximum is 3.2 mm, under the 4 mm floor."""
    with _scope_with_a_plane_at('100x Meiji', 3000.0) as session:
        asked = z_asked(session.scope, monkeypatch)

        with pytest.raises(ProtocolRunRefusedError) as refused:
            session.protocol_runner.start_autofocus('BF', from_the_floor=True)

        assert refused.value.reason == 'no_room_above_the_floor'
        assert asked == []
        assert settled_z(session.scope) == pytest.approx(_START_Z_UM, abs=0.01)


# --- On the LS720, the floor at 2 mm ----------------------------------------------


def _score_by_z(session, monkeypatch, *peaks: tuple[float, float, float]):
    # a stand-in by design: the LS720's simulated FX2 camera has no focus
    # model, and the simulated specimen draws one surface, never two; so
    # the frame's score is the Z it was made at, each ``(z, height, width)``
    # peak on a floor.
    motion = session.scope.motion

    def score(image):
        z = motion.get_current_position('Z')
        return 1e5 + sum(
            height * math.exp(-(((z - at) / width) ** 2)) for at, height, width in peaks
        )

    monkeypatch.setattr('_lumascope.modules.autofocus_functions.autofocus_score', score)


@pytest.mark.slow
def test_on_the_ls720_a_sweep_stays_between_the_floor_and_the_safe_maximum(monkeypatch):
    """The 2x Oly's window there is 2 to 7.2 mm (its 6.2 mm working
    distance); a plane at 3 mm. Every Z the sweep chooses lies in the
    window, and the sweep reaches both ends. (The 2x, not a 40x: the
    LS720's simulated board moves in real time, and the 2x's coarse pass
    is six points to the 40x's ninety.)"""
    with _homed_session('LS720', '2x Oly', 2500.0) as session:
        floor_um = session.scope.motion.floor_focus_z_um
        ceiling_um = session.scope.motion.max_safe_z_um('2x Oly')
        assert (floor_um, ceiling_um) == pytest.approx((2000.0, 7200.0))
        _score_by_z(session, monkeypatch, (3000.0, 1e6, 300.0))
        asked = z_asked(session.scope, monkeypatch)

        outcome = _find_focus(session)

        assert outcome.status == 'completed', outcome
        assert max(asked) == pytest.approx(ceiling_um, abs=0.01), max(asked)
        assert min(asked) == pytest.approx(floor_um, abs=0.01), min(asked)


@pytest.mark.slow
def test_on_the_ls720_a_best_at_the_floor_is_a_focus_its_windows_cut_at_the_floor(monkeypatch):
    """The 1.25x Oly's best at the 2 mm floor: every later window reaching
    below it is cut there, so the run ends on the floor's focus, never
    ``travel_exhausted`` for a window under the floor."""
    with _homed_session('LS720', '1.25x Oly', 2500.0) as session:
        _score_by_z(session, monkeypatch, (2000.0, 1e6, 300.0))

        outcome = _find_focus(session)

        assert outcome.status == 'completed', outcome
        assert settled_z(session.scope) == pytest.approx(2000.0, abs=300.0)
