# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A simulated pattern's focus score is highest at the focal Z and falls on both sides.

The cells and the Ronchi ruling were drawn through the objective's in-focus
resolution and the focus target was not: its one-pixel grid lines scored
higher under Vollath F4 slightly blurred than sharp, so its score peaked
about half a depth of field off focus at 20x and 40x, and the simulator
could not show an autofocus landing at focus. Every drawing now goes
through the one in-focus resolution, at binning 1, and is binned after,
as the sensor sums it.

Then the cells showed in brightfield as a dark field shows them, and at
10x the bright parts clipped and pulled the score off focus. In a bright
field they now pass a share of the light, and an autofocus on them in
brightfield finds a curve that falls on both sides of focus by well more
than the drift changes a score.
"""

from __future__ import annotations

import itertools

import cv2
import numpy as np
import pytest

from _lumascope.drivers.simulated_camera import SimulatedCamera
from _lumascope.modules import autofocus_functions
from _lumascope.modules.scope_session import ScopeSession
from tests.af_drives import park_z
from tests.camera_fakes import grab_a_frame_made_after_now
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings

_FOCAL_Z_UM = 5000.0
# Off focus by these depths of field: beyond the defocus model's flat top,
# within a seventh of a depth of field at binning 1, where a frame is drawn
# with no defocus blur.
_OFF_FOCUS_DOF = (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0)


def _brightfield_scores(
    pattern: str, objective: str, ma: float
) -> tuple[float, dict[float, float]]:
    """The focus score of ``pattern`` in BF at ``ma`` at the focal Z, and at each of ``_OFF_FOCUS_DOF``.

    Each frame is checked unclipped: a clipped frame's score is pulled off
    focus on the hardware as here.
    """
    session = ScopeSession.create(complete_settings(), simulate=True)
    try:
        scope = session.scope
        scope.imaging.enable_streaming()
        home_sim_scope(scope)
        camera = scope._camera_driver
        camera.set_test_pattern(enabled=True, pattern=pattern)
        session.select_objective(objective)
        scope.illumination.led_on('BF', ma)
        camera.set_focal_z(_FOCAL_Z_UM)
        dof = camera._depth_of_field_func()

        def score_at(dz_dof: float) -> float:
            park_z(scope, _FOCAL_Z_UM + dz_dof * dof)
            image = scope.imaging.capture_still(accept_dark=True).image
            assert image.max() < np.iinfo(image.dtype).max, f'clipped at {dz_dof} DOF'
            return autofocus_functions.autofocus_score(image=image)

        return score_at(0.0), {dz: score_at(dz) for dz in _OFF_FOCUS_DOF}
    finally:
        session.shutdown()


@pytest.mark.parametrize('objective', ['20x Oly', '40x Meiji'])
def test_the_focus_target_scores_highest_at_the_focal_z(objective):
    # A light at which the target does not clip.
    at_focus, off_focus = _brightfield_scores('focus_target', objective, 2.0)
    higher = {dz: s for dz, s in off_focus.items() if s >= at_focus}
    assert not higher, (objective, at_focus, off_focus)


@pytest.mark.parametrize('objective', ['10x Oly', '20x Oly'])
def test_the_cells_in_brightfield_score_highest_at_the_focal_z_by_a_margin(objective):
    """At BF's shipped current the cells' score falls at least 1 % by half a depth of field off focus and 2 % by one: the drift moves it 0.03 %."""
    at_focus, off_focus = _brightfield_scores('specimen', objective, 5.0)
    too_close = {
        dz: s for dz, s in off_focus.items() if s > at_focus * (1 - 0.02 * min(abs(dz), 1))
    }
    assert not too_close, (objective, at_focus, off_focus)


# Each objective's BF exposure at 1 mA: its cells' frame unclipped at focus.
_CURVE_EXPOSURE_MS = {'4x Oly': 0.8, '10x Oly': 4.0, '20x Oly': 20.0}
# The farthest a Find focus sweep reaches from a focus: the 4 mm floor to a
# 14 mm safe maximum.
_FARTHEST_UM = 10000.0
# What the half-window score must stand above every score a window or more
# off, as a share of the peak: three times the bench's empty-field scatter
# of about 1 %.
_HALF_WINDOW_MARGIN = 0.03
# The most a frame one coarse step off may score, as a share of the peak:
# the widest bench median, the 4x's, is 0.96.
_ONE_STEP_AT_MOST = 0.95


def test_the_cells_curve_keeps_falling_so_a_half_window_beats_every_far_frame():
    """The cells' score in BF, as a share of the peak, falls at every distance from focus out to 10 mm, and half an autofocus window off it stands 3 % of the peak above every frame a window or more off.

    A Find focus sweep steps by the objective's autofocus window, so the
    focus lies within half a window of its nearest target; the sweep takes
    its highest score for that target only when no frame farther off scores
    as high. One coarse step off, the score falls visibly, as every bench
    sweep's does. Before: the cells' score sat on its floor from a few
    depths of field out, and the 10x's rose again millimetres away.
    """
    wrong = []
    for objective, exposure_ms in _CURVE_EXPOSURE_MS.items():
        peak, scores, step, window = _cells_curve(objective, exposure_ms)
        share = {d: s / peak for d, s in scores.items()}
        named = sorted(share)
        rises = [(a, b) for a, b in itertools.pairwise(named) if share[b] > share[a]]
        if rises:
            wrong.append(f'{objective}: rises between {rises}: {share}')
        margin = share[window / 2] - max(s for d, s in share.items() if d >= window)
        if margin < _HALF_WINDOW_MARGIN:
            wrong.append(f'{objective}: half-window margin {margin:.3f}: {share}')
        if share[step] > _ONE_STEP_AT_MOST:
            wrong.append(f'{objective}: one coarse step off scores {share[step]:.3f}')
    assert not wrong, '\n'.join(wrong)


def _cells_curve(
    objective: str, exposure_ms: float
) -> tuple[float, dict[float, float], float, float]:
    """The cells' focus score in BF at focus and at distances above it; and the objective's coarse step and autofocus half-window.

    The distances: one and two coarse steps, half a window, one and two
    windows, and 1, 3 and 10 mm.
    """
    focal_z_um = 2000.0
    session = ScopeSession.create(complete_settings(), simulate=True)
    try:
        scope = session.scope
        entry = scope.objective(objective)
        step, window = entry.autofocus_step_max_um, entry.autofocus_half_range_um
        distances = sorted(
            {step, 2 * step, window / 2, window, 2 * window, 1000.0, 3000.0, _FARTHEST_UM}
        )
        scope.imaging.enable_streaming()
        home_sim_scope(scope)
        camera = scope._camera_driver
        camera.set_test_pattern(enabled=True, pattern='specimen')
        session.select_objective(objective)
        scope.illumination.led_on('BF', 1.0)
        scope.camera.set_exposure_ms(exposure_ms)
        camera.set_focal_z(focal_z_um)

        def score_at(d_um: float) -> float:
            park_z(scope, focal_z_um + d_um)
            image = scope.imaging.capture_still(accept_dark=True).image
            assert image.max() < np.iinfo(image.dtype).max, f'{objective} clipped at {d_um} um'
            return autofocus_functions.autofocus_score(image=image)

        return score_at(0.0), {d: score_at(d) for d in distances}, step, window
    finally:
        session.shutdown()


def test_a_binned_focus_target_is_the_unbinned_one_summed():
    """At binning 2 the target is the binning-1 frame binned: its features and blur are in sensor pixels."""
    cam = SimulatedCamera(width=256, height=192)
    cam.set_test_pattern(enabled=True, pattern='focus_target')
    cam.exposure_t(2.0)
    cam.gain(0.0)
    cam.open_and_start()
    try:
        unbinned = grab_a_frame_made_after_now(cam).image
        cam.set_binning_size(2)
        cam.set_frame_size(128, 96)
        binned = grab_a_frame_made_after_now(cam).image
    finally:
        cam.stop_grabbing()

    assert unbinned.max() < 255, 'the unbinned frame clipped'
    summed = cv2.resize(unbinned, (128, 96), interpolation=cv2.INTER_AREA)
    # The light scales each frame after it is binned, a level apart at most.
    assert np.abs(binned.astype(int) - summed.astype(int)).max() <= 1
