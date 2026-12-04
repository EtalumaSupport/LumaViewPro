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

Then the blur grew as the defocus to about the one-third power, so 5 mm
off a 4x the cells were barely blurred, and the cells had no detail finer
than their parts. The blur is now a lens's, from its numerical aperture,
and the whole slide carries a fine detail fitted so the 40x's score falls
as a bench's 40x sweeps fall.
"""

from __future__ import annotations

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
# Off focus by these depths of field.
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
        dof = scope.objective(objective).depth_of_field_um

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


# SN 11031's 40x w/collar brightfield sweeps, 2026-11-25, the four LED-only
# backlash passes at 12 mA (unclipped): each distance's score above its
# floor as a share of the peak's, the two sides of focus averaged (they
# differ by up to 0.2, which a symmetric blur cannot make).
_BENCH_40X_ABOVE_FLOOR = {
    0.5: 0.955,
    1.0: 0.85,
    2.0: 0.65,
    3.0: 0.44,
    4.0: 0.255,
    5.0: 0.11,
    7.0: 0.015,
}
# How close the simulated curve keeps to the bench's, as an rms over its
# distances; and how near its floor it is from 10 um out, where the bench's
# is on its floor and the cells' outlines keep the simulated one about 0.05
# above it (Eric 2026-12-04, absorbing granules over a brightening grain
# that reached the floor and clipped brightfield).
_BENCH_RMS = 0.05
_NEAR_THE_FLOOR = 0.06
# Blurred past all detail: within this share of the in-focus score above
# the floor.
_ON_THE_FLOOR = 0.02


def test_the_40x_cells_score_falls_with_defocus_as_the_bench_sweeps_fall():
    """The 40x cells' score in BF, above its floor, keeps within 0.05 rms of SN 11031's 40x sweeps from 0.5 to 7 um, and within 0.06 of its floor at 10, 15 and 25 um, either side of focus."""
    curve = _cells_above_the_floor(
        '40x w/collar', 160.0, [*_BENCH_40X_ABOVE_FLOOR, 10.0, 15.0, 25.0], both_sides=True
    )
    rms = np.sqrt(np.mean([(curve[d] - b) ** 2 for d, b in _BENCH_40X_ABOVE_FLOOR.items()]))
    far = {d: share for d, share in curve.items() if d >= 10.0 and share > _NEAR_THE_FLOOR}
    assert rms <= _BENCH_RMS and not far, (rms, far, curve)


def test_millimetres_off_a_10x_or_a_4x_the_cells_are_blurred_past_all_detail():
    """1 mm off a 10x and 5 mm off a 4x, the cells' score in BF stands within 0.02 of its floor: nothing is left to focus on, as on a scope."""
    ten = _cells_above_the_floor('10x Oly', 2.0, [1000.0])
    four = _cells_above_the_floor('4x Oly', 0.5, [5000.0])
    assert ten[1000.0] <= _ON_THE_FLOOR and four[5000.0] <= _ON_THE_FLOOR, (ten, four)


def _above_the_floor(image: np.ndarray) -> float:
    """``image``'s focus score less its floor: what a featureless frame of its mean scores.

    Vollath F4 scores a uniform frame at its mean squared times its width;
    only detail lifts a score above that.
    """
    region = autofocus_functions.scored_region(image).astype(np.float64)
    return autofocus_functions.autofocus_score(image=image) - region.mean() ** 2 * region.shape[1]


def _cells_above_the_floor(
    objective: str, exposure_ms: float, distances: list[float], both_sides: bool = False
) -> dict[float, float]:
    """The cells' score above its floor in BF at 1 mA at each distance from focus, as a share of the in-focus frame's.

    Each frame is checked unclipped. ``both_sides`` averages the frame
    above focus with the one below, as the bench's curve is.
    """
    focal_z_um = 2000.0
    session = ScopeSession.create(complete_settings(), simulate=True)
    try:
        scope = session.scope
        scope.imaging.enable_streaming()
        home_sim_scope(scope)
        camera = scope._camera_driver
        camera.set_test_pattern(enabled=True, pattern='specimen')
        session.select_objective(objective)
        scope.illumination.led_on('BF', 1.0)
        scope.camera.set_exposure_ms(exposure_ms)
        camera.set_focal_z(focal_z_um)

        def above_at(d_um: float) -> float:
            park_z(scope, focal_z_um + d_um)
            image = scope.imaging.capture_still(accept_dark=True).image
            assert image.max() < np.iinfo(image.dtype).max, f'{objective} clipped at {d_um} um'
            return _above_the_floor(image)

        peak = above_at(0.0)
        sides = (1.0, -1.0) if both_sides else (1.0,)
        return {d: float(np.mean([above_at(side * d) for side in sides])) / peak for d in distances}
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
