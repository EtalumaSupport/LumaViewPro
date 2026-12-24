# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A simulated pattern's focus score is highest at the focal Z and falls on both sides.

The cells and the Ronchi ruling were drawn through the objective's in-focus
resolution and the focus target was not: its one-pixel grid lines scored
higher under Vollath F4 slightly blurred than sharp, so its score peaked
about half a depth of field off focus at 20x and 40x, and the simulator
could not show an autofocus landing at focus. Every drawing now goes
through the one in-focus resolution, at binning 1, and is binned after,
as the sensor bins it.

Then the cells showed in brightfield as a dark field shows them, and at
10x the bright parts clipped and pulled the score off focus. In a bright
field they now pass a share of the light, and an autofocus on them in
brightfield finds a curve that falls on both sides of focus by well more
than the drift changes a score.

Then the blur grew as the defocus to about the one-third power, so 5 mm
off a 4x the cells were barely blurred, and the cells had no detail finer
than their parts. The cells now carry a fine detail, the medium between
them clear; how fast a frame blurs off focus is
``test_the_simulated_defocus_is_the_benchs.py``'s.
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
# Off focus by these micrometers, either side, by objective: where the
# bench's own focus score of a stained cell in BF (an LS850, 2026-12-08)
# has fallen 5 % or more above focus. Nearer than these the bench's score
# is flat (1.000 at 5 um at 10x), so a simulated frame that ties there is
# the scope's, not a fault.
_OFF_FOCUS_UM = {'10x Oly': (15.0, 25.0), '20x Oly': (3.0, 8.0), '40x Meiji': (2.0, 5.0)}


def _brightfield_scores(
    pattern: str, objective: str, ma: float
) -> tuple[float, dict[float, float]]:
    """The focus score of ``pattern`` in BF at ``ma`` at the focal Z, and either side of it at each of the objective's ``_OFF_FOCUS_UM``.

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

        def score_at(dz_um: float) -> float:
            park_z(scope, _FOCAL_Z_UM + dz_um)
            image = scope.imaging.capture_still(accept_dark=True).image
            assert image.max() < np.iinfo(image.dtype).max, f'clipped at {dz_um} um'
            return autofocus_functions.autofocus_score(image=image)

        distances = [side * d for d in _OFF_FOCUS_UM[objective] for side in (-1.0, 1.0)]
        return score_at(0.0), {dz: score_at(dz) for dz in distances}
    finally:
        session.shutdown()


@pytest.mark.parametrize('objective', ['20x Oly', '40x Meiji'])
def test_the_focus_target_scores_highest_at_the_focal_z(objective):
    """Where the bench's score has fallen, the target's scores below its score at focus."""
    # A light at which the target does not clip.
    at_focus, off_focus = _brightfield_scores('focus_target', objective, 2.0)
    higher = {dz: s for dz, s in off_focus.items() if s >= at_focus}
    assert not higher, (objective, at_focus, off_focus)


@pytest.mark.parametrize('objective', ['10x Oly', '20x Oly'])
def test_the_cells_in_brightfield_score_highest_at_the_focal_z_by_a_margin(objective):
    """At BF's shipped current the cells score no higher off focus, and at the objective's farther distance at least 2 % lower: the drift moves it 0.03 %.

    Nearer, the simulated cells' score falls less than the bench's (at 20x
    3 um off, 0.0005 % against 10 %): they carry less fine detail than the
    bench's stained cell, so the same blur takes less from their score.
    """
    at_focus, off_focus = _brightfield_scores('specimen', objective, 5.0)
    farther = max(_OFF_FOCUS_UM[objective])
    too_close = {
        dz: s for dz, s in off_focus.items() if s > at_focus * (0.98 if abs(dz) == farther else 1.0)
    }
    assert not too_close, (objective, at_focus, off_focus)


@pytest.mark.parametrize(('mode', 'block'), [('Sum', 4), ('Average', 4)])
def test_a_binned_focus_target_is_the_unbinned_one_binned_in_the_profiles_mode(mode, block):
    """At binning 2 the target is the binning-1 frame binned, its features and blur in
    sensor pixels: summed, each pixel carries its 2 x 2 block's signal, four times the
    block's mean, as the cameras' sum does; averaged, the same, the driver's copy
    multiplying the mean to the sum. The mode is the first the camera's profile lists."""
    cam = SimulatedCamera(width=256, height=192)
    cam.set_test_pattern(enabled=True, pattern='focus_target')
    cam.exposure_t(2.0)
    cam.gain(0.0)
    cam.profile.binning_modes = [mode]
    cam.open_and_start()
    try:
        unbinned = grab_a_frame_made_after_now(cam).image
        cam.set_binning_size(2)
        cam.set_frame_size(128, 96)
        binned = grab_a_frame_made_after_now(cam).image
    finally:
        cam.stop_grabbing()

    # Dim enough that four times the brightest block does not clip.
    assert 0 < unbinned.max() < 255 / 4, unbinned.max()
    mean = cv2.resize(unbinned, (128, 96), interpolation=cv2.INTER_AREA).astype(int)
    # The light scales each frame after it is binned, a few levels apart at most.
    assert np.abs(binned.astype(int) - block * mean).max() <= block
