# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A simulated frame goes out of focus as a scope's does.

Lit by a bright field, it blurs by one curve in sample micrometers whatever
the objective: the bench's (an LS850's brightfield sweeps of a stained cell
at 10x, 20x and 40x, 2026-12-08), about 19 um at 1 mm. Lit by a dark field,
it blurs by the objective's aperture, each point of the sample a source of
its own. A frame lit by both is each field's picture blurred by its own law,
summed.

Before, every light blurred by the aperture's law, so a brightfield frame
went out of focus 8x too fast at 10x (157 um at 1 mm) and 11-20x too fast at
40x, and a focus search on the simulator ran on a curve no lens gives.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from _lumascope.drivers.simulated_specimen import Form, defocus_blur_um
from _lumascope.modules.scope_session import ScopeSession
from tests.af_drives import park_z
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings

# The bench's brightfield blur above focus: the Gaussian sigma, in sample
# micrometers, whose blur of the in-focus frame gives each frame its focus
# score (Vollath F4 over its mean squared), by objective (its numerical
# aperture) and distance from focus.
_BENCH_FOCUS_SCORE_BLUR_UM = (
    ('10x', 0.30, 5.0, 0.17),
    ('10x', 0.30, 10.0, 0.27),
    ('10x', 0.30, 15.0, 0.35),
    ('10x', 0.30, 25.0, 0.60),
    ('10x', 0.30, 40.0, 0.96),
    ('10x', 0.30, 60.0, 1.29),
    ('10x', 0.30, 100.0, 2.09),
    ('10x', 0.30, 150.0, 2.84),
    ('10x', 0.30, 300.0, 5.11),
    ('10x', 0.30, 1000.0, 19.14),
    ('20x', 0.45, 5.0, 0.22),
    ('20x', 0.45, 8.0, 0.29),
    ('20x', 0.45, 12.0, 0.40),
    ('20x', 0.45, 20.0, 0.62),
    ('20x', 0.45, 30.0, 0.88),
    ('20x', 0.45, 50.0, 1.30),
    ('40x', 0.60, 5.0, 0.17),
    ('40x', 0.60, 8.0, 0.24),
    ('40x', 0.60, 12.0, 0.33),
    ('40x', 0.60, 20.0, 0.54),
    ('40x', 0.60, 30.0, 0.78),
    ('40x', 0.60, 50.0, 1.16),
    ('40x', 0.60, 100.0, 1.84),
)
# The bench's 10x frame 1 mm off as it looks: the sigma whose blur of the
# in-focus frame best correlates with it.
_BENCH_LOOK_AT_1_MM_UM = 24.4
# The law's fit to the bench is 20 % at its worst point.
_WITHIN = 0.25

_FOCAL_Z_UM = 5000.0


def test_the_bright_field_law_is_the_benchs_focus_score_blur():
    """At each of the bench's 23 points above focus the law's sigma is within 25 % of the bench's, and at 1 mm within 25 % of its look."""
    off = [
        (objective, dz, bench, round(law, 3))
        for objective, aperture, dz, bench in _BENCH_FOCUS_SCORE_BLUR_UM
        if abs((law := defocus_blur_um(dz, aperture, Form.TRANSMITTED)) - bench) > _WITHIN * bench
    ]
    look = defocus_blur_um(1000.0, 0.30, Form.TRANSMITTED)
    assert not off and abs(look - _BENCH_LOOK_AT_1_MM_UM) <= _WITHIN * _BENCH_LOOK_AT_1_MM_UM, (
        off,
        look,
    )


# The widest blur the measure looks for, in pixels, and the centered square
# of each frame it compares: three of the widest sigmas left out each side,
# so the crop's edges are never compared.
_MOST_PX = 80.0
_CROP_PX = 800


def _measured_blur_px(sharp: np.ndarray, blurred: np.ndarray) -> float:
    """The sigma, in pixels, of the Gaussian whose blur of ``sharp`` best matches ``blurred``.

    Least squares over the frames' centers, by a golden section search
    between 0 and ``_MOST_PX``.
    """
    h, w = sharp.shape
    top, left = (h - _CROP_PX) // 2, (w - _CROP_PX) // 2
    crop = (slice(top, top + _CROP_PX), slice(left, left + _CROP_PX))
    inner = (slice(int(3 * _MOST_PX), _CROP_PX - int(3 * _MOST_PX)),) * 2
    sharp_f = sharp[crop].astype(np.float32)
    target = blurred[crop].astype(np.float32)[inner]

    def misfit(sigma: float) -> float:
        trial = cv2.GaussianBlur(sharp_f, (0, 0), sigma) if sigma > 0.05 else sharp_f
        return float(((trial[inner] - target) ** 2).mean())

    low, high = 0.0, _MOST_PX
    ratio = (5**0.5 - 1) / 2
    for _ in range(30):
        a = high - ratio * (high - low)
        b = low + ratio * (high - low)
        if misfit(a) < misfit(b):
            high = b
        else:
            low = a
    return (low + high) / 2


def _still(scope) -> np.ndarray:
    """A still exposed after the call: the outside light changes no state a capture waits for."""
    image = scope.imaging.capture_still(accept_dark=True, exposed_after_call=True).image
    full = np.iinfo(image.dtype).max
    assert 30 < image.max() < full, f'the frame is unclipped and lit: max {image.max()} of {full}'
    return image


def _the_scope_at_focus():
    session = ScopeSession.create(complete_settings(), simulate=True)
    scope = session.scope
    scope.imaging.enable_streaming()
    home_sim_scope(scope)
    scope._camera_driver.set_test_pattern(enabled=True, pattern='specimen')
    scope._camera_driver.set_focal_z(_FOCAL_Z_UM)
    return session, scope


# Measured against a law it does not know, a fit of the blur lands within
# this of the true sigma, in pixels.
_MEASURE_FLOOR_PX = 0.7


@pytest.mark.slow
def test_a_brightfield_frame_off_focus_blurs_by_the_law_in_its_own_pixels():
    """At 10x 300 um and 40x 100 um off, at binning 1 and 2, a BF frame is its in-focus frame blurred by the law's sigma over the frame's pixel size, within the measure's floor."""
    # Binning 2 sums four pixels, so it takes a quarter of the light to stay unclipped.
    cases = (
        ('10x Oly', 300.0, 5.0, 1),
        ('10x Oly', 300.0, 1.25, 2),
        ('40x Meiji', 100.0, 50.0, 1),
        ('40x Meiji', 100.0, 12.5, 2),
    )
    session, scope = _the_scope_at_focus()
    off = []
    try:
        for objective, dz, ma, binning in cases:
            session.select_objective(objective)
            scope.camera.set_binning(binning)
            scope.illumination.led_on('BF', ma)
            aperture = scope.objective(objective).numerical_aperture
            law_px = (
                defocus_blur_um(dz, aperture, Form.TRANSMITTED) / scope.runtime_state.pixel_size_um
            )
            park_z(scope, _FOCAL_Z_UM)
            sharp = _still(scope)
            park_z(scope, _FOCAL_Z_UM + dz)
            measured = _measured_blur_px(sharp, _still(scope))
            if abs(measured - law_px) > _MEASURE_FLOOR_PX:
                off.append((objective, binning, round(law_px, 2), round(measured, 2)))
    finally:
        session.shutdown()
    assert not off, off


@pytest.mark.slow
def test_a_dark_field_blurs_by_the_objectives_aperture():
    """At 10x 100 um off, a fluorescence frame blurs within 20 % of the aperture's law and more than twice a BF frame at the same Z."""
    dz = 100.0
    session, scope = _the_scope_at_focus()
    try:
        session.select_objective('10x Oly')
        aperture = scope.objective('10x Oly').numerical_aperture
        law_px = defocus_blur_um(dz, aperture, Form.EMITTED) / scope.runtime_state.pixel_size_um

        def blur_under(channel: str, ma: float, exposure_ms: float) -> float:
            scope.illumination.led_on(channel, ma)
            scope.camera.set_exposure_ms(exposure_ms)
            park_z(scope, _FOCAL_Z_UM)
            sharp = _still(scope)
            park_z(scope, _FOCAL_Z_UM + dz)
            blurred = _still(scope)
            scope.illumination.led_off(channel)
            return _measured_blur_px(sharp, blurred)

        dark = blur_under('Ex488', 100.0, 500.0)
        bright = blur_under('BF', 5.0, 1.0)
    finally:
        session.shutdown()
    assert abs(dark - law_px) <= 0.2 * law_px and dark > 2 * bright, (law_px, dark, bright)


def test_a_frame_lit_by_both_fields_is_each_fields_frame_summed():
    """At 10x 300 um off, a frame lit by BF and the outside light (a dark field) is the frame of each alone, summed: each field's picture blurred by its own law.

    Within two grey levels: each frame alone is rounded once and the sum once.
    """
    dz = 300.0
    session, scope = _the_scope_at_focus()
    try:
        session.select_objective('10x Oly')
        park_z(scope, _FOCAL_Z_UM + dz)
        scope.illumination.led_on('BF', 4.0)
        bright = _still(scope)
        scope.simulation.light_outside(60.0)
        both = _still(scope)
        scope.illumination.led_off('BF')
        dark = _still(scope)
    finally:
        session.shutdown()
    summed = bright.astype(int) + dark.astype(int)
    assert summed.max() < np.iinfo(both.dtype).max, 'the summed frame clipped'
    assert np.abs(both.astype(int) - summed).max() <= 2
