# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The light and the reads the binning probes share: one patch of the sensor, dark and lit.

A 2x2 frame's patch is half as many pixels a side, so it covers the same
sensor area as the 1x1's and brightfield's fall-off to the edges does not
enter a ratio of the two.
"""

import numpy as np

LAYER = 'BF'
CROP = 400
MAX_STEPS = 16
MAX_EXPOSURE_MS = 200.0
MAX_MA = 100.0


def center(image, side):
    """The center ``side`` x ``side`` pixels of an image, its color planes kept."""
    a = np.asarray(image)
    h, w = a.shape[:2]
    top, left = (h - side) // 2, (w - side) // 2
    return a[top : top + side, left : left + side]


def _still(scope, lit, illumination_ma):
    try:
        if lit:
            scope.illumination.led_on(LAYER, illumination_ma)
        return scope.imaging.capture_still(force_to_8bit=False, accept_dark=True)
    finally:
        scope.illumination.leds_off()


def signal_at(scope, binning, illumination_ma):
    """The patch's lit mean less its dark mean at the ``binning`` the camera holds."""
    side = CROP // binning
    dark = center(_still(scope, False, illumination_ma).image, side)
    still = _still(scope, True, illumination_ma)
    lit = center(still.image, side)
    top = float(still.full_scale)
    return {
        'binning': binning,
        'patch': side,
        'dark_mean': round(float(dark.mean()), 3),
        'lit_mean': round(float(lit.mean()), 3),
        'signal': round(float(lit.mean() - dark.mean()), 3),
        'frac_at_full_scale': round(float((lit >= top).mean()), 5),
        'full_scale': top,
    }


def light_between(session, low, high):
    """Light the layer so a 1x1 signal sits between two fractions of full scale.

    From the layer's stored settings: the exposure halved when it is
    brighter, doubled up to MAX_EXPOSURE_MS when it is dimmer, then the
    current doubled up to MAX_MA. The camera is at binning 1. Answers the
    current and the last signal read, which the caller checks: a light that
    cannot reach the range leaves the signal outside it.
    """
    scope = session.scope
    camera = scope.camera
    stored = session.settings[LAYER]
    illumination_ma = float(stored['illumination_ma'])
    camera.set_gain_db(float(stored['gain_db']))
    camera.set_exposure_ms(float(stored['exposure_ms']))
    first = signal_at(scope, 1, illumination_ma)
    for _ in range(MAX_STEPS):
        top = first['full_scale']
        exposure_ms = camera.read_exposure_ms()
        if first['signal'] > top * high:
            camera.set_exposure_ms(exposure_ms / 2)
        elif first['signal'] >= top * low:
            break
        elif exposure_ms * 2 <= MAX_EXPOSURE_MS:
            camera.set_exposure_ms(exposure_ms * 2)
        elif illumination_ma * 2 <= MAX_MA:
            illumination_ma *= 2
        else:
            break
        first = signal_at(scope, 1, illumination_ma)
    return illumination_ma, first
