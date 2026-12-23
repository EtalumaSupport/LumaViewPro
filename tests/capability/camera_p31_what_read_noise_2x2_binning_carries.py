"""Camera P31: whether 2x2 binning carries one read noise, four averaged, or a single pixel's.

Camera P28 reads the noise of a lit frame, which is mostly the light's own.
This probe reads the two parts apart, at 1x1 and at 2x2:

- Read noise: stills with no light at a short exposure, at each of GAINS_DB.
- The light's noise: stills at one gain and a rising exposure. The variance
  rises in a line with the signal, and the slope of that line is the light's
  part alone, whatever the read noise is.

Noise is each pixel's change from one still to the next (P28's
`_pixel_noise`), so the fixed pattern is left out. For a camera whose 2x2
frame is as bright as its 1x1, against the 1x1:

    charge combined, then read once    read noise 0.25   slope 0.25
    four pixels read, then averaged    read noise 0.5    slope 0.25
    two pixels averaged                read noise 0.71   slope 0.5
    one pixel kept                     read noise 1      slope 1

For one that sums, each read noise above is 4 times that and each slope 4
times. The brightness is measured here, and both are divided by it. The 1x1
stills averaged 2x2 in software are the reference for the second row.

A dark frame clipped at zero reads too quiet, so the black level is raised
until under a thousandth of the patch is at zero, and a rounding to whole
numbers adds a twelfth to every variance, which is taken off. The dark reads
are made at 1x1, at 2x2 and at 1x1 again; the second 1x1 bounds the drift.

    python tests/capability/camera_p31_what_read_noise_2x2_binning_carries.py
    python tests/capability/camera_p31_what_read_noise_2x2_binning_carries.py --hardware

The simulated camera's frames have no pixel noise, so a simulated run
exercises the reads and gives no answer. No objective is named. Brightfield
is lit only for the lit stills; the settings come back at the end and
nothing is saved. With the sensor capped the dark half alone is read, and
the brightness is taken as 1, which is right only for an averaging camera.
"""

import sys
import traceback

import numpy as np

from camera_p28_binning_sums_or_averages import (
    CROP,
    LAYER,
    NOISE_STILLS,
    _averaged_2x2,
    _centre,
    _pixel_noise,
    _sim,
)
from harness import HARDWARE, check, figure, hardware_session, report
from _lumascope.modules.exceptions import CameraSettingUnsupportedError
from _lumascope.modules.image_mode import ImageMode
from _lumascope.modules.scope_parts import Board

GAINS_DB = (9.0, 18.0, 27.0)
DARK_EXPOSURE_MS = 1.0
LIT_GAIN_DB = 9.0
LONGEST_LIT_MS = 200.0
LIT_FRACTIONS = (0.125, 0.25, 0.5, 1.0)
ROUNDING_VARIANCE = 1 / 12


def _patches(scope, binning, illumination_ma=None):
    """The centre patch of NOISE_STILLS stills, lit throughout when a current is given."""
    patches = []
    try:
        if illumination_ma is not None:
            scope.illumination.led_on(LAYER, illumination_ma)
        for _ in range(NOISE_STILLS):
            still = scope.imaging.capture_still(
                force_to_8bit=False, accept_dark=True, exposed_after_call=True
            )
            patches.append(_centre(still.image, CROP // binning).astype(np.float64))
    finally:
        scope.illumination.leds_off()
    return patches


def _at_zero(patches):
    return max(float((p <= 0).mean()) for p in patches)


def _raise_black_level(scope):
    """The black level lifted until the highest gain's dark frame clears zero."""
    camera = scope.camera
    try:
        limits = camera.read_black_level_range()
        level = camera.read_black_level()
    except CameraSettingUnsupportedError:
        limits = level = None
    if limits is None or level is None:
        figure('black level', 'this camera has none to set')
        return
    figure('black level range, as found', (str(limits), level))
    camera.set_gain_db(max(GAINS_DB))
    camera.set_exposure_ms(DARK_EXPOSURE_MS)
    top = float(limits.max)
    for step in range(9):
        clipped = _at_zero(_patches(scope, 1))
        if clipped < 0.001:
            break
        level = min(top, max(level * 2, top * 2 ** (step - 8)))
        level = camera.set_black_level(level)
    figure('black level for the reads', level)


def _dark(scope, binning):
    camera = scope.camera
    camera.set_binning(binning)
    camera.set_exposure_ms(DARK_EXPOSURE_MS)
    out = {}
    for gain_db in GAINS_DB:
        camera.set_gain_db(gain_db)
        patches = _patches(scope, binning)
        row = {
            'gain_db': round(camera.read_gain_db(), 2),
            'mean': round(float(np.mean(patches)), 2),
            'at_zero': round(_at_zero(patches), 5),
            'variance': _pixel_noise(patches) ** 2,
        }
        if binning == 1:
            row['software_variance'] = _pixel_noise([_averaged_2x2(p) for p in patches]) ** 2
        out[gain_db] = row
    return out


def _longest_lit_ms(scope, illumination_ma):
    """The longest lit exposure: halved from LONGEST_LIT_MS until the mean is under 1500."""
    camera = scope.camera
    camera.set_binning(1)
    camera.set_gain_db(LIT_GAIN_DB)
    exposure_ms = LONGEST_LIT_MS
    while exposure_ms > 1:
        camera.set_exposure_ms(exposure_ms)
        try:
            scope.illumination.led_on(LAYER, illumination_ma)
            still = scope.imaging.capture_still(
                force_to_8bit=False, accept_dark=True, exposed_after_call=True
            )
        finally:
            scope.illumination.leds_off()
        if float(_centre(still.image, CROP).mean()) < 1500:
            break
        exposure_ms /= 2
    figure('longest lit exposure, ms', exposure_ms)
    return exposure_ms


def _lit(scope, binning, illumination_ma, longest_ms):
    """Signal and variance at each exposure, the first exposure's as the origin."""
    camera = scope.camera
    camera.set_binning(binning)
    camera.set_gain_db(LIT_GAIN_DB)
    points = []
    for fraction in LIT_FRACTIONS:
        camera.set_exposure_ms(longest_ms * fraction)
        patches = _patches(scope, binning, illumination_ma)
        points.append(
            (
                round(float(np.mean(patches)), 2),
                round(_pixel_noise(patches) ** 2, 3),
                round(_pixel_noise([_averaged_2x2(p) for p in patches]) ** 2, 3),
            )
        )
    return points


def _slope(points, column):
    return float(np.polyfit([p[0] for p in points], [p[column] for p in points], 1)[0])


def _measure(session):
    scope = session.scope
    camera = scope.camera
    figure('camera', scope.capabilities.camera_model)
    camera.set_image_mode(ImageMode.SCIENTIFIC)
    camera.set_binning(1)
    figure('pixel format', camera.read_pixel_format())
    _raise_black_level(scope)

    dark = {'1x1': _dark(scope, 1), '2x2': _dark(scope, 2), '1x1 again': _dark(scope, 1)}
    illumination_ma = float(session.settings[LAYER]['illumination_ma'])
    longest_ms = _longest_lit_ms(scope, illumination_ma)
    lit_one = _lit(scope, 1, illumination_ma, longest_ms)
    lit_two = _lit(scope, 2, illumination_ma, longest_ms)
    figure('lit 1x1 (mean, variance, averaged in software)', lit_one)
    figure('lit 2x2 (mean, variance, not used)', lit_two)

    brightness = 1.0
    if lit_one[-1][0] - lit_one[0][0] < 50:
        figure('2x2 brightness over 1x1', 'not read: no light; taken as 1, an averaging camera')
    else:
        brightness = (lit_two[-1][0] - lit_two[0][0]) / (lit_one[-1][0] - lit_one[0][0])
        figure('2x2 brightness over 1x1', round(brightness, 3))
    for name, rows in dark.items():
        for row in rows.values():
            figure(f'dark {name}', {k: round(v, 5) for k, v in row.items()})
    check(
        'no dark frame is clipped at zero',
        all(r['at_zero'] < 0.001 for rows in dark.values() for r in rows.values()),
    )
    if not all(r['variance'] > ROUNDING_VARIANCE for rows in dark.values() for r in rows.values()):
        figure('read noise, 2x2 over 1x1', 'not read: a dark frame has no noise above rounding')
        return

    def noise(row, key='variance'):
        return float(np.sqrt(row[key] - ROUNDING_VARIANCE))

    for gain_db in GAINS_DB:
        one, two, again = (dark[k][gain_db] for k in ('1x1', '2x2', '1x1 again'))
        base = (noise(one) + noise(again)) / 2
        # An average of four rounded pixels carries a quarter of the rounding.
        software = float(np.sqrt(one['software_variance'] - ROUNDING_VARIANCE / 4))
        figure(
            f'read noise at {one["gain_db"]} dB',
            {
                '1x1': round(base, 3),
                '2x2': round(noise(two), 3),
                '2x2 over 1x1, brightness taken out': round(noise(two) / base / brightness, 3),
                'four pixels averaged in software, over 1x1': round(software / noise(one), 3),
            },
        )
        drift = abs(noise(again) - noise(one)) / base
        check(f'the 1x1 read noise held within 5 % at {gain_db} dB', drift <= 0.05, f'{drift:.4f}')
    if lit_one[-1][0] - lit_one[0][0] < 50:
        figure("the light's noise", 'not read: no light reached the sensor')
        return
    slope = _slope(lit_one, 1)
    figure('1x1 variance per count of signal', round(slope, 3))
    figure(
        "the light's noise: variance slope over the 1x1's, brightness taken out",
        {
            '2x2': round(_slope(lit_two, 1) / slope / brightness, 3),
            'four pixels averaged in software': round(_slope(lit_one, 2) / slope, 3),
        },
    )


def main():
    session_cm = hardware_session(needs=(Board.CAMERA, Board.LED)) if HARDWARE else _sim()
    with session_cm as (session, _runner):
        camera = session.scope.camera
        found = (camera.read_exposure_ms(), camera.read_gain_db(), camera.image_mode)
        binning = camera.read_binning()
        try:
            black = camera.read_black_level()
        except CameraSettingUnsupportedError:
            black = None
        try:
            _measure(session)
        finally:
            camera.set_binning(binning)
            if black is not None:
                camera.set_black_level(black)
            camera.set_image_mode(found[2])
            camera.set_exposure_ms(found[0])
            camera.set_gain_db(found[1])


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
