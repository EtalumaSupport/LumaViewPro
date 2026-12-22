"""Camera P28: whether 2x2 binning sums the four pixels or averages them.

The camera profiles declare which binning modes a body has
(`CameraProfile.binning_modes`), and the simulated camera bins by summing.
An IDS U3-34L on the bench gave the same mean at 1x1 and 2x2 under one
exposure and gain (2026-12-18), so that body averaged; whether a daA3840
sums under the `'Sum'` mode LVP writes was never read on a body. This
probe reads it on whichever camera is connected.

At one light, exposure and gain, a dark and a lit still are taken at
binning 1, then at 2, then at 1 again (the second 1x1 bounds the light's
drift between the first and the binned one). Each still's signal is the
lit mean less the dark mean over the same patch of the sensor: the centre
CROP pixels square at 1x1 and the centre CROP/2 square at 2x2, so the
binned patch covers the same sensor area and brightfield's fall-off to the
edges does not enter the ratio. A summing camera gives a 2x2 signal near 4
times the 1x1's; an averaging one, near 1. Before the reads the light is
set from brightfield's stored settings so the 1x1 signal sits between a
32nd and an eighth of the frame's full scale: the exposure halved when it
is brighter, doubled up to MAX_EXPOSURE_MS when it is dimmer, then the
current doubled up to MAX_MA. Under an eighth, the 2x2 frame of a summing
camera does not clip; over a 32nd, an 8-bit frame's rounding does not
decide the ratio.

The camera's own binning-mode nodes are read beside the stills
(`BinningHorizontalMode`, `BinningVerticalMode`, and `BinningSelector`
where the camera has one).

    python tests/capability/camera_p28_binning_sums_or_averages.py             # a simulated LS850
    python tests/capability/camera_p28_binning_sums_or_averages.py --hardware  # the connected scope

No objective is named: the ratio does not depend on it, so the probe runs
on the objective as it stands. Brightfield is lit only while its stills
are taken; the stage homes at bring-up and nothing else moves; the binning
and the exposure come back to what the scope came up with. Nothing is saved.
"""

import sys
import traceback

import numpy as np

from harness import HARDWARE, check, figure, hardware_session, make_session, report
from _lumascope.modules.scope_parts import Board

LAYER = 'BF'
CROP = 400
MODE_NODES = ('BinningSelector', 'BinningHorizontalMode', 'BinningVerticalMode')
MAX_STEPS = 16
MAX_EXPOSURE_MS = 200.0
MAX_MA = 100.0


def _centre(image, side):
    a = np.asarray(image)
    h, w = a.shape[:2]
    top, left = (h - side) // 2, (w - side) // 2
    return a[top : top + side, left : left + side]


def _full_scale(image):
    return float(np.iinfo(np.asarray(image).dtype).max)


def _still(scope, lit, illumination_ma):
    try:
        if lit:
            scope.illumination.led_on(LAYER, illumination_ma)
        return scope.imaging.capture_still(force_to_8bit=False, accept_dark=True).image
    finally:
        scope.illumination.leds_off()


def _signal(scope, binning, illumination_ma):
    side = CROP // binning
    dark = _centre(_still(scope, False, illumination_ma), side)
    lit = _centre(_still(scope, True, illumination_ma), side)
    top = _full_scale(lit)
    return {
        'binning': binning,
        'patch': side,
        'dark_mean': round(float(dark.mean()), 3),
        'lit_mean': round(float(lit.mean()), 3),
        'signal': round(float(lit.mean() - dark.mean()), 3),
        'frac_at_full_scale': round(float((lit >= top).mean()), 5),
        'full_scale': top,
    }


def _modes(scope):
    """The camera's binning-mode nodes, or why it has none to read: the
    simulated camera has no named settings."""
    from _lumascope.modules.exceptions import CameraSettingUnsupportedError

    answers = {}
    for name in MODE_NODES:
        try:
            node = scope.diagnostics.read_camera_node(name)
        except CameraSettingUnsupportedError as e:
            return {'unreadable': str(e)}
        answers[name] = None if node is None else node.value
    return answers


def _measure(session):
    scope = session.scope
    camera = scope.camera
    figure('camera', scope.capabilities.camera_model)
    figure('pixel format', camera.read_pixel_format())
    figure('binning sizes offered', scope.capabilities.camera_binning_sizes)
    stored = session.settings[LAYER]
    illumination_ma = float(stored['illumination_ma'])
    camera.set_gain_db(float(stored['gain_db']))
    camera.set_exposure_ms(float(stored['exposure_ms']))
    figure('light: mA, gain dB', (illumination_ma, camera.read_gain_db()))

    first = _signal(scope, 1, illumination_ma)
    for _ in range(MAX_STEPS):
        top = first['full_scale']
        exposure_ms = camera.read_exposure_ms()
        if first['signal'] > top / 8:
            camera.set_exposure_ms(exposure_ms / 2)
        elif first['signal'] >= top / 32:
            break
        elif exposure_ms * 2 <= MAX_EXPOSURE_MS:
            camera.set_exposure_ms(exposure_ms * 2)
        elif illumination_ma * 2 <= MAX_MA:
            illumination_ma *= 2
        else:
            break
        first = _signal(scope, 1, illumination_ma)
    figure('light for the reads: mA, exposure ms', (illumination_ma, camera.read_exposure_ms()))
    if not check(
        'the 1x1 signal is between a 32nd and an eighth of full scale',
        first['full_scale'] / 32 <= first['signal'] <= first['full_scale'] / 8,
        f'{first["signal"]} of {first["full_scale"]}',
    ):
        return
    figure('1x1, first', first)
    figure('modes at 1x1', _modes(scope))

    try:
        camera.set_binning(2)
        check('the camera holds binning 2', camera.read_binning() == 2, f'{camera.read_binning()}')
        figure('modes at 2x2', _modes(scope))
        binned = _signal(scope, 2, illumination_ma)
    finally:
        camera.set_binning(1)
    figure('2x2', binned)
    last = _signal(scope, 1, illumination_ma)
    figure('1x1, after', last)

    drift = abs(last['signal'] - first['signal']) / first['signal']
    figure('1x1 drift across the reads', round(drift, 4))
    check('the light held within 5 % across the reads', drift <= 0.05, f'{drift:.4f}')
    check(
        'the 2x2 patch did not clip',
        binned['frac_at_full_scale'] < 0.001,
        f'{binned["frac_at_full_scale"]}',
    )
    one = (first['signal'] + last['signal']) / 2
    ratio = binned['signal'] / one
    figure('2x2 signal over 1x1 signal', round(ratio, 3))
    figure(
        'the camera',
        'sums (near 4)' if ratio > 3.0 else 'averages (near 1)' if ratio < 1.5 else 'neither',
    )


def main():
    session_cm = hardware_session(needs=(Board.CAMERA, Board.LED)) if HARDWARE else _sim()
    with session_cm as (session, _runner):
        camera = session.scope.camera
        exposure_ms = camera.read_exposure_ms()
        gain_db = camera.read_gain_db()
        try:
            _measure(session)
        finally:
            camera.set_binning(1)
            camera.set_exposure_ms(exposure_ms)
            camera.set_gain_db(gain_db)


def _sim():
    from contextlib import contextmanager

    @contextmanager
    def _session():
        session, _live = make_session('camera_p28', home=True)
        try:
            yield session, None
        finally:
            session.shutdown()

    return _session()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
