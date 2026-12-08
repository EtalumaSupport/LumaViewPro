"""Camera P26: where fluorescence auto-gain settles on a sparse field, by its target and gain limit.

#876's beads saturated under auto-gain because the camera's loop aims the
frame's mean at its target (0.3 of full scale shipped): bright beads on a
black background reach that mean only once the beads clip. Eric's ruling: a
small percentage of clipped pixels may stand, the percentage chosen from
what looks good on the bench. This records the choice's evidence. On the
field in view, the layer's stored manual settings are read first, then the
layer's continuous auto-gain, armed as a protocol step arms it (its class's
profile, floor and exposure ceiling) at each brightness target and gain
limit asked for. Each arm runs for `--settle-s`, then one frame-valid still
is taken under it, and the gain and exposure it settled at are read. Each
still's 8-bit mean, median and the percentage of its pixels at 255 are
recorded, and the still is saved beside the run's record as a TIFF for the
eye to judge.

    python tests/capability/camera_p26_fluorescence_auto_gain_on_a_sparse_field.py             # simulator
    python tests/capability/camera_p26_fluorescence_auto_gain_on_a_sparse_field.py --hardware  # a Basler scope
        [--layer Ex488] [--targets 0.3,0.2,0.1,0.05] [--max-gains 20,15] [--settle-s 10]
        [--x MM --y MM] [--z UM]

`--layer` is the fluorescence channel lit (the stock 488 channel by
default), at the current its layer stores in LumaViewPro. On hardware: beads
(or any sparse bright sample) in the field, in focus, nothing else moving.
Bring-up homes the stage, so a field focused in LumaViewPro is named back
with `--x`, `--y` (plate mm) and `--z` (um), read off the GUI. `--settle-s`
is how long each arm runs before its still: 10 s on hardware, since the
1.1 daA3840 took about 2.4 s to settle a fluorescence field at the 200 ms
ceiling (2026-12-01); 1 s on the simulator, whose loop settles within a
frame.
The loop and the LED are off at the end. The stills are the only files
written, beside the run's record.
"""

import argparse
import dataclasses
import sys
import time
import traceback

import numpy as np
import tifffile

from harness import HARDWARE, RECORD, check, figure, hardware_session, make_session, report
from _lumascope.modules.coord_transformations import PlateLocation
from _lumascope.modules.lumascope_api.camera import AutoGainSettings, CameraAutoMode
from _lumascope.modules.scope_parts import Board

# The stock 488 nm channel, #876's beads'.
from tests.stock_channels import LED1

EIGHT_BIT_TOP = 255


def _numbers(text):
    return tuple(float(part) for part in text.split(','))


def _args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hardware', action='store_true')
    parser.add_argument('--layer', default=LED1)
    parser.add_argument(
        '--targets',
        type=_numbers,
        default=(0.3, 0.2, 0.1, 0.05),
        help='brightness targets, fractions of full scale; 0.3 is the shipped one',
    )
    parser.add_argument('--max-gains', type=_numbers, default=(20.0, 15.0), help='gain limits, dB')
    parser.add_argument('--settle-s', type=float, default=10.0 if HARDWARE else 1.0)
    parser.add_argument(
        '--x', type=float, default=None, help='the sample, plate mm; bring-up homes it'
    )
    parser.add_argument('--y', type=float, default=None, help='the sample, plate mm')
    parser.add_argument('--z', type=float, default=None, help='the focus Z, um; bring-up homes it')
    return parser.parse_args()


def _levels(image):
    flat = np.asarray(image).reshape(-1)
    return {
        'mean': round(float(flat.mean()), 2),
        'median': float(np.median(flat)),
        'pct_at_255': round(100.0 * float((flat == EIGHT_BIT_TOP).mean()), 4),
    }


def _still(scope, label):
    """One frame-valid 8-bit still, its levels and the gain and exposure it was taken at."""
    still = scope.imaging.capture_still(force_to_8bit=True, accept_dark=True)
    path = f'{RECORD}_{label}.tif'
    tifffile.imwrite(path, still.image)
    reading = {
        'gain_db': round(scope.camera.read_gain_db(), 2),
        'exposure_ms': round(scope.camera.read_exposure_ms(), 3),
        **_levels(still.image),
        'file': path,
    }
    figure(label, reading)
    return reading


def _probe(session, args):
    scope = session.scope
    camera = scope.camera
    if not check(
        'the camera has hardware auto-gain',
        scope.capabilities.camera_supports_auto_gain,
        'this probe is for a body with auto-gain (a Basler)',
    ):
        return
    figure('camera', {'model': scope.capabilities.camera_model})
    if args.x is not None or args.y is not None:
        scope.motion.move_to_plate(PlateLocation(x_mm=args.x, y_mm=args.y, z_um=None))
    if args.z is not None:
        scope.motion.move_z(args.z)
    figure('field', {'x_mm': args.x, 'y_mm': args.y, 'z_um': args.z})
    layer = session.get_channel_configs([args.layer])[args.layer]
    channel_arm = AutoGainSettings.of_stored(session.settings['protocol']['autogain']).for_channel(
        args.layer, session.settings['ag_ae_max_exposure_ms']
    )
    figure(
        'layer',
        {
            'layer': args.layer,
            'illumination_ma': layer['illumination_ma'],
            'stored_gain_db': layer['gain_db'],
            'stored_exposure_ms': layer['exposure_ms'],
            'arm': dataclasses.asdict(channel_arm),
        },
    )
    readings = {}
    camera.set_auto_gain(CameraAutoMode.OFF)
    scope.illumination.led_on(args.layer, layer['illumination_ma'])
    try:
        camera.set_gain_db(layer['gain_db'])
        camera.set_exposure_ms(layer['exposure_ms'])
        readings['manual'] = _still(scope, 'manual_at_the_stored_settings')
        for max_gain_db in args.max_gains:
            for target in args.targets:
                label = f'auto_target_{target:g}_max_gain_{max_gain_db:g}dB'
                arm = dataclasses.replace(
                    channel_arm, target_brightness=target, max_gain_db=max_gain_db
                )
                camera.set_auto_gain(CameraAutoMode.OFF)
                camera.set_gain_db(layer['gain_db'])
                camera.set_exposure_ms(layer['exposure_ms'])
                camera.set_auto_gain(CameraAutoMode.CONTINUOUS, arm)
                time.sleep(args.settle_s)
                readings[label] = _still(scope, label)
    finally:
        camera.set_auto_gain(CameraAutoMode.OFF)
        scope.illumination.leds_off()
    figure(
        'summary: label, gain dB, exposure ms, mean, % at 255',
        [
            (label, r['gain_db'], r['exposure_ms'], r['mean'], r['pct_at_255'])
            for label, r in readings.items()
        ],
    )
    check(
        'every arm asked for was read',
        len(readings) == 1 + len(args.targets) * len(args.max_gains),
        f'{len(readings)} stills',
    )
    check(
        'both loops read Off at the end',
        (camera.read_auto_gain(), camera.read_auto_exposure()) == (CameraAutoMode.OFF,) * 2,
    )


def main():
    args = _args()
    if HARDWARE:
        with hardware_session(needs=(Board.CAMERA,)) as (session, _runner):
            _probe(session, args)
        return
    # The simulator comes up unhomed; a named field needs the bring-up home.
    session, _live = make_session(
        'probe_sparse_auto_gain', home=any(v is not None for v in (args.x, args.y, args.z))
    )
    try:
        _probe(session, args)
    finally:
        session.shutdown()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
