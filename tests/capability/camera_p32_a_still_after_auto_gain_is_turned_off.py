"""Camera P32: a still taken after a running auto-gain is turned off is kept.

Continuous auto-gain runs the camera's exposure loop too. Turned off by
`set_auto_gain('off')`, the camera stays at the exposure its loop reached; a
still after it is taken there and says so. If the off kept the exposure asked
for before the arm, no frame would match it and every later still would be
refused, `'chunk_rejected'`.

The loop is started from an exposure far shorter and then far longer than the
field needs, armed, given time to settle, and turned off; three stills are
then taken. A start whose loop ends near where it began shows nothing, so each
start's exposure must move by MOVED_RATIO or more. A start past the layer's
auto-gain ceiling (50 ms in brightfield) is cut to it at the arm, which is not
the loop's move, so a start stays under it.

    python tests/capability/camera_p32_a_still_after_auto_gain_is_turned_off.py             # simulator
    python tests/capability/camera_p32_a_still_after_auto_gain_is_turned_off.py --hardware  # a Basler scope
        [--layer BF] [--starts-ms 0.1 45]

On hardware: any field the light reaches, focused or not, nothing else moving.
Bring-up homes the stage and nothing moves after it. The loop and the LED are
off at the end. Nothing is saved.

The simulated camera's loop leaves the exposure where it was, so there the
probe shows only that it runs.
"""

import argparse
import sys
import threading
import traceback

from harness import HARDWARE, check, figure, hardware_session, make_session, report, void
from _lumascope.modules.exceptions import LumascopeError
from _lumascope.modules.lumascope_api.camera import AutoGainSettings, CameraAutoMode
from _lumascope.modules.scope_parts import Board

FRAMES_TO_SETTLE = 60
STILLS = 3
MOVED_RATIO = 1.5
# A frame's own exposure against the camera's, both read after the off.
SAME_PCT = 1.0


def _args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hardware', action='store_true')
    parser.add_argument('--layer', default='BF')
    parser.add_argument('--starts-ms', type=float, nargs='+', default=[0.1, 45.0])
    return parser.parse_args()


def _let_the_loop_run(scope):
    """Wait for FRAMES_TO_SETTLE delivered frames; whether they came."""
    full, lock, seen = threading.Event(), threading.Lock(), [0]

    def on_frame(_frame):
        with lock:
            seen[0] += 1
            if seen[0] >= FRAMES_TO_SETTLE:
                full.set()

    scope.imaging.add_frame_listener(on_frame, name='p32')
    try:
        return full.wait(FRAMES_TO_SETTLE * 0.5 + 10.0)
    finally:
        scope.imaging.remove_frame_listener(on_frame)


def _still(scope):
    """What one still answers: its record's exposure and gain, or its refusal."""
    try:
        record = scope.imaging.capture_still(force_to_8bit=False).record
    except LumascopeError as ex:
        return {'refused': getattr(ex, 'reason', type(ex).__name__), 'words': str(ex)}
    return {
        'exposure_ms': record.exposure_ms,
        'exposure_source': str(record.exposure_source),
        'gain_db': record.gain_db,
    }


def _one_start(scope, settings, start_ms):
    camera = scope.camera
    camera.set_auto_gain(CameraAutoMode.OFF)
    camera.set_gain_db(settings.min_gain_db)
    asked_ms = camera.set_exposure_ms(start_ms)
    camera.set_auto_gain(CameraAutoMode.CONTINUOUS, settings)
    came = _let_the_loop_run(scope)
    camera.set_auto_gain(CameraAutoMode.OFF)
    reached_ms = camera.read_exposure_ms()
    stills = [_still(scope) for _ in range(STILLS)]
    figure(
        f'from_{start_ms:g}_ms',
        {'asked_ms': asked_ms, 'reached_ms': reached_ms, 'stills': stills},
    )
    if not check(f'from {start_ms:g} ms: the loop had {FRAMES_TO_SETTLE} frames', came):
        return
    moved = max(reached_ms, start_ms) / min(reached_ms, start_ms)
    judged = check if HARDWARE else void
    judged(
        f'from {start_ms:g} ms: the loop moved the exposure, so the stills test the off',
        moved >= MOVED_RATIO,
        f'{moved:.2f} times, to {reached_ms:g} ms',
    )
    refused = [s for s in stills if 'refused' in s]
    if check(f'from {start_ms:g} ms: every still after the off is kept', not refused, str(refused)):
        check(
            f'from {start_ms:g} ms: each still states the exposure the loop reached',
            all(
                100.0 * abs(s['exposure_ms'] - reached_ms) <= SAME_PCT * reached_ms for s in stills
            ),
            f'{[s["exposure_ms"] for s in stills]} against {reached_ms:g} ms',
        )


def _probe(session, args):
    scope = session.scope
    if not check(
        'the camera has hardware auto-gain',
        scope.capabilities.camera_supports_auto_gain,
        'this probe is for a body with auto-gain (a Basler)',
    ):
        return
    settings = AutoGainSettings.for_channel(args.layer, scope.read_setting('auto_gain'))
    light_ma = session.get_channel_configs([args.layer])[args.layer]['illumination_ma']
    figure(
        'setup',
        {
            'camera': scope.capabilities.camera_model,
            'layer': args.layer,
            'light_ma': light_ma,
            'auto_gain': str(settings),
        },
    )
    try:
        scope.illumination.led_on(args.layer, light_ma)
        for start_ms in args.starts_ms:
            _one_start(scope, settings, start_ms)
    finally:
        scope.camera.set_auto_gain(CameraAutoMode.OFF)
        scope.illumination.leds_off()


def main():
    args = _args()
    if HARDWARE:
        with hardware_session(needs=(Board.CAMERA, Board.LED)) as (session, _runner):
            _probe(session, args)
        return
    session, _live = make_session('probe_auto_gain_off')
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
