"""Camera P12: what the camera reports of its own auto loops, and how auto-gain settles.

The auto-loop write guard reads the camera's mode (`read_auto_gain`,
`read_auto_exposure`) and trusts the held value except for a one-shot, on
three facts no Pylon text states: a one-shot's `Once` returns to `Off` on its
own, and how soon; a `Continuous` loop never turns itself off; and what a
`Gain` write does while the loop runs (Pylon may refuse it as a locked node,
or take it and let the loop move it back). #741's settle needs a fourth: how
a body's per-frame chunk gain and exposure move after an arm, and whether
the steady rule the scope holds (`capabilities.frame_rules`, read here,
not copied) ends each series within SETTLED_PCT of where the loop ends rather
than on a plateau partway up its ramp. Three series are recorded: from a dark start, from a
bright one, and as a protocol step arms, the layer's LED lit and the loop
armed at once from the layer's stored gain and exposure.

    python tests/capability/camera_p12_the_camera_reports_its_auto_modes.py             # simulator
    python tests/capability/camera_p12_the_camera_reports_its_auto_modes.py --hardware  # a Basler scope
        [--layer Ex488] [--max-exposure-ms 1000] [--series-only] [--unlit] [--x MM --y MM] [--z UM]

`--layer` is the channel lit (BF by default), at the current its layer
stores in LumaViewPro, set to a mid-range field: a field the loop can only
answer at the camera's shortest exposure never settles. The exposure ceiling
is the layer's channel class's (`auto_gain.max_exposure_ms`, as a protocol step
arms it) unless `--max-exposure-ms` names one. `--series-only` skips the
one-shot, the continuous hold and the gain write, whose watches are sized for
short frames. Each series records a fixed number of frames under the arm, so
a long ceiling takes longer. On hardware: a sample in the field, nothing
else moving. Bring-up homes the stage, so a field focused in LumaViewPro is
named back with `--x`, `--y` (plate mm) and `--z` (um), read off the GUI,
and the stage returns there before the first arm; a fluorescence field is
read in focus, where its bright objects are. It turns the loop and the LED
off at the end. Nothing is saved.

`--unlit` arms the layer's auto-gain settings (its class's profile, floor
and ceiling) and never touches an LED, for a scope without the layer's LED:
the field is whatever light reaches the camera, the third series is armed
from the layer's stored gain and exposure with nothing lit, and the verdict
says so. It shows how the body's loop moves under the class's settings, not
a fluorescence field.
"""

import argparse
import dataclasses
import sys
import threading
import time
import traceback

from harness import HARDWARE, check, figure, hardware_session, make_session, report
from _lumascope.modules.coord_transformations import PlateLocation
from _lumascope.modules.frame_validity import Counter, Credit, FrameValiditySource
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.lumascope_api.camera import AutoGainSettings, CameraAutoMode

AUTO_GAIN = AutoGainSettings(
    target_brightness=0.5,
    min_gain_db=0.0,
    max_gain_db=20.0,
    max_exposure_ms=100.0,
    min_exposure_ms=0.1,
)
ONCE_WATCH_S = 15.0
CONTINUOUS_HOLD_S = 60.0
# How far from the loop's end the steady rule may end a series. The rule's own
# tolerance bounds how much its frames differ from each other, not how far they
# are from the end: a loop closing in slowly meets it a little early, and on an
# LS850T it did so up to 4.9 % from where the loop settled.
SETTLED_PCT = 5.0
# (label, gain dB, exposure ms) the loop starts from when armed, the LED already lit.
STARTS = (('dark_start', 0.0, 1.0), ('bright_start', 12.0, 50.0))


def _args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hardware', action='store_true')
    parser.add_argument('--layer', default='BF')
    parser.add_argument(
        '--max-exposure-ms',
        type=float,
        default=None,
        help="the loop's exposure ceiling, ms; the layer's channel class's when absent",
    )
    parser.add_argument('--series-only', action='store_true')
    parser.add_argument(
        '--unlit', action='store_true', help="the layer's settings, no LED lit or turned off"
    )
    parser.add_argument(
        '--x', type=float, default=None, help='the sample, plate mm; bring-up homes it'
    )
    parser.add_argument('--y', type=float, default=None, help='the sample, plate mm')
    parser.add_argument('--z', type=float, default=None, help='the focus Z, um; bring-up homes it')
    return parser.parse_args()


def _modes(camera):
    return camera.read_auto_gain(), camera.read_auto_exposure()


def _one_shot(camera):
    camera.set_auto_gain(CameraAutoMode.OFF)
    camera.auto_gain_once(AUTO_GAIN)
    t0 = time.monotonic()
    seen = []
    off_at = {}
    while time.monotonic() - t0 < ONCE_WATCH_S:
        gain, exposure = _modes(camera)
        t = round(time.monotonic() - t0, 3)
        if not seen or seen[-1][1:] != (gain, exposure):
            seen.append((t, gain, exposure))
        for name, mode in (('gain', gain), ('exposure', exposure)):
            if mode is CameraAutoMode.OFF and name not in off_at:
                off_at[name] = t
        if len(off_at) == 2:
            break
        time.sleep(0.05)
    figure('one_shot', {'mode_changes': seen, 'off_at_s': off_at})
    check(
        'a one-shot reads Off on its own, both loops',
        len(off_at) == 2,
        f'still {seen[-1][1:]} after {ONCE_WATCH_S} s',
    )


def _continuous_hold(camera, settings):
    camera.set_auto_gain(CameraAutoMode.CONTINUOUS, settings)
    t0 = time.monotonic()
    readings = []
    while time.monotonic() - t0 < CONTINUOUS_HOLD_S:
        readings.append((round(time.monotonic() - t0, 1), *_modes(camera)))
        time.sleep(1.0)
    left = [r for r in readings if r[1:] != (CameraAutoMode.CONTINUOUS,) * 2]
    figure('continuous_hold', {'reads': len(readings), 'not_continuous': left})
    check('a continuous loop never turns itself off', left == [], str(left[:5]))


def _gain_write_under_the_loop(camera):
    before = camera.read_gain_db()
    asked = before + 3.0 if before + 3.0 <= AUTO_GAIN.max_gain_db else before - 3.0
    try:
        answered = camera.set_gain_db(asked)
        outcome = f'answered {answered}'
    except Exception as ex:
        outcome = f'raised {type(ex).__name__}: {getattr(ex, "reason", "")} {ex}'
    read_now = camera.read_gain_db()
    time.sleep(1.0)
    read_later = camera.read_gain_db()
    modes = _modes(camera)
    figure(
        'gain_write_under_continuous',
        {
            'before_db': before,
            'asked_db': asked,
            'outcome': outcome,
            'read_at_once_db': read_now,
            'read_after_1s_db': read_later,
            'modes_after': modes,
        },
    )
    check(
        'the loop is still on after a gain write under it',
        modes == (CameraAutoMode.CONTINUOUS,) * 2,
    )


def _where_the_rule_ends(steady, credits):
    """How many credits `steady` takes to end the series, or None."""
    for count in range(1, len(credits) + 1):
        if steady.holds(credits[:count]):
            return count
    return None


def _series(scope, label, settings, gain_db, exposure_ms, light=None):
    """Arm continuous auto-gain from `gain_db`, `exposure_ms` and record the
    frames under it; with `light` (layer, mA), the LED is dark until it is lit
    and the loop armed at once, as a protocol step arms."""
    camera = scope.camera
    rule = scope.capabilities.frame_rules[FrameValiditySource.AUTO_GAIN]
    steady, ceiling = rule.steady, rule.skip
    # Twice the wait's ceiling, so a series the rule does not end by the
    # ceiling still shows where the loop goes.
    frames_under_the_arm = 2 * ceiling
    camera.set_auto_gain(CameraAutoMode.OFF)
    if light is not None:
        scope.illumination.leds_off()
    camera.set_gain_db(gain_db)
    camera.set_exposure_ms(exposure_ms)
    time.sleep(0.5)
    credits = []
    armed_at_seq = None
    full = threading.Event()
    lock = threading.Lock()

    def on_frame(frame):
        with lock:
            # As the capture's wait counts: a frame the driver had when the
            # arm was recorded is not one of its frames, however late the
            # host delivers it.
            if armed_at_seq is None or frame.seq <= armed_at_seq:
                return
            credits.append(Credit.of(frame, Counter.DELIVERY))
            if len(credits) >= frames_under_the_arm:
                full.set()

    scope.imaging.add_frame_listener(on_frame, name='p12_series')
    try:
        time.sleep(0.5)
        if light is not None:
            scope.illumination.led_on(*light)
        camera.set_auto_gain(CameraAutoMode.CONTINUOUS, settings)
        # A frame numbered from here may still have been exposed before the
        # loop moved.
        with lock:
            armed_at_seq = scope.imaging.recorded_changes()[FrameValiditySource.AUTO_GAIN].at_seq
        deadline = frames_under_the_arm * (settings.max_exposure_ms / 1000.0 + 0.2) + 10.0
        full.wait(deadline)
    finally:
        scope.imaging.remove_frame_listener(on_frame)
    with lock:
        under = tuple(credits[:frames_under_the_arm])
    ended_at = _where_the_rule_ends(steady, under)
    tail = [c.brightness for c in under[-steady.frames :] if c.brightness is not None]
    end = sorted(tail)[len(tail) // 2] if tail else None
    declared = under[ended_at - 1].brightness if ended_at is not None else None
    off_pct = round(100.0 * abs(declared - end) / end, 2) if declared is not None and end else None
    figure(
        label,
        {
            'start': {'gain_db': gain_db, 'exposure_ms': exposure_ms},
            'lit_at_the_arm': light is not None,
            'frames_under_the_arm': len(under),
            'rule': {'frames': steady.frames, 'tolerance_pct': steady.tolerance_pct},
            'the_rule_ends_at_credit': ended_at,
            'met_by': 'steady' if ended_at is not None and ended_at <= ceiling else 'ceiling',
            'off_its_end_pct': off_pct,
            'series': [
                (
                    c.seq,
                    None if c.gain_db is None else round(c.gain_db, 3),
                    None if c.exposure_us is None else round(c.exposure_us / 1000.0, 3),
                )
                for c in under
            ],
        },
    )
    check(
        f'{label}: {frames_under_the_arm} frames under the arm, each with chunk gain and exposure',
        len(under) == frames_under_the_arm and all(c.brightness is not None for c in under),
        f'{len(under)} frames, {sum(c.brightness is None for c in under)} without both chunks',
    )
    if ended_at is not None and ended_at <= ceiling:
        check(
            f'{label}: where the steady rule ends the wait is within {SETTLED_PCT} % of where the loop ends',
            off_pct is not None and off_pct <= SETTLED_PCT,
            f"ended at credit {ended_at}, {off_pct} % off the last {steady.frames} frames' median",
        )


def _probe(session, args):
    scope = session.scope
    camera = scope.camera
    has_auto_gain = check(
        'the camera has hardware auto-gain',
        scope.capabilities.camera_supports_auto_gain,
        'this probe is for a body with auto-gain (a Basler)',
    )
    figure('camera', {'model': scope.capabilities.camera_model, 'at_bring_up': _modes(camera)})
    # Every step below arms a loop this camera does not have.
    if not has_auto_gain:
        return
    if args.x is not None or args.y is not None:
        scope.motion.move_to_plate(PlateLocation(x_mm=args.x, y_mm=args.y, z_um=None))
    if args.z is not None:
        scope.motion.move_z(args.z)
    figure('field', {'x_mm': args.x, 'y_mm': args.y, 'z_um': args.z})
    layer = session.get_channel_configs([args.layer])[args.layer]
    # The layer's class's bounds and profile, as a protocol step arms it, at
    # this probe's own target and gain limits.
    settings = dataclasses.replace(
        AutoGainSettings.for_channel(args.layer, session.scope.read_setting('auto_gain')),
        target_brightness=AUTO_GAIN.target_brightness,
        min_gain_db=AUTO_GAIN.min_gain_db,
        max_gain_db=AUTO_GAIN.max_gain_db,
    )
    if args.max_exposure_ms is not None:
        settings = dataclasses.replace(settings, max_exposure_ms=args.max_exposure_ms)
    figure(
        'layer',
        {
            'layer': args.layer,
            'illumination_ma': layer['illumination_ma'],
            'gain_db': layer['gain_db'],
            'exposure_ms': layer['exposure_ms'],
            'exposure_ceiling_ms': settings.max_exposure_ms,
            'exposure_floor_ms': settings.min_exposure_ms,
            'unlit': args.unlit,
        },
    )
    light = None if args.unlit else (args.layer, layer['illumination_ma'])
    if light is not None:
        scope.illumination.led_on(*light)
    try:
        if not args.series_only:
            _one_shot(camera)
            _continuous_hold(camera, settings)
            _gain_write_under_the_loop(camera)
        for label, gain_db, exposure_ms in STARTS:
            _series(scope, label, settings, gain_db, exposure_ms)
        _series(
            scope,
            'armed_at_the_stored_values' if light is None else 'lit_and_armed_at_once',
            settings,
            layer['gain_db'],
            layer['exposure_ms'],
            light,
        )
    finally:
        camera.set_auto_gain(CameraAutoMode.OFF)
        if light is not None:
            scope.illumination.leds_off()
    check('both loops read Off at the end', _modes(camera) == (CameraAutoMode.OFF,) * 2)


def main():
    args = _args()
    if HARDWARE:
        with hardware_session(needs=(Board.CAMERA,)) as (session, _runner):
            _probe(session, args)
        return
    # The simulator comes up unhomed; a named field needs the bring-up home.
    session, _live = make_session(
        'probe_auto_modes', home=any(v is not None for v in (args.x, args.y, args.z))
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
