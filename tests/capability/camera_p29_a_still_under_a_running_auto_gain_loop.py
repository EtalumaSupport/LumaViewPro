"""Camera P29: whether a still could be taken while auto-gain runs, and what one after a light change gets today.

A still under a standing auto-gain arm locks the loop first, writes back the
exposure and gain it reached, and arms it again. Taking the next frame
instead rests on three facts this measures on the scope:

1. The loop holds still on a still scene: the brightness of the frames under
   it varies no more than a fixed exposure's does.
2. A frame's own chunks say what it was exposed at: its brightness, over its
   chunk exposure and gain, is the ratio a fixed exposure gives. Asked of
   the chunks of the frame itself and of the frame before it, since a chunk
   can lead the picture by a frame.
3. The scope's steady rule (`capabilities.frame_rules`, read, not copied),
   asked of the frames after a light change alone, ends on a frame exposed
   as the settled ones are.

It also takes a still straight after a change, as a caller does today, and
compares it with a settled one: after the light goes to `--dim` and back, after
a light change so small that the loop starts close to where it ends, and, when
`--other-x` and `--other-y` name a second field of another brightness, after a
stage move there and back. And it times a run of stills with auto-gain on: the
frames the camera delivered a still, and each pause to settle.

    python tests/capability/camera_p29_a_still_under_a_running_auto_gain_loop.py             # simulator
    python tests/capability/camera_p29_a_still_under_a_running_auto_gain_loop.py --hardware  # a Basler scope
        [--layer BF] [--dim 0.25] [--changes 5] [--x MM --y MM] [--z UM]
        [--other-x MM --other-y MM]

The scene change is the light: `--layer` at the current its layer stores, and
at `--dim` of it, so no stage and no special sample is needed. On hardware: a
field that is not saturated, nothing else moving, room light steady. Bring-up
homes the stage; `--x`, `--y` (plate mm) and `--z` (um) name a field back. The
loop and the LED are off at the end. Nothing is saved.

The simulated camera's loop follows the light at about the pace an LS850T's did,
so the probe runs whole there; how a body's loop moves, only a body answers.
"""

import argparse
import itertools
import statistics
import sys
import threading
import time
import traceback

from harness import HARDWARE, check, figure, hardware_session, make_session, report
from _lumascope.modules.coord_transformations import PlateLocation
from _lumascope.modules.frame_validity import Counter, Credit, FrameValiditySource
from _lumascope.modules.lumascope_api.camera import AutoGainSettings, CameraAutoMode
from _lumascope.modules.scope_parts import Board

HELD_FRAMES = 200
FIXED_FRAMES = 100
AFTER_A_CHANGE_FRAMES = 60
HELD_PCT = 1.0
CHUNK_PCT = 1.0
STILL_PCT = 5.0
RUN_OF_STILLS = 120
# A run shares one settle for 50 frames, so a still costs well under this many
# frames on average; one that settled for each still costs nine or more.
RUN_FRAMES_A_STILL = 3.0
# The small light change, of the stored light: a loop that starts this near its
# end is nearly still from its first frame.
NEAR = 0.9
# The least a loop that follows the light moves for a change of `--dim`.
MOVED_RATIO = 1.5
# A pixel this near full scale no longer follows the exposure.
NEAR_FULL = 0.95


def _args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hardware', action='store_true')
    parser.add_argument('--layer', default='BF')
    parser.add_argument('--dim', type=float, default=0.25, help='the dim light, of the stored one')
    parser.add_argument('--changes', type=int, default=5, help='light changes each way')
    parser.add_argument('--x', type=float, default=None, help='the sample, plate mm')
    parser.add_argument('--y', type=float, default=None, help='the sample, plate mm')
    parser.add_argument('--z', type=float, default=None, help='the focus Z, um')
    parser.add_argument(
        '--other-x', type=float, default=None, help='a field of another brightness, plate mm'
    )
    parser.add_argument(
        '--other-y', type=float, default=None, help='a field of another brightness, plate mm'
    )
    args = parser.parse_args()
    if (args.other_x, args.other_y) != (None, None) and None in (args.x, args.y):
        parser.error('--other-x and --other-y need --x and --y, the field to come back to')
    return args


class _Seen:
    """One frame: what its chunks say, and how bright its middle is."""

    def __init__(self, frame):
        self.credit = Credit.of(frame, Counter.DELIVERY)
        self.mean, self.near_full = _middle(frame.image, frame.significant_bits)

    @property
    def said(self):
        return self.credit.brightness


def _middle(image, significant_bits):
    rows, cols = image.shape[:2]
    middle = image[rows // 4 : 3 * rows // 4 : 4, cols // 4 : 3 * cols // 4 : 4]
    full = (1 << significant_bits) - 1
    return float(middle.mean()), float((middle >= NEAR_FULL * full).mean())


def _record(scope, count, begin=None):
    """`count` frames delivered from when `begin` returns."""
    seen = []
    started, full, lock = threading.Event(), threading.Event(), threading.Lock()

    def on_frame(frame):
        if not started.is_set():
            return
        one = _Seen(frame)
        with lock:
            seen.append(one)
            if len(seen) >= count:
                full.set()

    scope.imaging.add_frame_listener(on_frame, name='p29')
    try:
        if begin is not None:
            begin()
        started.set()
        full.wait(count * 0.5 + 10.0)
    finally:
        scope.imaging.remove_frame_listener(on_frame)
    with lock:
        return seen[:count]


def _off_pct(value, reference):
    return 100.0 * (value - reference) / reference


def _spread_pct(values):
    return 100.0 * (max(values) - min(values)) / statistics.median(values)


def _worst(values):
    return round(max(values, key=abs), 3) if values else None


def _against_chunks(frames, dark, per_unit):
    """How far each frame's brightness is from what chunks say, by its own and by the frame before's."""
    own, before = [], []
    for earlier, frame in itertools.pairwise(frames):
        if frame.near_full > 0.001 or None in (frame.said, earlier.said):
            continue
        light = frame.mean - dark
        own.append(_off_pct(light, per_unit * frame.said))
        before.append(_off_pct(light, per_unit * earlier.said))
    return own, before


def _steady_frame(steady, frames, skip):
    """The first frame after `skip` frames and a steady window past them, or None."""
    credits = tuple(f.credit for f in frames)
    for end in range(skip + steady.frames, len(frames)):
        if steady.holds(credits[skip:end]):
            return end
    return None


def _stills_after(scope, change, names, dark):
    """A still straight after each `change(name)`, and how far it is from one taken once the loop has settled."""
    rows = []
    for name in names:
        change(name)
        asked = time.monotonic()
        now = scope.imaging.capture_still(force_to_8bit=False)
        took_ms = round((time.monotonic() - asked) * 1000.0, 1)
        _record(scope, AFTER_A_CHANGE_FRAMES)
        settled = scope.imaging.capture_still(force_to_8bit=False)
        _record(scope, AFTER_A_CHANGE_FRAMES)
        means = [
            _middle(s.image, s.record.frame_significant_bits)[0] - dark for s in (now, settled)
        ]
        rows.append(
            {
                'to': name,
                'took_ms': took_ms,
                'off_settled_pct': round(_off_pct(means[0], means[1]), 1),
                'said': str(now.record.auto_gain_convergence),
                'exposure_ms': (now.record.exposure_ms, settled.record.exposure_ms),
                'gain_db': (now.record.gain_db, settled.record.gain_db),
            }
        )
    return rows


def _check_stills(after, rows):
    check(
        f"today's still straight after {after} is within {STILL_PCT} % of a settled one",
        all(abs(r['off_settled_pct']) < STILL_PCT for r in rows),
        f'worst {_worst([r["off_settled_pct"] for r in rows])} %',
    )


def _settled_exposure(row):
    """The exposure a settled still took, its gain counted in, for comparing two scenes."""
    return row['exposure_ms'][1] * 10 ** (row['gain_db'][1] / 20.0)


def _probe(session, args):
    scope = session.scope
    camera = scope.camera
    if not check(
        'the camera has hardware auto-gain',
        scope.capabilities.camera_supports_auto_gain,
        'this probe is for a body with auto-gain (a Basler)',
    ):
        return
    if args.x is not None or args.y is not None:
        scope.motion.move_to_plate(PlateLocation(x_mm=args.x, y_mm=args.y, z_um=None))
    if args.z is not None:
        scope.motion.move_z(args.z)
    rules = scope.capabilities.frame_rules
    steady = rules[FrameValiditySource.AUTO_GAIN].steady
    ceiling = rules[FrameValiditySource.AUTO_GAIN].skip
    led_skip = rules[FrameValiditySource.LED].skip
    settings = AutoGainSettings.for_channel(args.layer, scope.read_setting('auto_gain'))
    bright_ma = session.get_channel_configs([args.layer])[args.layer]['illumination_ma']
    currents = {'dim': bright_ma * args.dim, 'near': bright_ma * NEAR, 'bright': bright_ma}
    figure(
        'setup',
        {
            'camera': scope.capabilities.camera_model,
            'layer': args.layer,
            'currents_ma': currents,
            'auto_gain': str(settings),
            'steady_rule': (steady.frames, steady.tolerance_pct),
            'ceiling_frames': ceiling,
            'led_skip_frames': led_skip,
        },
    )

    def light(name):
        scope.illumination.led_on(args.layer, currents[name])

    def arm():
        camera.set_auto_gain(CameraAutoMode.CONTINUOUS, settings)

    try:
        light('bright')
        arm()
        _record(scope, AFTER_A_CHANGE_FRAMES)

        held = _record(scope, HELD_FRAMES)
        locked = camera.lock_auto_gain()
        _record(scope, 10)
        fixed = _record(scope, FIXED_FRAMES)
        scope.illumination.leds_off()
        _record(scope, 10)
        dark = statistics.median(f.mean for f in _record(scope, 20))
        light('bright')

        complete = len(held) == HELD_FRAMES and len(fixed) == FIXED_FRAMES
        with_chunks = all(f.said is not None for f in held + fixed)
        if not check(
            'every frame came, each with its chunk exposure and gain',
            complete and with_chunks,
            f'{len(held)} held, {len(fixed)} fixed, chunks on all: {with_chunks}',
        ):
            return
        near_full = max(f.near_full for f in held)
        check(
            'the field is not saturated, so its brightness follows the exposure',
            near_full <= 0.001,
            f'{100 * near_full:.2f} % of pixels near full scale',
        )

        fixed_light = [f.mean - dark for f in fixed]
        held_light = [f.mean - dark for f in held]
        per_unit = statistics.median(m / f.said for m, f in zip(fixed_light, fixed, strict=True))
        own, before = _against_chunks(held, dark, per_unit)
        figure(
            'still_scene',
            {
                'lock_state': str(locked.state),
                'exposure_ms': locked.exposure_ms,
                'gain_db': locked.gain_db,
                'dark_level': round(dark, 2),
                'fixed_exposure_spread_pct': round(_spread_pct(fixed_light), 3),
                'under_the_loop_spread_pct': round(_spread_pct(held_light), 3),
                'chunks_spread_pct': round(_spread_pct([f.said for f in held]), 3),
                'off_own_chunks_worst_pct': _worst(own),
                'off_earlier_chunks_worst_pct': _worst(before),
            },
        )
        check(
            f'1. under the loop a still scene varies by less than {HELD_PCT} %',
            _spread_pct(held_light) < HELD_PCT,
            f'{_spread_pct(held_light):.3f} %, a fixed exposure {_spread_pct(fixed_light):.3f} %',
        )
        check(
            f'2. a frame under the loop is within {CHUNK_PCT} % of what its own chunks say',
            bool(own) and max(map(abs, own)) < CHUNK_PCT,
            f'worst {_worst(own)} % by its own, {_worst(before)} % by the frame before',
        )

        arm()
        _record(scope, AFTER_A_CHANGE_FRAMES)
        rule_rows, moving_own, moving_before, reached = [], [], [], []
        for turn in range(2 * args.changes):
            to = ('dim', 'bright')[turn % 2]
            frames = _record(scope, AFTER_A_CHANGE_FRAMES, begin=lambda to=to: light(to))
            # The light's gain on the sample differs by its current, so the
            # end of this series is its own reference.
            end = statistics.median(f.mean - dark for f in frames[-10:])
            end_said = statistics.median(f.said for f in frames[-10:])
            reached.append(end_said)
            taken = _steady_frame(steady, frames, led_skip)
            settling = frames[led_skip : led_skip + 20]
            own, before = _against_chunks(settling, dark, end / end_said)
            moving_own += own
            moving_before += before
            row = {'to': to, 'taken_at_frame': None if taken is None else taken + 1}
            if taken is not None:
                own, before = _against_chunks(frames[taken - 1 : taken + 1], dark, end / end_said)
                row['off_settled_pct'] = round(_off_pct(frames[taken].mean - dark, end), 2)
                row['off_own_chunks_pct'] = _worst(own)
                row['off_earlier_chunks_pct'] = _worst(before)
            rule_rows.append(row)
        moved = [max(a, b) / min(a, b) for a, b in itertools.pairwise(reached)]
        if not check(
            'the loop follows a light change, so what comes after it is a test of it',
            min(moved) >= MOVED_RATIO,
            f'exposure times gain moved {min(moved):.2f} to {max(moved):.2f} times',
        ):
            return
        figure('the_steady_rule_after_a_light_change', rule_rows)
        figure(
            'chunks_while_the_loop_moves',
            {
                'frames': len(moving_own),
                'off_own_worst_pct': _worst(moving_own),
                'off_earlier_worst_pct': _worst(moving_before),
                'off_own_median_pct': round(statistics.median(map(abs, moving_own)), 3)
                if moving_own
                else None,
                'off_earlier_median_pct': round(statistics.median(map(abs, moving_before)), 3)
                if moving_before
                else None,
            },
        )
        taken_rows = [r for r in rule_rows if r['taken_at_frame'] is not None]
        check(
            f'3. every frame the steady rule ends on is within {STILL_PCT} % of the settled ones',
            bool(taken_rows) and all(abs(r['off_settled_pct']) < STILL_PCT for r in taken_rows),
            f'worst {_worst([r["off_settled_pct"] for r in taken_rows])} %, '
            f'{len(rule_rows) - len(taken_rows)} never steady in {AFTER_A_CHANGE_FRAMES} frames',
        )

        still_rows = _stills_after(scope, light, ('dim', 'bright') * args.changes, dark)
        figure('todays_still_after_a_light_change', still_rows)
        _check_stills('a light change', still_rows)

        near_rows = _stills_after(scope, light, ('near', 'bright') * args.changes, dark)
        figure('todays_still_after_a_small_light_change', near_rows)
        _check_stills('a small light change', near_rows)

        if args.other_x is not None or args.other_y is not None:
            fields = {
                'other': PlateLocation(x_mm=args.other_x, y_mm=args.other_y, z_um=None),
                'first': PlateLocation(x_mm=args.x, y_mm=args.y, z_um=None),
            }
            stage_rows = _stills_after(
                scope,
                lambda name: scope.motion.move_to_plate(fields[name]),
                ('other', 'first') * args.changes,
                dark,
            )
            figure('todays_still_after_a_stage_move', stage_rows)
            first, other = (
                statistics.median(_settled_exposure(r) for r in stage_rows if r['to'] == name)
                for name in ('first', 'other')
            )
            apart = max(first, other) / min(first, other)
            check(
                'the two fields differ enough in brightness for a move between them to be a test',
                apart >= MOVED_RATIO,
                f'their settled exposures are {apart:.2f} times apart',
            )
            _check_stills('a stage move', stage_rows)

        delivered = itertools.count()
        scope.imaging.add_frame_listener(lambda _frame: next(delivered), name='p29_run')
        scope.imaging.capture_still(force_to_8bit=False)
        took_s, waited = [], []
        first = next(delivered)
        for _ in range(RUN_OF_STILLS):
            asked = time.monotonic()
            scope.imaging.capture_still(force_to_8bit=False)
            took_s.append(time.monotonic() - asked)
            waited.append(scope.imaging.last_capture_info['drained'])
        frames_a_still = (next(delivered) - first - 1) / RUN_OF_STILLS
        pauses = [
            {'at': at, 'frames': frames, 'ms': round(1000.0 * s)}
            for at, (frames, s) in enumerate(zip(waited, took_s, strict=True))
            if frames
        ]
        figure(
            'a_run_of_stills',
            {
                'stills': RUN_OF_STILLS,
                'stills_per_s': round(RUN_OF_STILLS / sum(took_s), 2),
                'frames_a_still': round(frames_a_still, 2),
                'pauses_to_settle': pauses,
            },
        )
        check(
            f'a run of stills takes under {RUN_FRAMES_A_STILL} frames a still',
            frames_a_still < RUN_FRAMES_A_STILL,
            f'{frames_a_still:.2f} frames a still, {len(pauses)} pauses',
        )
    finally:
        camera.set_auto_gain(CameraAutoMode.OFF)
        scope.illumination.leds_off()


def main():
    args = _args()
    if HARDWARE:
        with hardware_session(needs=(Board.CAMERA, Board.LED)) as (session, _runner):
            _probe(session, args)
        return
    session, _live = make_session(
        'probe_still_under_the_loop', home=any(v is not None for v in (args.x, args.y, args.z))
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
