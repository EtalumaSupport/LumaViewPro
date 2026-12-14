"""Motion P20: where repeated homes leave the stage, measured by the camera.

Every home sets its axis's zero at its switch, so after each home the
board's count reads the same whatever the stage did; where the stage really
is after a home is read from the image. This is the bench plan's row M2,
the spread of the homes' positions (`FIRMWARE_BENCH_PLAN_2026-12-12.md`),
and the baseline a soft stop at the home's end is judged against.

X and Y (``--part xy``), on a target with no repeating pattern (a USAF
target): ``--rounds`` times, ``home('ALL')``, then Z to ``--z`` and the
stage to ``--x`` ``--y``, one still. Each still's shift against the first
is read by phase correlation, to a fraction of a pixel, and scaled by the
pixel size: the figure ``xy.shift_um`` per round, the spread of each image
axis, and the correlation's peak, which falls when two stills share too
little of the field to compare (a home that lands more than about a third
of the field away).

Z (``--part z``), on a focus target (a Ronchi ruling): autofocus itself has
a spread, so two sets. First ``--rounds`` autofocuses from ``--z`` with no
home between (autofocus's own spread); then ``--rounds`` of ``home('Z')``,
Z to ``--z``, autofocus. The home's own spread is what the second set adds:
sqrt(var(homed) - var(autofocus alone)). When autofocus alone spreads as
far as the homed set, the home's spread is below what this can see, and
the figure says so.

Every move, home, still and autofocus goes through the API a caller uses.
Nothing is saved.

    python tests/capability/motion_p20_where_homes_leave_the_stage.py             # simulated
    python tests/capability/motion_p20_where_homes_leave_the_stage.py --hardware --part xy --x 60000 --y 40000 --z 4000
    python tests/capability/motion_p20_where_homes_leave_the_stage.py --hardware --part z --z 4000
"""

import argparse
import math
import statistics
import sys

import cv2
import numpy as np

import harness
from _lumascope.modules.scope_parts import Board
from harness import HARDWARE, check, figure, hardware_session, headless_session, probe_dir, report

# Below this phase-correlation peak two stills are not read as one field.
_LEAST_PEAK = 0.1


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hardware', action='store_true')
    parser.add_argument('--part', choices=('xy', 'z', 'both'), default='both')
    parser.add_argument('--rounds', type=int, default=20)
    parser.add_argument('--x', type=float, default=None, help='um; where X goes after each home')
    parser.add_argument('--y', type=float, default=None, help='um; where Y goes after each home')
    parser.add_argument('--z', type=float, default=None, help='um; where Z goes after each home')
    parser.add_argument('--layer', default='BF')
    parser.add_argument('--objective', default=None, help='a catalogue key, turned to first')
    return parser.parse_args()


def _gray(image):
    frame = np.asarray(image, dtype=np.float64)
    return frame.mean(axis=2) if frame.ndim == 3 else frame


def _still(session, layer):
    """One still of the shown channel, lit at its stored current, then dark."""
    illumination = session.scope.illumination
    session.show_channel(layer)
    illumination.led_on(layer, session.settings_snapshot[layer]['illumination_ma'])
    try:
        return session.capture_still(layer).image
    finally:
        illumination.leds_off()


def _xy(session, args, here):
    motion = session.scope.motion
    x, y, z = here
    first, window, shifts, peaks = None, None, [], []
    for index in range(args.rounds):
        motion.home('ALL', restore=False)
        motion.move_z(z)
        motion.move_xy(x, y)
        frame = _gray(_still(session, args.layer))
        if first is None:
            first = frame
            window = cv2.createHanningWindow(frame.shape[::-1], cv2.CV_64F)
            continue
        (dx, dy), peak = cv2.phaseCorrelate(first, frame, window)
        shifts.append((dx, dy))
        peaks.append(peak)
        figure(
            f'xy.round{index}',
            {'dx_px': round(dx, 3), 'dy_px': round(dy, 3), 'peak': round(peak, 3)},
        )
    pixel_um = session.scope.runtime_state.pixel_size_um
    figure('pixel_size_um', pixel_um)
    um = [(dx * pixel_um, dy * pixel_um) for dx, dy in shifts]
    figure('xy.shift_um', [(round(a, 3), round(b, 3)) for a, b in um])
    for name, values in (('image_x', [a for a, _ in um]), ('image_y', [b for _, b in um])):
        figure(f'xy.{name}.range_um', round(max(values) - min(values), 3))
        figure(f'xy.{name}.stdev_um', round(statistics.pstdev(values), 3))
    check(
        'xy: every still shares its field with the first',
        all(peak >= _LEAST_PEAK for peak in peaks),
        f'peaks {[round(p, 3) for p in peaks]}',
    )


def _focus(runner, motion, layer):
    outcome = runner.start_autofocus(channel=layer).result(timeout=300)
    check(
        'z: an autofocus completed',
        outcome.status == 'completed',
        f'{outcome.status} {outcome.reason}',
    )
    return motion.get_current_position('Z')


def _z(session, runner, args, z):
    motion = session.scope.motion
    alone = []
    for _ in range(args.rounds):
        motion.move_z(z)
        alone.append(_focus(runner, motion, args.layer))
    homed = []
    for _ in range(args.rounds):
        motion.home('Z', restore=False)
        motion.move_z(z)
        homed.append(_focus(runner, motion, args.layer))
    figure('z.autofocus_alone_um', [round(v, 3) for v in alone])
    figure('z.homed_um', [round(v, 3) for v in homed])
    var_alone, var_homed = statistics.pvariance(alone), statistics.pvariance(homed)
    figure('z.autofocus_alone.stdev_um', round(math.sqrt(var_alone), 3))
    figure('z.homed.stdev_um', round(math.sqrt(var_homed), 3))
    figure(
        'z.home_stdev_um',
        round(math.sqrt(var_homed - var_alone), 3)
        if var_homed > var_alone
        else 'below what autofocus alone resolves',
    )


def main():
    args = _arguments()
    live = probe_dir('where_homes_leave_the_stage')
    session_cm = (
        hardware_session(objective=args.objective, needs=(Board.CAMERA, Board.MOTOR))
        if HARDWARE
        else headless_session(live, acquiring=(args.layer,))
    )
    with session_cm as (session, runner):
        motion = session.scope.motion
        if not HARDWARE:
            camera = session.scope._camera_driver
            camera.set_test_pattern(enabled=True, pattern='focus_target')
            camera.set_focal_z(3030.0)
        positions = {str(a): p.position_um for a, p in motion.axis_positions.items()}
        here = (
            args.x if args.x is not None else positions.get('X'),
            args.y if args.y is not None else positions.get('Y'),
            args.z if args.z is not None else (positions.get('Z') if HARDWARE else 3000.0),
        )
        figure('objective', session.settings_snapshot['objective_id'])
        figure('place_um', here)
        if args.part in ('xy', 'both'):
            _xy(session, args, here)
        if args.part in ('z', 'both'):
            _z(session, runner, args, here[2])
    harness.assert_no_ui()
    sys.exit(report())


if __name__ == '__main__':
    main()
