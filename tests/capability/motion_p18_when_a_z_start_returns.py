"""Motion P18: when ``start_move_z`` returns, for a move down and a move up.

``MotionAPI.start_move_z``'s docstring: "Start Z moving to a place, in um;
return the started move." A move down to a target clear of the bottom first
drives to the backlash below it (``_backlash_leg``); the leg is part of the
move. The probe times, for each move, the ``start_move_z`` call itself and
the move's arrival (``Operation.result()``), ``--trials`` times down and up:

1. down, ``--high`` to ``--low``: the figure ``down.<trial>``, the start's and
   the arrival's seconds; the check, the start returned in under
   ``_STARTED_S``.
2. up, ``--low`` to ``--high``: the figure ``up.<trial>``; the same check.

The figure ``backlash_um`` is the board's Z antibacklash: with none, no move
takes a leg, and the down and up starts are alike by construction. Each
figure also carries ``landed_um``, Z's polled position at the arrival.

With ``--loose``, Z's precision mode is off for every move (the loose stop
threshold) and on again at the end, so the two runs' arrival times and
landings compare the thresholds over the same moves.

    python tests/capability/motion_p18_when_a_z_start_returns.py             # a simulated LS850T, realistic
    python tests/capability/motion_p18_when_a_z_start_returns.py --hardware  # the connected scope

Nothing is lit and nothing is saved. Z moves only between ``--low`` and
``--high`` (defaults 1500 and 3500 um, below 4 mm); X and Y are not moved.
"""

import argparse
import contextlib
import sys
import time

from harness import HARDWARE, check, figure, hardware_session, make_session, report

# A start that has only sent its target returns in well under this; one that
# waits out a leg of travel takes longer.
_STARTED_S = 0.25
_ARRIVE_TIMEOUT_S = 30.0


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hardware', action='store_true')
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--low', type=float, default=1500.0, help='um')
    parser.add_argument('--high', type=float, default=3500.0, help='um')
    parser.add_argument('--loose', action='store_true', help='precision mode off for the moves')
    return parser.parse_args()


def _timed_move(m, target):
    """Start Z to ``target``; return (seconds in the start call, seconds to arrival, Z polled at arrival)."""
    began = time.monotonic()
    operation = m.start_move_z(target)
    started = time.monotonic() - began
    try:
        operation.result(timeout=_ARRIVE_TIMEOUT_S)
    except TimeoutError:
        m.stop_motion()
        raise
    return started, time.monotonic() - began, m.axis_positions['Z'].position_um


def _measure(session, args):
    m = session.scope.motion
    figure('backlash_um', m._driver.backlash_um())
    figure('z_limits', {'min_um': m.axis_limits('Z').min_um, 'max_um': m.axis_limits('Z').max_um})
    figure('precision', 'off' if args.loose else 'on')
    m.set_precision_mode(not args.loose)
    try:
        _moves(m, args)
    finally:
        m.set_precision_mode(True)


def _moves(m, args):
    m.start_move_z(args.high).result(timeout=_ARRIVE_TIMEOUT_S)
    for trial in range(args.trials):
        for direction, target in (('down', args.low), ('up', args.high)):
            started, arrived, landed = _timed_move(m, target)
            figure(
                f'{direction}.{trial}',
                {'start_s': round(started, 3), 'arrive_s': round(arrived, 3), 'landed_um': landed},
            )
            check(
                f'{direction}.{trial}: start_move_z returned before the move travelled',
                started < _STARTED_S,
                f'start {started:.3f} s, arrival {arrived:.3f} s',
            )


def main():
    args = _arguments()
    if HARDWARE:
        session_cm = hardware_session()
    else:

        @contextlib.contextmanager
        def _sim():
            session, _live = make_session(
                'probe_z_start', home=True, microscope='LS850T', simulator_tier='realistic'
            )
            try:
                yield session, None
            finally:
                session.shutdown()

        session_cm = _sim()
    with session_cm as (session, _runner):
        _measure(session, args)


if __name__ == '__main__':
    main()
    sys.exit(report())
