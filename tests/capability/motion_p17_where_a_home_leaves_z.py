"""Motion P17: where a home leaves Z, put back off.

``MotionAPI.home``'s docstring: a home that does not put back leaves Z where
the home sends it -- for ``'ALL'``, at the position after home its
board's configuration sets, which differs by model, and for ``'Z'``, at 0,
the bottom. Z is first moved off both
(``--z``), then each home runs with ``restore=False`` and
``axis_positions`` is read after it, ``--trials`` times each:

1. ``home('ALL')``: the figure ``all.<trial>``, every axis's state and
   position; the check, Z the same after every full home (the board's
   position after home, which the figure states: the LS850 SN 12000 read
   4000 um on 2026-11-30, as the simulator does).
2. ``home('Z')``: the figure ``z.<trial>``; the check, Z at 0
   (``axis_limits('Z').min_um``).

    python tests/capability/motion_p17_where_a_home_leaves_z.py             # a simulated LS850T
    python tests/capability/motion_p17_where_a_home_leaves_z.py --hardware  # the connected scope

Nothing is lit and nothing is saved. Z moves only to ``--z`` (default
1000 um, off every model's position after home) and wherever a home takes it.
"""

import argparse
import sys

from harness import HARDWARE, check, figure, hardware_session, make_session, report

# How far apart two Z readings still count as one place, um: a microstep's
# worth of rounding, far under the --z move each home starts from.
_SAME_PLACE_UM = 5.0


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hardware', action='store_true')
    parser.add_argument('--trials', type=int, default=2)
    parser.add_argument('--z', type=float, default=1000.0, help='um; Z before each home')
    return parser.parse_args()


def _positions(m):
    return {
        str(axis): {'state': str(position.state), 'um': position.position_um}
        for axis, position in m.axis_positions.items()
    }


def _measure(session, args):
    m = session.scope.motion
    bottom = m.axis_limits('Z').min_um
    figure('z_limits', {'min_um': bottom, 'max_um': m.axis_limits('Z').max_um})
    figure('after_bring_up', _positions(m))
    after_all = None
    for trial in range(args.trials):
        m.move_z(args.z)
        m.home('ALL', restore=False)
        positions = _positions(m)
        figure(f'all.{trial}', positions)
        z = positions['Z']['um']
        after_all = z if after_all is None else after_all
        check(
            f"all.{trial}: a home('ALL') not put back leaves Z at one place, not --z",
            z is not None
            and abs(z - after_all) <= _SAME_PLACE_UM
            and abs(z - args.z) > _SAME_PLACE_UM,
            f'Z {z} um, first full home {after_all} um, --z {args.z} um',
        )

        m.move_z(args.z)
        m.home('Z', restore=False)
        positions = _positions(m)
        figure(f'z.{trial}', positions)
        z = positions['Z']['um']
        check(
            f"z.{trial}: a home('Z') not put back leaves Z at the bottom",
            z is not None and abs(z - bottom) <= _SAME_PLACE_UM,
            f'Z {z} um, bottom {bottom} um',
        )


def main():
    args = _arguments()
    if HARDWARE:
        with hardware_session() as (session, _runner):
            _measure(session, args)
        return
    session, _live = make_session('probe_home_z', home=True, microscope='LS850T')
    try:
        _measure(session, args)
    finally:
        session.shutdown()


if __name__ == '__main__':
    main()
    sys.exit(report())
