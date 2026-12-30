"""Motion P13: a move arrives where the board says it is, a later move supersedes it, and the overshoot leg's time.

The arrival plan's bench row. Through the motion API, on a homed scope:

1. A long downward move with the overshoot leg: Z from ``Z_CLEAR_UM`` down
   to the lowest target that still takes the leg (just above the bottom by
   the board's backlash), overshoot on. The leg is bounded by the motion
   monitor's stall and lost-board bounds, as every move is; this measures the
   move whole, and the leg itself is read off ``serial.log`` (the time
   between the leg's ``TARGET_WZ`` and the target's).
2. X, Y and Z moves, each waited: the position the API holds against a
   fresh board read (``read_actual_position``).
3. A retarget mid-move on X: the first move ends ``'superseded'``, the
   second arrives at its own target.
4. The same on Z with overshoot, the retarget sent while the first move is
   on its leg.

    python tests/capability/motion_p13_arrival.py             # a simulated LS850T
    python tests/capability/motion_p13_arrival.py --hardware  # the connected scope

Z stays at or below ``Z_CLEAR_UM``, X travels to its far limit; nothing is lit
and nothing is saved.
On the simulator the probe runs on the realistic tier, whose moves take time.
"""

import sys
import time
import traceback

from harness import (
    HARDWARE,
    Z_CLEAR_UM,
    check,
    figure,
    hardware_session,
    make_session,
    report,
)

from _lumascope.modules.exceptions import MoveSupersededError
from tests.motion_moves import axis_move, start_axis_move

# How far inside a limit a move to an end of travel stops, um, so no limit
# refuses it.
_MARGIN_UM = 50.0


def _timed_move(m, axis, position, **kwargs):
    start = time.perf_counter()
    axis_move(m, axis, position, **kwargs)
    return round(time.perf_counter() - start, 3)


def _held_against_the_board(m, axis):
    held = m.get_current_position(axis)
    board = m.read_actual_position(axis)
    figure(f'{axis} held vs board (um)', {'held': held, 'board': board})
    check(
        f"{axis}: the position the API holds is the board's", abs(held - board) < 1.0, (held, board)
    )


def _retarget(m, axis, first, second, **kwargs):
    # The second is started once the board has taken the first, while the
    # first still has its axis.
    one = start_axis_move(m, axis, first, **kwargs)
    check(f'{axis}: the first move is still under way at the retarget', not one.done())
    two = start_axis_move(m, axis, second, **kwargs)
    try:
        one.result()
        check(f'{axis}: the first move is superseded', False, 'it arrived')
    except MoveSupersededError as e:
        check(f'{axis}: the first move is superseded', e.reason == 'superseded', e.reason)
    check(f'{axis}: the second move arrives', two.result() is None)
    landed = m.read_actual_position(axis)
    figure(f'{axis} retarget landed (um)', {'target': second, 'board': landed})
    check(f'{axis}: the board is at the second target', abs(landed - second) < 1.0, landed)


def _measure(session):
    m = session.scope.motion
    z = m.axis_limits('Z')
    backlash = m._driver.backlash_um()
    figure('Z limits (um)', (z.min_um, z.max_um))
    figure('Z backlash (um)', backlash)

    z_mid = (z.min_um + Z_CLEAR_UM) / 2
    lowest_with_leg = backlash + 50 + _MARGIN_UM
    figure('long Z move (um)', (Z_CLEAR_UM, lowest_with_leg))
    figure('move up to its start, s', _timed_move(m, 'Z', Z_CLEAR_UM))
    figure(
        'long downward move with overshoot, s',
        _timed_move(m, 'Z', lowest_with_leg, approach_from_below=True),
    )
    check(
        'Z arrived at the bottom target', abs(m.read_actual_position('Z') - lowest_with_leg) < 1.0
    )

    x, y = m.axis_limits('X'), m.axis_limits('Y')
    x_mid, y_mid = (x.min_um + x.max_um) / 2, (y.min_um + y.max_um) / 2
    for axis, position in (('X', x_mid), ('Y', y_mid), ('Z', z_mid)):
        axis_move(m, axis, position)
        _held_against_the_board(m, axis)

    _retarget(m, 'X', x.max_um - _MARGIN_UM, x_mid + 2000.0)
    # Up first, so the retarget's first move is a downward one with a leg.
    m.move_z(Z_CLEAR_UM)
    _retarget(m, 'Z', lowest_with_leg, z_mid, approach_from_below=True)


def main():
    if HARDWARE:
        with hardware_session() as (session, _runner):
            _measure(session)
        return
    # The realistic tier: its moves take time, so a retarget lands mid-move.
    session, _live = make_session(
        'probe_arrival', home=True, microscope='LS850T', simulator_tier='realistic'
    )
    try:
        _measure(session)
    finally:
        session.shutdown()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
