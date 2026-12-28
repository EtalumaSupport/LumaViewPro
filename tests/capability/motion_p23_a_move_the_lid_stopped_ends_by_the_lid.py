# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Motion P23: on an LS720, a move the open lid stopped ends as stopped by the lid, never as arrived.

The stage stops all three axes when it refuses X or Y for the lid, and each
axis then reads "at target" where it stopped. One opening of the lid gives
both cases:

1. X goes back and forth, Z at 0, until the operator opens the lid. The move
   that was under way must end by the lid, short of its target.
2. With the lid still open, Z, which the lid does not hold, starts for
   Z_TARGET_UM, and X is asked to move while Z is on its way. X must be
   refused for the lid, and Z must end by the lid, at rest short of its target.

    python tests/capability/motion_p23_a_move_the_lid_stopped_ends_by_the_lid.py
    python tests/capability/motion_p23_a_move_the_lid_stopped_ends_by_the_lid.py --hardware

On hardware the lid starts closed and the stage empty. The bring-up homes
every axis; Z never goes above Z_TARGET_UM. The operator opens the lid when
the probe says so, and leaves it open until the verdict.
"""

import contextlib
import sys
import threading
import time
import traceback

from harness import HARDWARE, check, figure, hardware_session, make_session, report

Z_TARGET_UM = 3900.0
NEAR_FRACTION, FAR_FRACTION = 0.1, 0.9
LID_WAIT_S = 120.0
MOVE_TIMEOUT_S = 60.0
SETTLE_READ_S = 1.0


def _ended(handle):
    """How a move ended: its reason, or ``'arrived'``."""
    error = handle.exception(MOVE_TIMEOUT_S)
    return 'arrived' if error is None else getattr(error, 'reason', type(error).__name__)


def _at_rest(motion, axis):
    first = motion._driver.current_pos(axis)
    time.sleep(SETTLE_READ_S)
    last = motion._driver.current_pos(axis)
    check(f'{axis} is at rest', abs(last - first) < 1.0, f'{first:.1f} -> {last:.1f} um')
    return last


def _x_until_the_lid_opens(session):
    motion = session.scope.motion
    limits = motion.axis_limits('X')
    span = limits.max_um - limits.min_um
    ends = [limits.min_um + f * span for f in (NEAR_FRACTION, FAR_FRACTION)]
    if HARDWARE:
        print('\n>>> OPEN THE LID NOW, while X moves, and leave it open. <<<\n', flush=True)
    else:
        threading.Timer(1.0, lambda: session.scope.simulation.interlock(lid_open=True)).start()
    until = time.monotonic() + LID_WAIT_S
    moves = 0
    while time.monotonic() < until:
        target = ends[moves % 2]
        ended = _ended(motion.start_move_xy(x_um=target))
        moves += 1
        if ended != 'arrived':
            break
    else:
        raise RuntimeError(f'the lid was not opened in {LID_WAIT_S:.0f} s')
    figure('X moves before the lid stopped one', moves - 1)
    check('X, stopped by the lid, ended by the lid', ended == 'lid_open_mid_move', ended)
    rest = _at_rest(motion, 'X')
    check(
        'X stopped short of its target', abs(rest - target) > 100.0, f'{rest:.0f} of {target:.0f}'
    )


def _z_stopped_by_a_refused_x(session):
    motion = session.scope.motion
    lid = {i.value for i in motion.read_interlocks()}
    if not check('the board reads the lid open', 'lid_open' in lid, f'{sorted(lid)}'):
        raise RuntimeError('the lid is not open; the second case is not run')
    motion.start_move_z(0.0).result(timeout=MOVE_TIMEOUT_S)
    x = motion.get_current_position('X')
    handle = motion.start_move_z(Z_TARGET_UM)
    # Asked as soon as Z is seen to have left 0: it is at its target within a
    # second or so.
    until = time.monotonic() + 1.0
    while (on_the_way := motion._driver.current_pos('Z')) < 1.0 and time.monotonic() < until:
        pass
    check(
        'Z was on its way when X was asked',
        1.0 < on_the_way < Z_TARGET_UM - 100.0,
        f'{on_the_way:.0f} um',
    )
    try:
        motion.move_xy(x_um=x + 1000.0)
        refused = 'not refused'
    except Exception as e:
        refused = getattr(e, 'reason', type(e).__name__)
    check('X was refused for the lid', refused == 'lid_open_before_motion', refused)
    ended = _ended(handle)
    check('Z, stopped by the refusal, ended by the lid', ended == 'lid_open_mid_move', ended)
    rest = _at_rest(motion, 'Z')
    check(
        'Z stopped short of its target',
        rest < Z_TARGET_UM - 100.0,
        f'{rest:.0f} of {Z_TARGET_UM:.0f}',
    )


@contextlib.contextmanager
def _simulated():
    session, _live = make_session(
        'probe_lid', home=True, microscope='LS720', simulator_tier='realistic'
    )
    try:
        yield session, None
    finally:
        session.shutdown()


def main():
    with hardware_session() if HARDWARE else _simulated() as (session, _runner):
        motion = session.scope.motion
        figure('model', session.scope.channel_identity.model)
        motion.start_move_z(0.0).result(timeout=MOVE_TIMEOUT_S)
        check('Z is at 0 before X moves', abs(motion.get_current_position('Z')) < 5.0)
        _x_until_the_lid_opens(session)
        _z_stopped_by_a_refused_x(session)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
