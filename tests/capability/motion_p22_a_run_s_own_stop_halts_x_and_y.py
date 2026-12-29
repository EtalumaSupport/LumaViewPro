"""Motion P22: a run's own stop, its move's `stop()`, brings X and Y to rest short of their targets, with Z down throughout.

The engineering plugin's Board Tests measure the same stop, but they also
drive Z over 90 % of its travel, which a mounted objective under a mounted
target does not allow. Here Z never rises for the measurement:

1. Z homes alone, before the turret or the stage moves.
2. The startup motion homes the rest, and Z goes back to 0.
3. X, then Y, starts for the far end of its travel and is halted on the way,
   under a diagnostic's claim, by its own `stop()`, as Board Tests stop it.
   Each must come to rest short of its target, and stay there.
4. X, Y and then Z go back to where the board said they were before the first
   home, if `--expect=X,Y,Z` (um) says the same; otherwise Z stays at 0.

    python tests/capability/motion_p22_a_run_s_own_stop_halts_x_and_y.py
    python tests/capability/motion_p22_a_run_s_own_stop_halts_x_and_y.py --hardware --expect=58130,40490,10190
"""

import contextlib
import sys
import time
import traceback

from harness import HARDWARE, check, figure, hardware_session, make_session, report

NEAR_FRACTION, FAR_FRACTION = 0.1, 0.9
HALT_AFTER_S = 0.3
SETTLE_READ_S = 1.0
EXPECT_WITHIN_UM = 100.0

_found: dict[str, float] = {}


def _z_first(session):
    """Read where the axes stand, then home Z alone; raise unless it is down."""
    motion = session.scope.motion
    _found.update({axis: motion._driver.current_pos(axis) for axis in ('X', 'Y', 'Z')})
    figure('X, Y, Z before any motion um', {a: round(v, 1) for a, v in _found.items()})
    motion.home('Z', restore=False)
    _require_z_down(motion)


def _require_z_down(motion):
    z = motion.get_current_position('Z')
    if not check('Z is at 0', z is not None and abs(z) < 5.0, f'{z}'):
        raise RuntimeError(f'Z is at {z}, not 0; nothing more is moved')


def _halt_on_the_way(motion, axis):
    limits = motion.axis_limits(axis)
    span = limits.max_um - limits.min_um
    near, far = (limits.min_um + f * span for f in (NEAR_FRACTION, FAR_FRACTION))
    name = f'{axis.lower()}_um'
    _require_z_down(motion)
    motion.move_xy(**{name: near})
    move = motion.start_move_xy(**{name: far})
    time.sleep(HALT_AFTER_S)
    asked_at = motion._driver.current_pos(axis)
    asked = time.monotonic()
    move.stop()
    figure(f'{axis}: stop() returned after s', round(time.monotonic() - asked, 3))
    motion.wait_until_finished_moving(timeout_s=10.0)
    rest = motion._driver.current_pos(axis)
    time.sleep(SETTLE_READ_S)
    later = motion._driver.current_pos(axis)
    figure(
        f'{axis}: from / asked at / at rest / target um',
        [round(v, 1) for v in (near, asked_at, rest, far)],
    )
    check(f'{axis} was moving when halted', asked_at > near + 100.0, f'{asked_at - near:.0f} um on')
    check(f'{axis} came to rest short of its target', rest < far - 1000.0)
    check(f'{axis} stayed at rest', abs(later - rest) < 1.0, f'{later - rest:.2f} um')


def _put_back(motion):
    expected = next((a.split('=', 1)[1] for a in sys.argv if a.startswith('--expect=')), None)
    if expected is None:
        return
    wanted = dict(zip(('X', 'Y', 'Z'), map(float, expected.split(',')), strict=True))
    same = all(abs(_found[a] - wanted[a]) < EXPECT_WITHIN_UM for a in wanted)
    if not check('the axes stood where --expect says', same, f'{_found} against {wanted}'):
        return
    motion.move_xy(x_um=_found['X'], y_um=_found['Y'])
    motion.move_z(_found['Z'])
    figure('put back at um', {a: round(motion.get_current_position(a), 1) for a in wanted})


@contextlib.contextmanager
def _simulated():
    session, _live = make_session('probe_halt', microscope='LS850T', simulator_tier='realistic')
    try:
        _z_first(session)
        session.startup_motion()
        yield session, None
    finally:
        session.shutdown()


def main():
    with (
        hardware_session(before_startup_motion=_z_first) if HARDWARE else _simulated() as (
            session,
            _runner,
        )
    ):
        motion = session.scope.motion
        figure('motor board', session.scope.diagnostics.motor_info.to_dict())
        motion.move_z(0.0)
        with session.diagnostic_claim():
            for axis in ('X', 'Y'):
                _halt_on_the_way(motion, axis)
        _require_z_down(motion)
        session.scope.illumination.leds_off()
        _put_back(motion)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
