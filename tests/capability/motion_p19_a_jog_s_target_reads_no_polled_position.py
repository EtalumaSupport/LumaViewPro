"""Motion P19: while Z jogs faster than each jog ends, target_positions answers only targets the API wrote.

The Z slider shows ``MotionAPI.target_positions['Z']`` at every Z position
change (``ui/vertical_control.py`` ``show_z``). On the LS850T SN 12078,
2026-12-10, at LVP ``0a549c5ec`` (which carries ``472ad2950``, a move being
sent answers where the move it replaces was going), the slider still went to
the target, back to where Z was, and forward again during fast Z clicks.
This probe asks the API the one question that splits the cause: does
``target_positions['Z']`` ever answer anything but a Z target the API wrote
to the board? If it does, the API leaks the polled position; if it never
does, the jump is the GUI's.

Every Z target written to the board is recorded at the driver's one target
write (``MotorBoard.move``), and every Z ``PositionChanged`` reads
``target_positions['Z']`` and the polled position at once, as the slider's
redraw does. A reading that is no target ever written (a backlash leg's
final target counts once written) is a leak. A reading that steps back
against the burst's direction is the slider's jump, counted on its own.

    python tests/capability/motion_p19_a_jog_s_target_reads_no_polled_position.py             # a simulated LS850T
    python tests/capability/motion_p19_a_jog_s_target_reads_no_polled_position.py --hardware  # the connected scope

Z stays between START_UM and START_UM + BURST * the coarse step, below 4 mm,
safe on every scope; X and Y are not moved. Jogs go JOG_GAP_S apart, the
pace of the clicks in that walk's api.log.
"""

import contextlib
import itertools
import sys
import threading
import time
import traceback

from harness import HARDWARE, check, figure, hardware_session, make_session, report

START_UM = 1500.0
BURST = 8
BURSTS = 3
JOG_GAP_S = 0.105
SETTLE_S = 1.5
MATCH_UM = 0.05


@contextlib.contextmanager
def _z_writes(driver):
    """Every Z target written to the board, in um."""
    written = []
    lock = threading.Lock()
    real = driver.move

    def recorded(axis, steps):
        real(axis, steps)
        if axis == 'Z':
            with lock:
                written.append(driver.steps_to_position('Z', steps))

    driver.move = recorded
    try:
        yield written
    finally:
        driver.move = real


def _burst(motion, direction, readings):
    """BURST coarse jogs in ``direction``, JOG_GAP_S apart; then the stage settles."""
    first = len(readings)
    for _ in range(BURST):
        motion.start_jog('Z', direction, coarse=True)
        # The GUI's second read: its redraw once the jog is started
        # (ui_helpers.jog's on-done, VerticalControl.redraw_z).
        readings.append(
            (
                time.monotonic(),
                motion.target_positions.get('Z'),
                motion.axis_positions['Z'].position_um,
            )
        )
        time.sleep(JOG_GAP_S)
    time.sleep(SETTLE_S)
    return readings[first:]


def _steps_back(burst, direction):
    """Readings that step against the burst's direction: the slider's jump."""
    back = []
    for (_t0, a, _p0), (t1, b, p1) in itertools.pairwise(burst):
        if a is not None and b is not None and (b - a) * direction < -MATCH_UM:
            back.append((round(t1 - burst[0][0], 3), round(a, 1), round(b, 1), round(p1, 1)))
    return back


def main():
    if HARDWARE:
        session_cm = hardware_session()
    else:

        @contextlib.contextmanager
        def _sim():
            from tests.scope_fakes import TEST_TURRET_OBJECTIVES

            session, _live = make_session(
                'probe_jog_target',
                home=True,
                microscope='LS850T',
                simulator_tier='realistic',
                turret_objectives=dict(TEST_TURRET_OBJECTIVES),
            )
            # A jog's step is the objective's: the hardware bring-up turns
            # the turret to slot 1; the simulated home leaves it in none.
            session.scope.motion.home('T')
            session.scope.motion.move_turret(1)
            try:
                yield session, None
            finally:
                session.shutdown()

        session_cm = _sim()

    with session_cm as (session, _runner):
        motion = session.scope.motion
        motion.start_move_z(START_UM).result(timeout=30.0)
        figure('Z before the jogs um', round(motion.get_current_position('Z'), 1))
        readings = []

        def seen(changed):
            if changed.axis == 'Z':
                readings.append(
                    (
                        time.monotonic(),
                        motion.target_positions.get('Z'),
                        changed.axis_position.position_um,
                    )
                )

        with _z_writes(motion._driver) as written:
            start_target = motion.target_positions.get('Z')
            motion.add_position_listener(seen)
            try:
                bursts = []
                for _ in range(BURSTS):
                    bursts.append((+1, _burst(motion, +1, readings)))
                    bursts.append((-1, _burst(motion, -1, readings)))
            finally:
                motion.remove_position_listener(seen)
        known = [start_target, *written]
        leaks = [
            (round(t - readings[0][0], 3), round(target, 1), round(polled, 1))
            for t, target, polled in readings
            if target is not None
            and polled is not None
            and not any(abs(target - k) <= MATCH_UM for k in known if k is not None)
        ]
        figure('Z targets written', len(written))
        figure('Z position changes read', len(readings))
        figure('readings that are no written target (s, target, polled)', leaks[:20])
        check(
            'target_positions answered only targets the API wrote',
            not leaks,
            f'{len(leaks)} of {len(readings)}',
        )
        for i, (direction, burst) in enumerate(bursts):
            back = _steps_back(burst, direction)
            figure(
                f'burst {i} ({"up" if direction > 0 else "down"}): steps back (s, from, to, polled)',
                back,
            )
            check(f'burst {i}: the target never stepped back', not back, f'{len(back)}')
        figure('Z after the jogs um', round(motion.get_current_position('Z'), 1))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
