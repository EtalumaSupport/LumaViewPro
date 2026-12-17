"""P20: the shown channel's LED lights while the turret turns, and the turn still lands.

Motion has a lane of its own, so a turret change holds no LED write: a
person who presses an objective and then Enable LED sees the light at once,
not after the turn. Whether the LED board takes its write while the motor
board turns the turret is the hardware's question, asked here on the
connected scope.

The turret is started toward the slot two away from the light path's
(`start_move_turret`, what the GUI's turret buttons start), and the shown
channel's LED is lit at once (`light_shown_channel`, what Enable LED
calls). The light is judged by the LED store, the turn by the turret's
own slot when it ends. Then the LED is darkened and the turret turned back.

    python tests/capability/motion_p20_an_led_lights_during_a_turret_change.py             # a simulated LS850T
    python tests/capability/motion_p20_an_led_lights_during_a_turret_change.py --hardware  # the connected scope

On hardware the operator watches the LED light while the turret is still
turning.
"""

import time
import traceback

from harness import HARDWARE, SCRATCH, check, figure, hardware_session, headless_session, report

from _lumascope.modules.lumascope_api.illumination import LedState

CHANNEL = 'BF'
# An LED write that waited on the turn would take the turn's seconds; one on
# its own lane takes a board exchange. The bound the plan set for the LED
# cells (TURRET_CHANGE_OFF_THE_IO_LANE_PLAN section 7).
LIT_WITHIN_S = 0.2
TURN_TIMEOUT_S = 60.0


def _lit_channels(illumination):
    return sorted(str(r.channel) for r in illumination.led_states if r.state is LedState.LIT)


def main():
    session_cm = (
        hardware_session()
        if HARDWARE
        else headless_session(SCRATCH / 'p20_live', microscope='LS850T')
    )
    with session_cm as (session, _runner):
        motion = session.scope.motion
        illumination = session.scope.illumination
        if not HARDWARE:
            # The hardware bring-up turns the turret to slot 1; the simulated
            # session's home leaves it in no known slot. The simulator's
            # realistic timing gives the turn its seconds, where the fast
            # tier the harness sets ends it before the LED is asked.
            motion.home('T')
            motion.move_turret(1)
            session.scope._motion_driver.set_timing_mode('realistic')

        start_slot = motion.turret_status.slot
        if not check('the turret is in a known slot', start_slot is not None):
            return
        away_slot = (start_slot + 1) % 4 + 1
        figure('turret slot at start, slot turned to', (start_slot, away_slot))
        session.show_channel(CHANNEL)
        check('no LED is lit before the turn', not _lit_channels(illumination))

        turn = motion.start_move_turret(away_slot)
        asked = time.monotonic()
        session.light_shown_channel(True)
        lit_after_s = time.monotonic() - asked
        turning_when_lit = not turn.done()
        lit_during = _lit_channels(illumination)

        figure('LED write returned after (s)', round(lit_after_s, 3))
        check(
            f'the LED write returned within {LIT_WITHIN_S} s of the turn starting',
            lit_after_s < LIT_WITHIN_S,
            f'{lit_after_s:.3f} s',
        )
        check('the turret was still turning when the LED write returned', turning_when_lit)
        check(f'the LED store reads {CHANNEL} lit, alone', lit_during == [CHANNEL], str(lit_during))

        turn.result(timeout=TURN_TIMEOUT_S)
        turned_s = time.monotonic() - asked
        figure('turn ended after (s)', round(turned_s, 2))
        check(
            'the turn landed on its slot',
            motion.turret_status.slot == away_slot,
            str(motion.turret_status),
        )
        check(
            f'{CHANNEL} is still lit after the turn',
            _lit_channels(illumination) == [CHANNEL],
            str(_lit_channels(illumination)),
        )

        session.light_shown_channel(False)
        check('the LED darkens', not _lit_channels(illumination))
        motion.move_turret(start_slot)
        check('the turret is back on its first slot', motion.turret_status.slot == start_slot)


if __name__ == '__main__':
    import sys

    try:
        main()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
