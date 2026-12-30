"""P10 -- an autofocus whose search would leave Z's travel is refused, by the API.

GUI entry: ui/vertical_control.py run_autofocus_from_ui -> the standalone
autofocus run, the one `ProtocolRunner.start_autofocus` starts.

Two starts, each through `start_autofocus` and the Session's outcome
listener, which hears the failure no caller waits on:

  bottom of travel  the first window reaches below the minimum: refused before
                    the stage moves, Z unchanged (it used to be clamped to 0
                    and searched).
  Z_CLEAR_UM        the window fits: no travel refusal. Whether a focus is
                    found depends on what is on the stage, so the focus is a
                    figure, not a check.

The top of travel, where a fitted objective would meet the stage, is refused by
the same judge and is driven on the simulated scope alone, by
tests/test_an_autofocus_window_past_travel_is_refused.py.

Run with --hardware for the connected scope; the simulator otherwise.
"""

import sys

from harness import (
    HARDWARE,
    Z_CLEAR_UM,
    check,
    figure,
    hardware_session,
    headless_session,
    live_dir,
    report,
)
from _lumascope.modules.scope_parts import Board

LAYER = 'BF'
TIMEOUT_S = 300


def _autofocus_from(session, runner, z, heard):
    """Autofocus once from ``z``; return (outcome, travel refusals heard, Z after)."""
    motion = session.scope.motion
    motion.move_z(z)
    heard.clear()
    outcome = runner.start_autofocus(channel=LAYER).result(timeout=TIMEOUT_S)
    while motion.is_any_axis_moving():
        pass
    refused = [n for n in heard if getattr(n, 'reason', None) == 'out_of_travel']
    return outcome, refused, motion.get_current_position('Z')


def body(session, runner):
    heard = []
    session.add_outcome_listener(heard.append)
    limits = session.scope.motion.axis_limits('Z')
    objective = session.scope.runtime_state.get_current_objective()
    half_range = objective.autofocus_half_range_um
    figure('Z travel', limits)
    figure('objective', session.scope.runtime_state.get_current_objective_id())
    figure('autofocus_half_range_um', half_range)

    bottom = limits.min_um
    outcome, refused, z_after = _autofocus_from(session, runner, bottom, heard)
    figure('bottom: status', outcome.status)
    figure('bottom: focus', outcome.autofocus_z_um)
    figure('bottom: Z after', z_after)
    check(
        'bottom of travel: the autofocus is refused as out_of_travel, reported once',
        len(refused) == 1,
        f'out_of_travel reports heard: {len(refused)}; all reasons: '
        f'{[getattr(n, "reason", None) for n in heard]}',
    )
    check('bottom of travel: no focus is reported', outcome.autofocus_z_um is None)
    check(
        'bottom of travel: Z is where the autofocus started',
        abs(z_after - bottom) < 1.0,
        f'start {bottom}, after {z_after}',
    )

    outcome, refused, _ = _autofocus_from(session, runner, Z_CLEAR_UM, heard)
    figure('inside travel: status', outcome.status)
    figure('inside travel: focus', outcome.autofocus_z_um)
    figure('inside travel: reasons heard', [getattr(n, 'reason', None) for n in heard])
    check('inside travel: the autofocus is not refused for travel', not refused)


def main():
    if HARDWARE:
        with hardware_session(needs=(Board.CAMERA,)) as (session, runner):
            body(session, runner)
    else:
        with headless_session(live_dir('p10')) as (session, runner):
            body(session, runner)
    sys.exit(report())


main()
