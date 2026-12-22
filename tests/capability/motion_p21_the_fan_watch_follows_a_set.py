"""Motion P21: the fan watch follows the PWM fan to its new speed after a set.

``ScopeSession.start_fan_watch``'s docstring: "The board counts its
tachometer once a second, so the count a set leaves settles over the reads
that follow it". The probe starts the watch, sets the PWM fan to ``--low``,
to ``--high`` and to ``--low`` again, and keeps each answer the watch hands
over for ``--seconds`` after each set.

- Each set: the figure ``<n>.to_<percent>``, the readings as (seconds after
  the set, rpm). The check, the last three readings are within ``_HELD`` of
  their middle one: the count holds.
- The check, the fan held faster at ``--high`` than at ``--low``.
- The check, a reading before the count held differed from it: a read made
  once, right after a set, would have shown a speed the fan was leaving.
- The check, the watch answered once a second.

The scope is one whose unit file names the PWM fan alone; the on/off fan
pulses the same line, and with both the count is neither's.

    python tests/capability/motion_p21_the_fan_watch_follows_a_set.py             # a simulated LS850
    python tests/capability/motion_p21_the_fan_watch_follows_a_set.py --hardware  # the connected scope

The simulated board's tachometer never counts, so the simulator run shows
only that the watch answers. Neither runs the startup motion: nothing moves
and nothing is lit. The fan's percent is put back to what it was found at.
"""

import argparse
import sys
import time

from harness import HARDWARE, check, figure, make_session, report

from _lumascope.lib.fans import TACHOMETER_COUNT_S, Fan

# How far a held count may wander from its middle reading.
_HELD = 0.05


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hardware', action='store_true')
    parser.add_argument('--low', type=int, default=30, help='percent')
    parser.add_argument('--high', type=int, default=80, help='percent')
    parser.add_argument('--seconds', type=float, default=8.0, help='watched after each set')
    return parser.parse_args()


def _open():
    if not HARDWARE:
        session, _live = make_session(
            'probe_fan_watch',
            microscope='LS850',
            simulator_tier='firmware',
            simulator_firmware='5.0',
        )
        return session, None
    from _lumascope.modules.path_utils import get_source_root
    from _lumascope.modules.scope_session import ScopeSession

    root = get_source_root()
    current = root / 'data' / 'current.json'
    if not current.is_file():
        print(f'REFUSED: no {current}: start LumaViewPro once on this machine first.', flush=True)
        sys.exit(2)
    session = ScopeSession.create(
        ScopeSession.load_user_settings(str(root)), installation_path=str(root)
    )
    return session, current


def _watched(session, percents, seconds):
    """The watch's readings after each set, as (seconds after it, rpm)."""
    motion, answers, readings = session.scope.motion, [], []
    watch = session.start_fan_watch(
        lambda state: answers.append((time.monotonic(), state.tachometer_rpm))
    )
    try:
        for percent in percents:
            motion.set_pwm_fan_pct(percent)
            at = time.monotonic()
            time.sleep(seconds)
            readings.append([(round(t - at, 2), rpm) for t, rpm in list(answers) if t >= at])
    finally:
        watch.stop()
    watch.result(timeout=5)
    return readings


def _held(rpms):
    """The middle of the last three readings, and whether all three are near it."""
    last = sorted(rpms[-3:])
    middle = last[len(last) // 2]
    return middle, all(abs(rpm - middle) <= _HELD * middle for rpm in last)


def _measure(session, args):
    capabilities, motion = session.scope.capabilities, session.scope.motion
    figure('fans', sorted(fan.value for fan in capabilities.fans))
    figure('tachometer_shared', capabilities.tachometer_shared)
    found = motion.read_fans()
    figure('found', str(found))
    percents = (args.low, args.high, args.low)
    try:
        readings = _watched(session, percents, args.seconds)
    finally:
        motion.set_pwm_fan_pct(found.pwm_fan_pct)
    for n, (percent, after) in enumerate(zip(percents, readings, strict=True)):
        figure(f'{n}.to_{percent}', after)
        check(
            f'{n}.to_{percent}: the watch answered once a second',
            abs(len(after) - args.seconds / TACHOMETER_COUNT_S) <= 1,
            len(after),
        )
    if not HARDWARE:
        return
    rpms = [[rpm for _, rpm in after] for after in readings]
    check('one fan on the line, and it is the PWM fan', set(capabilities.fans) == {Fan.PWM})
    held = [_held(r) for r in rpms]
    for n, (percent, (middle, steady)) in enumerate(zip(percents, held, strict=True)):
        check(f'{n}.to_{percent}: the count holds', steady and middle > 0, rpms[n][-3:])
    low, high, low_again = (middle for middle, _ in held)
    check('the fan held faster at the higher percent', high > max(low, low_again), held)
    for n in (1, 2):
        check(
            f'{n}.to_{percents[n]}: the count moved before it held',
            abs(rpms[n][0] - held[n][0]) > _HELD * held[n][0],
            rpms[n],
        )


def main():
    args = _arguments()
    session, current = _open()
    stamp = None if current is None else current.stat().st_mtime_ns
    try:
        _measure(session, args)
    finally:
        session.shutdown()
    if current is not None:
        check("the installation's current.json is unchanged", current.stat().st_mtime_ns == stamp)


if __name__ == '__main__':
    main()
    sys.exit(report())
