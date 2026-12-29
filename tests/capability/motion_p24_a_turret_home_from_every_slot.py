# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Motion P24: a turret home ends homed from every slot.

``MotionAPI.home('T')``'s contract: the turret ends on slot 1, whatever slot
it was on. A turret homes onto one flag, turning one way, so how far it
turns first depends on its slot. Each round puts the turret on each slot in
turn and homes the turret alone, at each of ``--irun``'s run currents in
turn (0 to 31, the driver's level; the part's own when not given), so two
currents meet the same turret in the same minutes. A home that fails is
counted by its slot and current, and a home of the whole scope follows it at
the highest of them, since a turret in no known slot refuses its own.

    python tests/capability/motion_p24_a_turret_home_from_every_slot.py             # a simulated LS850T
    python tests/capability/motion_p24_a_turret_home_from_every_slot.py --hardware  # the connected scope

Bring-up homes every axis; after it only the turret turns, and Z as a turret
change and a turret home move it. Nothing is lit and nothing is saved. A
person watching says whether the turret turned on a home that failed, which
no board reads: its count runs whether or not the motor follows.
"""

import argparse
import contextlib
import sys
import time
import traceback

from harness import HARDWARE, check, figure, hardware_session, make_session, report

from _lumascope.modules.exceptions import HomingFaultError

SLOTS = (1, 2, 3, 4)


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hardware', action='store_true')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--slots', type=int, nargs='+', default=list(SLOTS), choices=SLOTS)
    parser.add_argument('--irun', type=int, nargs='+', help='run currents to compare')
    parser.add_argument('--rest', type=float, default=1.0, help='seconds on a slot before its home')
    return parser.parse_args()


def _home(motion, target):
    """``target`` homed: how long it took, and its failure or None."""
    start = time.monotonic()
    failure = None
    try:
        motion.home(target, restore=False)
    except HomingFaultError as e:
        failure = e
    return round(time.monotonic() - start, 2), failure


def _measure(session, args):
    motion = session.scope.motion
    if not check('the scope has a turret', session.scope.capabilities.has_turret):
        return
    normal = motion.run_current_normal('T')
    figure("the turret's normal run current", normal)
    currents = args.irun or [normal]
    if motion.turret_status.slot is None:
        # Bring-up's home left it lost: its own current may be one that stalls.
        with motion.held_run_current('T', max(currents)):
            took, failure = _home(motion, 'ALL')
        figure('bring-up left the turret lost; the home after', (took, repr(failure)))
        if failure is not None:
            check('the turret homes before the comparison', False, repr(failure))
            return
    failed = {(slot, irun): 0 for slot in args.slots for irun in currents}
    for trial in range(1, args.rounds + 1):
        for slot in args.slots:
            for irun in currents:
                name = f'{trial}: slot {slot} at {irun}'
                with motion.held_run_current('T', irun):
                    motion.move_turret(slot)
                    time.sleep(args.rest)
                    print(f'{time.strftime("%H:%M:%S")} {name}', flush=True)
                    took, failure = _home(motion, 'T')
                at = motion.turret_status.slot
                figure(f'{name}: s, slot after, failure', (took, at, repr(failure)))
                if failure is None and at == 1:
                    continue
                failed[slot, irun] += 1
                with motion.held_run_current('T', max(currents)):
                    took, failure = _home(motion, 'ALL')
                figure(f'{name}: the whole home after', (took, repr(failure)))
                if failure is not None:
                    check('the turret comes back on a whole home', False, repr(failure))
                    return
    for (slot, irun), count in failed.items():
        check(f'every home from slot {slot} at {irun} ended homed', count == 0, f'{count} failed')


@contextlib.contextmanager
def _simulated():
    session, _live = make_session(
        'probe_turret_home',
        home=True,
        microscope='LS850T',
        simulator_firmware='5.0',
        simulator_tier='realistic',
    )
    try:
        yield session, None
    finally:
        session.shutdown()


def main():
    args = _arguments()
    with hardware_session() if HARDWARE else _simulated() as (session, _runner):
        _measure(session, args)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
