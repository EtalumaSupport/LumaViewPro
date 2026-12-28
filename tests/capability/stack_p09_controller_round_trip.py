"""How long the motor controller and the LED controller each take to answer one
command, with nothing homed and nothing moved.

A position read is one command and one reply on every motor board. An LED on or
off is one command on an EL-0940's LED board; on a Classic it is three one-byte
writes with the driver's 10 ms wait after each, so 30 ms of it is the driver's.
Each is timed through the API, as a caller waits for it. BF blinks at 5 and
10 mA.

    python tests/capability/stack_p09_controller_round_trip.py            # simulator
    python tests/capability/stack_p09_controller_round_trip.py --hardware
"""

import os
import statistics
import sys
import time

import harness
from harness import HARDWARE, check, figure, hardware_session, report

READS = 200
LED_CYCLES = 50


def _load(name):
    if hasattr(os, 'getloadavg'):  # Windows keeps none
        figure(name, round(os.getloadavg()[0], 1))


def _ms(samples):
    s = sorted(samples)
    return {
        'n': len(s),
        'min_ms': round(s[0] * 1000, 2),
        'median_ms': round(statistics.median(s) * 1000, 2),
        'p95_ms': round(s[int(0.95 * (len(s) - 1))] * 1000, 2),
        'max_ms': round(s[-1] * 1000, 2),
    }


def _timed(fn, *args):
    t = time.perf_counter()
    answer = fn(*args)
    return time.perf_counter() - t, answer


def body(session):
    motion = session.scope.motion
    light = session.scope.illumination
    _load('load_avg_1m_at_start')

    for axis in ('X', 'Y', 'Z'):
        reads = [_timed(motion.read_actual_position, axis) for _ in range(READS)]
        check(f'every {axis} read was answered', all(at is not None for _, at in reads))
        check(f'{axis} did not move', len({at for _, at in reads}) == 1)
        figure(f'motor.read_{axis}', _ms([took for took, _ in reads]))

    lit, darkened = [], []
    try:
        for i in range(LED_CYCLES):
            asked = (5.0, 10.0)[i % 2]
            took, commanded = _timed(light.led_on, 'BF', asked)
            lit.append(took)
            if not commanded:
                check('BF was lit', False, f'asked {asked} mA, commanded {commanded}')
            darkened.append(_timed(light.led_off, 'BF')[0])
    finally:
        light.leds_off()
    figure('led.on', _ms(lit))
    figure('led.off', _ms(darkened))
    _load('load_avg_1m_at_end')


def main():
    if HARDWARE:
        with hardware_session(home=False) as (session, _runner):
            body(session)
        sys.exit(report())
    harness.run(body)


if __name__ == '__main__':
    main()
