"""Where the time of a 5.0 motor board's position read goes, told from the host
by commands that differ in one thing. Nothing is homed and nothing moves.

A verb the board does not have is read, checked, parsed and refused, so its time
against its length is the cost of a byte and of everything a request costs
whatever it asks. A `REG` read adds one driver register, and `POS` adds three
for every axis, their text and the longer reply. The commands are taken in turn,
so a slow spell of the host falls on all of them. Only a real board's times are
the board's: the simulator runs the 5.0 firmware on this computer.

    python tests/capability/stack_p10_where_a_position_read_goes.py            # simulator
    python tests/capability/stack_p10_where_a_position_read_goes.py --hardware
"""

import contextlib
import statistics
import sys
import time

from harness import HARDWARE, check, figure, hardware_session, make_session, report
from _lumascope.drivers.board_link import build_request
from _lumascope.drivers.exceptions import BoardReportedError

ROUNDS = 200
# Lengths of a verb no build has; 3 is POS's.
VERB_LENGTHS = (1, 3, 10, 20, 30, 45)
# The X motor's count: XY chip, motor base 0x20, XACTUAL 0x01. Reading it
# clears nothing.
X_COUNT = ('REG', 'XY', '33')


def body(session):
    driver = session.scope._motion_driver
    asked = {f'unknown_{n}': ('Q' * n,) for n in VERB_LENGTHS}
    asked |= {'SHIFT': ('SHIFT',), 'REG': X_COUNT, 'POS': ('POS',)}
    took = {name: [] for name in asked}
    for _ in range(ROUNDS):
        for name, words in asked.items():
            t = time.perf_counter()
            with contextlib.suppress(BoardReportedError):
                driver._ask(*words)
            took[name].append((time.perf_counter() - t) * 1000)

    ms = {name: statistics.median(times) for name, times in took.items()}
    sent = {name: len(build_request(w[0], w[1:], 'zz')) for name, w in asked.items()}
    for name in asked:
        figure(name, {'request_bytes': sent[name], 'median_ms': round(ms[name], 2)})
    figure('POS.answer', driver._ask('POS').values)
    figure('SHIFT.answer', driver._ask('SHIFT').values)

    unknown = [f'unknown_{n}' for n in VERB_LENGTHS]
    line = statistics.linear_regression([sent[n] for n in unknown], [ms[n] for n in unknown])
    worst = max(abs(line.intercept + line.slope * sent[n] - ms[n]) for n in unknown)
    figure(
        'split',
        {
            'ms_per_request_byte': round(line.slope, 3),
            'ms_fixed': round(line.intercept, 2),
            'worst_miss_of_the_line_ms': round(worst, 2),
            'POS_request_bytes_ms': round(line.slope * sent['POS'], 2),
            'POS_past_an_unknown_verb_of_its_length_ms': round(ms['POS'] - ms['unknown_3'], 2),
            'REG_past_a_verb_of_its_length_ms': round(
                ms['REG'] - (line.intercept + line.slope * sent['REG']), 2
            ),
        },
    )
    check('every command was timed', all(len(times) == ROUNDS for times in took.values()))


def main():
    if HARDWARE:
        with hardware_session(home=False) as (session, _runner):
            body(session)
        sys.exit(report())
    session, _live = make_session(
        'stack_p10',
        microscope='LS850T',
        simulator_tier='firmware',
        simulator_firmware='5.0',
    )
    try:
        body(session)
    finally:
        session.shutdown()
    sys.exit(report())


if __name__ == '__main__':
    main()
