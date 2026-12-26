# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``FaultBurst``: a fault that repeats is said once per cause, then counted.

The log is the product here, so the lines are what is asserted: which
events are written in full, and that the counts account for every event.
"""

import pytest

from _lumascope.lib.log_helpers import FaultBurst


class _Clock:
    """The burst's time, moved by hand."""

    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return _Clock()


@pytest.fixture
def lines():
    return []


@pytest.fixture
def burst(clock, lines):
    return FaultBurst('Failed grabs', lines.append, quiet_s=30.0, clock=clock)


def test_a_fault_that_happens_once_is_one_line(burst, clock, lines):
    burst.happened('0x1', 'grab failed: 0x1')
    clock.now += 31.0
    burst.good()
    burst.end()

    assert lines == ['grab failed: 0x1; repeats are counted']


def test_repeats_of_one_cause_are_counted_and_summed_when_it_goes_quiet(burst, clock, lines):
    for _ in range(5):
        burst.happened('0x1', 'grab failed: 0x1')
        clock.now += 10.0
        burst.good()
    assert len(lines) == 1, lines

    clock.now += 20.0
    burst.good()

    assert lines[1:] == ['Failed grabs: over, none for 30 s; 5 in 40.0 s (0x1 x5)']


def test_a_new_cause_is_said_in_full_the_first_time_it_appears(burst, lines):
    burst.happened('0x1', 'grab failed: 0x1')
    burst.happened('0x2', 'grab failed: 0x2')
    burst.happened('0x1', 'grab failed: 0x1')
    burst.happened('0x2', 'grab failed: 0x2')
    burst.happened('0x2', 'grab failed: 0x2')
    burst.end()

    assert lines == [
        'grab failed: 0x1; repeats are counted',
        'grab failed: 0x2; repeats are counted',
        'Failed grabs: still going at the end; 5 in 0.0 s (0x1 x2, 0x2 x3)',
    ]


def test_a_repeats_detail_is_never_built(burst, lines):
    """A traceback costs far more than a count, and a fault can repeat on every frame."""
    built = []

    def detail():
        built.append('built')
        return 'Traceback: the whole of it'

    for _ in range(100):
        burst.happened('ValueError', 'handling raised', detail=detail)

    assert lines == ['handling raised; repeats are counted\nTraceback: the whole of it']
    assert len(built) == 1


def test_an_event_after_the_quiet_time_closes_the_burst_and_opens_another(burst, clock, lines):
    """No good event came between them: the stream was stalled, not failing."""
    burst.happened('0x1', 'grab failed: 0x1')
    clock.now += 1.0
    burst.happened('0x1', 'grab failed: 0x1')
    clock.now += 30.0
    burst.happened('0x1', 'grab failed: 0x1')

    assert lines == [
        'grab failed: 0x1; repeats are counted',
        'Failed grabs: over, none for 30 s; 2 in 1.0 s (0x1 x2)',
        'grab failed: 0x1; repeats are counted',
    ]


def test_a_fault_that_goes_on_writes_a_running_total_every_ten_minutes(burst, clock, lines):
    """A support report is taken while the fault is happening, so it holds a count."""
    for _ in range(131):
        burst.happened('0x1', 'grab failed: 0x1')
        clock.now += 10.0

    assert lines[1:] == [
        'Failed grabs: still going; 61 in 600.0 s (0x1 x61)',
        'Failed grabs: still going; 121 in 1200.0 s (0x1 x121)',
    ]


def test_an_event_of_several_counts_each(burst, lines):
    burst.happened('skipped', '3 frame(s) skipped', count=3)
    burst.happened('skipped', '2 frame(s) skipped', count=2)
    burst.end()

    assert lines[-1].endswith('5 in 0.0 s (skipped x5)')


def test_a_fault_gone_quiet_before_the_stream_ended_is_not_said_to_be_going(burst, clock, lines):
    burst.happened('0x1', 'grab failed: 0x1')
    burst.happened('0x1', 'grab failed: 0x1')
    clock.now += 60.0
    burst.end()

    assert lines[1:] == ['Failed grabs: over, none for 30 s; 2 in 0.0 s (0x1 x2)']


def test_a_stream_that_ended_starts_its_next_burst_afresh(burst, lines):
    burst.happened('0x1', 'grab failed: 0x1')
    burst.happened('0x1', 'grab failed: 0x1')
    burst.end()
    del lines[:]

    burst.end()
    assert lines == []
    burst.happened('0x1', 'grab failed: 0x1')
    assert lines == ['grab failed: 0x1; repeats are counted']
