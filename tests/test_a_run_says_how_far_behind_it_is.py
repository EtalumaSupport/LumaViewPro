# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A run whose scans outlast its period says how far behind its schedule it has fallen.

The contract (``RunProgress.behind_schedule_s``, ``RunBehindScheduleNotice``):

- The figure is the time lost to scans that ran past the period, added up:
  how late the last scan started, against the schedule the run set out on.
- A scan that fits its period loses nothing, a timer that wakes late
  included, and neither does a run of one scan.
- Progress states it from a minute on, while the run is live; None under a
  minute and once the run is not live.
- The person is told once, at the run's end, however it ended, by the same
  minute's judgment; a run that kept its schedule is told nothing.
"""

import datetime
import threading

import pandas as pd
import pytest

from _lumascope.modules import sequenced_capture_runner
from _lumascope.modules.exceptions import RunBehindScheduleNotice
from _lumascope.modules.protocol import Protocol
from _lumascope.modules.run_events import RunEvents
from tests.protocol_fixtures import protocol_of
from tests.test_a_late_write_records_its_frame import _step
from tests.test_a_timelapse_keeps_its_period import FakeClock, _make_parent, _run
from tests.test_composite_run_e2e import headless_settings, open_composite_session

WAIT_S = 120.0
_PERIOD_S = 100.0


def _time_lost(clock, **parent_kwargs):
    """(the time the run says it lost, how late its last scan started), on the fake clock."""
    p = _make_parent(clock, period_s=_PERIOD_S, **parent_kwargs)
    _run(clock, p)
    captures = p.capture_times
    # Scan 2 is a period after scan 1's capture, which is where the schedule
    # is anchored; each later scan's capture is its own 5 s lead after its start.
    last_start = captures[-1] - 5.0
    scheduled = captures[0] + (len(captures) - 1) * _PERIOD_S
    return p._time_lost_s, last_start - scheduled


def test_scans_that_all_overrun_add_up_to_the_last_scans_lateness():
    lost, late = _time_lost(FakeClock(), n_scans=6, scan_tail_s=250.0)

    assert lost == pytest.approx(late)
    assert lost > 4 * _PERIOD_S


def test_a_few_overruns_add_up_to_the_last_scans_lateness():
    lost, late = _time_lost(FakeClock(), n_scans=8, long_scans={1: 150.0, 4: 130.0})

    # Each long scan ran 5 s of lead and its tail, against a 100 s period.
    assert lost == pytest.approx(55.0 + 35.0)
    assert lost == pytest.approx(late)


def test_scans_that_fit_lose_nothing_with_a_timer_that_wakes_late():
    lost, _late = _time_lost(FakeClock(overshoot_s=0.016), n_scans=21)

    assert lost == 0.0


def test_a_run_of_one_scan_loses_nothing():
    clock = FakeClock()
    p = _make_parent(clock, n_scans=1, period_s=_PERIOD_S, scan_tail_s=500.0)
    _run(clock, p)

    assert p._time_lost_s == 0.0


def _time_lapse(period_s, scans):
    period = datetime.timedelta(seconds=period_s)
    return protocol_of(
        config={
            'version': Protocol.CURRENT_VERSION,
            'steps': pd.DataFrame([_step('C1', 0, x=20.0, gain=1.0)]),
            'period': period,
            'duration': period * scans,
            'labware_id': '6 well microplate',
            'file_name_prefix': '',
            'tiling': '1x1',
        },
    )


def _real_run(tmp_path, *, lost_s, stop_in_scan=None):
    """Run three scans on the simulator, each later one *lost_s* late; its progress as scan 2 ends.

    The lateness is put on the runner's own schedule: its anchor is moved
    back before the gate reads it, as a scan that long would leave it.
    """
    seen = []
    handle = {}
    started = threading.Event()

    with open_composite_session(headless_settings(tmp_path)) as (session, runner):
        engine = session._sequenced_capture_runner

        def scan_ended(scan):
            assert started.wait(WAIT_S), 'the start never returned its operation'
            if scan.scan_index == 1:
                seen.append(handle['run'].progress())
            if scan.scan_index == stop_in_scan:
                handle['run'].stop()
                return
            with engine._protocol_state_lock:
                engine._start_t -= lost_s

        run = runner.start_protocol(
            protocol=_time_lapse(1.0, 3),
            parent_dir=str(tmp_path / 'runs'),
            events=RunEvents(scan_ended=scan_ended),
        )
        handle['run'] = run
        started.set()
        outcome = run.result(timeout=WAIT_S)
        seen.append(run.progress())
    return outcome, seen


def _told(center_posts):
    return [p for p in center_posts if p.title == RunBehindScheduleNotice.title and p.shown]


def test_a_run_that_fell_behind_says_so_in_its_progress_and_once_at_its_end(tmp_path, center_posts):
    outcome, (during, after) = _real_run(tmp_path, lost_s=3600.0)

    assert outcome.status == 'completed'
    # One scan late when read, less the second its period allowed at most.
    assert 3590.0 <= during.behind_schedule_s <= 3660.0
    assert (after.is_live, after.behind_schedule_s) == (False, None)
    (told,) = _told(center_posts)
    assert told.reason == 'run_behind_schedule'
    assert 'fell 1h 59m behind' in told.detail or 'fell 2h 00m behind' in told.detail
    assert 'the interval (1 second)' in told.detail


def test_a_run_stopped_partway_is_told_how_far_behind_it_had_fallen(tmp_path, center_posts):
    outcome, _seen = _real_run(tmp_path, lost_s=3600.0, stop_in_scan=1)

    assert outcome.status == 'aborted'
    assert len(_told(center_posts)) == 1


def test_a_run_less_than_a_minute_behind_states_nothing(tmp_path, center_posts):
    outcome, (during, _after) = _real_run(tmp_path, lost_s=5.0)

    assert outcome.status == 'completed'
    assert during.is_live
    assert during.behind_schedule_s is None
    assert _told(center_posts) == []


def test_a_minute_behind_is_where_the_figure_starts():
    engine = sequenced_capture_runner.SequencedCaptureRunner.__new__(
        sequenced_capture_runner.SequencedCaptureRunner
    )
    engine._protocol_state_lock = threading.Lock()
    said = []
    for lost_s in (0.0, 59.9, 60.0, 114_740.0):
        engine._time_lost_s = lost_s
        said.append(engine._behind_schedule_s())

    assert said == [None, None, 60.0, 114_740.0]


def test_the_notice_says_how_far_the_period_and_what_to_change():
    notice = RunBehindScheduleNotice(behind_schedule_s=114_740.0, period_s=1200.0)

    assert str(notice) == (
        'This run fell 31h 52m behind its schedule. That happens when a scan takes longer than '
        'the interval (20 minutes). To keep to the schedule, please set a longer interval or '
        'image fewer steps.'
    )
    assert notice.behind_schedule_s == 114_740.0


def test_the_notice_of_a_run_under_an_hour_behind_says_the_seconds():
    said = [
        str(RunBehindScheduleNotice(behind_schedule_s=s, period_s=1200.0)).split(' behind')[0]
        for s in (60.0, 65.0, 119.9, 3599.9, 3600.0)
    ]

    assert said == [
        f'This run fell {t}' for t in ('1m 00s', '1m 05s', '1m 59s', '59m 59s', '1h 00m')
    ]
