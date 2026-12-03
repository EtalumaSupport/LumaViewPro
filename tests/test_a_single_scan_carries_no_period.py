# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A run of one scan carries no period; a run of several carries its protocol's.

The clause: `ScanStarted.period_s`, `ScanEnded.period_s` and
`RunProgress.period_s` are how often the run scans, None for a run of one
scan. A single scan reported the protocol's schedule, a period it never
keeps, so a client branching on `period_s` read every single scan as a
timelapse. A full protocol whose duration is at least one period and under
two is one scan as well, and is told so (`SingleScanNotice`), shown, once
the run has started; a run refused at its start is told nothing of it.

Driven end to end on the simulated scope, the progress read from the run's
own operation while its scan runs.
"""

import datetime
import threading

import pandas as pd
import pytest

from _lumascope.modules.exceptions import ProtocolRunRefusedError
from _lumascope.modules.protocol import Protocol
from _lumascope.modules.run_events import RunEvents
from tests.disk_fakes import free_space_is
from tests.protocol_fixtures import protocol_of
from tests.test_a_late_write_records_its_frame import _step
from tests.test_composite_run_e2e import headless_settings, open_composite_session

WAIT_S = 120.0
_PERIOD = datetime.timedelta(seconds=1.0)


def _protocol(duration):
    return protocol_of(
        config={
            'version': Protocol.CURRENT_VERSION,
            'steps': pd.DataFrame([_step('C1', 0, x=20.0, gain=1.0)]),
            'period': _PERIOD,
            'duration': duration,
            'labware_id': '6 well microplate',
            'capture_root': '',
            'tiling': '1x1',
        },
    )


def _periods_seen(tmp_path, start_name, duration):
    """Each scan's (scan_started's period, the progress's, scan_ended's), of a run that completed."""
    seen = []
    ended = []
    handle = {}
    started = threading.Event()

    def scan_started(_index, _remaining, period_s):
        # The operation is the caller's once the start returns; the scan
        # runs on the run's thread meanwhile.
        assert started.wait(WAIT_S), 'the start never returned its operation'
        seen.append((period_s, handle['run'].progress().period_s))

    def scan_ended(_index, _remaining, period_s):
        ended.append(period_s)

    with open_composite_session(headless_settings(tmp_path)) as (_session, runner):
        run = getattr(runner, start_name)(
            protocol=_protocol(duration),
            parent_dir=str(tmp_path / 'runs'),
            events=RunEvents(scan_started=scan_started, scan_ended=scan_ended),
        )
        handle['run'] = run
        started.set()
        outcome = run.result(timeout=WAIT_S)
        assert run.files.result(timeout=WAIT_S) is not None, 'the run never finished its files'
    assert outcome.status == 'completed', outcome
    return [(*scan, end) for scan, end in zip(seen, ended, strict=True)]


def _single_scans_told(centre_posts):
    """The single-scan notices a person was shown, by their words."""
    return [post.message for post in centre_posts if post.title == 'Single Scan' and post.shown]


def test_a_single_scan_carries_no_period(tmp_path, centre_posts):
    # The protocol's own schedule is three scans a second apart.
    assert _periods_seen(tmp_path, 'start_single_scan', _PERIOD * 3) == [(None, None, None)]
    assert _single_scans_told(centre_posts) == []


def test_a_protocol_of_one_scan_carries_no_period_and_is_told_why(tmp_path, centre_posts):
    # Longer than one period, shorter than two: the first scan's period
    # elapses within the duration, the second's would not.
    duration = _PERIOD * 1.5
    assert _periods_seen(tmp_path, 'start_protocol', duration) == [(None, None, None)]
    assert _single_scans_told(centre_posts) == [
        'This run performs a single scan because the duration (0:00:01.500000) '
        'is shorter than two capture periods (0:00:01 each).'
    ]


def test_a_protocol_of_one_scan_refused_at_its_start_is_not_told_it_scans_once(
    tmp_path, monkeypatch, centre_posts
):
    # The disk gate is the start's last, after the scan count is known.
    with open_composite_session(headless_settings(tmp_path)) as (_session, runner):
        free_space_is(monkeypatch, 0)
        with pytest.raises(ProtocolRunRefusedError) as refusal:
            runner.start_protocol(
                protocol=_protocol(_PERIOD * 1.5), parent_dir=str(tmp_path / 'runs')
            )
    assert refusal.value.reason == 'disk_space_insufficient'
    assert [post.title for post in centre_posts if post.title == 'Single Scan'] == []


def test_a_protocol_of_two_scans_carries_its_period(tmp_path, centre_posts):
    assert _periods_seen(tmp_path, 'start_protocol', _PERIOD * 2) == [(1.0, 1.0, 1.0)] * 2
    assert _single_scans_told(centre_posts) == []
