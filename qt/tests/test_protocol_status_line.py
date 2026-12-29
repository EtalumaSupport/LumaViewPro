# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Full Protocol's status line says how far behind its schedule the run is.

The line shows ``RunProgress.behind_schedule_s`` as the run states it, on
the last scan too, and says nothing of the schedule when the run states
none. The stage the interaction log compares carries the fact and not the
figure, so a figure that grows is not a line a scan more.
"""

import dataclasses
from types import SimpleNamespace

from _lumascope.modules.sequenced_capture_runner import RunProgress
from qt.panels.protocol_runs import _protocol_status_text

_SCANNING = RunProgress(
    is_live=True,
    is_stopping=False,
    is_last_run=True,
    run_dir=None,
    step_index=0,
    num_steps=4,
    scans_remaining=12,
    period_s=1200.0,
    is_scanning=True,
    next_scan_at=None,
)


def _line(**facts):
    # A stand-in by design: the subject is the words made of one record; a
    # simulated run this far behind takes minutes.
    record = dataclasses.replace(_SCANNING, **facts)
    return _protocol_status_text(SimpleNamespace(progress=lambda: record))


def test_a_run_behind_its_schedule_says_by_how_much():
    assert _line(behind_schedule_s=19_440.0) == (
        '12 scans remaining, Scanning, 5h 24m behind schedule',
        '12 scans remaining, scanning, behind schedule',
    )


def test_the_last_scan_says_it_too():
    text, _stage = _line(behind_schedule_s=119.9, scans_remaining=1)

    assert text == '1 scan remaining, Scanning, 1m 59s behind schedule'


def test_a_run_on_schedule_says_nothing_of_it():
    assert _line() == ('12 scans remaining, Scanning', '12 scans remaining, scanning')
