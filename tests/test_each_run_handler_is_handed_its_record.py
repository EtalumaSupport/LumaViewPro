# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Each run handler is handed one argument, its event's record.

The clause: ``RunEvents`` -- each handler field declares its event's record
(``ScanStarted``, ``FrameCaptured``, ...), the one argument its handler is
handed, so a field the record gains later reaches every handler unchanged.

Driven end to end on the simulated scope: one scan of one step, every
handler but ``video_progress`` (a video step's alone) listening. The
handlers take ``*args`` so a spread call is seen as what it is.
"""

import dataclasses
import datetime

import pandas as pd

from _lumascope.modules import api_surface
from _lumascope.modules.protocol import Protocol
from _lumascope.modules.run_events import RunEvents
from tests.protocol_fixtures import protocol_of
from tests.test_a_late_write_records_its_frame import _step
from tests.test_composite_run_e2e import headless_settings, open_composite_session

WAIT_S = 120.0
# Sent only by a video step.
_NOT_SENT_BY_A_STILL_SCAN = frozenset({'video_progress'})


def test_each_handler_of_a_scan_is_handed_its_events_record(tmp_path):
    records = {
        f.name: api_surface.field_event(RunEvents, f.name)
        for f in dataclasses.fields(RunEvents)
        if api_surface.field_event(RunEvents, f.name) is not None
    }
    expected = set(records) - _NOT_SENT_BY_A_STILL_SCAN
    heard: dict[str, list[tuple]] = {name: [] for name in records}
    events = RunEvents(
        **{name: (lambda *args, name=name: heard[name].append(args)) for name in records}
    )
    protocol = protocol_of(
        config={
            'version': Protocol.CURRENT_VERSION,
            'steps': pd.DataFrame([_step('C1', 0, x=20.0, gain=1.0)]),
            'period': datetime.timedelta(seconds=1.0),
            'duration': datetime.timedelta(seconds=1.0),
            'labware_id': '6 well microplate',
            'file_name_prefix': '',
            'tiling': '1x1',
        },
    )

    with open_composite_session(headless_settings(tmp_path)) as (_session, runner):
        run = runner.start_single_scan(
            protocol=protocol, parent_dir=str(tmp_path / 'runs'), events=events
        )
        assert run.result(timeout=WAIT_S).status == 'completed'
        assert run.files.result(timeout=WAIT_S) is not None, 'the run never finished its files'

    assert {name for name, calls in heard.items() if calls} == expected
    wrong = {
        name: [tuple(type(arg).__name__ for arg in args) for args in calls]
        for name, calls in heard.items()
        if any(len(args) != 1 or not isinstance(args[0], records[name]) for args in calls)
    }
    assert not wrong, f'handed something other than one record of its event: {wrong}'
