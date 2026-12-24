# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A step whose autofocus did not focus is on the run's record.

An autofocus scan, and a capture protocol with autofocus steps, carry on at
the fallback Z when a step's autofocus fails -- and ended 'completed', "The
run finished normally.", with nothing on the outcome to say which steps
were captured, or left, at a focus nobody found. Now the outcome lists each
such step (``RunOutcome.focus_failures``), once however many scans it did
not focus in, and the ending's words name them; the status stays 'completed'.
"""

from __future__ import annotations

import pytest

import _lumascope.modules.autofocus_functions as autofocus_functions
from _lumascope.modules.exceptions import AutofocusFailedError
from _lumascope.modules.image_utils import read_file_record
from _lumascope.modules.run_outcome import PendingRunOutcome, RunEnding
from _lumascope.modules.sequenced_capture_runner import SequencedCaptureRunMode
from tests.test_a_late_write_records_its_frame import _step
from tests.test_a_run_reports_what_it_captured import _run
from tests.test_composite_run_e2e import headless_settings, open_composite_session
from tests.test_run_outcome_reports_autofocus_data import COMPLETION_TIMEOUT, _AfRig

NO_SCORES = str(AutofocusFailedError('no_focus_scores'))


@pytest.fixture
def every_score_zero(monkeypatch):
    """Every frame scores zero: no autofocus sweep has a usable score."""
    monkeypatch.setattr(autofocus_functions, 'autofocus_score', lambda **kwargs: 0.0)


def test_an_autofocus_scan_names_the_step_whose_focus_was_not_updated(tmp_path, every_score_zero):
    rig = _AfRig()
    try:
        plan = rig.prepare_autofocus(
            tmp_path, save_data=False, run_mode=SequencedCaptureRunMode.SINGLE_AUTOFOCUS_SCAN
        )
        outcome = rig.runner.start(plan).result(timeout=COMPLETION_TIMEOUT)
    finally:
        rig.close()

    assert outcome.status == 'completed', outcome
    assert outcome.message == (
        'The scan finished; autofocus did not focus 1 step, whose focus was not updated.'
    )
    assert [
        (f.step_index, f.step_name, f.count, f.first_scan_index, f.message)
        for f in outcome.focus_failures
    ] == [(0, 'AF_test', 1, 0, NO_SCORES)]


def test_a_capture_protocol_captures_the_step_at_its_fallback_and_names_it(
    tmp_path, every_score_zero
):
    with open_composite_session(headless_settings(tmp_path)) as (_session, runner):
        outcome = _run(
            runner,
            tmp_path / 'runs',
            [_step('C0', 0, x=20.0, gain=1.0, autofocus=True), _step('C1', 1, x=30.0, gain=1.0)],
        )

    assert outcome.status == 'completed', outcome
    assert (outcome.captures.asked, outcome.captures.captured) == (2, 2)
    assert outcome.message == (
        'The run finished; autofocus did not focus 1 step, which was captured at its '
        'fallback focus.'
    )
    assert [(f.step_index, f.step_name, f.message) for f in outcome.focus_failures] == [
        (0, 'C0', NO_SCORES)
    ]


@pytest.mark.slow
def test_a_step_that_did_not_focus_in_every_scan_is_one_step(tmp_path, every_score_zero):
    import datetime

    import pandas as pd

    from _lumascope.modules.protocol import Protocol
    from tests.protocol_fixtures import protocol_of

    period = datetime.timedelta(seconds=1.0)
    protocol = protocol_of(
        config={
            'version': Protocol.CURRENT_VERSION,
            'steps': pd.DataFrame(
                [
                    _step('C0', 0, x=20.0, gain=1.0, autofocus=True),
                    _step('C1', 1, x=30.0, gain=1.0),
                ]
            ),
            'period': period,
            'duration': period * 2,
            'labware_id': '6 well microplate',
            'file_name_prefix': '',
            'tiling': '1x1',
        },
    )
    with open_composite_session(headless_settings(tmp_path)) as (_session, runner):
        pending = runner.start_protocol(protocol=protocol, parent_dir=str(tmp_path / 'runs'))
        outcome = pending.result(timeout=COMPLETION_TIMEOUT)
        assert pending.files.result(timeout=COMPLETION_TIMEOUT) is not None

    assert outcome.message == (
        'The run finished; autofocus did not focus 1 step, which was captured at its '
        'fallback focus.'
    )
    assert [
        (f.step_index, f.step_name, f.count, f.first_scan_index, f.message)
        for f in outcome.focus_failures
    ] == [(0, 'C0', 2, 0, NO_SCORES)]


def test_a_file_taken_at_its_fallback_focus_says_so(tmp_path, every_score_zero):
    """The run's outcome names the step, but a file travels without it: the
    file of a step captured at its fallback focus states why autofocus did
    not focus, and a file of a step with no autofocus states nothing."""
    runs = tmp_path / 'runs'
    with open_composite_session(headless_settings(tmp_path)) as (_session, runner):
        _run(
            runner,
            runs,
            [_step('C0', 0, x=20.0, gain=1.0, autofocus=True), _step('C1', 1, x=30.0, gain=1.0)],
        )

    def _saved(name):
        [path] = [p for p in runs.rglob('*.tiff') if name in p.name]
        return read_file_record(path)

    assert _saved('C0')['fallback_focus'] == NO_SCORES
    assert 'fallback_focus' not in _saved('C1')


@pytest.mark.slow
def test_a_recorded_frame_taken_at_its_fallback_focus_says_so(tmp_path, every_score_zero):
    """A video step's frames go through the still's writer, so each frame's
    file of a step recorded at its fallback focus states why autofocus did
    not focus, and a frame of a step with no autofocus states nothing."""
    settings = headless_settings(tmp_path)
    settings['video_recording_format'] = 'frames'
    steps = [
        _step('V0', 0, x=20.0, gain=1.0, autofocus=True),
        _step('V1', 1, x=30.0, gain=1.0),
    ]
    for step in steps:
        step['Acquire'] = 'video'
        step['Video Config'] = {'duration': 0.4}
    runs = tmp_path / 'runs'
    with open_composite_session(settings) as (_session, runner):
        _run(runner, runs, steps)

    def _frames(name):
        frames = [p for p in runs.rglob('*_Frame_*.tiff') if name in p.parent.name]
        assert frames, f'step {name} wrote no frame files'
        return [read_file_record(path) for path in frames]

    assert {written.get('fallback_focus') for written in _frames('V0')} == {NO_SCORES}
    assert all('fallback_focus' not in written for written in _frames('V1'))


def test_every_settle_path_carries_the_focus_failures():
    from _lumascope.modules.run_outcome import FocusFailure

    failures = (
        FocusFailure(step_index=1, step_name='B', count=1, first_scan_index=0, message='flat'),
    )
    ending = RunEnding('completed', 'completed', 'm')
    for settle in (
        lambda pending: pending.resolve_if_pending(ending),
        lambda pending: pending.force_resolve(fallback=ending),
        lambda pending: pending.resolve(
            pending.arm(ending), artifact_path=None, merge_reason='merge_wrote_no_file'
        ),
    ):
        pending = PendingRunOutcome()
        pending.record_focus_failures(failures)
        assert settle(pending) is True
        assert pending.wait(timeout_s=1.0).focus_failures == failures


def _the_failure_lines(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelname == 'WARNING' and '[PROTOCOL] Autofocus failed' in r.getMessage()
    ]


@pytest.mark.slow
def test_the_failure_line_says_what_each_kind_of_run_does_next(tmp_path, every_score_zero, caplog):
    """The log line of a step whose autofocus did not focus says what the
    run does: a run that captures captures at the Z it holds for the step,
    the single autofocus ends, and Autofocus All Steps keeps that Z."""
    import logging

    caplog.set_level(logging.WARNING)
    with open_composite_session(headless_settings(tmp_path)) as (session, runner):
        _run(runner, tmp_path / 'runs', [_step('C0', 0, x=20.0, gain=1.0, autofocus=True)])
        [captured] = _the_failure_lines(caplog)
        caplog.clear()

        runner.start_autofocus(channel='BF').result(timeout=COMPLETION_TIMEOUT)
        [single] = _the_failure_lines(caplog)
        caplog.clear()

        protocol = session.new_protocol()
        runner.start_autofocus_all_steps(protocol).result(timeout=COMPLETION_TIMEOUT)
        all_steps = _the_failure_lines(caplog)

    assert captured.endswith(
        "capturing at the step's last found focus, else its saved Z, and continuing"
    ), captured
    assert single.endswith('the run ends: its autofocus did not focus'), single
    # One line for each step of the session's new protocol.
    assert all_steps and all(
        line.endswith("keeping the step's last found focus, else its saved Z, and continuing")
        for line in all_steps
    ), all_steps
