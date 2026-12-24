# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""A step that meets a transient fault is tried once more, then is that step's failure; no step is ever taken twice.

The step runner's attempt (``ProtocolStepRunner.scan_loop``): a fault the
run's judge does not end the run on, met inside a step, is that step's,
never the scan's. The step is tried again right away, from its move; if it
fails again it is the step's failed capture (one ``capture_failed`` row, one
strike), and the scan goes on to the next step. Three steps failing in a row
end the run ``steps_failed``. A fault met once the step was taken is told,
and the step stands. Before this, any such fault started the scan over at
step 0 under the same scan count: every capture already taken got a ``_001``
twin and a second record row, and the run still ended completed.

Driven end to end on the simulated LS720, whose LED board refuses a write
through ``scope.simulation.refuse_led_write`` and stays on the bus (the
LS850's LED board cannot refuse one). Each fault is armed from the run's
own events, delivered on the run thread, so the write it refuses is known:
at a step's ``step_started`` the next LED write is that attempt's light; at
a frame's ``frame_captured`` it is that step's boundary decision.
"""

import collections
import contextlib
import pathlib

import pytest

from _lumascope.drivers.exceptions import BoardPortFailedError
from _lumascope.modules.notification_center import cause_in_words
from _lumascope.modules.run_events import RunEvents

from tests.test_a_late_write_records_its_frame import _step
from tests.test_a_run_reports_what_it_captured import _record_rows, _run
from tests.scope_fakes import drain_camera_lane
from tests.test_composite_run_e2e import headless_settings

STEPS = 4


def _four_steps():
    return [_step(f'C{i}', i, x=20.0 + 10 * i, gain=1.0) for i in range(STEPS)]


@contextlib.contextmanager
def _ls720(tmp_path):
    """A homed headless session on the simulated LS720, and its runner.

    Opened here rather than through ``open_composite_session``, which sets
    every simulated driver's timing tier and homes through the tiered motor
    board's, members the LS720's FX2 LED board and TMCM-6110 do not have.
    """
    from _lumascope.modules.scope_session import ScopeSession

    settings = headless_settings(tmp_path)
    settings['microscope'] = 'LS720'
    session = ScopeSession.create(settings, simulate=True)
    try:
        session.scope.motion.home()
        drain_camera_lane(session.scope)
        yield session, session.protocol_runner
    finally:
        session.shutdown()


def _light_refused_at(session, times_by_step):
    """Events that refuse step ``i``'s light on its first ``times_by_step[i]`` attempts, and the scans started."""
    left = dict(times_by_step)
    scans = []

    def scan_started(event):
        scans.append(event.scan_index)

    def step_started(event):
        if left.get(event.step_index, 0) > 0:
            left[event.step_index] -= 1
            session.scope.simulation.refuse_led_write(count=1)

    return RunEvents(scan_started=scan_started, step_started=step_started), scans


def _one_file_and_one_row_per_step(run_parent):
    """The run's image files and its record's rows by name, after asserting none is there twice."""
    files = sorted(p.name for p in pathlib.Path(run_parent).rglob('*.tif*'))
    assert not [name for name in files if '_001' in name], f'a step was taken twice: {files}'
    rows = collections.Counter(_record_rows(run_parent))
    assert all(count == 1 for name, count in rows.items() if name != 'capture_failed'), (
        f'a step has two rows: {rows}'
    )
    return files, rows


class TestOneFaultInAStep:
    @pytest.mark.slow
    def test_a_light_refused_once_is_tried_again_and_the_step_is_taken_once(self, tmp_path):
        run_parent = tmp_path / 'runs'
        with _ls720(tmp_path) as (session, runner):
            events, scans = _light_refused_at(session, {2: 1})
            outcome = _run(runner, run_parent, _four_steps(), events)

        assert (outcome.status, outcome.captures.captured) == ('completed', STEPS), outcome
        assert outcome.captures.failed == (), outcome.captures
        assert scans == [0], f'the scan started over: {scans}'
        files, rows = _one_file_and_one_row_per_step(run_parent)
        assert (len(files), len(rows)) == (STEPS, STEPS), (files, rows)

    @pytest.mark.slow
    def test_a_light_refused_twice_is_that_step_s_failed_capture_and_the_scan_goes_on(
        self, tmp_path
    ):
        run_parent = tmp_path / 'runs'
        with _ls720(tmp_path) as (session, runner):
            events, scans = _light_refused_at(session, {2: 2})
            outcome = _run(runner, run_parent, _four_steps(), events)

        assert outcome.status == 'incomplete', outcome
        assert outcome.captures.captured == STEPS - 1, outcome.captures
        (failed,) = outcome.captures.failed
        assert (failed.scan_index, failed.step_index) == (0, 2), failed
        # The board's refusal, in its type's words, is the cause.
        assert failed.message == cause_in_words(BoardPortFailedError('refused')), failed.message
        assert scans == [0], f'the scan started over: {scans}'
        files, rows = _one_file_and_one_row_per_step(run_parent)
        assert len(files) == STEPS - 1, files
        assert rows['capture_failed'] == 1, rows


class TestTheStepLimit:
    @pytest.mark.slow
    def test_three_steps_failing_in_a_row_end_the_run_naming_them_and_the_last_cause(
        self, tmp_path
    ):
        run_parent = tmp_path / 'runs'
        with _ls720(tmp_path) as (session, runner):
            events, _scans = _light_refused_at(session, {1: 2, 2: 2, 3: 2})
            outcome = _run(runner, run_parent, _four_steps(), events)

        assert (outcome.status, outcome.reason) == ('failed', 'steps_failed'), outcome
        assert [f.step_index for f in outcome.captures.failed] == [1, 2, 3], outcome.captures
        for name in ('C1', 'C2', 'C3'):
            assert name in outcome.message, outcome.message
        assert 'camera' not in outcome.message.lower(), (
            f'an LED fault is not blamed on the camera: {outcome.message}'
        )
        _one_file_and_one_row_per_step(run_parent)


class TestAFaultAfterTheStepWasTaken:
    @pytest.mark.slow
    def test_a_boundary_light_refused_after_the_frame_is_told_and_the_step_stands(
        self, tmp_path, centre_posts
    ):
        """The fault of the run that found this defect: the light's write at
        a step's boundary, after its frame was taken."""
        run_parent = tmp_path / 'runs'
        with _ls720(tmp_path) as (session, runner):
            frames = []

            def frame_captured(_event):
                frames.append(True)
                if len(frames) == 2:
                    session.scope.simulation.refuse_led_write(count=1)

            outcome = _run(
                runner, run_parent, _four_steps(), RunEvents(frame_captured=frame_captured)
            )

        assert (outcome.status, outcome.captures.captured) == ('completed', STEPS), outcome
        assert outcome.captures.failed == (), outcome.captures
        files, _rows = _one_file_and_one_row_per_step(run_parent)
        assert len(files) == STEPS, files
        told = [
            n
            for n in centre_posts
            if n.title == BoardPortFailedError.title and n.category == 'Protocol'
        ]
        assert len(told) == 1, f'the fault after the step is told once: {centre_posts}'
