# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A run whose part is lost ends on the loss, naming the part, and tells it once.

``run_outcome.lost_parts_ending`` is the one question a run asks about its
parts, asked of the scope's presence record and never of the failure in
hand; the step machine asks it on every tick. So a step that keeps a
failure for itself cannot carry the run past a lost part: an autofocus
sweep whose camera left was once recorded as a focus that failed, and
Autofocus All drove the stage on to every remaining step before the run
noticed; a single autofocus ended ``autofocus_failed`` naming no part.

Driven end to end on the simulated scope: the camera leaves the bus as
the run's first step starts.
"""

import contextlib


from _lumascope.lib.lumascope_error import LumascopeError
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.scope_parts import Board

from tests.test_autofocus_all_steps_writes_the_focus import (
    WAIT_S,
    _focusing_session,
    _reports_of,
    _three_steps,
)


@contextlib.contextmanager
def _camera_lost_as_the_first_step_starts(tmp_path):
    """A focusing session, the steps each run started, and the events that remove the camera at step 0."""
    with _focusing_session(tmp_path) as (session, runner):
        started = []

        def _step_started(index):
            started.append(index)
            if index == 0:
                session.scope.simulation.remove_camera()

        yield runner, started, RunEvents(step_started=_step_started)


def _told(reported):
    """The outcomes shown or recorded that speak of the lost camera."""
    return [
        outcome
        for outcome in reported
        if getattr(outcome, 'reason', None) in ('not_connected', 'camera_disconnected')
    ]


class TestAutofocusAllStopsAtTheStepThatLostTheCamera:
    def test_the_run_ends_camera_disconnected_and_drives_to_no_later_step(self, tmp_path):
        with (
            _reports_of(LumascopeError) as reported,
            _camera_lost_as_the_first_step_starts(tmp_path) as (runner, started, events),
        ):
            outcome = runner.start_autofocus_all_steps(_three_steps(), events=events).result(
                timeout=WAIT_S
            )

        assert outcome.reason == 'camera_disconnected', outcome
        assert outcome.unconnected_parts == (Board.CAMERA,), outcome
        assert started == [0], f'the scan drove on to steps {started[1:]} with no camera'
        assert not outcome.focus_failures, 'the lost camera was recorded as focus failures'
        assert [o.reason for o in _told(reported)] == ['camera_disconnected'], _told(reported)


class TestASingleAutofocusNamesTheLostCamera:
    def test_it_ends_camera_disconnected_told_once(self, tmp_path):
        with (
            _reports_of(LumascopeError) as reported,
            _camera_lost_as_the_first_step_starts(tmp_path) as (runner, _started, events),
        ):
            outcome = runner.start_autofocus('BF', events=events).result(timeout=WAIT_S)

        assert outcome.reason == 'camera_disconnected', outcome
        assert outcome.unconnected_parts == (Board.CAMERA,), outcome
        assert [o.reason for o in _told(reported)] == ['camera_disconnected'], _told(reported)
