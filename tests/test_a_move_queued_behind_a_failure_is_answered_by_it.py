# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A person's move queued behind their own failed move is answered by that failure.

The clause pinned is the motion gate's (``MotionAPI``'s pre-drive refusal and
``refuse_unknown_positions`` on the lane). A request a window runs on the
MOTION lane that was asked before a move of the same person's failed and lost
an axis is refused quiet, ``'behind_a_failure'``: the failure they are shown
answers it. A request asked after the loss, or one queued behind a failure
nobody was shown (an in-process caller's), is refused ``'position_unknown'``
and shown, as before.

Driven as the GUI drives the scope (``gui_request.submit_reported`` on the
MOTION lane), on the fast simulator. The failure is the simulator's own: the
Z target write's reply is dropped.
"""

from __future__ import annotations

import threading

import pytest

from _lumascope.modules import gui_request
from _lumascope.modules.exceptions import MoveFaultError, MoveNotCompletedError
from _lumascope.modules.notification_center import Severity
from _lumascope.modules.sequential_io_executor import IOTask
from tests.scope_fakes import home_sim_scope

_WAIT_S = 10.0
# Upward from where the home leaves Z, so the move writes its final target
# first: a downward move sends a backlash leg before it.
_Z_FAILED_UM = 6000.0


@pytest.fixture
def scope(sim_scope):
    home_sim_scope(sim_scope)
    yield sim_scope
    sim_scope.simulation.clear()


def _drop_z_target(scope, z_um: float) -> None:
    """Z's target write goes unanswered once, so the move fails at its start."""
    steps = scope._motion_driver.position_to_steps('Z', z_um)
    scope.simulation.drop_replies('motor', count=1, command=f'TARGET_WZ{steps}')


def _hold_lane(scope) -> threading.Event:
    """Hold the MOTION lane until the returned event is set, so the requests
    submitted meanwhile are queued behind each other, as fast clicks are."""
    release = threading.Event()
    scope.motion_lane().put(IOTask(action=lambda: release.wait(_WAIT_S)))
    return release


def _from_a_window(scope, call, label):
    return gui_request.submit_reported(call, None, label, lane=scope.motion_lane())


def _shown(centre_posts):
    """Every post the person is shown, by its request's label and severity."""
    return [(n.category, n.severity) for n in centre_posts]


def _move_z_from_a_window(scope, z_um):
    return _from_a_window(scope, lambda: scope.motion.start_move_z(z_um), 'MOVE_Z')


def test_requests_queued_behind_the_persons_failed_move_are_answered_by_it(scope, centre_posts):
    release = _hold_lane(scope)
    _drop_z_target(scope, _Z_FAILED_UM)
    failed = _move_z_from_a_window(scope, _Z_FAILED_UM)
    queued = [
        _move_z_from_a_window(scope, _Z_FAILED_UM + 200.0),
        # Refused on the lane by the gesture's own consult, before the gate.
        _from_a_window(
            scope, lambda: scope.motion.start_center_on(0.6, 0.6), 'SCOPE_CLICK_TO_CENTER'
        ),
    ]
    release.set()

    fault = failed.exception(timeout=_WAIT_S)
    answers = [op.exception(timeout=_WAIT_S) for op in queued]

    assert isinstance(fault, MoveFaultError)
    assert [(isinstance(a, MoveNotCompletedError), a.reason) for a in answers] == [
        (True, 'behind_a_failure'),
        (True, 'behind_a_failure'),
    ]
    assert _shown(centre_posts) == [('UI:MOVE_Z', Severity.ERROR)]


def test_a_request_asked_after_the_failure_is_refused_and_shown(scope, centre_posts):
    _drop_z_target(scope, _Z_FAILED_UM)
    assert isinstance(
        _move_z_from_a_window(scope, _Z_FAILED_UM).exception(timeout=_WAIT_S), MoveFaultError
    )

    after = _move_z_from_a_window(scope, _Z_FAILED_UM + 200.0).exception(timeout=_WAIT_S)

    assert after.reason == 'position_unknown'
    assert _shown(centre_posts) == [
        ('UI:MOVE_Z', Severity.ERROR),
        ('UI:MOVE_Z', Severity.WARNING),
    ]


def test_a_request_queued_behind_an_in_process_failure_is_refused_and_shown(scope, centre_posts):
    release = _hold_lane(scope)
    _drop_z_target(scope, _Z_FAILED_UM)
    script_failed = []

    def a_script_moves_z():
        try:
            scope.motion.start_move_z(_Z_FAILED_UM)
        except MoveFaultError as e:
            script_failed.append(e)

    scope.motion_lane().put(IOTask(action=a_script_moves_z))
    behind = _move_z_from_a_window(scope, _Z_FAILED_UM + 200.0)
    release.set()

    answer = behind.exception(timeout=_WAIT_S)

    assert len(script_failed) == 1
    assert answer.reason == 'position_unknown'
    assert _shown(centre_posts) == [('UI:MOVE_Z', Severity.WARNING)]
