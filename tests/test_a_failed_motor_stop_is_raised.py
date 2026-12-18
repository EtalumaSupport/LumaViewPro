# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A motor STOP that fails is raised, and each caller says it once.

``stop_motion`` used to post "Motor stop failed ... during shutdown" and
swallow the error, whoever had called it, so a script that stopped the
stage heard nothing and a run stopping a timed-out move said "during
shutdown". Now it raises ``MotorStopFailedError`` chained from the
driver's error, with the stop generation already moved, so no waited move
reads itself as arrived; ``disconnect`` reports it once and still tears
the scope down.
"""

from __future__ import annotations

import pytest

from _lumascope.drivers.exceptions import BoardNoReplyError
from _lumascope.modules.exceptions import (
    DisconnectStep,
    MotorStopFailedError,
    ScopeDisconnectFailedError,
)
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.axes import AxisState
from tests.scope_fakes import build_scope


@pytest.fixture
def scope():
    return build_scope(simulate=True)


def _stop_fails(scope, monkeypatch):
    cause = BoardNoReplyError('no response from motor board')

    def _dead():
        raise cause

    monkeypatch.setattr(scope._motion_driver, 'motor_stop', _dead)
    return cause


def test_a_failed_stop_raises_chained_and_moves_the_generation(scope, centre_posts, monkeypatch):
    cause = _stop_fails(scope, monkeypatch)
    generation = scope.motion._stop_generation

    with pytest.raises(MotorStopFailedError) as raised:
        scope.motion.stop_motion()

    assert raised.value.__cause__ is cause
    assert raised.value.title == 'Motor Stop Failed'
    assert 'power-cycle the microscope' in str(raised.value)
    assert scope.motion._stop_generation == generation + 1
    assert centre_posts == []


def test_a_defect_in_the_stop_leaves_as_itself_and_moves_the_generation(scope, monkeypatch):
    def defect():
        # a stand-in by design: our own defect inside the driver's stop,
        # which no simulated board fault produces
        raise TypeError('scripted defect')

    monkeypatch.setattr(scope._motion_driver, 'motor_stop', defect)
    generation = scope.motion._stop_generation

    with pytest.raises(TypeError, match='scripted defect'):
        scope.motion.stop_motion()

    assert scope.motion._stop_generation == generation + 1, (
        'the board may have taken the STOP, so no move in flight is vouched for'
    )


def test_disconnect_raises_a_failed_stop_after_finishing(scope, centre_posts, monkeypatch):
    _stop_fails(scope, monkeypatch)

    with pytest.raises(ScopeDisconnectFailedError) as excinfo:
        scope.disconnect()

    assert [(f.board, f.step) for f in excinfo.value.failures] == [
        (Board.MOTOR, DisconnectStep.MOTOR_STOP)
    ]
    assert isinstance(excinfo.value.__cause__, MotorStopFailedError)
    assert centre_posts == [], 'disconnect shows nothing; its caller reports it'
    assert scope.motor_connected is False
    assert all(
        scope.motion.get_axis_state(ax) == AxisState.UNKNOWN for ax in scope.motion._axis_state
    )
