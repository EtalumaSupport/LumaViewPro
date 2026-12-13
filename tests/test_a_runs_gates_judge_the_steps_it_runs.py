# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A run's gates judge the steps it runs: the protocol as it stood when its start was asked.

``SequencedCaptureRunner.prepare()`` takes the run's own copy of the
caller's protocol before its first gate, and every gate, the disk sizing
and the plan read that copy. A REST or SDK caller that edits its protocol
on another thread while the start is being judged edits a protocol the run
no longer reads: the run neither performs a step no gate judged nor is
refused for a step it will not perform.

The copy used to be taken partway down, after the camera and step checks,
while the travel gate after it still read the caller's protocol.
"""

from __future__ import annotations

import pytest

from tests.test_a_protocol_needs_its_objectives_on_the_turret import _prepare
from tests.test_protocol_execution import (  # noqa: F401 -- pytest fixtures
    _make_multi_step_protocol,
    executor,
    executors,
    scope,
)


@pytest.mark.parametrize(
    ('api', 'member'),
    [
        # The camera's streaming read, ahead of every step gate.
        ('imaging', 'read_streaming_once_settled'),
        # The stage's interlocks read, after the objective and position
        # gates and before the travel gate.
        ('motion', 'read_interlocks'),
    ],
)
def test_an_edit_landing_during_the_start_reaches_neither_the_gates_nor_the_run(
    executor, scope, tmp_path, monkeypatch, api, member
):
    protocol = _make_multi_step_protocol([{'name': 'in_range'}])
    asked_z = float(protocol.steps()['Z'].iloc[0])
    past_z = scope.motion.axis_limits('Z').max_um + 500.0
    read = getattr(getattr(scope, api), member)

    def edited_meanwhile():
        # A stand-in by design: the caller's other thread, landing its edit
        # at a known moment of the start; the read itself is the scope's.
        protocol.modify_step_z_height(0, past_z)
        return read()

    monkeypatch.setattr(getattr(scope, api), member, edited_meanwhile)

    plan = _prepare(executor, protocol, tmp_path)

    assert float(plan.protocol.steps()['Z'].iloc[0]) == asked_z, (
        'the run performs the step as it stood when its start was asked'
    )
    assert float(protocol.steps()['Z'].iloc[0]) == past_z, (
        "the caller's protocol keeps its own edit"
    )
