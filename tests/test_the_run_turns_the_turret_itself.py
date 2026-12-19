# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A run turns the turret to each step's objective itself, on every host.

A headless or REST run used to move only X, Y and Z: the turret move lived
in the GUI's step navigation, so a script's run captured every step through
whatever glass was in the light path and named each file for the objective
the step asked for. The run engine now issues the turret move before each
step's X, Y and Z, through the motion API under the run's taking, and a
host's step callback only displays. A move the lane refuses raises rather
than being skipped, so a step never captures at the position the last move left.
"""

from types import SimpleNamespace

import pytest

from _lumascope.modules.exceptions import HardwareCommandRefusedError
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.protocol_step_runner import ProtocolStepRunner
from tests.scope_fakes import TEST_TURRET_OBJECTIVES
from tests.test_a_saved_frame_keeps_its_objective import _two_objective_protocol
from tests.test_composite_run_e2e import headless_settings, open_composite_session


def test_a_headless_run_visits_each_steps_slot(tmp_path, monkeypatch):
    with open_composite_session(headless_settings(tmp_path)) as (session, runner):
        motion = session.scope.motion
        real_turret_move = motion._move_turret_impl
        visited = []

        def _turret_move(slot, *, member, restore_z=True):
            real_turret_move(slot=slot, member=member, restore_z=restore_z)
            visited.append((slot, restore_z))

        monkeypatch.setattr(motion, '_move_turret_impl', _turret_move)
        displayed = []

        outcome = runner.start_single_scan(
            protocol=_two_objective_protocol(),
            parent_dir=str(tmp_path / 'runs'),
            events=RunEvents(step_started=lambda started: displayed.append(started.step_index)),
        )
        result = outcome.result(timeout=60.0)
        assert result is not None and result.status == 'completed', result

    slots = {obj: slot for slot, obj in TEST_TURRET_OBJECTIVES.items() if obj}
    protocol = _two_objective_protocol()
    expected = [
        slots[protocol.step_row(step_index=i)['Objective']] for i in range(protocol.num_steps)
    ]
    # Each step's slot, in order; Z is not restored after the safety park
    # because the step's own Z move follows.
    assert [slot for slot, _ in visited][: len(expected)] == expected
    assert all(restore_z is False for _, restore_z in visited)
    # The host is told each step as it starts; the run moves the turret itself.
    assert displayed == list(range(protocol.num_steps))


def test_a_refused_move_raises_instead_of_being_skipped():
    refusal = HardwareCommandRefusedError('scope_held', 'move', 'diagnostic')

    def _refuse(*args, **kwargs):
        raise refusal

    parent = SimpleNamespace(
        _io_executor=None,
        _scope=SimpleNamespace(motion=SimpleNamespace(start_move_xy=_refuse, move_turret=_refuse)),
    )
    step_runner = ProtocolStepRunner(parent)

    with pytest.raises(HardwareCommandRefusedError) as excinfo:
        step_runner._move_to_stage(1000.0, 2000.0, None)
    assert excinfo.value is refusal

    with pytest.raises(HardwareCommandRefusedError) as excinfo:
        step_runner._move_turret_on_the_motion_lane(2)
    assert excinfo.value is refusal
