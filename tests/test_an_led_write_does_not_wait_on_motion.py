# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An LED write answers at once whatever the stage is doing.

Motion has a lane of its own (``Lumascope._lane_for``): a turret change is
one task on it that waits out its Z park, its turn and its restore, and the
LED board's writes run on the IO lane beside it. Were they one worker, an
LED write asked mid-change would wait the change out, and past its 5 s
bound overrun with ``call_overran``, a Fault for a scope that is fine.

Each test holds the turret mid-turn (``simulation.start_hold_axis``) and asks the
write there: the write returning while the change has not ended is the
proof it did not wait. The hold is cleared well inside the motion monitor's
2 s stall window, so the change then ends as asked.
"""

from __future__ import annotations

import threading

import pytest

_WAIT_S = 10.0


class _Change:
    """A turret change from slot 1 to 2 running on its own thread, held mid-turn."""

    def __init__(self, session) -> None:
        self.session = session
        self.ended = threading.Event()
        self.outcome: object = None

    def run(self) -> None:
        try:
            self.session.scope.motion.move_turret(2)
            self.outcome = 'returned'
        except BaseException as ex:
            self.outcome = ex
        finally:
            self.ended.set()


@pytest.fixture
def mid_change(sim_turreted_session):
    """The turret held mid-turn in a change from slot 1 to 2; released, and the change judged, after the test."""
    scope = sim_turreted_session.scope
    scope.motion.move_turret(1)
    scope.illumination.leds_off()
    change = _Change(sim_turreted_session)
    held = scope.simulation.start_hold_axis('T')
    changing = threading.Thread(target=change.run)
    changing.start()
    try:
        held.result(_WAIT_S)
        yield change
    finally:
        scope.simulation.clear()
        changing.join(_WAIT_S)
        scope.illumination.leds_off()
    assert change.outcome == 'returned'
    assert scope.motion.turret_status.slot == 2


def test_an_led_write_during_a_turret_change_lands_at_once(mid_change):
    illumination = mid_change.session.scope.illumination
    illumination.led_on('BF', 10.0)
    assert not mid_change.ended.is_set(), 'the LED write waited for the turret change'
    address = illumination.led_address_of('BF')
    assert [r.state.name for r in illumination.led_states if r.address == address] == ['LIT']


def test_lighting_the_shown_channel_during_a_turret_change_lands_at_once(mid_change):
    shown = mid_change.session.light_shown_channel(True)
    assert not mid_change.ended.is_set(), 'Enable LED waited for the turret change'
    assert shown.lit


def test_an_led_diagnostic_during_a_turret_change_runs_on_the_led_boards_lane(mid_change):
    reply = mid_change.session.scope.diagnostics.send_diagnostic_command('led', 'INFO')
    assert not mid_change.ended.is_set(), 'the LED diagnostic waited for the turret change'
    assert reply
