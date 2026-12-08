# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A light that would take the LED board past its total is refused by the API, with nothing written.

An LED board may limit the current it drives across all its channels at
once (``LEDBoardProtocol.max_total_ma``, published as
``capabilities.max_led_total_ma``). The API judged one limit, the
channel's, so four lights at a channel's limit each passed it and the
board was left to refuse the last, after the others were written.

The total has one judge, handed the state the writes would leave:

* one light: what the API believes lit, with that address at its
  commanded current;
* a diff: its target, at the commanded currents, before anything is
  turned off.

A diff then writes the lights that do not raise an address's current
before those that do, so no state on the way holds more than the target.
An address held unknown counts as nothing. A board that states no total
refuses nothing.

The fast tier's simulated board is the field firmware's, which states no
total, so the scope here is that one with its board given a total of
3000 mA. The board that states one, the 5.0 LED board, is refused the same
on the firmware tier in
``test_a_simulated_scope_runs_the_5_0_led_firmware``.
"""

from unittest.mock import MagicMock

import pytest

from _lumascope.drivers.exceptions import BoardNoReplyError
from _lumascope.drivers.simulated_ledboard import SimulatedLEDBoard
from _lumascope.modules.exceptions import ArgumentRefusedError
from _lumascope.modules.lumascope_api.illumination import (
    LedReading,
    LedState,
    snapshot_lit_pairs,
)
from tests.scope_fakes import build_scope, led_reading

_TOTAL_MA = 3000


@pytest.fixture
def scope(monkeypatch):
    # a stand-in by design: the fast tier's board is the field firmware's,
    # which states no total (a simulator gap: the 5.0 LED board, which states
    # one, runs on the firmware tier alone), so the simulated board's answer
    # is given here, before the capabilities read it.
    monkeypatch.setattr(SimulatedLEDBoard, 'max_total_ma', lambda self: _TOTAL_MA)
    built = build_scope(simulate=True)
    built._led_driver.set_timing_mode('fast')
    return built


def _lit(scope) -> dict[int, float]:
    return {
        r.address: r.illumination_ma
        for r in scope.illumination.led_states
        if r.state is LedState.LIT
    }


def _light(scope, currents: dict[int, float]) -> None:
    for address, illumination_ma in currents.items():
        scope.illumination.led_on_by_address(address, illumination_ma)


def _readings(currents: dict[int, float]) -> tuple[LedReading, ...]:
    return tuple(
        LedReading(address, None, LedState.LIT, illumination_ma)
        for address, illumination_ma in currents.items()
    )


def _writes(scope) -> list[tuple[int, LedState, float | None]]:
    """The LED changes made from here on, in the order they were made."""
    events: list[tuple[int, LedState, float | None]] = []
    scope.illumination.add_led_listener(
        lambda r: events.append((r.address, r.state, r.illumination_ma))
    )
    return events


def test_the_capabilities_publish_the_boards_total(scope):
    assert scope.capabilities.max_led_total_ma == _TOTAL_MA


def test_one_light_past_the_total_is_refused_and_every_led_is_as_it_was(scope):
    _light(scope, {0: 1000, 1: 1000, 2: 1000})
    writes = _writes(scope)

    with pytest.raises(ArgumentRefusedError) as refused:
        scope.illumination.led_on_by_address(3, 1)

    assert refused.value.reason == 'led_total_exceeded'
    assert refused.value.value == 3001
    assert refused.value.takes == '3000 mA'
    assert writes == []
    assert _lit(scope) == {0: 1000, 1: 1000, 2: 1000}


def test_a_lit_channel_at_the_total_is_lowered_and_raised_again(scope):
    """The address's own current is replaced in the sum, not added to it."""
    _light(scope, {0: 1000, 1: 1000, 2: 1000})

    scope.illumination.led_on_by_address(2, 500)
    scope.illumination.led_on_by_address(2, 1000)

    assert _lit(scope) == {0: 1000, 1: 1000, 2: 1000}


def test_a_diff_whose_target_passes_the_total_is_refused_before_anything_is_turned_off(scope):
    _light(scope, {0: 500})
    writes = _writes(scope)

    with pytest.raises(ArgumentRefusedError) as refused:
        scope.illumination.restore_led_state(_readings({1: 1000, 2: 1000, 3: 1000, 4: 1}))

    assert refused.value.reason == 'led_total_exceeded'
    assert writes == []
    assert _lit(scope) == {0: 500}


def test_a_diff_from_three_channels_at_the_limit_to_a_fourth_is_written(scope):
    """The target is what a diff leaves lit: what it turns off is not in the sum."""
    _light(scope, {0: 1000, 1: 1000, 2: 1000})

    scope.illumination.restore_led_state(_readings({0: 1000, 1: 1000, 3: 1000}))

    assert _lit(scope) == {0: 1000, 1: 1000, 3: 1000}


def test_a_diff_inside_the_total_writes_its_lowers_before_its_raises(scope):
    """Raised first, 2 would go to 400 beside 1000, 1000 and 900: 3300 mA."""
    _light(scope, {0: 1000, 1: 1000, 2: 100, 3: 900})
    target = _readings({0: 1000, 1: 1000, 2: 400, 3: 200})
    # The target set's own order, which the diff wrote in, raises first.
    assert next(iter(snapshot_lit_pairs(target))) == (2, 400)
    writes = _writes(scope)

    scope.illumination.restore_led_state(target)

    assert writes == [(3, LedState.LIT, 200), (2, LedState.LIT, 400)]
    assert _lit(scope) == {0: 1000, 1: 1000, 2: 400, 3: 200}


def test_a_diff_is_judged_by_its_commanded_currents_not_its_requests(scope):
    """The requests sum to 2999.8 mA; the board's step lights 3001."""
    target = {0: 1000, 1: 1000, 2: 999.6, 3: 0.2}
    assert sum(target.values()) < _TOTAL_MA
    writes = _writes(scope)

    with pytest.raises(ArgumentRefusedError) as refused:
        scope.illumination.restore_led_state(_readings(target))

    assert refused.value.reason == 'led_total_exceeded'
    assert refused.value.value == 3001
    assert writes == []


def test_an_address_held_unknown_counts_as_nothing_and_a_diff_writes_it_once(scope, monkeypatch):
    _light(scope, {0: 1000, 1: 1000})
    # a stand-in by design: the fast simulated LED board cannot lose a reply
    # (scope.simulation.drop_replies is the firmware tier's), so the write
    # that gets none is the driver's light replaced for one call.
    with monkeypatch.context() as lost_reply:
        lost_reply.setattr(
            scope._led_driver, 'led_on', MagicMock(side_effect=BoardNoReplyError('no reply'))
        )
        with pytest.raises(BoardNoReplyError):
            scope.illumination.led_on_by_address(2, 1000)
    assert led_reading(scope, 2).state is LedState.UNKNOWN

    # Counted at the 1000 mA it was asked, 3 at 1000 would be refused.
    scope.illumination.led_on_by_address(3, 1000)
    writes = _writes(scope)
    scope.illumination.restore_led_state(_readings({0: 1000, 1: 1000, 2: 500}))

    assert writes == [(3, LedState.DARK, None), (2, LedState.LIT, 500)]
    assert _lit(scope) == {0: 1000, 1: 1000, 2: 500}


def test_a_board_that_states_no_total_refuses_nothing():
    plain = build_scope(simulate=True)
    plain._led_driver.set_timing_mode('fast')
    assert plain.capabilities.max_led_total_ma is None

    _light(plain, {0: 1000, 1: 1000, 2: 1000, 3: 1000})

    assert _lit(plain) == {0: 1000, 1: 1000, 2: 1000, 3: 1000}
