"""The LED current cap is published by the connected LED driver.

Before this, ``ScopeCapabilities.from_drivers`` took a ``max_led_ma``
parameter with a module-constant default that no production call site
passed, so every scope advertised 1000 mA -- including the Classic, whose
peripheral's full scale is 840. The API's range guard, the illumination
sliders and the protocol validator each carried their own copy of the
number. Now each LED driver answers ``max_ma()``, capabilities reads it,
and every bound reads capabilities.
"""

from __future__ import annotations

import inspect

from _lumascope.drivers import fx2driver
from _lumascope.drivers.ledboard import FIRMWARE_LED_CH_MAX_MA, LEDBoard
from _lumascope.drivers.null_ledboard import NullLEDBoard
from _lumascope.drivers.registry import led_registry
from _lumascope.drivers.simulated_ledboard import SimulatedLEDBoard
from _lumascope.modules.scope_capabilities import ScopeCapabilities
from tests.case_walk import failing_cases
from tests.scope_fakes import capabilities_of

# ---------------------------------------------------------------------------
# Every registered LED driver publishes a cap (the build-failing guard)
# ---------------------------------------------------------------------------


# The drivers whose ceiling is the board's own statement, read at connect:
# one has no answer before it has a board, and its answer is pinned against
# the board in its own file (``test_el0940_ledboard``).
_STATED_BY_THE_BOARD = frozenset({'el0940'})


def test_every_registered_led_driver_answers_max_ma():
    def check(name):
        cls = led_registry.get(name)
        fn = getattr(cls, 'max_ma', None)
        assert callable(fn), f'{cls.__name__} does not publish max_ma()'
        if name in _STATED_BY_THE_BOARD:
            return
        value = fn(object.__new__(cls))
        assert isinstance(value, int) and value >= 0, f'{cls.__name__}.max_ma() -> {value!r}'

    failed = failing_cases(sorted(led_registry.registered_names()), check)
    assert not failed, failed


def test_the_four_drivers_publish_their_own_boards_ceiling():
    assert LEDBoard.max_ma(object.__new__(LEDBoard)) == FIRMWARE_LED_CH_MAX_MA == 1000
    assert SimulatedLEDBoard.max_ma(object.__new__(SimulatedLEDBoard)) == FIRMWARE_LED_CH_MAX_MA
    assert fx2driver.FX2LEDController.max_ma(object.__new__(fx2driver.FX2LEDController)) == 840
    assert NullLEDBoard().max_ma() == 0


# ---------------------------------------------------------------------------
# Capabilities asks the driver and has no parameter to forget
# ---------------------------------------------------------------------------


def _caps_with(led) -> ScopeCapabilities:
    return capabilities_of(led=led)


def test_capabilities_reports_the_connected_drivers_cap():
    assert _caps_with(object.__new__(fx2driver.FX2LEDController)).max_led_ma == 840
    assert _caps_with(object.__new__(LEDBoard)).max_led_ma == 1000
    # No board came up: there is no cap, not a cap of 0 mA.
    assert _caps_with(NullLEDBoard()).max_led_ma is None


def test_capabilities_report_no_total_for_a_board_that_limits_only_its_channels():
    """The field firmware and the Classic's peripheral limit each channel alone."""
    assert _caps_with(object.__new__(fx2driver.FX2LEDController)).max_led_total_ma is None
    assert _caps_with(object.__new__(LEDBoard)).max_led_total_ma is None
    assert _caps_with(NullLEDBoard()).max_led_total_ma is None


def test_from_drivers_has_no_led_cap_parameter():
    params = inspect.signature(ScopeCapabilities.from_drivers).parameters
    assert 'max_led_ma' not in params


def test_the_module_constant_is_gone():
    import _lumascope.modules.scope_capabilities as caps_module

    assert not hasattr(caps_module, 'LED_MAX_MA')
