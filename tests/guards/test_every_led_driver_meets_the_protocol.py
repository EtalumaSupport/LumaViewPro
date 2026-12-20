# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``LEDBoardProtocol`` is the LED drivers' contract, and nothing held one to it.

It was a type hint: it named ``connect``, ``leds_enable`` and
``leds_disable``, which nothing above the drivers calls on every board, and
left out the firmware's version, date and answer and
``supports_firmware_stim``, which the API reads on every one. ``led_on``'s
timeout had two spellings across the drivers. A driver written to it would
have come up short at its first support report.

So every LED driver the registry holds is checked here, as the motor
drivers are by ``test_every_motor_driver_meets_the_protocol``:

* against ``LEDBoardProtocol``, every member with the protocol's parameters;
* against ``TakesTextCommands`` and ``TakesLedTextCommands`` when its
  ``takes_text_commands`` is true, and with no member of either when it is
  false, since the API reads those only after that answer;
* that every public member of the LED drivers this track owns is a
  protocol's or is called outside its class, as the motor drivers' are.
"""

from _lumascope.drivers import protocols
from _lumascope.drivers.registry import led_registry
from tests.guards.test_every_motor_driver_meets_the_protocol import (
    _PUBLIC_FOR_THEIR_OWN,
    _members,
    _names_a_driver_has,
    _owned_classes,
    _shortfalls,
    members_nothing_calls,
    named_but_called,
)

_TEXT_CAPABILITIES = (protocols.TakesTextCommands, protocols.TakesLedTextCommands)


def _led_driver_classes():
    return [led_registry.get(name) for name in led_registry.registered_names()]


def test_every_led_driver_has_every_member_of_the_protocol():
    drivers = _led_driver_classes()
    assert len(drivers) >= 5, f'found only {[cls.__name__ for cls in drivers]}'
    shortfalls = [line for cls in drivers for line in _shortfalls(cls, protocols.LEDBoardProtocol)]
    assert not shortfalls, 'not an LED driver by its contract:\n  ' + '\n  '.join(shortfalls)


def test_an_led_driver_has_the_text_capabilities_whole_or_not_at_all():
    shortfalls = []
    for cls in _led_driver_classes():
        has = _names_a_driver_has(cls)
        for protocol in _TEXT_CAPABILITIES:
            if cls.takes_text_commands:
                shortfalls += _shortfalls(cls, protocol)
            elif _members(protocol) & has:
                shortfalls.append(
                    f'{cls.__name__} takes no text commands and has '
                    f'{sorted(_members(protocol) & has)}'
                )
    assert not shortfalls, 'half a capability:\n  ' + '\n  '.join(shortfalls)


_OWNED_LED_DRIVERS = (
    '_lumascope.drivers.ledboard.LEDBoard',
    '_lumascope.drivers.null_ledboard.NullLEDBoard',
    '_lumascope.drivers.el0940_ledboard.El0940LedBoard',
)


def test_every_public_member_of_an_led_driver_is_a_protocols_or_called():
    classes = _owned_classes(_OWNED_LED_DRIVERS)
    unexplained = sorted(members_nothing_calls(classes) - set(_PUBLIC_FOR_THEIR_OWN))
    assert not unexplained, (
        'public on a driver, named by no protocol and called by nothing outside its '
        f'class: delete it or make it private: {unexplained}'
    )
    stale = sorted(named_but_called(classes))
    assert not stale, f'named in _PUBLIC_FOR_THEIR_OWN and no longer uncalled: {stale}'
