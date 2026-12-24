# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An LED command for hardware the scope does not have is refused, and names what is missing.

With no LED board every LED command logged one WARNING and returned the
None a successful off returns, so an L2 ``led_on`` on a board-less scope
answered as if it had lit. After ``disconnect()`` the state reads still
said the last channel was lit, the capabilities took the null board's 0 mA
as a real cap (a run was refused "Illumination must be 0-0 mA"), an LS560
asked to light channel 2 lit LED 2, and a run whose LED board was pulled
captured on, dark, to its end.

Every LED command now asks for the LED controller on the io lane, and an
on asks the model for the LED; an off whose end state already holds is
satisfied with no write. The reads answer None with no board installed,
the capabilities carry no cap and no channels, and a run is refused for
the missing LED controller before its steps are judged.
"""

from __future__ import annotations

import dataclasses
import logging

import pytest

from _lumascope.drivers.null_ledboard import NullLEDBoard
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    MissingPart,
    ProtocolRunRefusedError,
)
from _lumascope.modules.scope_parts import Part
from _lumascope.modules.lumascope_api.illumination import (
    LedReading,
    LedState,
    LedTransition,
    LedTransitionCtx,
    lit_other_than,
)
from tests.test_a_command_for_absent_motion_hardware_is_refused import (
    EVERY_MODEL,
    _protocol,
    _refused,
    _wait,
    make_session,  # noqa: F401 -- the fixture this file's tests take
)
from tests.log_capture import messages, records_of
from tests.scope_fakes import channel_reading, led_reading
from tests.test_run_refusal_contract import _build_real_protocol, _make_single_step_protocol
from tests.stock_channels import LED0, LED1, LED2


def _spy_led_writes(monkeypatch, scope) -> list:
    """Every on, off and all-off sent to the LED driver, in order."""
    sent = []
    driver = scope._led_driver
    for name in ('led_on', 'led_off', 'leds_off'):
        real = getattr(driver, name)

        def spy(*args, _name=name, _real=real, **kwargs):
            sent.append((_name, *args))
            return _real(*args, **kwargs)

        monkeypatch.setattr(driver, name, spy)
    return sent


def _remove_board(monkeypatch, scope) -> None:
    """The scope as one whose LED board never came up: the null board installed."""
    monkeypatch.setattr(scope, '_led_driver', NullLEDBoard())


def _led_lines(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.WARNING and 'led' in r.getMessage().lower()
    ]


def _preview(lit: bool) -> LedTransitionCtx:
    return LedTransitionCtx(led_address=3, illumination_ma=10.0, preview_on=lit)


# --- Board present: nothing changes but an LED the model lacks --------------------


# parametrize-justified: each model brings up its own scope and LED board
@pytest.mark.parametrize('model', EVERY_MODEL)
def test_with_its_board_an_led_lights_and_goes_dark_as_before(make_session, caplog, model):
    illumination = make_session(model).scope.illumination

    commanded = illumination.led_on('BF', 10.0)
    lit = channel_reading(illumination, 'BF')
    assert (lit.channel, lit.state, lit.illumination_ma) == ('BF', LedState.LIT, commanded)
    illumination.led_off('BF')
    assert channel_reading(illumination, 'BF').state is LedState.DARK
    illumination.led_on('BF', 10.0)
    illumination.leds_off()

    assert {r.channel: r for r in illumination.led_states}['BF'].state is LedState.DARK
    assert _led_lines(caplog) == []


_LIGHTS = {
    f'the name {LED2}': (
        lambda il: il.led_on(LED2, 10.0),
        MissingPart(Part.CHANNEL_LED, channel=LED2),
    ),
    'the address 2': (
        lambda il: il.led_on_by_address(2, 10.0),
        MissingPart(Part.LED_ADDRESS, address=2),
    ),
}


@pytest.mark.slow
@pytest.mark.parametrize('led', _LIGHTS)
def test_an_led_the_model_lacks_is_refused_by_name_and_lights_nothing(
    make_session, monkeypatch, led
):
    scope = make_session('LS560').scope
    sent = _spy_led_writes(monkeypatch, scope)
    light, part = _LIGHTS[led]

    refusal = _refused(lambda: light(scope.illumination))

    assert (refusal.reason, refusal.missing) == ('not_on_this_scope', part)
    assert sent == []
    assert led_reading(scope, 2) == LedReading(2, None, LedState.DARK, None)


@pytest.mark.slow
def test_a_restore_of_an_address_the_model_lacks_is_refused_naming_the_restore(
    make_session, monkeypatch
):
    """A light refused on the LED lane names the member called, not the lane's ``led_on``."""
    scope = make_session('LS560').scope
    sent = _spy_led_writes(monkeypatch, scope)
    snapshot = (LedReading(2, None, LedState.LIT, 10.0),)

    refusal = _refused(lambda: scope.illumination.restore_led_state(snapshot))

    assert (refusal.reason, refusal.member, refusal.missing) == (
        'not_on_this_scope',
        'restore_led_state',
        MissingPart(Part.LED_ADDRESS, address=2),
    )
    assert sent == []


_OFFS = {
    LED2: lambda il: il.led_off(LED2),
    'address 2': lambda il: il.led_off_by_address(2),
    'Lumi': lambda il: il.led_off('Lumi'),
}


@pytest.mark.parametrize(
    ('model', 'led'), [('LS560', LED2), ('LS560', 'address 2'), ('Lumi', 'Lumi')]
)
def test_an_off_of_an_led_the_model_lacks_is_silent(make_session, monkeypatch, caplog, model, led):
    scope = make_session(model).scope
    sent = _spy_led_writes(monkeypatch, scope)

    _OFFS[led](scope.illumination)

    assert sent == []
    assert _led_lines(caplog) == []


@pytest.mark.slow
def test_a_name_that_is_no_layer_and_an_address_off_the_board_are_the_requests(make_session):
    """Neither is absent hardware: no scope has a Purple layer, and an FX2 board has no address 5."""
    illumination = make_session('LS620').scope.illumination

    with pytest.raises(ArgumentRefusedError) as purple:
        illumination.led_on('Purple', 10.0)
    with pytest.raises(ArgumentRefusedError) as five:
        illumination.led_on_by_address(5, 10.0)

    assert purple.value.reason == 'channel_unknown'
    assert (five.value.reason, five.value.offered) == ('led_address_unknown', (0, 1, 2, 3))


# --- No LED board ----------------------------------------------------------------


# parametrize-justified: each model brings up its own scope and LED board
@pytest.mark.parametrize('model', EVERY_MODEL)
def test_without_its_board_a_light_is_refused_and_an_off_is_satisfied(
    make_session, monkeypatch, caplog, model
):
    scope = make_session(model).scope
    _remove_board(monkeypatch, scope)
    illumination = scope.illumination

    for light in (
        lambda: illumination.led_on('BF', 10.0),
        lambda: illumination.apply_transition(LedTransition.MANUAL_STEP, _preview(True)),
    ):
        refusal = _refused(light)
        assert (refusal.reason, refusal.missing) == ('not_connected', MissingPart(Part.LED))
        assert str(refusal) == MissingPart(Part.LED).sentence
    illumination.led_off('BF')
    illumination.leds_off()
    illumination.apply_transition(LedTransition.MANUAL_STEP, _preview(False))

    assert _led_lines(caplog) == []


def test_the_reads_answer_none_and_nothing_is_believed_lit_after_disconnect(make_session):
    session = make_session('LS850')
    illumination = session.scope.illumination
    heard = []
    illumination.add_led_listener(lambda reading: heard.append((reading.channel, reading.state)))
    illumination.led_on('BF', 10.0)

    session.shutdown()

    assert channel_reading(illumination, 'BF') is None
    assert illumination.led_states is None
    assert ('BF', LedState.DARK) in heard
    assert lit_other_than(illumination, LED1) == []


@pytest.mark.parametrize('model', ('LS850', 'LS620'))
def test_after_disconnect_a_light_says_the_scope_is_disconnected(make_session, model):
    session = make_session(model)
    session.shutdown()

    refusal = _refused(lambda: session.scope.illumination.led_on('BF', 10.0))

    assert refusal.reason == 'scope_disconnected'


@pytest.mark.parametrize('model', ('LS820', 'LS620'))
def test_go_to_step_after_disconnect_says_the_scope_is_disconnected(make_session, model):
    """The scope disconnected under an open session: a go-to-step is refused
    naming the scope. Once the session has closed it is refused as the
    session's close, as every write is."""
    session = make_session(model)
    session.scope.disconnect()
    protocol = _protocol()

    refusal = _refused(
        lambda: session.start_go_to_step(
            protocol, 0, step_list_revision=protocol.step_list_revision
        )
    )

    assert refusal.reason == 'scope_disconnected'


def test_a_shutdown_after_disconnect_logs_nothing_for_the_led(make_session, caplog):
    session = make_session('LS850')
    session.scope.disconnect()

    session.shutdown()
    session.scope.disconnect()

    assert _led_lines(caplog) == []


@pytest.mark.slow
def test_a_scope_that_came_up_without_its_board_has_no_led_cap_or_channels(make_session):
    from _lumascope.modules.scope_capabilities import ScopeCapabilities

    scope = make_session('LS620').scope

    caps = ScopeCapabilities.from_drivers(
        motion=scope._motion_driver,
        led=NullLEDBoard(),
        camera=None,
        channel_identity=scope.channel_identity,
        scope_models=scope.scope_models,
        timing_record=None,
    )

    assert (caps.max_led_ma, caps.led_addresses) == (None, None)
    assert caps.led_channels == ('BF', LED0, LED1, LED2)


def test_a_run_without_the_led_board_is_refused_for_the_led_controller(
    make_session, monkeypatch, tmp_path
):
    session = make_session('LS850')
    scope = session.scope
    _remove_board(monkeypatch, scope)
    monkeypatch.setattr(
        scope,
        'capabilities',
        dataclasses.replace(scope.capabilities, max_led_ma=None, led_addresses=None),
    )
    runner = session.protocol_runner

    with pytest.raises(ProtocolRunRefusedError) as exc:
        runner.start_single_scan(
            protocol=_protocol(),
            parent_dir=str(tmp_path),
        )

    assert exc.value.reason == 'not_connected'
    assert str(exc.value).startswith('The LED controller is not connected.')


@pytest.mark.parametrize(('preview_on', 'moves'), [(False, True), (True, False)])
def test_go_to_step_without_the_board_moves_only_when_its_preview_is_dark(
    make_session, monkeypatch, preview_on, moves
):
    session = make_session('LS820', protocol_led_on=preview_on)
    scope = session.scope
    _remove_board(monkeypatch, scope)
    before = scope.motion.get_current_position('Z')
    protocol = _protocol()

    if moves:
        session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)
        assert scope.motion.get_current_position('Z') == pytest.approx(3000.0, abs=1.0)
    else:
        refusal = _refused(
            lambda: session.start_go_to_step(
                protocol, 0, step_list_revision=protocol.step_list_revision
            )
        )
        assert (refusal.reason, refusal.missing) == ('not_connected', MissingPart(Part.LED))
        assert scope.motion.get_current_position('Z') == before


# --- A board pulled mid-run ------------------------------------------------------


def test_a_board_pulled_mid_run_ends_the_run_at_its_next_led_write(
    make_session, monkeypatch, tmp_path, caplog
):
    import _lumascope.modules.sequenced_capture_runner as runner_module

    caplog.set_level(logging.DEBUG)
    session = make_session('LS850')
    scope = session.scope
    driver = scope._led_driver
    real_on = driver.led_on

    def pulled_after_this(*args, **kwargs):
        result = real_on(*args, **kwargs)
        monkeypatch.setattr(driver, 'is_connected', lambda: False)
        return result

    monkeypatch.setattr(driver, 'led_on', pulled_after_this)
    first = {**_make_single_step_protocol().step_row(step_index=0), 'Z': 3000.0}
    second = {**first, 'Name': 'A1_second', 'Label': 'A1_second', 'channel': LED0, 'X': 12.0}
    runner = session.protocol_runner

    run = runner.start_single_scan(
        protocol=_build_real_protocol([first, second]),
        parent_dir=str(tmp_path),
    )

    assert _wait(run) == ('failed', 'hardware_disconnected')
    # The channel lit before the pull may still be lit on the board; the
    # cleanup says so rather than that it forced it dark.
    cleanup = [
        m
        for m in messages(records_of(caplog, runner_module))
        if 'Cleanup: LED end-state undecided' in m
    ]
    assert cleanup and all('could be forced dark' in m for m in cleanup), cleanup
