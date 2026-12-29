# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""One request asks for every board's firmware update, or for none.

The contract is ``ScopeSession.request_firmware_updates``: every board named
is judged as a request for it alone is, and only then is each recorded, so
one board's refusal leaves no board recorded. It names the boards by the
version each one's offer states, so a board no update is for, and a call
naming none, are refused. Over REST it is served only where the installation
allows a firmware update, by a switch of its own route.

What one board's request is refused for is
``tests/test_a_firmware_update_is_offered_and_asked_for_through_the_session.py``'s
and the motor board's file's.
"""

import contextlib

import pytest
from starlette.testclient import TestClient

from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    ControlSessionRefusedError,
    FirmwareUpdateRefusedError,
    HardwareCommandRefusedError,
)
from _lumascope.modules.lumascope_api.firmware import needs_lvp
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.app import PREFIX, build_app
from tests.settings_fixtures import complete_settings, installation_of_its_own

pytestmark = pytest.mark.firmware_tier

_BOTH = {Board.LED: needs_lvp(Board.LED), Board.MOTOR: needs_lvp(Board.MOTOR)}


@contextlib.contextmanager
def _session(*, allowed_over_rest=False):
    """A scope whose two boards are each on a port, in engineering mode."""
    settings = complete_settings(
        microscope='LS850',
        simulator_tier='firmware',
        simulator_firmware='5.0',
        simulator_led_firmware='5.0',
    )
    settings['rest_api']['allow_firmware_update'] = allowed_over_rest
    built = ScopeSession.create(
        settings, installation_path=str(installation_of_its_own()), simulate=True
    )
    try:
        built.set_engineering_mode(True)
        yield built
    finally:
        built.shutdown()


@pytest.fixture
def session():
    with _session() as built:
        yield built


def _waiting(session):
    return {board: session.scope.firmware.waiting_request(board) for board in _BOTH}


_NONE_WAITS = dict.fromkeys(_BOTH)


def test_every_board_named_is_recorded_and_answered(session):
    asked = session.request_firmware_updates(_BOTH)

    assert asked == _waiting(session)
    assert {board: request.build for board, request in asked.items()} == {
        board: session.firmware_offer(board).package_build for board in _BOTH
    }


def test_a_refusal_of_either_board_records_neither(session):
    session.scope.simulation.unplug(Board.LED)
    # The board finds its cable pulled at its next command.
    session.scope.illumination.leds_off()

    # The motor board first: judged and let through before the LED board's refusal.
    for named in (_BOTH, dict(reversed(_BOTH.items()))):
        with pytest.raises(FirmwareUpdateRefusedError) as refused:
            session.request_firmware_updates(named)

        assert (refused.value.reason, refused.value.board) == ('board_absent', Board.LED)
        assert _waiting(session) == _NONE_WAITS


def test_a_board_whose_version_is_not_confirmed_is_refused_and_neither_recorded(session):
    with pytest.raises(FirmwareUpdateRefusedError) as refused:
        session.request_firmware_updates({**_BOTH, Board.MOTOR: '4.0.0'})

    assert (refused.value.reason, refused.value.board) == (
        'needs_lvp_not_confirmed',
        Board.MOTOR,
    )
    assert _waiting(session) == _NONE_WAITS


def test_a_call_naming_no_board_or_one_no_update_is_for_is_refused(session):
    with pytest.raises(ArgumentRefusedError) as nothing:
        session.request_firmware_updates({})
    with pytest.raises(ArgumentRefusedError) as another:
        session.request_firmware_updates({**_BOTH, Board.CAMERA: '4.1.0'})

    assert nothing.value.reason == 'missing_key'
    assert (another.value.reason, another.value.offered) == ('not_offered', ('led', 'motor'))
    assert _waiting(session) == _NONE_WAITS


def test_it_is_refused_outside_engineering_mode_and_while_another_holds_the_scope(session):
    with session.diagnostic_claim(), pytest.raises(HardwareCommandRefusedError) as held:
        session.request_firmware_updates(_BOTH)
    session.set_engineering_mode(False)
    with pytest.raises(FirmwareUpdateRefusedError) as unreleased:
        session.request_firmware_updates(_BOTH)
    session.take_control('another client')
    with pytest.raises(ControlSessionRefusedError) as controlled:
        session.request_firmware_updates(_BOTH)

    assert held.value.reason == 'scope_held'
    assert unreleased.value.reason == 'not_released'
    assert controlled.value.reason == 'control_session_held'
    assert _waiting(session) == _NONE_WAITS


def _asked_over_rest(session):
    asked = {'confirmed_needs_lvp': {str(board): version for board, version in _BOTH.items()}}
    with TestClient(build_app(session)) as client:
        return client.post(f'{PREFIX}/request_firmware_updates', json=asked)


def test_the_shipped_server_refuses_it_by_the_route_itself(session):
    answer = _asked_over_rest(session)

    assert answer.status_code == 403
    assert 'rest_api.allow_firmware_update' in answer.json()['detail']
    assert _waiting(session) == _NONE_WAITS


def test_where_the_installation_allows_it_every_board_is_asked_for_over_rest():
    with _session(allowed_over_rest=True) as session:
        answer = _asked_over_rest(session)
        waiting = _waiting(session)

    assert answer.status_code == 200, answer.json()
    assert {board: request['build'] for board, request in answer.json().items()} == {
        str(board): request.build for board, request in waiting.items()
    }
