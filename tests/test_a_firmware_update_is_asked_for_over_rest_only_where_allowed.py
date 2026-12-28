# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Over REST a firmware update is asked for, or withdrawn, only where the installation allows it.

The contract is ``rest_api.allow_firmware_update``, judged by the REST
server's one judge (``_lumascope.rest.served.judged``): false, as shipped,
the server refuses ``request_firmware_update`` and ``withdraw_firmware_update``
``403 not_allowed_on_this_server`` naming the key before either member runs;
true, it serves them as the session answers them (the judge's refusal of a
value that is not true or false is ``tests/test_rest_api_is_judged_by_the_server.py``'s).
A caller in the process is not affected, so the gate is the wire's alone.
A member marked with a key the server does not read refuses the app's build.

Engineering mode, which the request also needs, is turned on in-process
here: it is not the subject.
"""

import pytest
from starlette.testclient import TestClient

from _lumascope.modules.api_surface import api
from _lumascope.modules.exceptions import ConfigurationDefectError
from _lumascope.modules.lumascope_api import firmware
from _lumascope.modules.lumascope_api.firmware import needs_lvp
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.app import PREFIX, build_app
from _lumascope.rest.problems import TYPE_PREFIX
from tests.settings_fixtures import complete_settings, installation_of_its_own

_REFUSED = TYPE_PREFIX + 'not_allowed_on_this_server'
_REQUEST = {'board': 'led', 'confirmed_needs_lvp': needs_lvp(Board.LED)}


def _session(allowed: bool) -> ScopeSession:
    settings = complete_settings(
        microscope='LS850', simulator_tier='firmware', simulator_led_firmware='5.0'
    )
    settings['rest_api']['allow_firmware_update'] = allowed
    session = ScopeSession.create(
        settings, installation_path=str(installation_of_its_own()), simulate=True
    )
    session.set_engineering_mode(True)
    return session


@pytest.fixture
def shipped():
    session = _session(False)
    yield session
    session.shutdown()
    firmware.take_updates_at_start()


@pytest.mark.slow
def test_the_shipped_server_refuses_a_request_naming_the_key_and_records_nothing(shipped):
    with TestClient(build_app(shipped)) as client:
        answer = client.post(f'{PREFIX}/request_firmware_update', json=_REQUEST)

    assert answer.status_code == 403
    assert answer.json()['type'] == _REFUSED
    assert 'rest_api.allow_firmware_update' in answer.json()['detail']
    assert shipped.firmware_offer(Board.LED).waiting is None


@pytest.mark.slow
def test_the_shipped_server_refuses_a_withdrawal_and_the_request_still_waits(shipped):
    waiting = shipped.request_firmware_update(Board.LED, confirmed_needs_lvp=needs_lvp(Board.LED))

    with TestClient(build_app(shipped)) as client:
        answer = client.post(f'{PREFIX}/withdraw_firmware_update', json={'board': 'led'})

    assert answer.status_code == 403
    assert answer.json()['type'] == _REFUSED
    assert shipped.firmware_offer(Board.LED).waiting == waiting


@pytest.mark.slow
def test_where_the_installation_allows_it_a_request_is_recorded():
    session = _session(True)
    try:
        with TestClient(build_app(session)) as client:
            answer = client.post(f'{PREFIX}/request_firmware_update', json=_REQUEST)

        assert answer.status_code == 200, answer.json()
        assert session.firmware_offer(Board.LED).waiting is not None
    finally:
        session.shutdown()
        firmware.take_updates_at_start()


@pytest.mark.slow
def test_a_member_marked_with_a_key_the_server_does_not_read_refuses_the_build(
    shipped, monkeypatch
):
    @api(wire_allowed_by='allow_everything')
    def marked(self) -> None:
        """A member served by a key nobody reads.

        Raises:
            Nothing.
        """

    monkeypatch.setattr(ScopeSession, 'marked', marked, raising=False)

    with pytest.raises(ConfigurationDefectError) as refused:
        build_app(shipped)
    assert refused.value.reason == 'wire_switch_unknown'
