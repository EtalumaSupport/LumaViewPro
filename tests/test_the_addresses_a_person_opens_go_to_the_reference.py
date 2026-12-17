# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The addresses a person opens to see the server run send a browser to the reference, ``/docs``.

A person checking that the server runs opens ``http://127.0.0.1:8000``, or
the API's address the startup line prints, ``http://127.0.0.1:8000/api/v1``;
answered ``404 not_found``, the server looked broken when it was serving.
"""

from __future__ import annotations

from starlette.testclient import TestClient

from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.app import PREFIX, build_app
from tests.settings_fixtures import complete_settings


def test_the_bare_and_the_api_address_redirect_to_the_reference(tmp_path):
    session = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    try:
        with TestClient(build_app(session)) as client:
            answers = {
                address: (client.get(address, follow_redirects=False), client.get(address))
                for address in ('/', PREFIX)
            }
    finally:
        session.shutdown()

    wrong = {
        address: (answer.status_code, answer.headers.get('location'), followed.status_code)
        for address, (answer, followed) in answers.items()
        if (answer.status_code, answer.headers.get('location')) != (307, '/docs')
        or followed.status_code != 200
        or 'swagger-ui' not in followed.text
    }
    assert not wrong, f'Not sent to the reference: {wrong}'
