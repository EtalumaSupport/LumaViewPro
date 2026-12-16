# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The server's bare address, ``/``, sends a browser to the interactive reference, ``/docs``.

A person checking that the server runs opens ``http://127.0.0.1:8000`` first;
answered ``404 not_found``, the server looked broken when it was serving.
"""

from __future__ import annotations

from starlette.testclient import TestClient

from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.app import build_app
from tests.settings_fixtures import complete_settings


def test_the_bare_address_redirects_to_the_reference(tmp_path):
    session = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    try:
        with TestClient(build_app(session)) as client:
            answer = client.get('/', follow_redirects=False)
            followed = client.get('/')
    finally:
        session.shutdown()

    assert answer.status_code == 307
    assert answer.headers['location'] == '/docs'
    assert followed.status_code == 200
    assert 'swagger-ui' in followed.text
