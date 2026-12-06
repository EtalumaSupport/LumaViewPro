# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A path the API hands a caller is a ``pathlib.Path``, as every other is.

Two published members answered a path as text: the installation's user
configuration file (``ScopeSession.user_settings_file``) and the folder
the startup reading read the free space of (``HostReading.live_folder``).
A caller that joined either with ``/`` or read ``.parent`` met a ``str``
where every other path the API answers is a ``Path``, and on the wire
the reading's folder was a bare string where every path is a
``{"name", "host_path"}`` object.
"""

from __future__ import annotations

import pathlib

from fastapi.testclient import TestClient

from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.app import build_app
from tests.settings_fixtures import complete_settings


def test_the_user_settings_file_is_a_path(tmp_path):
    answer = ScopeSession.user_settings_file(tmp_path)

    assert isinstance(answer, pathlib.Path), type(answer)
    assert answer == tmp_path / 'data' / 'current.json'


def test_the_startup_readings_folder_is_a_path_and_crosses_the_wire_as_one(tmp_path):
    session = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    try:
        session.run_application_session(disable_homing=True)
        reading = session.host_reading

        assert isinstance(reading.live_folder, pathlib.Path), type(reading.live_folder)
        assert reading.live_folder == tmp_path
        with TestClient(build_app(session)) as client:
            wire = client.get('/api/v1/host_reading').json()
        assert wire['live_folder'] == {'name': '.', 'host_path': str(tmp_path)}, wire
    finally:
        session.shutdown()
