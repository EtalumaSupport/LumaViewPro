# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``python -m lumascope.rest --installation FOLDER`` runs on that folder's ``data/``, as ``ScopeSession.create`` does.

Before, the server always ran on its own installation's files, so a
simulated server, or a client's example run against one, wrote into the
user's settings and capture folder. A folder that holds no installation is
refused naming the file it lacks, and the server exits 1.
"""

from __future__ import annotations

import json
import threading

import pytest
import uvicorn

from tests.settings_fixtures import complete_settings, installation_of_its_own


def test_a_simulated_server_saves_nothing_into_the_folders_settings(
    monkeypatch, a_host_in_this_process
):
    """A simulated server reads the folder's ``current.json`` and never writes it.

    That file is the one a real start from the folder reads, so a setting
    changed on the simulator would otherwise come up on the instrument.
    """
    import _lumascope.rest.server
    from _lumascope.rest.app import build_app
    from _lumascope.rest.headless import main
    from _lumascope.rest.server import Server

    root = installation_of_its_own()
    settings_file = root / 'data' / 'current.json'
    settings_file.write_text(json.dumps(complete_settings(lvp_lock_port=0, jpg_quality=95)))
    before = settings_file.read_bytes()
    served = []
    in_effect = []

    def serve_write_and_close(session, *, shut_down):
        # The real server, on a port of its own; once it serves, a setting
        # is written and the host's own close ends it.
        app = build_app(session)
        server = Server(
            uvicorn.Config(app, host='127.0.0.1', port=0, log_level='warning'),
            session,
            app.state.closing,
            shut_down=shut_down,
        )

        def write_then_close():
            while not server.serving:
                threading.Event().wait(0.01)
            in_effect.append(session.setting('jpg_quality'))
            session.set_setting('jpg_quality', 80)
            in_effect.append(session.setting('jpg_quality'))
            server.close()

        threading.Thread(target=write_then_close, daemon=True).start()
        served.append(session)
        return server

    monkeypatch.setattr(_lumascope.rest.server, 'build_server', serve_write_and_close)

    try:
        exited = main(['--simulate', '--installation', str(root)])
    finally:
        for session in served:
            session.shutdown()

    assert exited == 0
    # It ran on the folder's settings, and the write was taken.
    assert in_effect == [95, 80]
    assert settings_file.read_bytes() == before


def test_the_server_reads_the_settings_of_the_folder_it_is_given(capsys, a_host_in_this_process):
    from _lumascope.rest.headless import main

    root = installation_of_its_own()
    current = complete_settings()
    # A port no server can take, written only in this folder's settings.
    current.update(lvp_lock_port=0, rest_api={**current['rest_api'], 'port': 70000})
    (root / 'data' / 'current.json').write_text(json.dumps(current))

    exited = main(['--simulate', '--installation', str(root)])

    said = capsys.readouterr()
    assert exited == 1
    assert 'rest_api.port' in said.err
    assert 'REST server:' not in said.out


def test_help_names_the_program_that_was_started(capsys):
    # An installation has no Python, so its own server's help cannot say
    # `python -m lumascope.rest`.
    from _lumascope.rest.headless import main

    with pytest.raises(SystemExit) as ended:
        main(['--help'], program='lumaviewpro_server')

    assert ended.value.code == 0
    said = capsys.readouterr().out
    assert said.startswith('usage: lumaviewpro_server ')
    assert 'python -m' not in said


def test_a_folder_with_no_installation_is_refused_and_the_server_exits_1(
    tmp_path, capsys, a_host_in_this_process
):
    from _lumascope.rest.headless import main

    exited = main(['--simulate', '--installation', str(tmp_path)])

    said = capsys.readouterr()
    assert exited == 1
    assert 'settings.json' in said.err
    assert 'REST server:' not in said.out
