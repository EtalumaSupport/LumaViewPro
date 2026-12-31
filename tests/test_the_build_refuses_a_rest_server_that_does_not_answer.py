# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The release build ships a REST server only once it has started it and been answered.

``build.ps1`` runs ``check_rest_server.py`` on the built server. A frozen
server is made only by a build, so here the check starts the same server from
source, which answers, and programs that end or never serve, which it refuses.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time

import pytest

from _lumascope.modules.path_utils import read_version
from tests.bench_results import REPO, launched_from, linked_checkout

_spec = importlib.util.spec_from_file_location(
    'check_rest_server', REPO / 'scripts' / 'appBuild' / 'config' / 'check_rest_server.py'
)
check_rest_server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_rest_server)


@pytest.mark.slow
def test_a_server_that_answers_passes_and_the_shipped_data_is_left_as_it_was(tmp_path, monkeypatch):
    folder = linked_checkout(tmp_path)
    # Its logs go beside the folder it is started from.
    monkeypatch.chdir(folder)
    monkeypatch.setenv('PYTHONPATH', launched_from(folder)['PYTHONPATH'])
    data = folder / 'data'
    before = {path: path.read_bytes() for path in data.rglob('*') if path.is_file()}

    answered = check_rest_server.answered_version([sys.executable, '-m', 'lumascope.rest'], data)

    assert answered == read_version()[0]
    assert {path: path.read_bytes() for path in data.rglob('*') if path.is_file()} == before


@pytest.fixture
def shipped_data(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'settings.json').write_text(json.dumps({'rest_api': {}}), encoding='utf-8')
    return data


def test_a_server_that_ends_is_refused_with_what_it_printed(shipped_data):
    # a stand-in by design: a build whose server cannot start, as one that
    # looks for its installation in its own folder.
    broken = [sys.executable, '-c', "import sys; sys.exit('settings.json is missing')"]

    with pytest.raises(SystemExit, match=r'(?s)exit code 1 before.*settings\.json is missing'):
        check_rest_server.answered_version(broken, shipped_data)


@pytest.mark.slow
def test_a_server_that_never_serves_is_refused_and_stopped(shipped_data, tmp_path):
    ticks = tmp_path / 'ticks'
    # a stand-in by design: a server that starts and hangs.
    hung = [
        sys.executable,
        '-c',
        'import sys, time\n'
        f'while True:\n    open({str(ticks)!r}, "a").write(".")\n    time.sleep(0.02)',
    ]

    with pytest.raises(SystemExit, match='did not answer'):
        check_rest_server.answered_version(hung, shipped_data, within_s=2.0)

    size = ticks.stat().st_size
    time.sleep(0.2)
    assert ticks.stat().st_size == size, 'the server was left running'
