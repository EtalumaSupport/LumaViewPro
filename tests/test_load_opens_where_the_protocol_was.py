# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``ScopeSession.folder_to_load_protocol_from``: where a window's Load and Save As open.

The folder of the protocol the next start opens (``protocol.filepath``), so
a person loads from where they last opened or saved one; the live folder
when none is remembered, when the one remembered is the shipped template's
own default (a fresh install), or when its folder is gone. Asked in Python
and over REST, as a window and a REST client ask it.
"""

from __future__ import annotations

import pathlib
import shutil
import sys

import pytest
from fastapi.testclient import TestClient

from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.app import build_app
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings
from tests.test_labware_name_resolution import _protocol_file
from tests.test_loading_a_protocol_puts_the_scope_on_its_plate import FILE_PLATE


@pytest.fixture
def live(tmp_path):
    return tmp_path / 'live'


def _session(live, **overrides):
    return ScopeSession.create(complete_settings(live_folder=str(live), **overrides), simulate=True)


@pytest.fixture
def session(live):
    built = _session(live)
    yield built
    built.shutdown()


def test_after_a_protocol_is_opened_load_opens_its_folder(session, tmp_path):
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    session.open_protocol(_protocol_file(elsewhere, FILE_PLATE))

    with TestClient(build_app(session)) as client:
        over_rest = client.get('/api/v1/folder_to_load_protocol_from').json()['host_path']

    assert session.folder_to_load_protocol_from == elsewhere.resolve()
    assert pathlib.Path(over_rest) == elsewhere.resolve()


def test_after_new_load_opens_the_live_folder(session, live, tmp_path):
    home_sim_scope(session.scope)
    session.open_protocol(_protocol_file(tmp_path, FILE_PLATE))

    session.new_shown_protocol()

    assert session.folder_to_load_protocol_from == live.resolve()


def test_on_a_fresh_install_load_opens_the_live_folder(live):
    """A fresh install remembers the template's own default protocol, a
    folder no person chose (Eric, 2026-12-19)."""
    shipped = complete_settings()['protocol']['filepath']
    session = _session(live, protocol={'filepath': shipped})
    try:
        assert session.settings['protocol']['filepath'], 'the template remembers no protocol'
        assert session.folder_to_load_protocol_from == live.resolve()
    finally:
        session.shutdown()


def test_when_the_remembered_folder_is_gone_load_opens_the_live_folder(session, live, tmp_path):
    gone = tmp_path / 'gone'
    gone.mkdir()
    session.open_protocol(_protocol_file(gone, FILE_PLATE))

    shutil.rmtree(gone)

    assert session.folder_to_load_protocol_from == live.resolve()


@pytest.mark.skipif(sys.platform == 'win32', reason='making a link needs a privilege on Windows')
def test_a_folder_reached_through_a_link_is_answered_as_the_link(session, tmp_path):
    """The path the person chose, as the setting stores it, never the folder the link leads to."""
    (tmp_path / 'target').mkdir()
    link = tmp_path / 'link'
    link.symlink_to(tmp_path / 'target', target_is_directory=True)
    session.open_protocol(_protocol_file(link, FILE_PLATE))

    assert session.folder_to_load_protocol_from == link
