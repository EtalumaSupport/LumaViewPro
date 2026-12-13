# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The remembered protocol is forgotten only when its file is gone or cannot be read.

The GUI opened the protocol the last start left behind and decided the
remembered path's fate itself, clearing it only when no file was there: a
file that was there but could not be read kept its path, and the next start
failed on it again. ``ScopeSession.open_remembered_protocol`` owns the rule
beside the path's one writer (``_set_protocol_filepath``), on the path the
session came up with: a path with no file at it (nothing, or a
folder) is forgotten quietly, an unreadable file is forgotten and raised, and
a refusal (a plate the catalogue lacks, a malformed file, glass the turret
cannot place) keeps the path, because the file is real and what is wrong can
be put right.
"""

import logging

import pytest

from _lumascope.modules.exceptions import ProtocolNotLoadedError
import _lumascope.modules.protocol as protocol_module
from _lumascope.modules.protocol import ProtocolFormatError
from tests.test_labware_name_resolution import _protocol_file
from tests.test_loading_a_protocol_puts_the_scope_on_its_plate import _create, _shutdown


@pytest.fixture
def left_behind():
    """Bring up a session whose settings the last start left remembering a path; answer it.

    The remembered path is the stored ``protocol.filepath`` the session
    comes up with, as an installed scope's ``current.json`` holds it.
    """
    made = []

    def bring_up(path):
        made.append(_create(protocol={'filepath': str(path)}))
        return made[-1]

    yield bring_up
    for session in made:
        _shutdown(session)


def _remembered(session) -> str:
    return session.settings['protocol']['filepath']


def test_no_remembered_path_opens_nothing(left_behind):
    session = left_behind('')

    assert session.open_remembered_protocol() is None
    assert _remembered(session) == ''


@pytest.mark.parametrize('kind', ['deleted', 'a folder'])
def test_a_remembered_path_with_no_file_is_forgotten_at_info(left_behind, tmp_path, caplog, kind):
    path = tmp_path / 'protocol.tsv'
    if kind == 'a folder':
        path.mkdir()
    session = left_behind(path)

    with caplog.at_level(logging.INFO):
        assert session.open_remembered_protocol() is None

    assert _remembered(session) == ''
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_remembered_file_that_cannot_be_read_is_forgotten_and_raised(
    left_behind, tmp_path, monkeypatch
):
    path = _protocol_file(tmp_path, '6 well microplate')
    session = left_behind(path)

    # a stand-in by design: a disk that fails a read, which the simulator
    # cannot produce; the reader opens the file through its module's ``open``.
    def failing_open(*args, **kwargs):
        raise PermissionError(13, 'Permission denied')

    monkeypatch.setattr(protocol_module, 'open', failing_open, raising=False)

    with pytest.raises(ProtocolNotLoadedError):
        session.open_remembered_protocol()

    assert _remembered(session) == ''


@pytest.mark.parametrize(
    'contents',
    [None, 'not a protocol\n'],
    ids=['plate-not-in-catalog', 'malformed'],
)
def test_a_refused_remembered_file_keeps_its_path(left_behind, tmp_path, contents):
    path = _protocol_file(tmp_path, 'A plate no catalog has')
    if contents is not None:
        path.write_text(contents)
    session = left_behind(path)

    with pytest.raises(ProtocolFormatError):
        session.open_remembered_protocol()

    assert _remembered(session) == str(path)


def test_a_remembered_file_that_loads_is_opened_and_kept(left_behind, tmp_path):
    path = _protocol_file(tmp_path, '6 well microplate')
    session = left_behind(path)

    protocol = session.open_remembered_protocol()

    assert protocol is not None and protocol.labware_id == '6 well microplate'
    assert _remembered(session) == str(path)
