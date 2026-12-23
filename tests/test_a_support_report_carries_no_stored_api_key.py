# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A support report copies the data folder with every stored ``api_key`` value blanked.

A file there that an installed build reads from the build instead is named
in ``NOT_COPIED.txt``, not carried as if it were read.

The data folder's copy (``TechSupportReport._step_data_folder``, both
reports' one copier) blanks the value of every ``"api_key"`` in every
``current.json*`` -- the live file, each file set aside as rejected, a
temporary a power cut left (``path_utils.written_whole`` names it from
``current.json``) -- and keeps every other byte, on the bytes: those files
are copied because they may not parse, and a rejected one may not decode,
so support can read the corruption. A copy that fails fails the report; a
temporary the settings save moves onto ``current.json`` between the
listing and its copy is not there to copy, and is left out and named.

Driven through ``make_logs_zip``, the cheaper of the two reports that share
the copier.
"""

from __future__ import annotations

import os
import pathlib
import sys
import zipfile

import pytest

from _lumascope.modules import path_utils
from _lumascope.modules.exceptions import SupportReportNotSavedError
from tests.installation_fixtures import INSTALLATION_FILES, copy_installation_files

# A settings save's temporary, as path_utils.written_whole names it.
_LEFT_BY_A_POWER_CUT = 'current.json.0a1b2c3d.tmp'

# Each file as it sits in the data folder, and as the report must carry it.
_FILES = {
    # The live file, in the platform encoding (an accented path, cp1252),
    # with a plugin's own key beside the server's.
    'current.json': (
        b'{"live_folder": "C:\\\\Users\\\\Ren\xe9", "plugins": {"x": {"api_key": "plugin-own"}},'
        b' "rest_api": {"enabled": false, "port": 8000, "api_key": "s3cr3t"}}',
        b'{"live_folder": "C:\\\\Users\\\\Ren\xe9", "plugins": {"x": {"api_key": ""}},'
        b' "rest_api": {"enabled": false, "port": 8000, "api_key": ""}}',
    ),
    # Set aside because it did not parse: not JSON, nor decodable.
    'current.json.rejected-20261021-101500': (
        b'{"rest_api": {"api_key": "s3cr3t", "port": 8000,,, \xff\xfe',
        b'{"rest_api": {"api_key": "", "port": 8000,,, \xff\xfe',
    ),
    # A power cut mid-write: cut off inside the value, then a NUL tail.
    _LEFT_BY_A_POWER_CUT: (
        b'{\n    "rest_api": {\n        "api_key": "s3cr' + b'\x00' * 8,
        b'{\n    "rest_api": {\n        "api_key": ""',
    ),
    # Shipped null: kept as it is.
    'current.json.rejected-20261020-090000': (
        b'{"rest_api": {"api_key": null}}',
        b'{"rest_api": {"api_key": null}}',
    ),
    # Not a settings file: copied as it is.
    'notes/api_key.txt': (b'"api_key": "not a setting"', b'"api_key": "not a setting"'),
}


@pytest.fixture
def data(sim_session_on_its_own_installation):
    """The data folder of the session's installation, holding ``_FILES``."""
    folder = sim_session_on_its_own_installation.scope.installation_path / 'data'
    for name, (stored, _) in _FILES.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(stored)
    return folder


@pytest.fixture
def session(sim_session_on_its_own_installation, data):
    return sim_session_on_its_own_installation


def _copied(zip_path: pathlib.Path) -> dict[str, bytes]:
    with zipfile.ZipFile(zip_path) as z:
        return {
            name.partition('data/')[2]: z.read(name)
            for name in z.namelist()
            if '/data/' in f'/{name}' and not name.endswith('/')
        }


def test_every_stored_api_key_is_blanked_and_every_other_byte_kept(session, data, tmp_path):
    copied = _copied(session.make_logs_zip(output_dir=tmp_path / 'out').path)

    assert {name: copied.get(name) for name in _FILES} == {
        name: carried for name, (_, carried) in _FILES.items()
    }
    # Beside them, the installation's own files, each byte as it ships: an
    # installation of its own is read from its own folder.
    for name in INSTALLATION_FILES:
        assert copied[name] == (data / name).read_bytes()


def test_an_installed_builds_report_names_the_copies_it_does_not_read(
    session, data, tmp_path, monkeypatch
):
    """An installed build reads its template and catalogues from the build.

    Copies an earlier build of the version left in the data folder are not
    what ran, so the report names them as not copied instead of carrying
    them as if read; the user's files there (their settings, their plates,
    anything else they keep) are carried.
    """
    root = session.scope.installation_path
    bundle = tmp_path / 'bundle'
    (bundle / 'data').mkdir(parents=True)
    copy_installation_files(bundle / 'data')
    # a stand-in by design: an installed build is a frozen process launched
    # beside the installer's marker, which this test process is not; the
    # session's folder stands as its data folder, and a bundle holding the
    # shipped files as its build (a checkout's data/ also holds its own
    # current.json, which no build ships).
    monkeypatch.setattr(path_utils, 'installed_data_root', lambda: root)
    monkeypatch.setattr(path_utils, 'build_root', lambda: bundle)

    copied = _copied(session.make_logs_zip(output_dir=tmp_path / 'out').path)

    assert copied['current.json'] == _FILES['current.json'][1]
    assert copied['notes/api_key.txt'] == _FILES['notes/api_key.txt'][1]
    assert copied['labware.json'] == (data / 'labware.json').read_bytes()
    not_copied = copied['NOT_COPIED.txt'].decode()
    for name in set(INSTALLATION_FILES) - set(path_utils.USER_DATA_FILES):
        assert name not in copied
        assert name in not_copied, not_copied


@pytest.mark.skipif(
    sys.platform == 'win32' or os.geteuid() == 0, reason='a file its reader may not open'
)
def test_a_copy_that_fails_fails_the_report(session, data, tmp_path):
    unreadable = data / 'current.json'
    unreadable.chmod(0)
    try:
        with pytest.raises(SupportReportNotSavedError) as raised:
            session.make_logs_zip(output_dir=tmp_path / 'out')
    finally:
        unreadable.chmod(0o644)

    assert 'current.json' in str(raised.value)
    assert not list(tmp_path.rglob('*.zip'))


class _Listed:
    """Entries already read, as ``os.scandir`` hands them: an iterator and a context manager."""

    def __init__(self, entries):
        self._entries = iter(entries)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._entries)


def test_a_settings_temporary_moved_away_mid_copy_is_left_out_and_named(
    session, data, tmp_path, monkeypatch
):
    real_scandir = os.scandir

    def listed_then_saved(path='.'):
        if isinstance(path, int) or pathlib.Path(path) != data:
            return real_scandir(path)
        with real_scandir(path) as listing:
            entries = list(listing)
        if (data / _LEFT_BY_A_POWER_CUT).exists():
            # The save's move, landing between the listing and the copy.
            os.replace(data / _LEFT_BY_A_POWER_CUT, data / 'current.json')
        return _Listed(entries)

    # a stand-in by design: times the settings save's os.replace into the
    # copier's walk, a window no simulated scope can be timed to hit.
    monkeypatch.setattr(os, 'scandir', listed_then_saved)
    copied = _copied(session.make_logs_zip(output_dir=tmp_path / 'out').path)

    assert _LEFT_BY_A_POWER_CUT not in copied
    # What the move put in place, blanked.
    assert copied['current.json'] == _FILES[_LEFT_BY_A_POWER_CUT][1]
    assert _LEFT_BY_A_POWER_CUT.encode() in copied['NOT_COPIED.txt']
