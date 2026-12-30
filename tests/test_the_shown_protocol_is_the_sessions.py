# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The protocol the person has open is the Session's, and so is the next start's file.

``ScopeSession.shown_protocol`` is the one store of the protocol the window
shows: bring-up makes it an empty protocol, ``open_protocol``,
``new_shown_protocol`` and ``open_remembered_protocol`` replace it, and a
``save_protocol`` of it makes its file the one the next start opens
(``protocol.filepath``), where a save of any other protocol leaves that
file. No GUI writes the path: each GUI copied "is this the shown protocol"
and "New forgets the file" before, and a customer's GUI would have copied
them again.
"""

import pytest

from _lumascope.modules.acquire_mode import AcquireMode
from _lumascope.modules.exceptions import CameraSettingFailedError, ProtocolRunRefusedError
from tests.scope_fakes import home_sim_scope
from tests.test_loading_a_protocol_puts_the_scope_on_its_plate import _create, _shutdown

OTHER_PLATE = '6 well microplate'


@pytest.fixture
def session():
    built = _create()
    # Homed, so New's steps know their Z; and a channel that acquires: New
    # builds its steps, and a save writes its Layer Settings, which a load
    # then puts on the camera.
    home_sim_scope(built.scope)
    built.set_channel_settings('BF', acquire=AcquireMode.IMAGE)
    yield built
    _shutdown(built)


def _remembered(session) -> str:
    return session.settings['protocol']['filepath']


def _saved_on(session, plate, path):
    """A protocol file on ``plate``, written by a save of a protocol that is not the shown one.

    BF's gain is changed after the save, so a load of the file writes the
    saved gain to the camera.
    """
    protocol = session.create_empty_protocol()
    session.set_protocol_labware(protocol, plate)
    gain = session.settings['BF']['gain_db']
    session.save_protocol(protocol, path)
    session.set_channel_settings('BF', gain_db=gain + 1.0)
    return path


def test_after_bring_up_the_shown_protocol_is_an_empty_one_on_the_scopes_plate(session):
    shown = session.shown_protocol

    assert shown.num_steps == 0
    assert shown.labware_id == session.settings['protocol']['labware']


def test_a_save_of_the_shown_protocol_makes_its_file_the_next_starts(session, tmp_path):
    path = tmp_path / 'mine.tsv'

    session.save_protocol(session.shown_protocol, path)

    assert _remembered(session) == str(path)


def test_a_save_of_another_protocol_leaves_the_next_starts_file(session, tmp_path):
    # A script's scratch save, or the protocol a Save As was opened for
    # before a New replaced it on the window.
    session.save_protocol(session.shown_protocol, tmp_path / 'mine.tsv')
    other = session.create_empty_protocol()

    session.save_protocol(other, tmp_path / 'scratch.tsv')

    assert _remembered(session) == str(tmp_path / 'mine.tsv')
    assert session.shown_protocol is not other


def test_a_load_makes_the_protocol_shown_and_its_file_the_next_starts(session, tmp_path):
    path = _saved_on(session, OTHER_PLATE, tmp_path / 'plate.tsv')

    opened = session.open_protocol(path)

    assert session.shown_protocol is opened
    assert _remembered(session) == str(path)


def test_a_new_makes_its_protocol_shown_and_forgets_the_file(session, tmp_path):
    session.save_protocol(session.shown_protocol, tmp_path / 'mine.tsv')

    built = session.new_shown_protocol()

    assert session.shown_protocol is built
    assert _remembered(session) == ''


def test_a_refused_new_leaves_the_shown_protocol_and_the_file(session, tmp_path):
    session.save_protocol(session.shown_protocol, tmp_path / 'mine.tsv')
    shown = session.shown_protocol
    session.set_channel_settings('BF', acquire=None)

    with pytest.raises(ProtocolRunRefusedError) as refused:
        session.new_shown_protocol()

    assert refused.value.reason == 'no_acquiring_channel'
    assert session.shown_protocol is shown
    assert _remembered(session) == str(tmp_path / 'mine.tsv')


def test_a_protocol_built_by_new_protocol_is_not_shown_and_leaves_the_file(session, tmp_path):
    session.save_protocol(session.shown_protocol, tmp_path / 'mine.tsv')
    shown = session.shown_protocol

    session.new_protocol()

    assert session.shown_protocol is shown
    assert _remembered(session) == str(tmp_path / 'mine.tsv')


def test_a_refused_load_leaves_the_shown_protocol_and_the_file(session, tmp_path):
    session.save_protocol(session.shown_protocol, tmp_path / 'mine.tsv')
    shown = session.shown_protocol
    path = _saved_on(session, OTHER_PLATE, tmp_path / 'plate.tsv')
    session.scope.simulation.refuse_camera_write('gain', 'raise', count=10)
    session.scope.simulation.refuse_camera_write('exposure', 'raise', count=10)

    with pytest.raises(CameraSettingFailedError):
        session.open_protocol(path)

    assert session.shown_protocol is shown
    assert _remembered(session) == str(tmp_path / 'mine.tsv')


def test_a_start_up_open_refused_after_the_plate_moved_shows_an_empty_protocol_on_that_plate(
    session, tmp_path
):
    # Remembered by a load, then the scope put back on its own plate: the
    # start-up open moves it to the file's plate before the channel write
    # it then refuses, and the scope stays there.
    path = _saved_on(session, OTHER_PLATE, tmp_path / 'plate.tsv')
    session.open_protocol(path)
    session.select_labware('96 well microplate')
    session.set_channel_settings('BF', gain_db=session.settings['BF']['gain_db'] + 1.0)
    before = session.shown_protocol
    session.scope.simulation.refuse_camera_write('gain', 'raise', count=10)
    session.scope.simulation.refuse_camera_write('exposure', 'raise', count=10)

    with pytest.raises(CameraSettingFailedError):
        session.open_remembered_protocol()

    shown = session.shown_protocol
    assert shown is not before
    assert shown.num_steps == 0
    assert shown.labware_id == OTHER_PLATE
    assert _remembered(session) == str(path)
