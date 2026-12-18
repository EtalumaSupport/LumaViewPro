# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Each setting the Session owns has a read of its own, answering what its setter wrote.

A setting changed by its own member (``SETTINGS_WITH_A_MEMBER``) was read
only by its dotted path through ``setting``, or inside a dict on
another object, so a caller wrote it by one name and read it by another.
Each now has a named read on the Session, beside its setter.
"""

import logging
import re

import pytest
from fastapi.testclient import TestClient

from _lumascope.modules import settings_paths
from _lumascope.modules.api_surface import API, mark_of, sets_of
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    HardwareCommandRefusedError,
    ObjectiveUnknownError,
    PositionOutOfRangeError,
)
from _lumascope.modules.lumascope_api.camera import CameraAPI
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.app import build_app
from tests.ast_seams import REPO_ROOT
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings
from tests.stock_channels import LED0, LED1


def _shutdown(session):
    try:
        session.shutdown()
    except Exception:
        logging.getLogger(__name__).debug('teardown noise is not the measurement', exc_info=True)


@pytest.fixture
def session(tmp_path):
    built = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path), microscope='LS850'), simulate=True
    )
    home_sim_scope(built.scope)
    yield built
    _shutdown(built)


def test_each_read_answers_what_its_setter_wrote(session):
    # Every value differs from the shipped one, so a read of the template,
    # or of nothing, answers wrong.
    session.scope.motion.move_xy(x_um=30000)
    session.scope.motion.move_z(6000)
    writes = {
        'selected_model': (
            lambda: session.select_model('LS560'),
            lambda: session.selected_model,
            'LS560',
        ),
        'objective_id': (
            lambda: session.select_objective('10x Oly'),
            lambda: session.objective_id,
            '10x Oly',
        ),
        'labware_id': (
            lambda: session.select_labware('384 well microplate'),
            lambda: session.labware_id,
            '384 well microplate',
        ),
        'scale_bar_enabled': (
            lambda: session.set_scale_bar_enabled(True),
            lambda: session.scale_bar_enabled,
            True,
        ),
        'acceleration_limit_pct': (
            lambda: session.set_acceleration_limit_pct(40),
            lambda: session.acceleration_limit_pct,
            40,
        ),
        'channel_settings': (
            lambda: session.set_channel_settings(LED1, acquire='video', auto_gain=True),
            lambda: (
                session.channel_settings(LED1).acquire,
                session.channel_settings(LED1).auto_gain,
            ),
            ('video', True),
        ),
    }
    wrong = {}
    for name, (write, read, expected) in writes.items():
        write()
        if read() != expected:
            wrong[name] = (read(), expected)
    saved = session.save_bookmark(('X', 'Y', 'Z'))
    if session.bookmark != saved:
        wrong['bookmark'] = (session.bookmark, saved)
    assert wrong == {}, f'read, expected: {wrong}'


def test_a_channel_read_refuses_a_name_that_is_no_channel(session):
    with pytest.raises(ArgumentRefusedError) as raised:
        session.channel_settings('Purple')
    assert raised.value.reason == 'channel_unknown'


def test_the_objective_is_refused_while_the_turret_slot_is_unknown(tmp_path):
    # Every slot holds the objective, so once the turret's slot is known
    # the answer is it, whichever slot the home leaves in the light path;
    # before the home no slot is, so the read is refused, naming that.
    settings = complete_settings(live_folder=str(tmp_path), microscope='LS850T')
    settings['turret_objectives'] = dict.fromkeys(range(1, 5), '10x Oly')
    turreted = ScopeSession.create(settings, simulate=True)
    try:
        with pytest.raises(ObjectiveUnknownError) as unknown:
            _ = turreted.objective_id
        assert unknown.value.reason == 'slot_unknown'
        home_sim_scope(turreted.scope)
        assert turreted.objective_id == '10x Oly'
    finally:
        _shutdown(turreted)


def test_a_turret_slot_reads_what_was_bound_to_it(tmp_path):
    turreted = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path), microscope='LS850T'), simulate=True
    )
    try:
        turreted.assign_turret_objective(2, '10x Oly')
        assert turreted.turret_objective(2) == '10x Oly'
        assert turreted.turret_objective(3) is None
        with pytest.raises(PositionOutOfRangeError) as refused:
            turreted.turret_objective(5)
        assert (refused.value.axis, refused.value.requested) == ('T', 5)
    finally:
        _shutdown(turreted)


def test_a_turret_slot_is_refused_on_a_scope_with_no_turret(session):
    with pytest.raises(HardwareCommandRefusedError) as refused:
        session.turret_objective(1)
    assert refused.value.reason == 'axis_absent'


def test_the_turret_map_answers_what_each_slot_reads(tmp_path):
    turreted = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path), microscope='LS850T'), simulate=True
    )
    try:
        turreted.assign_turret_objective(2, '10x Oly')
        expected = {slot: turreted.turret_objective(slot) for slot in range(1, 5)}
        assert turreted.turret_objectives == expected
    finally:
        _shutdown(turreted)


def test_a_wire_client_reads_every_turret_slot_at_once(tmp_path):
    turreted = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path), microscope='LS850T'), simulate=True
    )
    try:
        turreted.assign_turret_objective(2, '10x Oly')
        with TestClient(build_app(turreted)) as client:
            answered = client.get('/api/v1/turret_objectives')
        assert answered.status_code == 200, answered.text
        # A JSON object's keys are strings: the slot numbers arrive as '1'-'4'.
        assert answered.json() == {
            str(slot): objective for slot, objective in turreted.turret_objectives.items()
        }
        assert answered.json()['2'] == '10x Oly'
    finally:
        _shutdown(turreted)


def test_the_turret_map_is_empty_on_a_scope_with_no_turret_and_the_stored_slots_are_kept(
    tmp_path,
):
    # Assignments stored under a turreted model are no turret's on this one,
    # as turret_objective refuses every slot here; the setting is untouched.
    settings = complete_settings(live_folder=str(tmp_path), microscope='LS850')
    settings['turret_objectives'] = dict.fromkeys(range(1, 5), '10x Oly')
    turretless = ScopeSession.create(settings, simulate=True)
    try:
        assert turretless.turret_objectives == {}
        assert turretless.settings['turret_objectives'] == dict.fromkeys(range(1, 5), '10x Oly')
    finally:
        _shutdown(turretless)


def test_get_setting_refuses_a_setting_with_its_own_read_and_names_it(session):
    # The table's paths, a layer's for '*': each owned setting is refused,
    # naming its read -- a setter's own, an action's from the table -- and
    # only the settings the host moves, whose writers no wire carries, are
    # answered.
    wrong = {}
    for pattern, member in settings_paths.SETTINGS_WITH_A_MEMBER.items():
        path = pattern.replace('*', LED0, 1)
        owner = ScopeSession if member.owner == 'ScopeSession' else CameraAPI
        writer = getattr(owner, member.name)
        try:
            session.setting(path)
        except ArgumentRefusedError as refused:
            answered = (refused.reason, refused.member)
        else:
            answered = 'answered'
        if mark_of(writer) != API:
            expected = 'answered'
        else:
            expected = ('has_member', member.path_of(sets_of(writer) or member.read))
        if answered != expected:
            wrong[path] = (answered, expected)
    assert wrong == {}
    # An action's setting is refused for the action's read, at the key and
    # below it, as a setter's is.
    for path, read in (
        ('bookmark', 'bookmark'),
        ('bookmark.z', 'bookmark'),
        ('objective_confirmed', 'objective_question'),
        ('binning.size', 'scope.camera.binning'),
        # Every path under a channel's block is the channel resource's, a
        # path naming no setting there among them.
        (f'{LED0}.gain_db', 'channel_settings'),
        (f'{LED0}.stim_config.frequency', 'channel_settings'),
        (f'{LED0}.bogus', 'channel_settings'),
    ):
        with pytest.raises(ArgumentRefusedError) as refused:
            session.setting(path)
        assert (refused.value.reason, refused.value.member) == ('has_member', read), path


def test_the_settings_table_names_the_read_that_answers_each_setting(session):
    # The published table, read as a caller reads it: every row's Read by
    # is what setting does with the path, answered there or refused
    # has_member for the member the row names, so no row's read is a
    # surprise refusal. A channel row is read for one channel.
    reference = (REPO_ROOT / 'docs' / 'api-reference.md').read_text(encoding='utf-8')
    rows = [line for line in reference.splitlines() if line.startswith('| <a id="setting.')]
    assert rows
    wrong = {}
    for row in rows:
        path = re.search(r'</a>`([^`]+)`', row).group(1).replace('<channel>', LED0)
        read_cell = row.rstrip(' |').rsplit(' | ', 2)[-2]
        named = re.fullmatch(r'\[`([^`]+)`\]\(#[^)]+\)', read_cell)
        try:
            session.setting(path)
        except ArgumentRefusedError as refused:
            answered = refused.member if refused.reason == 'has_member' else refused.reason
        else:
            answered = 'setting'
        if named is None or named.group(1) != answered:
            wrong[path] = (read_cell, answered)
    assert wrong == {}, f'row read cell, what setting does: {wrong}'


def test_an_unpublished_setting_has_no_row_and_is_still_stored(session):
    # Unpublished is off the reference, not out of the store: each path is
    # still a setting a new install holds, read in-process by its path.
    reference = (REPO_ROOT / 'docs' / 'api-reference.md').read_text(encoding='utf-8')
    published = {
        re.search(r'</a>`([^`]+)`', line).group(1)
        for line in reference.splitlines()
        if line.startswith('| <a id="setting.')
    }
    stored = {path for path, _ in settings_paths._leaf_paths(session.settings_snapshot)}
    on_the_table = {
        path
        for path in settings_paths.UNPUBLISHED_SETTINGS
        if path.replace('*', '<channel>') in published
    }
    unstored = {
        path
        for path in settings_paths.UNPUBLISHED_SETTINGS
        if path.replace('*', LED0) not in stored
    }
    assert (on_the_table, unstored) == (set(), set())


def test_a_wire_get_setting_of_an_owned_setting_names_its_read(session):
    with TestClient(build_app(session)) as client:
        refused = client.get('/api/v1/setting', params={'path': 'scale_bar.enabled'})
        answered = client.get('/api/v1/setting', params={'path': 'live_folder'})
    assert refused.status_code == 422
    assert (refused.json()['reason'], refused.json()['member']) == (
        'has_member',
        'scale_bar_enabled',
    )
    assert answered.status_code == 200
