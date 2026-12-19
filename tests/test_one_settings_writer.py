# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``set_setting(path, value)`` is the one write to the live settings.

It writes one setting, named by its dotted path, under the lock -- or it
refuses, naming why, and writes nothing: the path is not a setting, names a
block, belongs to a Session member, is set only by the installation, or the
value is the wrong kind or out of the setting's range. A REST caller, a script and the GUI all reach the same
checks, because they all reach the same member. Its read by path,
``setting``, refuses a path that names no setting.
"""

import copy
import math
import os
import re
import sys
import threading

import pytest

from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    CameraSettingFailedError,
    HardwareCommandRefusedError,
    Limits,
    Refusal,
    SettingRefusedError,
)
from _lumascope.modules import settings_paths
from _lumascope.modules.coord_transformations import PlateLocation
from _lumascope.modules.lumascope_api.camera import CameraAPI
from _lumascope.modules.scope_session import ScopeSession
from tests.installation_fixtures import copy_installation_files
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings
from tests.stock_channels import LED0


@pytest.fixture(scope='module')
def session(tmp_path_factory):
    s = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path_factory.mktemp('live'))), simulate=True
    )
    yield s
    s.shutdown()


def test_a_nested_setting_is_written(session):
    session.set_setting('video.max_fps', 25)
    assert session.settings['video']['max_fps'] == 25
    session.set_channel_settings(LED0, frames_summed=3)
    assert session.settings[LED0]['frames_summed'] == 3


def test_a_leaf_with_no_shipped_value_takes_the_kind_it_holds_when_set(session):
    # The template ships a channel's colour override as null ("none"): a
    # colour is its value.
    session.set_channel_settings(LED0, display_color='#ff00ff')
    assert session.settings[LED0]['display_color'] == '#ff00ff'


@pytest.mark.parametrize(
    ('path', 'value', 'reason'),
    [
        ('no_such_setting', 1, 'not_a_setting'),
        ('video.no_such_limit', 1, 'not_a_setting'),
        ('video', {'max_fps': 1}, 'block'),
        # A number setting given anything but a finite number, as an
        # argument is refused for it.
        ('video.max_fps', '30', 'not_a_number'),
        ('video.max_fps', True, 'not_a_number'),
        ('zstack.range_um', [1], 'not_a_number'),
        ('zstack.range_um', '5', 'not_a_number'),
        # Another kind of setting given a value of another kind.
        ('show_tooltips', 1, 'wrong_kind'),
        ('zstack.step_size_um', -1, 'out_of_range'),
        # NaN and an infinity are not numbers to the writer, ranged or not:
        # every range compares, and a comparison with NaN passes.
        ('zstack.range_um', math.nan, 'not_a_number'),
        ('zstack.range_um', math.inf, 'not_a_number'),
        ('video.max_fps', 201, 'out_of_range'),
        ('live_view_fps', 61, 'out_of_range'),
        # Whole seconds, 1 to 10: none is outside the range; a fraction, and
        # a whole number held as a float, are the wrong kind of number.
        ('capture_shown_s', 0, 'out_of_range'),
        ('capture_shown_s', 11, 'out_of_range'),
        ('capture_shown_s', 2.5, 'wrong_kind'),
        ('capture_shown_s', 2.0, 'wrong_kind'),
        ('video.max_duration_s', 0, 'out_of_range'),
        ('tiling_overlap_pct', 75.0, 'out_of_range'),
        ('image_output_format.live', 'BMP', 'not_offered'),
        # A format of the set the live selector does not offer.
        ('image_output_format.live', 'OME-TIFF Hyperstack', 'not_offered'),
        # A second channel order every 4.0 beta stored; the drawers' is the one.
        ('step_channel_order', ['BF'], 'not_a_setting'),
        # The recording format's yes or no, retired: video_recording_format
        # is the choice.
        ('video_as_frames', True, 'not_a_setting'),
        ('video_recording_format', 'avi', 'not_offered'),
        # A closed set judged in its own way: the log level's names, in any case.
        ('logging.default.level', 'LOUD', 'not_offered'),
    ],
)
def test_a_refused_write_names_why_and_writes_nothing(session, path, value, reason):
    before = session.settings_snapshot
    with pytest.raises(SettingRefusedError) as refused:
        session.set_setting(path, value)
    assert refused.value.reason == reason
    assert refused.value.path == path
    assert session.settings_snapshot == before


def test_how_long_a_capture_is_shown_is_stored_at_each_end_of_its_range(session):
    stored = []
    for seconds in (1, 10):
        session.set_setting('capture_shown_s', seconds)
        stored.append(session.setting('capture_shown_s'))
    assert stored == [1, 10]


# A session member is named by its name, and its words say ``ScopeSession.``;
# a camera member is named by where a caller reaches it, ``scope.camera.``.
@pytest.mark.parametrize(
    ('path', 'owner', 'member', 'words', 'reason'),
    [
        ('microscope', ScopeSession, 'select_model', 'ScopeSession.select_model', 'has_member'),
        # An in-process member: only the host moves the live folder, which
        # confines every path a wire caller sends. A member not published
        # is named to nobody (tests/guards/
        # test_a_settings_refusal_names_only_a_published_member.py).
        (
            'live_folder',
            ScopeSession,
            'set_live_folder',
            'ScopeSession.set_live_folder',
            'host_only',
        ),
        (
            'objective_id',
            ScopeSession,
            'start_select_objective',
            'ScopeSession.start_select_objective',
            'has_member',
        ),
        (
            'turret_objectives.1',
            ScopeSession,
            'assign_turret_objective',
            'ScopeSession.assign_turret_objective',
            'has_member',
        ),
        (
            'protocol.labware',
            ScopeSession,
            'select_labware',
            'ScopeSession.select_labware',
            'has_member',
        ),
        (
            'image_mode',
            CameraAPI,
            'scope.camera.set_image_mode',
            'scope.camera.set_image_mode',
            'has_member',
        ),
        (
            'binning.size',
            CameraAPI,
            'scope.camera.set_binning',
            'scope.camera.set_binning',
            'has_member',
        ),
        (
            'frame.width',
            CameraAPI,
            'scope.camera.set_frame_size',
            'scope.camera.set_frame_size',
            'has_member',
        ),
        # Every setting of a channel, at its block and below it.
        (
            LED0,
            ScopeSession,
            'set_channel_settings',
            'ScopeSession.set_channel_settings',
            'has_member',
        ),
        (
            f'{LED0}.acquire',
            ScopeSession,
            'set_channel_settings',
            'ScopeSession.set_channel_settings',
            'has_member',
        ),
        (
            f'{LED0}.stim_frequency_hz',
            ScopeSession,
            'set_channel_settings',
            'ScopeSession.set_channel_settings',
            'has_member',
        ),
    ],
)
def test_a_setting_with_a_member_is_refused_naming_it(session, path, owner, member, words, reason):
    with pytest.raises(
        SettingRefusedError, match=f'it is changed by {re.escape(words)}'
    ) as refused:
        session.set_setting(path, None)
    assert refused.value.reason == reason
    assert refused.value.member == member
    # The name it gives is a member a caller can call, on the class that owns it.
    assert callable(getattr(owner, member.rpartition('.')[2]))


@pytest.mark.parametrize(
    ('path', 'value'),
    [
        ('rest_api.enabled', True),
        ('rest_api.port', 9000),
        ('mode', 'engineering'),
        ('lvp_lock_port', 1),
        ('profile_trace_output_dir', '/elsewhere'),
        ('debug_mode', True),
        ('profile_trace_enabled', True),
        ('memory_profile_enabled', True),
        ('memory_profile_interval_s', 1),
        ('profiling.handle_trace_enabled', True),
        ('profiling.open_files_enabled', True),
        ('profiling.metrics_interval_s', 5.0),
    ],
)
def test_a_setting_only_the_installation_sets_is_refused(session, path, value):
    before = session.settings_snapshot
    with pytest.raises(SettingRefusedError, match="installation's settings file") as refused:
        session.set_setting(path, value)
    assert refused.value.reason == 'installation_only'
    assert refused.value.path == path
    assert session.settings_snapshot == before


def test_a_live_folder_no_file_system_can_name_is_refused(session):
    before = session.settings_snapshot
    with pytest.raises(SettingRefusedError) as refused:
        session.set_live_folder('/no/such\x00place')
    assert refused.value.reason == 'wrong_kind'
    assert refused.value.path == 'live_folder'
    assert session.settings_snapshot == before


def test_a_live_folder_under_a_file_is_refused_and_the_old_one_stays(session, tmp_path):
    # Told at the write, not at the first capture into it.
    blocker = tmp_path / 'a_file'
    blocker.write_text('')
    before = session.settings_snapshot
    with pytest.raises(SettingRefusedError) as refused:
        session.set_live_folder(str(blocker / 'captures'))
    assert (refused.value.reason, refused.value.path) == (
        'capture_location_unusable',
        'live_folder',
    )
    assert str(blocker / 'captures') in str(refused.value)
    assert session.settings_snapshot == before


@pytest.mark.skipif(
    sys.platform == 'win32' or os.geteuid() == 0,
    reason='a directory mode binds neither on Windows nor for root',
)
def test_a_live_folder_the_os_will_not_create_is_refused(session, tmp_path):
    # Any reason the folder cannot be made, not only a file in the way.
    locked = tmp_path / 'locked'
    locked.mkdir()
    locked.chmod(0o500)
    try:
        before = session.settings_snapshot
        with pytest.raises(SettingRefusedError) as refused:
            session.set_live_folder(str(locked / 'captures'))
        assert (refused.value.reason, refused.value.path) == (
            'capture_location_unusable',
            'live_folder',
        )
        assert session.settings_snapshot == before
    finally:
        locked.chmod(0o700)


def test_a_protocol_schedule_no_protocol_can_run_is_refused(session):
    # The protocol's own range, refused in the writer's one vocabulary.
    before = session.settings['protocol']['period_minutes']
    with pytest.raises(SettingRefusedError) as refused:
        session.set_setting('protocol.period_minutes', 0.001)
    assert (refused.value.reason, refused.value.path) == ('out_of_range', 'protocol.period_minutes')
    assert session.settings['protocol']['period_minutes'] == before


def test_a_refusal_whose_judge_says_no_numbers_says_what_the_setting_takes(session):
    # Another owner's judge, and a rule with logic of its own: neither row
    # carries numbers, so each says what it takes, and its refusal says it.
    with pytest.raises(SettingRefusedError) as judged:
        session.set_setting('protocol.period_minutes', 0.001)
    with pytest.raises(SettingRefusedError) as ruled:
        session.set_setting('logging.default.level', 'LOUD')
    assert judged.value.takes == '0 (one scan) or at least 1/60 (one second)'
    assert ruled.value.takes.startswith('a log level, in any case: ')
    assert 'DEBUG' in ruled.value.takes.split(': ')[1].split(', ')


def test_a_fraction_where_a_whole_number_is_held_says_the_range_it_must_be_in(session):
    # The wrong kind of number, never judged by its value, but told the
    # range a whole number must be in, as a field and in words.
    with pytest.raises(SettingRefusedError) as refused:
        session.set_setting('jpg_quality', 50.0)
    low, high = settings_paths.JPG_QUALITY_RANGE
    assert (refused.value.reason, refused.value.limits) == ('wrong_kind', Limits(low, high))
    assert refused.value.takes == f'a whole number between {low} and {high}'


def test_a_count_below_its_range_is_refused_naming_the_range():
    # A count is judged whole first, then by its range, whose ends the
    # refusal names: a pulse count of 0 is below 1 to 300, not merely
    # below 1. Read as a protocol step's values are; no member writes it.
    low, high = settings_paths.STIM_PULSE_COUNT_RANGE
    (below,) = settings_paths.refused_channel_values(LED0, {'stim_pulse_count': low - 1})
    assert (below.reason, below.limits) == ('out_of_range', Limits(low, high))
    (fraction,) = settings_paths.refused_channel_values(LED0, {'stim_pulse_count': 1.5})
    assert (fraction.reason, fraction.limits) == ('wrong_kind', Limits(low, high))


def test_a_log_level_is_taken_in_any_case(session):
    session.set_setting('logging.default.level', 'debug')
    assert session.setting('logging.default.level') == 'debug'


def test_a_minimum_gain_left_above_the_maximum_is_refused_at_the_arm_and_not_stored(tmp_path):
    # Each bound is written alone, so the pair is judged where auto-gain is
    # armed with it: the shown layer's arm, here, before the store.
    s = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    try:
        layer = s.shown_channel.channel
        s.set_channel_settings(layer, auto_gain=True)
        earlier = s.setting('auto_gain.min_gain_db')
        with pytest.raises(ArgumentRefusedError) as refused:
            s.set_setting('auto_gain.min_gain_db', 30.0)
        assert refused.value.reason == 'gain_range_inverted'
        assert s.setting('auto_gain.min_gain_db') == earlier
    finally:
        s.shutdown()


def test_the_sessions_own_model_write_is_not_refused(session):
    # select_model writes the setting the writer refuses to everyone else.
    model = session.scope.channel_identity.model
    session.select_model(model)
    assert session.settings['microscope'] == model


def test_a_snapshot_never_sees_a_write_half_done(session):
    stop = threading.Event()
    torn = []

    def write():
        while not stop.is_set():
            session.set_setting('video.max_fps', 10)
            session.set_setting('video.max_fps', 20)

    writer = threading.Thread(target=write)
    writer.start()
    try:
        for _ in range(200):
            value = session.settings_snapshot['video']['max_fps']
            if value not in (10, 20, 25, 0):
                torn.append(value)
    finally:
        stop.set()
        writer.join()
    assert torn == []


def test_a_write_into_the_live_settings_raises_at_any_depth_and_changes_nothing(tmp_path):
    """The live settings a host reads are read-only: a write through them,
    which would skip the range, the not-a-setting refusal and a held control
    session, raises, and neither the store nor a still sees it."""
    session = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path), BF={'gain_db': 3.0, 'auto_gain': False}),
        simulate=True,
    )
    try:
        home_sim_scope(session.scope)
        live = session.settings
        writes = {
            'a leaf': lambda: live['BF'].__setitem__('gain_db', 5.0),
            'a delete': lambda: live['BF'].__delitem__('sum'),
            'a list': lambda: live['rest_api']['allowed_clients'].append('10.0.0.9'),
            'a block': lambda: live.__setitem__('BF', {}),
        }
        let_through = []
        for name, write in writes.items():
            try:
                write()
            except (TypeError, AttributeError):
                continue
            let_through.append(name)

        assert let_through == []
        assert session.channel_settings('BF').gain_db == 3.0
        assert session.settings['rest_api']['allowed_clients'] == []
        assert session.capture_still('BF').record.gain_db == 3.0
    finally:
        session.shutdown()


def test_a_copy_of_the_live_settings_is_a_plain_dict_its_holder_may_edit(session):
    session.set_channel_settings(LED0, frames_summed=2)

    copied = copy.deepcopy(session.settings[LED0])
    copied['frames_summed'] = 7

    assert type(copied) is dict
    assert session.channel_settings(LED0).frames_summed == 2


def test_a_write_into_a_channel_config_changes_no_setting(session):
    session.set_channel_settings('BF', video_duration_s=5)

    configs = session.get_channel_configs(['BF'])
    configs['BF']['video_duration_s'] = 999

    assert session.channel_settings('BF').video_duration_s == 5


@pytest.mark.parametrize('path', ['bogus', 'video.bogus', 'video.max_fps.deeper', ''])
def test_a_read_of_a_path_that_names_no_setting_is_refused_naming_it(session, path):
    with pytest.raises(ArgumentRefusedError) as refused:
        session.setting(path)
    assert (refused.value.reason, refused.value.argument, refused.value.value) == (
        'not_a_setting',
        'path',
        path,
    )


def test_a_relative_live_folder_is_stored_absolute_and_created(tmp_path):
    # The load rule, wherever the value enters: relative means the installation's.
    data = tmp_path / 'data'
    data.mkdir()
    copy_installation_files(data)
    s = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path / 'live')),
        installation_path=str(tmp_path),
        simulate=True,
    )
    try:
        s.set_live_folder('captures/run7')
        stored = s.settings['live_folder']
        assert stored == str((tmp_path / 'captures' / 'run7').resolve())
        assert (tmp_path / 'captures' / 'run7').is_dir()
    finally:
        s.shutdown()


def test_a_live_folder_given_as_a_path_is_stored_as_its_text(session, tmp_path):
    folder = tmp_path / 'as_a_path'
    session.set_live_folder(folder)
    assert session.setting('live_folder') == str(folder)
    assert folder.is_dir()


@pytest.mark.parametrize(
    ('member', 'camera_body', 'path'),
    [
        ('set_high_conversion_gain', '_set_high_conversion_gain_impl', 'high_conversion_gain'),
        ('set_line_noise_reduction', '_set_line_noise_reduction_impl', 'line_noise_reduction'),
    ],
)
def test_a_camera_mode_is_stored_only_once_the_camera_took_it(
    session, monkeypatch, member, camera_body, path
):
    camera = session.scope.camera
    # a stand-in by design: the simulated camera has neither mode, so on is refused before the camera; the gap is the simulator's missing nodes
    monkeypatch.setattr(camera, camera_body, lambda value: True)
    getattr(session.scope.camera, member)(True)
    assert session.settings['camera'][path] is True

    def refused(value):
        raise CameraSettingFailedError(path, value, message='refused')

    monkeypatch.setattr(camera, camera_body, refused)
    with pytest.raises(CameraSettingFailedError):
        getattr(session.scope.camera, member)(False)
    assert session.settings['camera'][path] is True, 'a mode the camera refused is not stored'


def test_the_scale_bar_read_and_its_setting_change_together(session):
    session.set_scale_bar_enabled(True)
    assert session.scale_bar_enabled is True
    assert session.settings['scale_bar']['enabled'] is True
    session.set_scale_bar_enabled(False)
    assert session.scale_bar_enabled is False
    assert session.settings['scale_bar']['enabled'] is False


def test_a_number_that_is_not_one_is_one_reason_at_the_member_and_the_store(session):
    """A gain of NaN is ``'not_a_number'`` whether the camera's member or the channel's store takes it.

    The two doors once answered ``'not_a_number'`` and ``'wrong_kind'`` for it.
    A value of another Python type never reaches the member's rule: the
    door refuses it by its type (``ArgumentTypeRefusedError``).
    """
    with pytest.raises(ArgumentRefusedError) as by_member:
        session.scope.camera.set_gain_db(math.nan)
    with pytest.raises(SettingRefusedError) as by_path:
        session.set_channel_settings('BF', gain_db=math.nan)
    assert (by_member.value.reason, by_path.value.reason) == ('not_a_number', 'not_a_number')


def test_an_acceleration_out_of_range_is_refused_and_not_stored(session):
    session.set_acceleration_limit_pct(60)
    assert session.settings['motion']['acceleration_max_pct'] == 60
    with pytest.raises(ValueError):
        session.set_acceleration_limit_pct(500)
    assert session.settings['motion']['acceleration_max_pct'] == 60


def test_an_acceleration_out_of_range_is_a_refusal_not_a_fault(session):
    """Reported as a fault it read "Operation failed ... Check the main log"."""
    with pytest.raises(ArgumentRefusedError) as refused:
        session.set_acceleration_limit_pct(250)
    assert isinstance(refused.value, Refusal) and isinstance(refused.value, ValueError)
    assert (refused.value.reason, refused.value.limits) == ('out_of_range', Limits(1, 100))
    assert '250' in str(refused.value) and '1 to 100' in str(refused.value)


def test_an_acceleration_with_no_motor_controller_is_refused_and_not_stored(session, monkeypatch):
    session.set_acceleration_limit_pct(37)
    monkeypatch.setattr(type(session.scope), 'motor_connected', property(lambda self: False))
    for val_pct in (60, 500):
        with pytest.raises(HardwareCommandRefusedError) as refused:
            session.set_acceleration_limit_pct(val_pct)
        assert refused.value.reason == 'not_connected'
    assert session.settings['motion']['acceleration_max_pct'] == 37


def test_an_acceleration_the_motion_api_sets_is_the_one_stored(session):
    """The board and the store cannot disagree, whichever member sets the limit.

    The limit is stored where the motor controller takes it, so a caller of
    the scope's motion member leaves the session reading, and the next
    bring-up giving the board, the limit it has.
    """
    session.set_acceleration_limit_pct(100)
    session.scope.motion.set_acceleration_limit_pct(limit_pct=37)
    assert session.acceleration_limit_pct == 37
    assert session.settings['motion']['acceleration_max_pct'] == 37


def test_a_bookmark_is_the_live_position_in_the_go_to_frame(session):
    session.scope.motion.home('ALL')
    saved = session.save_bookmark(('X', 'Y', 'Z'))
    assert saved == session.plate_position
    assert session.bookmark == saved


def test_set_all_bookmarks_sets_the_focus_of_the_scopes_own_channels_and_nothing_else(session):
    # Every other field of every channel is kept: stored as each channel's
    # whole block, the write left the focus alone, and every later write to
    # the channel was refused for a key the channel no longer had.
    session.scope.motion.home('ALL')
    before = session.settings_snapshot
    saved = session.save_all_bookmarks()
    z = session.plate_position.z_um
    assert saved == PlateLocation(x_mm=None, y_mm=None, z_um=z)
    on_scope = {record.key_name for record in session.scope.channel_identity.channels}
    expected = copy.deepcopy(before)
    expected['bookmark']['z'] = z
    for channel in on_scope:
        expected[channel]['focus_z_um'] = z
    assert session.settings_snapshot == expected
