# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A renamed member or argument answers under its new name only; the old one is gone from the wire.

A rename is a hard rename: the old route answers 404 and an old body or
query key 422, so a client still speaking the old word learns it at once
instead of having its argument dropped. A renamed reason is declared under
its new string only, so a client branching on the old one learns it from
the reference, never from a problem that still carries it. One row per
renamed route, key or reason.
"""

from __future__ import annotations

import inspect

import pytest
from fastapi.testclient import TestClient

import lumascope

from _lumascope.lib.lumascope_error import defined_classes
from _lumascope.modules import exceptions
from _lumascope.modules.api_surface import fields_of
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.app import build_app
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings
from tests.stock_channels import LED0

# Stands for a new empty protocol's handle, made for each request that names it.
PROTOCOL = '<protocol>'
# Stands for a new protocol with steps, for a member that edits a step.
STEPPED = '<protocol with steps>'


def _cell_count_method(threshold: str, area: str, perimeter: str, intensity: str) -> dict:
    """The default cell-count method as a wire client sends it, its fields under the given names.

    ``intensity`` is the intensity filters' name with ``{}`` where its
    statistic goes (``min``, ``mean``, ``max``).
    """
    filters = {
        area: {'min': None, 'max': None},
        perimeter: {'min': None, 'max': None},
        'sphericity': {'min': 0.0, 'max': 1.0},
    }
    for which in ('min', 'mean', 'max'):
        filters[intensity.format(which)] = {'min': 0, 'max': 100}
    return {'pixels_per_um': None, 'fluorescent_mode': True, threshold: 20, 'filters': filters}


# The cell-count method's fields under their current names.
METHOD_FIELDS = ('threshold_pct', 'area_um2', 'perimeter_um', '{}_intensity_pct')

# (method, old route, old arguments, new route, new arguments): a GET's
# arguments are its query, any other method's its JSON body. PROTOCOL in a
# route or an argument is the new protocol's id.
RENAMED = [
    # The six per-channel members, retired into the channel resource, each
    # under its last name and the layer-era name before it.
    (
        'PUT',
        'channel_acquire',
        {'channel': 'BF', 'mode': 'image'},
        'channel_settings',
        {'channel': 'BF', 'acquire': 'image'},
    ),
    ('GET', 'channel_acquire', {'channel': 'BF'}, 'channel_settings', {'channel': 'BF'}),
    (
        'PUT',
        'layer_acquire',
        {'channel': 'BF', 'mode': 'image'},
        'channel_settings',
        {'channel': 'BF', 'acquire': 'image'},
    ),
    ('GET', 'layer_acquire', {'channel': 'BF'}, 'channel_settings', {'channel': 'BF'}),
    (
        'PUT',
        'channel_auto_gain',
        {'channel': LED0, 'enabled': True},
        'channel_settings',
        {'channel': LED0, 'auto_gain': True},
    ),
    ('GET', 'channel_auto_gain', {'channel': LED0}, 'channel_settings', {'channel': LED0}),
    (
        'GET',
        'channel_auto_gain_lock',
        {'layer': LED0},
        'channel_auto_gain_lock',
        {'channel': LED0},
    ),
    (
        'PUT',
        'layer_auto_gain',
        {'channel': LED0, 'enabled': True},
        'channel_settings',
        {'channel': LED0, 'auto_gain': True},
    ),
    ('GET', 'layer_auto_gain', {'channel': LED0}, 'channel_settings', {'channel': LED0}),
    (
        'GET',
        'layer_auto_gain_lock',
        {'channel': LED0},
        'channel_auto_gain_lock',
        {'channel': LED0},
    ),
    (
        'PUT',
        'saved_focus_z_um',
        {'channel': LED0, 'z_um': 5000.0},
        'channel_settings',
        {'channel': LED0, 'focus_z_um': 5000.0},
    ),
    ('GET', 'saved_focus_z_um', {'channel': LED0}, 'channel_settings', {'channel': LED0}),
    (
        'PUT',
        'saved_focus',
        {'channel': LED0, 'z_um': 5000.0},
        'channel_settings',
        {'channel': LED0, 'focus_z_um': 5000.0},
    ),
    ('GET', 'saved_focus', {'channel': LED0}, 'channel_settings', {'channel': LED0}),
    (
        'GET',
        'scope/motion/jog_step',
        {'axis': 'Z', 'coarse': True},
        'scope/motion/jog_step_um',
        {'axis': 'Z', 'coarse': True},
    ),
    ('GET', 'scope/camera/read_frame_rate', {}, 'scope/camera/read_frame_rate_fps', {}),
    ('GET', 'scope/camera/read_exposure_ms_min', {}, 'scope/camera/setting_limits', {}),
    ('GET', 'scope/camera/read_exposure_min_ms', {}, 'scope/camera/setting_limits', {}),
    (
        'PUT',
        'scope/camera/black_level',
        {'value': 4.0},
        'scope/camera/black_level',
        {'level': 4.0},
    ),
    ('POST', 'show_channel', {'layer': LED0}, 'show_channel', {'channel': LED0}),
    (
        'POST',
        'add_step',
        {'protocol': PROTOCOL, 'layers': ['BF']},
        'add_step',
        {'protocol': PROTOCOL, 'channels': ['BF']},
    ),
    (
        'POST',
        'apply_focus_to_layer_steps',
        {'protocol': PROTOCOL, 'channel': 'BF'},
        'apply_focus_to_channel_steps',
        {'protocol': PROTOCOL, 'channel': 'BF'},
    ),
    (
        'POST',
        # One with steps: an empty one stops every channel acquiring, and the
        # rows after this build steps from the channels that do.
        'apply_layer_settings',
        {'protocol': STEPPED},
        'apply_channel_settings',
        {'protocol': STEPPED},
    ),
    ('GET', 'scope/layer_identity', {}, 'scope/channel_identity', {}),
    (
        'PUT',
        'labware',
        {'labware_id': '384 well microplate'},
        'labware_id',
        {'labware_id': '384 well microplate'},
    ),
    (
        'PUT',
        'labware_id',
        {'labware_name': '384 well microplate'},
        'labware_id',
        {'labware_id': '384 well microplate'},
    ),
    ('GET', 'labware', {}, 'labware_id', {}),
    (
        'POST',
        'set_protocol_labware',
        {'protocol': PROTOCOL, 'plate_key': '6 well microplate'},
        'set_protocol_labware',
        {'protocol': PROTOCOL, 'labware_id': '6 well microplate'},
    ),
    (
        'GET',
        f'handles/Protocol/{PROTOCOL}/labware',
        {},
        f'handles/Protocol/{PROTOCOL}/labware_id',
        {},
    ),
    (
        'GET',
        f'handles/Protocol/{PROTOCOL}/layer_settings',
        {},
        f'handles/Protocol/{PROTOCOL}/channel_settings',
        {},
    ),
    (
        'PUT',
        'turret_objective',
        {'position': 2, 'objective_id': '10x Oly'},
        'turret_objective',
        {'slot': 2, 'objective_id': '10x Oly'},
    ),
    ('GET', 'turret_objective', {'position': 2}, 'turret_objective', {'slot': 2}),
    ('POST', 'clear_turret_objective', {'position': 4}, 'clear_turret_objective', {'slot': 4}),
    (
        'POST',
        'scope/motion/start_move_turret',
        {'position': 1},
        'scope/motion/start_move_turret',
        {'slot': 1},
    ),
    (
        'POST',
        'confirm_objective',
        {'objective_id': '10x Oly', 'turret_position': 1},
        'confirm_objective',
        {'objective_id': '10x Oly', 'slot': 1},
    ),
    (
        'POST',
        'post_processing/save_cell_count_method',
        {
            'method': _cell_count_method('threshold', 'area', 'perimeter', 'intensity_{}'),
            'path': 'cells.json',
        },
        'post_processing/save_cell_count_method',
        {
            'method': _cell_count_method(
                'threshold_pct', 'area_um2', 'perimeter_um', '{}_intensity_pct'
            ),
            'file_path': 'cells.json',
        },
    ),
    (
        'POST',
        'post_processing/save_cell_count_method',
        {
            'method': _cell_count_method(
                'threshold_pct', 'area_um2', 'perimeter_um', 'intensity_{}_pct'
            ),
            'path': 'cells.json',
        },
        'post_processing/save_cell_count_method',
        {
            'method': _cell_count_method(
                'threshold_pct', 'area_um2', 'perimeter_um', '{}_intensity_pct'
            ),
            'file_path': 'cells.json',
        },
    ),
    (
        'GET',
        'scope/motion/safe_max_z_um',
        {'objective_id': '10x Oly'},
        'scope/motion/max_safe_z_um',
        {'objective_id': '10x Oly'},
    ),
    (
        'POST',
        'scope/motion/start_move_z',
        {'z_um': 1000.0, 'overshoot_enabled': True},
        'scope/motion/start_move_z',
        {'z_um': 1000.0, 'approach_from_below': True},
    ),
    (
        'POST',
        'scope/motion/start_move_z_by',
        {'dz_um': 10.0, 'overshoot_enabled': True},
        'scope/motion/start_move_z_by',
        {'dz_um': 10.0, 'approach_from_below': True},
    ),
    # One row for both keys: a second home asked while the first drives is
    # refused 'home_in_flight', so a second row's new name could not answer.
    (
        'POST',
        'scope/motion/start_home',
        {'axis': 'Z', 'put_back': False},
        'scope/motion/start_home',
        {'target': 'Z', 'restore': False},
    ),
    (
        'GET',
        'scope/plate',
        {'labware_id': '96 well microplate'},
        'scope/labware',
        {'labware_id': '96 well microplate'},
    ),
    (
        'POST',
        'set_protocol_capture_root',
        {'protocol': PROTOCOL, 'root': 'plate1'},
        'set_protocol_file_name_prefix',
        {'protocol': PROTOCOL, 'prefix': 'plate1'},
    ),
    (
        'GET',
        f'handles/Protocol/{PROTOCOL}/capture_root',
        {},
        f'handles/Protocol/{PROTOCOL}/file_name_prefix',
        {},
    ),
    (
        'POST',
        'post_processing/save_cell_count_method',
        {'method': _cell_count_method(*METHOD_FIELDS), 'path': 'cells.json'},
        'post_processing/save_cell_count_method',
        {'method': _cell_count_method(*METHOD_FIELDS), 'file_path': 'cells.json'},
    ),
    (
        'POST',
        'rename_step',
        {'protocol': STEPPED, 'step_index': 0, 'name': 'first'},
        'rename_step',
        {'protocol': STEPPED, 'step_index': 0, 'label': 'first'},
    ),
    (
        'POST',
        'still',
        {'accept_dark': True, 'all_ones_check': True},
        'still',
        {'accept_dark': True, 'measure_saturation': True},
    ),
    # The one write of a setting is a PUT on its read's URL, and the old
    # update_settings path is gone.
    (
        'PUT',
        'update_settings',
        {'path': 'jpg_quality', 'value': 80},
        'setting',
        {'path': 'jpg_quality', 'value': 80},
    ),
    # A binning factor is named binning, not size, which reads as pixels.
    ('PUT', 'scope/camera/binning', {'size': 2}, 'scope/camera/binning', {'binning': 2}),
    (
        'GET',
        'scope/camera/frame_at_binning',
        {'size': 2},
        'scope/camera/frame_at_binning',
        {'binning': 2},
    ),
    # A member that starts work and returns its operation is named start_.
    # Late, since the hold stays armed on the axis until a move ends it.
    (
        'POST',
        'scope/simulation/hold_axis',
        {'axis': 'X'},
        'scope/simulation/start_hold_axis',
        {'axis': 'X'},
    ),
    # The protocol runner is a field at fixed routes: no call hands out its
    # handle. Last, since its scan holds the scope while it runs.
    (
        'POST',
        'protocol_runner',
        {},
        'protocol_runner/start_single_scan',
        {'protocol': STEPPED, 'enable_image_saving': False},
    ),
]

# (route, its query, the keys from the answer's top to the record, old
# key, new key): a renamed field of a record a GET answers.
OBJECTIVE = {'objective_id': '10x Oly'}
CELL_FILTERS = ('post_processing/default_cell_count_method', {}, ('filters',))
RENAMED_KEYS = [
    ('scope/camera/setting_limits', {}, (), 'gain_min_db', 'min_gain_db'),
    ('scope/camera/setting_limits', {}, (), 'gain_max_db', 'max_gain_db'),
    ('scope/camera/setting_limits', {}, (), 'analog_gain_max_db', 'max_analog_gain_db'),
    ('scope/camera/setting_limits', {}, (), 'exposure_min_ms', 'min_exposure_ms'),
    ('scope/camera/setting_limits', {}, (), 'exposure_max_ms', 'max_exposure_ms'),
    ('scope/capabilities', {}, ('camera_limits',), 'frame_min', 'min_frame'),
    ('scope/capabilities', {}, ('camera_limits',), 'frame_max', 'max_frame'),
    (
        'scope/capabilities',
        {},
        (),
        'max_camera_significant_bits',
        'camera_full_depth_bits',
    ),
    ('scope/capabilities', {}, (), 'led_max_ma', 'max_led_ma'),
    ('status', {}, (), 'lock', 'controls_lock'),
    ('scope/objective', OBJECTIVE, (), 'autofocus_step_min_um', 'min_autofocus_step_um'),
    ('scope/objective', OBJECTIVE, (), 'autofocus_step_max_um', 'max_autofocus_step_um'),
    (*CELL_FILTERS, 'intensity_min_pct', 'min_intensity_pct'),
    (*CELL_FILTERS, 'intensity_mean_pct', 'mean_intensity_pct'),
    (*CELL_FILTERS, 'intensity_max_pct', 'max_intensity_pct'),
    (
        'scope/diagnostics/read_camera_link',
        {},
        (),
        'inter_packet_delay',
        'inter_packet_delay_ticks',
    ),
]

# (old reason, new reason, the class that carries it): one string per fact.
RENAMED_REASONS = [
    ('none_selected', 'objective_not_confirmed', exceptions.ObjectiveUnknownError),
    ('frame_size_unknown', 'frame_size_unread', exceptions.ProtocolRunRefusedError),
    ('turret_slot_ambiguous', 'objective_in_several_slots', exceptions.ProtocolRunRefusedError),
    ('merge_failed', 'merge_wrote_no_file', exceptions.CompositeFailedError),
    ('merge_error', 'merge_raised', exceptions.CompositeFailedError),
    ('cleanup_error', 'settling_raised', exceptions.CompositeFailedError),
    ('geometry', 'images_not_one_shape', exceptions.InputFramesUnusableError),
    ('unreadable', 'image_unreadable', exceptions.InputFramesUnusableError),
    ('unreadable', 'image_unreadable', exceptions.PostProcessingRefusedError),
    ('focus_not_saved', 'no_saved_focus', exceptions.NoSavedFocusError),
    ('over_budget', 'handler_over_budget', exceptions.FrameHandlerRemovedNotice),
    ('raised', 'handler_raised', exceptions.FrameHandlerRemovedNotice),
    # The scope held by another activity, in every carrier; the word level
    # 167 retired for one of them, now the one word for all six.
    ('exclusive_activity_running', 'scope_held', exceptions.ProtocolRunRefusedError),
    ('exclusive_activity_running', 'scope_held', exceptions.RecordingRefusedError),
    ('exclusive_activity_running', 'scope_held', exceptions.PostProcessingRefusedError),
    ('exclusive_activity_running', 'scope_held', exceptions.HardwareCommandRefusedError),
    ('exclusive_activity_running', 'scope_held', exceptions.DiagnosticRefusedError),
    ('exclusive_activity_running', 'scope_held', exceptions.ControlSessionRefusedError),
    ('channel_setting_capped', 'channel_setting_clamped', exceptions.ChannelSettingClampedNotice),
]

# (old class name, new class name): a published outcome named for what it is.
RENAMED_CLASSES = [
    ('FocusNotSavedError', 'NoSavedFocusError'),
    ('ScopeDisconnectError', 'ScopeDisconnectFailedError'),
    ('LiveFolderPathRefusedError', 'PathRefusedError'),
    ('CameraSettingRejected', 'CameraSettingFailedError'),
]

# (published closed set, old value, new value): what a stored or wire value now says.
RENAMED_VALUES = [
    (lumascope.RecordingEndReason, 'aborted', 'write_raised'),
    (lumascope.PostProcessingOperation, 'Composite', 'composite'),
    (lumascope.PostProcessingOperation, 'Stitch', 'stitch'),
    (lumascope.PostProcessingOperation, 'Z-Projection', 'z_projection'),
    (lumascope.PostProcessingOperation, 'Video', 'video'),
    (lumascope.PostProcessingOperation, 'Hyperstack', 'hyperstack'),
    (lumascope.PostProcessingOperation, 'Cell Count', 'cell_count'),
    (lumascope.PostProcessingOperation, 'Graphing', 'graphing'),
    (lumascope.PostProcessingOperation, 'Trendline', 'trendline'),
    (lumascope.PostProcessingOperation, 'Quick Enhance', 'quick_enhance'),
    (lumascope.PostProcessingOperation, 'Post-Processing', 'post_processing'),
    (lumascope.CameraAutoMode, 'Off', 'off'),
    (lumascope.CameraAutoMode, 'Once', 'once'),
    (lumascope.CameraAutoMode, 'Continuous', 'continuous'),
    (lumascope.AutoGainConvergence, 'CONVERGED', 'converged'),
    (lumascope.AutoGainConvergence, 'AT_MAXIMUM', 'at_maximum'),
    (lumascope.AutoGainConvergence, 'AT_MINIMUM', 'at_minimum'),
    (lumascope.AutoGainConvergence, 'FAILED', 'failed'),
    (lumascope.ZProjectMethod, 'Min', 'min'),
    (lumascope.ZProjectMethod, 'Max', 'max'),
    (lumascope.ZProjectMethod, 'Average', 'average'),
    (lumascope.ZProjectMethod, 'Median', 'median'),
    (lumascope.ZProjectMethod, 'Sum', 'sum'),
    (lumascope.ZProjectMethod, 'StdDev', 'stddev'),
    (lumascope.Trendline, 'Linear', 'linear'),
    (lumascope.Trendline, 'Quadratic', 'quadratic'),
    (lumascope.Trendline, 'Exponential', 'exponential'),
    (lumascope.Trendline, 'Power', 'power'),
    (lumascope.Trendline, 'Logarithmic', 'logarithmic'),
]

# (in-process callable, old parameter, new parameter): no route serves these,
# so the signature is what a caller meets. None on one side is a parameter
# that left the callable or came to it: `no_engineering` moved from `create`
# to the call it governs.
RENAMED_PARAMETERS = [
    (lumascope.ScopeSession.create, 'source_path', 'installation_path'),
    (lumascope.ScopeSession.create, 'simulated', 'simulated_scope'),
    (lumascope.ScopeSession.create, 'no_engineering', None),
    (lumascope.ScopeSession.load_plugins, None, 'no_engineering'),
    (lumascope.ScopeSession.load_user_settings, 'source_path', 'installation_path'),
    (lumascope.ScopeSession.user_settings_file, 'source_path', 'installation_path'),
    (lumascope.Lumascope, 'source_path', 'installation_path'),
    # An id is named an id: the control session's.
    (lumascope.ScopeSession.end_control, 'session_id', 'control_session_id'),
    (lumascope.ScopeSession.renew_control, 'session_id', 'control_session_id'),
    (lumascope.ScopeSession.acting_in_control, 'session_id', 'control_session_id'),
]

# (published class, old field, new field): a field of a record or an
# outcome, in Python and on the wire alike.
RENAMED_FIELDS = [
    (lumascope.ControlSessionRefusedError, 'control_session', 'control_session_name'),
    (lumascope.Remedy, 'member', 'name'),
    # A value held at the hardware's limit is clamped, the API's one word.
    (lumascope.AppliedGain, 'capped', 'clamped'),
    (lumascope.AppliedExposure, 'capped', 'clamped'),
    (lumascope.AppliedAutoGain, 'capped', 'clamped'),
    # A binning factor is named binning, as the camera's own members name it.
    (lumascope.FrameRecord, 'binning_size', 'binning'),
    # How a run's files ended is a status; outcome names the run's record.
    (lumascope.RunFiles, 'outcome', 'status'),
    (lumascope.FilesWritten, 'outcome', 'status'),
    # An outcome's words are its detail, as a problem's are.
    (lumascope.Notification, 'message', 'detail'),
    # A time is a datetime, ISO 8601 on the wire, as every other time is.
    (lumascope.ControlSession, 'taken_at_epoch_s', 'taken_at'),
    (lumascope.Notification, 'wall_time_epoch_s', 'wall_time'),
]

# (class, old member, new member): a member no route serves, or whose
# Python spelling a caller meets first.
RENAMED_MEMBERS = [
    (lumascope.ScopeSession, 'run_startup_motion', 'startup_motion'),
    (lumascope.SimulationAPI, 'hold_axis', 'start_hold_axis'),
    (lumascope.ScopeSession, 'capped_channels', 'clamped_channels'),
]

# (old command-line flag, new flag) of `python -m lumascope.rest`.
RENAMED_FLAGS = [('--source-path', '--installation')]


@pytest.fixture
def client(tmp_path):
    # A turret model, with an objective in the slot the startup home leaves
    # in the light path, so the turret's members answer as well.
    session = ScopeSession.create(
        complete_settings(
            live_folder=str(tmp_path),
            microscope='LS850T',
            objective_confirmed=True,
            turret_objectives={'1': '10x Oly', '2': '10x Oly', '3': None, '4': None},
        ),
        simulate=True,
    )
    try:
        home_sim_scope(session.scope)
        with TestClient(build_app(session)) as client:
            yield client
    finally:
        session.shutdown()


def _send(client, method: str, route: str, arguments: dict):
    for sentinel, maker in ((PROTOCOL, 'create_empty_protocol'), (STEPPED, 'new_protocol')):
        if sentinel in route or sentinel in arguments.values():
            handle = client.post(f'/api/v1/{maker}', json={}).json()['handle']
            route = route.replace(sentinel, handle)
            arguments = {k: handle if v == sentinel else v for k, v in arguments.items()}
    if method == 'GET':
        return client.get(f'/api/v1/{route}', params=arguments)
    return client.request(method, f'/api/v1/{route}', json=arguments)


@pytest.mark.slow
def test_each_renamed_name_answers_and_its_old_name_is_refused(client):
    wrong = {}
    for method, old_route, old, new_route, new in RENAMED:
        answer = _send(client, method, new_route, new)
        # A start route answers its operation's job, 202, as it starts.
        if answer.status_code not in (200, 202):
            wrong[f'{method} {new_route} {sorted(new)}'] = (answer.status_code, answer.text[:300])
        answer = _send(client, method, old_route, old)
        if answer.status_code not in (404, 422):
            # The still answers pixels, so the body is shown as text, cut short.
            wrong[f'{method} {old_route} {sorted(old)} (old)'] = (
                answer.status_code,
                answer.text[:300],
            )
    assert not wrong, wrong


def test_each_renamed_field_is_answered_under_its_new_key_only(client):
    wrong = []
    for route, query, path, old, new in RENAMED_KEYS:
        record = _send(client, 'GET', route, query).json()
        for key in path:
            record = record[key]
        if new not in record or old in record:
            wrong.append(f'{route} {"/".join(path)}: {old} -> {new}, answered {sorted(record)}')
    assert not wrong, wrong


def test_each_renamed_reason_is_declared_under_its_new_string_only():
    declared = {reason for cls in defined_classes() for reason in vars(cls).get('causes', {})}
    wrong = [
        f'{carrier.__name__}: {old} -> {new}'
        for old, new, carrier in RENAMED_REASONS
        if old in declared or new not in vars(carrier)['causes']
    ]
    assert not wrong, wrong


def test_each_renamed_class_is_published_under_its_new_name_only():
    # A caller's `except` on the old name fails at import, never matches nothing.
    defined = {cls.__name__ for cls in defined_classes()}
    wrong = [
        f'{old} -> {new}'
        for old, new in RENAMED_CLASSES
        if hasattr(lumascope, old) or old in defined or not hasattr(lumascope, new)
    ]
    assert not wrong, wrong


def test_each_renamed_value_is_its_closed_sets_under_its_new_string_only():
    wrong = [
        f'{closed.__name__}: {old} -> {new}'
        for closed, old, new in RENAMED_VALUES
        if old in {*closed} or new not in {*closed}
    ]
    assert not wrong, wrong


def test_each_renamed_parameter_is_taken_under_its_new_name_only():
    # A keyword a caller still passes under its old name raises TypeError
    # at the call, never lands in **kwargs or a default.
    wrong = []
    for owner, old, new in RENAMED_PARAMETERS:
        taken = inspect.signature(owner).parameters
        if (old is not None and old in taken) or (new is not None and new not in taken):
            wrong.append(f'{owner.__qualname__}: {old} -> {new}, takes {sorted(taken)}')
    assert not wrong, wrong


def test_each_renamed_field_is_published_under_its_new_name_only():
    wrong = [
        f'{owner.__name__}: {old} -> {new}, publishes {fields_of(owner)}'
        for owner, old, new in RENAMED_FIELDS
        if old in fields_of(owner) or new not in fields_of(owner)
    ]
    assert not wrong, wrong


def test_each_renamed_member_is_published_under_its_new_name_only():
    wrong = [
        f'{owner.__name__}: {old} -> {new}'
        for owner, old, new in RENAMED_MEMBERS
        if hasattr(owner, old) or not hasattr(owner, new)
    ]
    assert not wrong, wrong


def test_a_session_and_its_scope_answer_their_installation_under_its_new_name_only(tmp_path):
    session = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    try:
        held = {
            'session': (session, 'source_path', 'installation_path'),
            'scope': (session.scope, 'source_path', 'installation_path'),
            'session (flag)': (session, 'no_engineering', None),
        }
        wrong = [
            f'{label}: {old} -> {new}'
            for label, (holder, old, new) in held.items()
            if hasattr(holder, old) or (new is not None and not hasattr(holder, new))
        ]
    finally:
        session.shutdown()
    assert not wrong, wrong


def test_each_renamed_flag_is_taken_under_its_new_name_only(capsys):
    from _lumascope.rest.headless import main

    # The parser's own help lists every flag it takes; one it does not list,
    # argparse refuses before anything starts.
    with pytest.raises(SystemExit):
        main(['--help'])
    offered = capsys.readouterr().out
    wrong = [
        f'{old} -> {new}' for old, new in RENAMED_FLAGS if old in offered or new not in offered
    ]
    assert not wrong, offered
