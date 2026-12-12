# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every range the writer holds is refused at the write and replaced at the load.

``settings_paths._RANGES`` is the one place a setting's range lives. Its two
halves are a write through ``ScopeSession.set_setting``, which refuses a
value outside the range with ``SettingRefusedError`` (``out_of_range``;
``not_offered`` for a setting that holds a closed set; ``wrong_kind`` for a
fraction where a whole number is held) and writes nothing, and the load, which replaces a stored value outside it with
the shipped value for that key alone and tells it once. The load tests and the
writer tests each pin the cases they were written for; this guard is the
completeness check: the table below holds one out-of-range sample per range,
and its first assertion is that the table and ``_RANGES`` name the same paths,
so a range added to the writer without its sample here fails the build.
"""

import json
import logging
import shutil

import pytest

from _lumascope.modules import settings_init, settings_paths
from _lumascope.modules.exceptions import SettingRefusedError
from _lumascope.modules.api_surface import API, mark_of
from _lumascope.modules.scope_session import ScopeSession, _owner_of
from tests.ast_seams import REPO_ROOT
from tests.settings_fixtures import complete_settings, shipped_template
from tests.case_walk import failing_cases
from tests.stock_channels import LED0

TEMPLATE = REPO_ROOT / 'data' / 'settings.json'

# One value outside each range. The keys are asserted equal to ``_RANGES``'s:
# the table mirrors the owner on purpose, and that assertion is what keeps
# the mirror from drifting. ``*`` is any layer; the tests walk it as LED0, the
# layer the template gives every block (a stimulation config among them).
_OUT_OF_RANGE = {
    'binning.size': '2x4',
    'simulator_tier': 'warp',
    'simulator_firmware': '6.0',
    'simulator_led_firmware': '6.0',
    'zstack.position': 'Current Position at Middle',
    'image_mode': '16bit',
    'logging.default.level': 'loud',
    'motion.acceleration_max_pct': 500,
    'motion.fan.on_off': 'medium',
    'motion.fan.pwm_pct': 101,
    'protocol.period_minutes': 0.001,
    'protocol.duration_hours': -1,
    'tiling_overlap_pct': 75.0,
    'image_output_format.live': 'BMP',
    'image_output_format.run': 'BMP',
    'video_recording_format': 'avi',
    'video.max_fps': settings_paths.VIDEO_MAX_FPS_LIMIT + 1,
    'video.max_duration_s': 0,
    'jpg_quality': settings_paths.JPG_QUALITY_RANGE[1] + 1,
    'live_view_fps': -3,
    'capture_shown_s': settings_paths.CAPTURE_SHOWN_S_RANGE[1] + 1,
    'zstack.step_size_um': -1,
    'zstack.range_um': -0.5,
    'auto_gain.target_fraction.transmitted': 1.5,
    'auto_gain.target_fraction.fluorescence': 0,
    'auto_gain.target_fraction.luminescence': -0.1,
    'auto_gain.min_gain_db': -1.0,
    'auto_gain.max_gain_db': -2,
    'profiling.metrics_interval_s': 0,
    'memory_profile_interval_s': 0,
    'auto_gain.max_exposure_ms.transmitted': 0.0,
    'auto_gain.max_exposure_ms.fluorescence': -5.0,
    'auto_gain.max_exposure_ms.luminescence': -1,
    '*.acquire': 'stack',
    '*.exposure_ms': 0.0,
    '*.gain_db': -3.0,
    '*.illumination_ma': -1.0,
    '*.frames_summed': 0,
    '*.video_duration_s': settings_paths.VIDEO_STEP_DURATION_S_MAX + 1,
    '*.composite_brightness_threshold_pct': 101.0,
    '*.stim_frequency_hz': settings_paths.STIM_FREQUENCY_HZ_RANGE[1] + 1,
    '*.stim_pulse_width_ms': settings_paths.STIM_PULSE_WIDTH_MS_RANGE[0] - 1,
    '*.stim_pulse_count': settings_paths.STIM_PULSE_COUNT_RANGE[1] + 1,
    '*.stim_illumination_ma': -1,
    '*.display_color': '#800080',
}

# The settings that hold a closed set, whose write refuses a value outside it
# ``not_offered``, the set's one word, not ``out_of_range``.
_CLOSED_SETS = frozenset(
    {
        'zstack.position',
        'simulator_tier',
        'simulator_firmware',
        'simulator_led_firmware',
        'logging.default.level',
        'image_output_format.live',
        'image_output_format.run',
        'video_recording_format',
    }
)

# A whole-number setting's fraction, inside its bounds: the board and the
# encoder each take a whole number, so a fraction is the wrong kind of number.
_A_FRACTION = {
    'motion.acceleration_max_pct': 62.5,
    'motion.fan.pwm_pct': 40.5,
    'jpg_quality': 85.5,
    'capture_shown_s': 2.5,
}

_CASES = sorted(
    (pattern.replace('*', LED0, 1), value)
    for table in (_OUT_OF_RANGE, _A_FRACTION)
    for pattern, value in table.items()
)


def test_the_table_names_every_range_the_writer_holds():
    assert set(_OUT_OF_RANGE) == set(settings_paths._RANGES)


@pytest.fixture(scope='module')
def session(tmp_path_factory):
    s = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path_factory.mktemp('live'))), simulate=True
    )
    yield s
    s.shutdown()


def test_a_write_outside_the_range_is_refused_and_nothing_is_written(session):
    def check(path, value):
        before = session.settings_snapshot
        member = settings_paths.member_for(path)
        if member is not None:
            # A ranged setting with its own member is refused for the member
            # first, as the host's when no wire carries the member; its range
            # is the load's half only.
            with pytest.raises(SettingRefusedError) as refused:
                session.set_setting(path, value)
            writer = getattr(_owner_of(member), member.name)
            assert refused.value.reason == ('has_member' if mark_of(writer) == API else 'host_only')
        elif settings_paths.is_installation_only(path):
            # No write reaches it at all; its range is the load's half and a
            # handed dict's.
            with pytest.raises(SettingRefusedError) as refused:
                session.set_setting(path, value)
            assert refused.value.reason == 'installation_only'
        else:
            with pytest.raises(SettingRefusedError) as refused:
                session.set_setting(path, value)
            if path in _CLOSED_SETS:
                expected = 'not_offered'
            elif _A_FRACTION.get(path) == value:
                expected = 'wrong_kind'
            else:
                expected = 'out_of_range'
            assert refused.value.reason == expected
            assert refused.value.path == path
        assert session.settings_snapshot == before

    failed = failing_cases(_CASES, check)
    assert not failed, failed


# parametrize-justified: each case writes its own data folder and runs its own load
@pytest.mark.parametrize(('path', 'value'), _CASES)
def test_a_stored_value_outside_the_range_is_replaced_at_load_and_told_once(tmp_path, path, value):
    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    shutil.copy(TEMPLATE, data_dir / 'settings.json')
    shipped = shipped_template()
    current = shipped_template()
    *blocks, leaf = path.split('.')
    holder, shipped_holder = current, shipped
    for block in blocks:
        holder, shipped_holder = holder[block], shipped_holder[block]
    holder[leaf] = value
    (data_dir / 'current.json').write_text(json.dumps(current))

    settings = settings_init.prepare_settings(
        logging.getLogger(__name__), str(tmp_path), fall_back_to_template=False
    )
    told = settings_init.take_stored_replacements(settings)

    loaded = settings
    for block in blocks:
        loaded = loaded[block]
    assert loaded[leaf] == shipped_holder[leaf]
    assert told == [(path, value, shipped_holder[leaf])]
