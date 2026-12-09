# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The per-layer key rename carries real user values across, on every read path.

`settings[layer]['ill_ma'/'exp_ms']` became `illumination_ma`/`exposure_ms`
when the storage dict became the L2 API surface. The failure these tests
exist to catch is silent: the settings.json default-merge only ADDS missing
keys, so an install carrying ill_ma = 25.0 would get the shipped
illumination_ma = 5.0 merged in beside it and come up on the default while
the real value sat unread one key away. Nothing raises; the user just finds
their illumination changed.
"""

import json
import logging
import os
import shutil
import tempfile
from unittest.mock import MagicMock

import pytest

from _lumascope.modules import config_helpers, settings_init
from tests.test_settings_schema_parity import (
    MIGRATED_PER_LAYER,
    RETIRED_PER_LAYER,
    RUNTIME_ONLY_PER_LAYER,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE = os.path.join(REPO_ROOT, 'data', 'settings.json')


@pytest.fixture(autouse=True)
def _restore_settings_globals():
    """Put settings_init's provisional verdict back after every test here.

    ``load_lvp_settings`` writes ``rejected_current_json`` and leaves it
    set for the rest of the process, where it would make a later session
    provisional.
    """
    saved_rejected = settings_init.rejected_current_json
    try:
        yield
    finally:
        settings_init.rejected_current_json = saved_rejected


_COMMON = {
    'gain_db': 1.0,
    'acquire': None,
    'autofocus': False,
    'false_color': False,
    'focus': 4950.0,
    'sum': 1,
    'auto_gain': False,
    'file_root': 'BF_',
    'video_config': {'duration': 5},
}

OLD_SHAPE = {**_COMMON, 'ill_ma': 25.0, 'exp_ms': 14.56}
NEW_SHAPE = {**_COMMON, 'illumination_ma': 7.0, 'exposure_ms': 8.0}
# What a downgrade leaves behind: the new names hold the values the previous
# upgrade wrote, the old names hold what the user set on the downgraded build.
BOTH_SHAPES = {
    **_COMMON,
    'illumination_ma': 25.0,
    'exposure_ms': 14.56,
    'ill_ma': 111.0,
    'exp_ms': 33.0,
}


def _appdata_with(tmp_dir, bf_layer):
    """Lay out a data/ dir holding the shipped template and a current.json."""
    data_dir = os.path.join(tmp_dir, 'data')
    os.makedirs(data_dir, exist_ok=True)
    shutil.copy(TEMPLATE, os.path.join(data_dir, 'settings.json'))
    with open(TEMPLATE, encoding='utf-8') as template_file:
        current = json.load(template_file)
    current['BF'] = bf_layer
    with open(os.path.join(data_dir, 'current.json'), 'w', encoding='utf-8') as current_file:
        json.dump(current, current_file)
    return tmp_dir


@pytest.mark.parametrize(
    'bf_layer, expected_illumination, expected_exposure, why',
    [
        (OLD_SHAPE, 25.0, 14.56, 'old spellings carry their values, not template defaults'),
        (NEW_SHAPE, 7.0, 8.0, 'an already-migrated file is untouched'),
        (
            BOTH_SHAPES,
            111.0,
            33.0,
            'both names present: the OLD one wins, because a build carrying the '
            'migration never writes it -- finding it proves an older build wrote '
            'this file more recently, so its value is the fresher one',
        ),
    ],
    ids=['old-shape', 'already-migrated', 'both-names-after-rollback'],
)
def test_gui_load_carries_layer_values(bf_layer, expected_illumination, expected_exposure, why):
    with tempfile.TemporaryDirectory() as tmp_dir:
        _appdata_with(tmp_dir, bf_layer)
        loaded = settings_init.load_lvp_settings(MagicMock(), tmp_dir)['BF']

    assert loaded['illumination_ma'] == expected_illumination, why
    assert loaded['exposure_ms'] == expected_exposure, why
    leftover = sorted(MIGRATED_PER_LAYER & set(loaded))
    assert not leftover, f'old spellings survived the load: {leftover}'


def test_headless_session_read_path_carries_layer_values():
    """A host with no GUI reads an old current.json through the one preparation.

    A fresh REST or CLI process has loaded no settings, and
    ``ScopeSession.load_user_settings`` prepares the installation's
    current.json through ``settings_init.prepare_settings``, the call every
    host makes. A migration living in the GUI's load path would never run
    here, and ``get_channel_configs`` would raise KeyError on every
    pre-upgrade config.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        _appdata_with(tmp_dir, OLD_SHAPE)
        settings, _rejected = settings_init.prepare_settings(
            logging.getLogger(__name__), tmp_dir, fall_back_to_template=False
        )

    config = config_helpers.get_channel_configs(settings, ['BF'])['BF']
    assert config['illumination_ma'] == 25.0
    assert config['exposure_ms'] == 14.56


def test_old_shape_current_json_passes_per_layer_parity():
    """A stale current.json must not read as schema drift.

    The parity test is skipped when no current.json exists, so on CI it
    asserts nothing about this. Constructing the old-shape file here makes
    the exemption a real guard rather than a property of one developer's
    machine.
    """
    with open(TEMPLATE, encoding='utf-8') as template_file:
        template = json.load(template_file)
    current = json.loads(json.dumps(template))
    current['BF'] = OLD_SHAPE

    drift = []
    for key in set(template) & set(current):
        template_value, current_value = template[key], current[key]
        if not (isinstance(template_value, dict) and isinstance(current_value, dict)):
            continue
        allowed = (
            RUNTIME_ONLY_PER_LAYER.get(key, set())
            | RETIRED_PER_LAYER.get(key, set())
            | MIGRATED_PER_LAYER
        )
        current_only = set(current_value) - set(template_value) - allowed
        if current_only:
            drift.append(f'{key}: {sorted(current_only)}')

    assert not drift, f'old-shape current.json read as drift: {drift}'


def _a_file_in_every_old_name(tmp_dir):
    """A current.json an earlier release wrote, every renamed setting under its old path, each a value of its own.

    Returns the fluorescence channel whose stimulation it holds.
    """
    current = settings_init.load_template(logging.getLogger(__name__), TEMPLATE)
    bf = current['BF']
    for new in ('frames_summed', 'focus_z_um', 'video_duration_s'):
        del bf[new]
    bf.update(sum=3, focus=1234.5, video_config={'duration': 7, 'fps': 30})
    lumi = current['Lumi']
    del lumi['composite_brightness_threshold_pct']
    lumi['composite_brightness_threshold'] = 35
    # A fluorescence channel, which alone carries the stimulation.
    channel = next(
        name
        for name, block in current.items()
        if isinstance(block, dict) and 'stim_enabled' in block
    )
    fluorescence = current[channel]
    for new in (
        'stim_enabled',
        'stim_illumination_ma',
        'stim_frequency_hz',
        'stim_pulse_width_ms',
        'stim_pulse_count',
    ):
        del fluorescence[new]
    fluorescence['stim_config'] = {
        'enabled': True,
        'illumination': 80,
        'frequency': 2,
        'pulse_width': 15,
        'pulse_count': 40,
    }
    current['zstack'] = {'step_size': 2.5, 'range': 40.0, 'position': 'top'}
    protocol = current['protocol']
    del protocol['period_minutes'], protocol['duration_hours']
    protocol.update(period_min=15, duration_h=6)
    auto_gain = current.pop('auto_gain')
    ceilings = auto_gain.pop('max_exposure_ms')
    protocol['autogain'] = {
        'target_brightness': 0.4,
        'min_gain_db': 1.0,
        'max_gain_db': 12.0,
        'max_duration_seconds': 3,
    }
    current['ag_ae_max_exposure_ms'] = {**ceilings, 'fluorescence': 300.0}
    del current['tiling_overlap_pct']
    current['tiling_overlap_percent'] = 15.0
    del current['image_output_format']['run']
    current['image_output_format']['sequenced'] = 'ImageJ Hyperstack'
    data_dir = os.path.join(tmp_dir, 'data')
    os.makedirs(data_dir, exist_ok=True)
    shutil.copy(TEMPLATE, os.path.join(data_dir, 'settings.json'))
    with open(os.path.join(data_dir, 'current.json'), 'w', encoding='utf-8') as current_file:
        json.dump(current, current_file)
    return channel


def test_a_file_holding_every_old_name_loads_under_the_new_names_with_its_values(tmp_path):
    """Every setting renamed to its field's or its unit's name keeps the value an older file holds.

    The default merge only adds what is missing, so a rename the load did
    not move would come up on the shipped value beside the person's, read
    by nothing. The repairs and retirements are spelled in the new paths,
    so they still find what they repair once it has moved.
    """
    channel = _a_file_in_every_old_name(tmp_path)

    settings, rejected = settings_init.prepare_settings(
        logging.getLogger(__name__), str(tmp_path), fall_back_to_template=False
    )

    assert rejected is None
    bf = settings['BF']
    assert (bf['frames_summed'], bf['focus_z_um'], bf['video_duration_s']) == (3, 1234.5, 7)
    assert settings['Lumi']['composite_brightness_threshold_pct'] == 35
    stimulation = {
        key: value for key, value in settings[channel].items() if key.startswith('stim_')
    }
    assert stimulation == {
        'stim_enabled': True,
        'stim_illumination_ma': 80,
        'stim_frequency_hz': 2,
        'stim_pulse_width_ms': 15,
        'stim_pulse_count': 40,
    }
    assert settings['zstack'] == {'step_size_um': 2.5, 'range_um': 40.0, 'position': 'top'}
    assert (settings['protocol']['period_minutes'], settings['protocol']['duration_hours']) == (
        15,
        6,
    )
    # Moved whole, so the retired wait and the retired single target are
    # retired under its new home; each kind of light takes the shipped target.
    assert settings['auto_gain'] == {
        'target_fraction': {'transmitted': 0.3, 'fluorescence': 0.1, 'luminescence': 0.3},
        'min_gain_db': 1.0,
        'max_gain_db': 12.0,
        'max_exposure_ms': {'transmitted': 50.0, 'fluorescence': 300.0, 'luminescence': 1000.0},
    }
    assert settings['tiling_overlap_pct'] == 15.0
    # The retired label is repaired at its new path, not replaced by the shipped TIFF.
    assert settings['image_output_format']['run'] == 'OME-TIFF Hyperstack'

    left = [
        path
        for path, holder, key in (
            ('BF.sum', bf, 'sum'),
            ('BF.focus', bf, 'focus'),
            ('BF.video_config', bf, 'video_config'),
            (
                'Lumi.composite_brightness_threshold',
                settings['Lumi'],
                'composite_brightness_threshold',
            ),
            (f'{channel}.stim_config', settings[channel], 'stim_config'),
            ('protocol.period_min', settings['protocol'], 'period_min'),
            ('protocol.duration_h', settings['protocol'], 'duration_h'),
            ('protocol.autogain', settings['protocol'], 'autogain'),
            ('ag_ae_max_exposure_ms', settings, 'ag_ae_max_exposure_ms'),
            ('tiling_overlap_percent', settings, 'tiling_overlap_percent'),
            ('image_output_format.sequenced', settings['image_output_format'], 'sequenced'),
        )
        if key in holder
    ]
    assert not left, f'old paths survived the load: {left}'


def test_a_channel_saved_with_the_old_shipped_focus_is_still_never_saved_once_moved(tmp_path):
    """The focus retirement reads the moved key: a focus at the old shipped 4950 is no saved focus."""
    _a_file_in_every_old_name(tmp_path)
    current_path = tmp_path / 'data' / 'current.json'
    current = json.loads(current_path.read_text())
    current['BF']['focus'] = 4950.0
    current_path.write_text(json.dumps(current))

    settings, _rejected = settings_init.prepare_settings(
        logging.getLogger(__name__), str(tmp_path), fall_back_to_template=False
    )

    assert settings['BF']['focus_z_um'] is None
