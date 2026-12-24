# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A stored value no write could store is replaced at load, that key alone, and told once.

A current.json written before a range was held, or edited by hand, loaded
such a value unchanged; the GUI's settings panel then wrote it back through
the writer, which refused it -- a refusal nobody caused, at start-up. The
load holds the writer's own kind and range rules, so what the app runs on is
what a write could have stored.
"""

import json
import logging
import math
import pathlib
import shutil

import pytest

from _lumascope.modules import settings_init

REPO = pathlib.Path(__file__).resolve().parents[1]
TEMPLATE = REPO / 'data' / 'settings.json'


def _prepare(tmp_path, edit):
    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    shutil.copy(TEMPLATE, data_dir / 'settings.json')
    current = json.loads(TEMPLATE.read_text())
    edit(current)
    (data_dir / 'current.json').write_text(json.dumps(current))
    settings = settings_init.prepare_settings(
        logging.getLogger(__name__), str(tmp_path), fall_back_to_template=False
    )
    return settings, settings_init.take_stored_replacements(settings)


@pytest.mark.parametrize(
    'section, key, saved',
    [
        ('video', 'max_fps', 500),
        ('image_output_format', 'live', 'OME-TIFF Hyperstack'),
        ('image_output_format', 'run', 'PNG'),
        ('motion', 'acceleration_max_pct', 500),
        ('motion', 'acceleration_max_pct', '50'),
        ('protocol', 'period_minutes', 0.001),
        # A leaf with no range is held to its kind too, an infinity not a number.
        ('zstack', 'step_size_um', math.inf),
        # Valid JSON no float can hold: replaced, not a crash before the fallback.
        ('zstack', 'range_um', 10**400),
        ('scale_bar', 'enabled', 'yes'),
        # A leaf shipped null is held to the kind it holds when set.
        ('BF', 'acquire', 5),
        ('BF', 'focus_z_um', 'abc'),
        ('BF', 'focus_z_um', True),
        ('BF', 'display_color', 7),
    ],
)
def test_that_key_alone_takes_the_shipped_value_and_is_told(tmp_path, section, key, saved):
    shipped = json.loads(TEMPLATE.read_text())

    def edit(current):
        current[section][key] = saved
        current['video']['max_duration_s'] = 120

    settings, told = _prepare(tmp_path, edit)

    assert settings[section][key] == shipped[section][key]
    assert settings['video']['max_duration_s'] == 120, 'a value in range was replaced'
    assert told == [(f'{section}.{key}', saved, shipped[section][key])]


def test_a_stored_value_outside_a_closed_set_is_replaced_and_told(tmp_path):
    def edit(current):
        current['image_mode'] = '16bit'

    settings, told = _prepare(tmp_path, edit)

    assert settings['image_mode'] == '8bit'
    assert told == [('image_mode', '16bit', '8bit')]


def test_a_stored_nan_is_replaced_and_told(tmp_path):
    shipped = json.loads(TEMPLATE.read_text())

    def edit(current):
        current['zstack']['range_um'] = math.nan

    settings, told = _prepare(tmp_path, edit)

    assert settings['zstack']['range_um'] == shipped['zstack']['range_um']
    ((path, saved, replaced_by),) = told
    assert (path, replaced_by) == ('zstack.range_um', shipped['zstack']['range_um'])
    assert math.isnan(saved)


def test_a_stored_ceiling_no_write_could_store_is_replaced_and_told(tmp_path):
    """A hand-edited auto-gain exposure ceiling of NaN or of the wrong kind
    reached a run's camera arm unchanged; each class is replaced alone and
    told, and a class the file leaves out takes the shipped value."""
    shipped = json.loads(TEMPLATE.read_text())['auto_gain']['max_exposure_ms']

    def edit(current):
        current['auto_gain']['max_exposure_ms'] = {'fluorescence': math.nan, 'transmitted': True}

    settings, told = _prepare(tmp_path, edit)

    assert settings['auto_gain']['max_exposure_ms'] == shipped
    replaced = {path: (saved, by) for path, saved, by in told}
    assert set(replaced) == {
        'auto_gain.max_exposure_ms.fluorescence',
        'auto_gain.max_exposure_ms.transmitted',
    }
    assert math.isnan(replaced['auto_gain.max_exposure_ms.fluorescence'][0])
    assert replaced['auto_gain.max_exposure_ms.transmitted'] == (True, shipped['transmitted'])


def test_a_stored_ceiling_in_range_is_kept(tmp_path):
    def edit(current):
        current['auto_gain']['max_exposure_ms'] = {'fluorescence': 150.0}

    settings, told = _prepare(tmp_path, edit)

    assert settings['auto_gain']['max_exposure_ms']['fluorescence'] == 150.0
    assert told == []


@pytest.mark.slow
def test_every_value_one_load_replaced_is_in_one_notice(tmp_path):
    """The centre shows one notice of a kind at a time: a notice per value
    showed the first and hid the rest. The session the load is handed to
    tells them, once it has a listener."""
    from _lumascope.modules.scope_session import ScopeSession

    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    shutil.copy(TEMPLATE, data_dir / 'settings.json')
    current = json.loads(TEMPLATE.read_text())
    current['video']['max_fps'] = 500
    current['motion']['acceleration_max_pct'] = 500
    (data_dir / 'current.json').write_text(json.dumps(current))
    settings = settings_init.prepare_settings(
        logging.getLogger(__name__), str(tmp_path), fall_back_to_template=False
    )
    heard = []

    session = ScopeSession.create(settings, simulate=True, outcome_listener=heard.append)
    session.shutdown()

    (notice,) = [n for n in heard if n.reason == 'stored_setting_replaced']
    assert 'video.max_fps 500' in notice.detail
    assert 'motion.acceleration_max_pct 500' in notice.detail


def test_a_stored_auto_gain_range_whose_minimum_is_above_its_maximum_is_replaced_and_told(
    tmp_path,
):
    """Each bound is in range alone, so the leaf rules keep both; the pair is
    the arm's rule, and an inverted stored pair stopped bring-up there, at the
    BF hold, with auto-gain on. The pair takes the shipped bounds, both."""
    shipped = json.loads(TEMPLATE.read_text())['auto_gain']

    def edit(current):
        current['auto_gain']['min_gain_db'] = 10.0
        current['auto_gain']['max_gain_db'] = 2.0
        current['BF']['auto_gain'] = True

    settings, told = _prepare(tmp_path, edit)

    stored = settings['auto_gain']
    assert (stored['min_gain_db'], stored['max_gain_db']) == (
        shipped['min_gain_db'],
        shipped['max_gain_db'],
    )
    assert settings['BF']['auto_gain'] is True, 'a value in range was replaced'
    assert told == [
        ('auto_gain.min_gain_db', 10.0, shipped['min_gain_db']),
        ('auto_gain.max_gain_db', 2.0, shipped['max_gain_db']),
    ]


def test_values_in_range_are_kept_and_nothing_is_told(tmp_path):
    def edit(current):
        current['video']['max_fps'] = 25
        current['motion']['acceleration_max_pct'] = 37
        current['image_output_format']['live'] = 'JPG'

    settings, told = _prepare(tmp_path, edit)

    assert settings['video']['max_fps'] == 25
    assert settings['motion']['acceleration_max_pct'] == 37
    assert settings['image_output_format']['live'] == 'JPG'
    assert told == []


def test_a_stored_step_order_is_dropped_untold(tmp_path):
    """Every 4.0 beta stored a second channel order, derived from the
    catalogue and never a person's choice; every build follows the drawers'
    order now, so the load drops it without telling anyone of a value they
    never set, and the next save writes none."""
    stored = ['BF', 'PC', 'DF', 'Ex488', 'Ex405', 'Ex589', 'Lumi', 'Ex550', 'Ex640']

    settings, told = _prepare(tmp_path, lambda current: current.update(step_channel_order=stored))

    assert 'step_channel_order' not in settings
    assert told == []
