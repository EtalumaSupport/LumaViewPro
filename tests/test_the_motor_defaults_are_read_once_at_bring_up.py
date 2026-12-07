# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The shipped motor defaults are read once, from the install, at bring-up, every figure judged.

Every value a motor board does not report itself -- travel limits,
microsteps per mm, ramp parameters -- comes from
`data/motorconfig_defaults.json`. Each driver used to open it relative to
the working directory and run on an empty table when it was not there, so
a scope started from another folder converted positions and bounded moves
by hardcoded fallbacks with only a log line to say so.

Now the scope reads it once, from the folder it was started on, beside
the catalogues, and hands it to the motor drivers. A missing or unreadable
file stops the bring-up, naming the file.
"""

import json
import threading

import pytest

from _lumascope.drivers.motorconfig import MICROSTEPS, MotorConfig
from _lumascope.modules.exceptions import InstallationFileError
from _lumascope.modules.scope_session import ScopeSession
from tests.motorconfig_fixtures import SHIPPED_MOTOR_DEFAULTS
from tests.scope_fakes import build_scope
from tests.installation_fixtures import copy_installation_files
from tests.settings_fixtures import complete_settings


def _session(root, model: str = 'LS850T') -> ScopeSession:
    return ScopeSession.create(
        complete_settings(microscope=model),
        simulate=True,
        installation_path=str(root),
        warn_pre_release=False,
    )


def _install_with_defaults(tmp_path, content):
    """An installation folder whose motor defaults hold ``content`` (None: missing)."""
    data = tmp_path / 'data'
    data.mkdir()
    copy_installation_files(data)
    path = data / 'motorconfig_defaults.json'
    if content is None:
        path.unlink()
    else:
        path.write_text(content, encoding='utf-8')
    return tmp_path, path


@pytest.mark.parametrize(
    ('content', 'says'),
    [
        (None, 'is missing'),
        ('{"Axis Travel Limit": ', 'is not valid JSON'),
        ('[1, 2]', 'not a JSON object'),
    ],
    ids=['missing', 'corrupt', 'not-an-object'],
)
def test_a_bad_defaults_file_stops_the_bring_up_naming_it(tmp_path, content, says):
    root, path = _install_with_defaults(tmp_path, content)
    threads_before = set(threading.enumerate())

    with pytest.raises(InstallationFileError, match=says) as refused:
        _session(root)

    assert refused.value.file_path == path
    # Refused before anything was started, so nothing is left running.
    assert set(threading.enumerate()) <= threads_before


def _defaults_with(section, axis, value):
    defaults = json.loads(json.dumps(SHIPPED_MOTOR_DEFAULTS))
    if value is None:
        del defaults[section][axis]
    else:
        defaults[section][axis] = value
    return json.dumps(defaults)


@pytest.mark.parametrize(
    ('section', 'axis', 'value', 'says'),
    [
        ('Axis Travel Margin', 'X', 120, 'gives X no travel limit .*leaves none of the travel'),
        ('Axis Travel Margin', 'Z', None, "states no 'Axis Travel Margin' for Z"),
        ('Axis Travel Limit', 'Y', 0, 'gives Y no travel limit .*travel 0 is not a positive'),
        ('Axis Travel Margin', 'Y', True, 'gives Y no travel limit .*margin True is not a number'),
        (MICROSTEPS, 'T', None, r"states no 'Axis Microsteps per mm / Objective' for T"),
        (MICROSTEPS, 'Z', 0, 'Z: microsteps per mm 0 is not a whole number of 1 or more'),
        (MICROSTEPS, 'X', 20157.5, 'X: microsteps per mm 20157.5 is not a whole number'),
        (MICROSTEPS, 'Y', -20157, 'Y: microsteps per mm -20157 is not a whole number'),
        ('TurretPosition', '2', -1, '2: position -1 is not a whole number of microsteps'),
        ('Axis antibacklash', 'Z', -25, 'Z: antibacklash -25 is not a number of um'),
        ('Optics', 'PixelSize', '2.0', "PixelSize: optics figure '2.0' is not a positive"),
        ('Optics', 'LensFocalLength', 0, 'LensFocalLength: optics figure 0 is not a positive'),
        ('Z Focus on Stage Floor', 'Z', None, "states no 'Z Focus on Stage Floor' for Z"),
        ('Z Focus on Stage Floor', 'Z', '4', "Z: stage floor focus '4' is not a positive"),
        ('Z Focus on Stage Floor', 'Z', 0, 'Z: stage floor focus 0 is not a positive'),
    ],
    ids=[
        'margin-the-whole-travel',
        'no-margin',
        'no-travel',
        'a-bool-margin',
        'no-turret-microsteps',
        'zero-microsteps',
        'fractional-microsteps',
        'negative-microsteps',
        'a-negative-turret-slot',
        'negative-antibacklash',
        'a-pixel-size-written-as-text',
        'a-zero-focal-length',
        'no-stage-floor',
        'a-stage-floor-written-as-text',
        'a-zero-stage-floor',
    ],
)
def test_a_figure_a_driver_cannot_use_stops_the_bring_up(tmp_path, section, axis, value, says):
    """Every figure of the shipped defaults is judged by its section's rule
    where the file is read, before any driver is built, and a figure a
    driver reads must be there: a refused or missing one is the file's
    fault, naming the file and the key. The travel limit is the travel
    less the margin, so a pair that gives none is refused too."""
    root, path = _install_with_defaults(tmp_path, _defaults_with(section, axis, value))

    with pytest.raises(InstallationFileError, match=says) as refused:
        _session(root)

    assert refused.value.file_path == path


@pytest.mark.parametrize('model', ['LS620', 'LS850T'])
def test_a_bad_defaults_file_stops_the_bring_up_on_every_model(tmp_path, model):
    # The motor probe runs on every model, and a board it finds takes the
    # defaults, so a scope with no motors is not exempt.
    root, _path = _install_with_defaults(tmp_path, None)

    with pytest.raises(InstallationFileError, match=r'motorconfig_defaults\.json'):
        _session(root, model)


def test_the_defaults_are_found_from_any_working_directory(monkeypatch, tmp_path):
    # The scope, which builds the motor driver, resolves from the install.
    # (A Session's own data helpers take the source path they are given.)
    monkeypatch.chdir(tmp_path)
    scope = build_scope(
        simulate=True, sim_model='LS850T', warn_pre_release=False, register_atexit=False
    )
    motorconfig = scope._motion_driver.motorconfig
    assert motorconfig.travel_limit_mm('Z') == SHIPPED_MOTOR_DEFAULTS['Axis Travel Limit']['Z']
    assert (
        motorconfig.usteps_per_mm('Z')
        == SHIPPED_MOTOR_DEFAULTS['Axis Microsteps per mm / Objective']['Z']
    )


def test_a_board_merge_leaves_the_shared_defaults_alone():
    defaults = json.loads(json.dumps(SHIPPED_MOTOR_DEFAULTS))
    shipped_z = defaults['Axis Travel Limit']['Z']
    merged = MotorConfig(defaults)
    other = MotorConfig(defaults)

    merged.update_from_board({'Axis Travel Limit': {'Z': shipped_z + 5}})

    assert merged.travel_limit_mm('Z') == shipped_z + 5
    assert other.travel_limit_mm('Z') == shipped_z
    assert defaults['Axis Travel Limit']['Z'] == shipped_z
