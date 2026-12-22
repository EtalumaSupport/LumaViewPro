# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A field board's ``motorconfig.json`` made into a 5.0 unit's file
(`drivers/unit_file.py`), over the shapes the field units' files have."""

import copy
import json

from _lumascope.drivers.motorconfig import UNIT_FILE_KEYS
from _lumascope.drivers.sim_wire.backend import _MOTORCONFIG_BASE
from _lumascope.drivers.unit_file import migrated, unit_file_bytes

_FIELD = json.loads(_MOTORCONFIG_BASE.read_text())
_MICROSTEPS = 'Axis Microsteps per mm / Objective'


def _made(without=(), **facts):
    field = copy.deepcopy(_FIELD)
    field.update(facts)
    for key in without:
        field.pop(key, None)
    return migrated(field)


def test_the_file_states_the_unit_and_none_of_its_parts_figures():
    unit = _made(
        **{'Serial Number': 'SN12074', 'LEDChannel': {'BF': 3}, 'Channels': {'BF': {}}},
        Mainboard='EL-0940-04 Integrated Mainboard',
    ).unit
    assert set(unit) <= UNIT_FILE_KEYS
    assert (unit['Serial Number'], unit['Mainboard']) == ('12074', 'EL-0940-04')
    assert unit['Channels'] == {'BF': {}}
    assert unit['Optics'] == _FIELD['Optics']


def test_the_z_module_is_the_one_the_microsteps_name_and_none_without_a_z():
    present = {'X': 0, 'Y': 0, 'Z': 0, 'T': 1}
    assert _made(**{_MICROSTEPS: {'Z': 170666}}).unit['Z Module'] == 'EL-1210'
    assert _made(**{_MICROSTEPS: {'Z': 80630}}).unit['Z Module'] == 'EL-1225'
    unit = _made(**{'Axis Present': present, _MICROSTEPS: {'Z': 1}}).unit
    assert 'Z Module' not in unit
    assert set(unit['Axis Offset']) == {'T'}


def test_an_image_centre_written_1050_too_high_is_corrected_and_an_unmeasured_one_left_out():
    stated = {(1089, 1069): (39, 19), (46, -31): (46, -31), (1050, 1050): None, (37, -42): None}
    made = {}
    for x, y in stated:
        centre = _made(ImageCenter={'X': x, 'Y': y}).unit.get('ImageCenter')
        made[x, y] = centre and (centre['X'], centre['Y'])
    assert made == stated


def test_the_fans_are_as_the_field_firmware_reads_them():
    """No shipped unit has a PWM fan: a file that does not say one is
    present has none, and its on/off fan is fitted unless denied."""
    without = ('Fan PWM Behavior',)
    assert _made(without, **{'Fan Behavior': {'Startup': 1}}).unit['Fan'] == {
        'HiLo': 'fitted',
        'PWM': 'none',
    }
    absent = {'Fan PWM Behavior': {'Present': 0, 'Startup': 50}}
    assert _made(**absent).unit['Fan']['PWM'] == 'none'
    pwm = {'Fan Behavior': {'Present': 0}, 'Fan PWM Behavior': {'Present': 1, 'Startup': 50}}
    assert _made(**pwm).unit['Fan'] == {'HiLo': 'none', 'PWM': 50}


def test_what_the_unit_will_run_on_a_shipped_figure_of_is_noted():
    notes = ' '.join(_made(('Optics', 'TurretPosition'), **{'Serial Number': 'ChangeMe'}).notes)
    for fact in ('LensFocalLength', 'TurretPosition', 'ChangeMe'):
        assert fact in notes


def test_a_file_the_board_could_not_take_its_axes_or_fans_from_is_refused():
    wrong = {
        'Axis Present': {'X': 1},
        'Axis Offset': {'X': 1.5, 'Y': 0, 'T': 0},
        _MICROSTEPS: {'Z': 12345},
        'Fan PWM Behavior': {'Present': 1, 'Startup': 101},
    }
    taken = []
    for key, value in wrong.items():
        try:
            _made(**{key: value})
        except ValueError:
            continue
        taken.append(key)
    assert taken == []


def test_the_files_bytes_hold_nothing_a_reply_cannot_carry_and_read_back_whole():
    unit = {'Filterset': 'Custom #2 * 5 \u00b5m'}
    data = unit_file_bytes(unit)
    assert not [byte for byte in data if byte != 10 and (not 32 <= byte <= 126 or byte in b'#*')]
    assert json.loads(data) == unit
