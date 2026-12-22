# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A 5.0 unit's file (``motorconfig2.json``) made from a field board's own.

A field board's ``motorconfig.json`` states the unit and its parts together.
The 5.0 board holds the parts' figures itself, by the part's name, so its
file states the unit alone: ``UNIT_FILE_KEYS`` is every key it has. This is
the one reading of the field file as that one, for a board's bring-up and
for the simulated unit.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass

from _lumascope.drivers.motorconfig import MICROSTEPS, MODEL, OPTICS, SERIAL_NUMBER, TURRET
from _lumascope.lib.real_numbers import is_integer_number

# The Z module a field unit is built with, by the Z microsteps per mm its
# file states: the one figure in it that names the part. EL-1210 and EL-1215
# are one part to the board.
Z_MODULE_BY_MICROSTEPS: Mapping[int, str] = {170666: 'EL-1210', 80630: 'EL-1225'}

_AXES = ('X', 'Y', 'Z', 'T')

# Six units' image centers were written 1050 too high on both axes; no other
# unit's reaches 130, so the two cannot be mistaken for one another.
_CENTER_OFFSET = 1050

# What the field files hold where nothing was measured: the templates' image
# center and axis offsets, and the serial number of a file never filled in.
_UNMEASURED_CENTER = (37, -42)
_UNMEASURED_OFFSETS = {'X': 10078, 'Y': 10078, 'T': -9000}
_UNFILLED_SERIAL = 'ChangeMe'

# Carried as the field file states them.
_CARRIED = (
    MODEL,
    'OpticsSN',
    'Manufacture Date',
    TURRET,
    OPTICS,
    'Overwritable',
    'Channels',
    'Filterset',
)


@dataclass(frozen=True)
class MigratedUnit:
    """A unit's file made from its field one.

    Attributes:
        unit: What the file states.
        notes: What a person should know of it, a line each: a figure the
            unit will run on the shipped one of, or one corrected or left
            out. None of them stops the board running.
    """

    unit: dict
    notes: tuple[str, ...]


def _axes_present(field: Mapping) -> dict[str, int]:
    present = field.get('Axis Present')
    if not isinstance(present, Mapping) or set(present) != set(_AXES):
        raise ValueError('it does not state Axis Present for X, Y, Z and T')
    if not all(is_integer_number(present[axis]) and present[axis] in (0, 1) for axis in _AXES):
        raise ValueError('it states an Axis Present that is not 0 or 1')
    return {axis: present[axis] for axis in _AXES}


def _offsets(field: Mapping, present: Mapping[str, int]) -> dict[str, int]:
    """The measured offset of each axis the unit has but Z, whose offset is
    its module's."""
    stated = field.get('Axis Offset')
    offsets = {}
    for axis in _UNMEASURED_OFFSETS:
        if not present[axis]:
            continue
        if not isinstance(stated, Mapping) or not is_integer_number(stated.get(axis)):
            raise ValueError(f'it does not state a whole Axis Offset for {axis}')
        offsets[axis] = stated[axis]
    return offsets


def _z_module(field: Mapping) -> str:
    microsteps = field.get(MICROSTEPS)
    per_mm = microsteps.get('Z') if isinstance(microsteps, Mapping) else None
    module = Z_MODULE_BY_MICROSTEPS.get(per_mm) if is_integer_number(per_mm) else None
    if module is None:
        raise ValueError(f'its Z microsteps per mm, {per_mm!r}, are no Z module known here')
    return module


def _section(field: Mapping, key: str) -> Mapping:
    """A section of the field file, empty when it has none."""
    section = field.get(key, {})
    if not isinstance(section, Mapping):
        raise ValueError(f'its {key} is not an object')
    return section


def _fans(field: Mapping) -> dict[str, str | int]:
    """The fans as the field firmware reads them: the on/off fan is fitted
    unless the file says it is not, and the PWM fan only when it says so."""
    pwm = _section(field, 'Fan PWM Behavior')
    percent: str | int = 'none'
    if pwm.get('Present') == 1:
        percent = pwm.get('Startup')
        if not is_integer_number(percent) or not 0 <= percent <= 100:
            raise ValueError(f'its PWM fan starts at {percent!r}, which is no percent')
    on_off = _section(field, 'Fan Behavior').get('Present', 1)
    return {'HiLo': 'none' if on_off == 0 else 'fitted', 'PWM': percent}


def _image_center(field: Mapping, notes: list[str]) -> dict[str, int] | None:
    """The measured image center, or None where none was measured."""
    stated = _section(field, 'ImageCenter')
    center = (stated.get('X'), stated.get('Y'))
    if not all(is_integer_number(value) for value in center):
        return None
    if center == _UNMEASURED_CENTER or center == (_CENTER_OFFSET, _CENTER_OFFSET):
        notes.append(f'ImageCenter {center[0]}/{center[1]} was never measured: left out')
        return None
    if min(center) >= _CENTER_OFFSET:
        x, y = (value - _CENTER_OFFSET for value in center)
        notes.append(f'ImageCenter {center[0]}/{center[1]} corrected to {x}/{y}')
        return {'X': x, 'Y': y}
    return {'X': center[0], 'Y': center[1]}


def migrated(field: Mapping) -> MigratedUnit:
    """The unit's file made from ``field``, a field board's ``motorconfig.json``.

    A key the field file lacks is left out, and what the unit then runs on
    is among the notes.

    Raises:
        ValueError: the board could not take its axes or its fans from the
            result; its words say what of ``field`` is wrong.
    """
    notes: list[str] = []
    present = _axes_present(field)
    unit = {key: field[key] for key in _CARRIED if key in field}

    serial = field.get(SERIAL_NUMBER)
    if serial is None or serial == _UNFILLED_SERIAL:
        notes.append(f'the unit has no serial number of its own ({serial!r})')
    if serial is not None:
        serial = str(serial)
        unit[SERIAL_NUMBER] = serial[2:] if serial.upper().startswith('SN') else serial
    if 'Mainboard' in field:
        # The field files follow the part number with its description.
        unit['Mainboard'] = str(field['Mainboard']).partition(' ')[0]

    unit['Axis Present'] = present
    unit['Axis Offset'] = _offsets(field, present)
    unmeasured = [
        axis for axis, offset in unit['Axis Offset'].items() if offset == _UNMEASURED_OFFSETS[axis]
    ]
    if unmeasured:
        notes.append(f"Axis Offset of {', '.join(unmeasured)} is still the template's")
    if present['Z']:
        unit['Z Module'] = _z_module(field)
    unit['Fan'] = _fans(field)

    center = _image_center(field, notes)
    if center is not None:
        unit['ImageCenter'] = center
    if 'LensFocalLength' not in _section(field, OPTICS):
        notes.append("no LensFocalLength: the image scale is the nominal lens's")
    if present['T'] and TURRET not in field:
        notes.append('no TurretPosition: the turret goes to the shipped slots')
    return MigratedUnit(unit, tuple(notes))


def unit_file_bytes(unit: Mapping) -> bytes:
    """``unit`` as the file the board holds, which its ``UNIT`` relays.

    A reply's line is printable ASCII with neither of the language's marks,
    so any other character is written as JSON's own escape, which reads back
    as the character. JSON puts a mark nowhere but inside a string.
    """
    text = json.dumps(unit, indent=2)
    return (text.replace('#', '\\u0023').replace('*', '\\u002a') + '\n').encode('ascii')
