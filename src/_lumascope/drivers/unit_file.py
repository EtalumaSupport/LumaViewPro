# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A 5.0 unit's file (``motorconfig2.json``): made from a field board's own,
judged when a person prepared it, and the lock either file states.

A field board's ``motorconfig.json`` states the unit and its parts together.
The 5.0 board holds the parts' figures itself, by the part's name, so its
file states the unit alone: ``UNIT_FILE_KEYS`` is every key it has. This is
the one reading of the field file as that one (`migrated`), for a board's
bring-up and for the simulated unit.

`judged` is the one judge of a prepared unit file, asked before any board is
touched. The board's own code is the authority on what it takes: whatever
passes here the board takes, and a file it would take may be refused.

`lock_of` reads an OEM's lock, the ``Overwritable`` section, from the files a
board holds.
"""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass

from _lumascope.drivers.motorconfig import (
    IMAGE_CENTER,
    MICROSTEPS,
    MODEL,
    OPTICS,
    SERIAL_NUMBER,
    TURRET,
    UNIT_FILE_KEYS,
    measured_image_center,
)
from _lumascope.lib.real_numbers import is_integer_number

# The unit's file, the one the 5.0 motor build reads (its ``UNIT_FILE``).
MOTOR_UNIT_FILE = 'motorconfig2.json'
# The field firmware's, which stays on the board, unread by a 5.0 build.
FIELD_UNIT_FILE = 'motorconfig.json'

# The Z modules a unit's file may name, the names in the board's parts table.
Z_MODULES = frozenset({'EL-1210', 'EL-1215', 'EL-1225'})

# The Z module a field unit is built with, by the Z microsteps per mm its
# file states: the one figure in it that names the part. EL-1210 and EL-1215
# are one part to the board.
Z_MODULE_BY_MICROSTEPS: Mapping[int, str] = {170666: 'EL-1210', 80630: 'EL-1225'}

# The section that states an OEM's lock, and its flags, each 0 where the OEM
# keeps what it names from being changed: the board's MicroPython, its
# firmware, and its unit's settings.
OVERWRITABLE = 'Overwritable'
UF2 = 'uf2'
MAIN = 'Main'
INI_FILES = 'IniFiles'

_AXES = ('X', 'Y', 'Z', 'T')

# What the field files hold where nothing was measured: the templates' axis
# offsets, and the serial number of a file never filled in.
_UNMEASURED_OFFSETS = {'X': 10078, 'Y': 10078, 'T': -9000}
_UNFILLED_SERIAL = 'ChangeMe'

# Carried as the field file states them.
_CARRIED = (
    MODEL,
    'OpticsSN',
    'Manufacture Date',
    TURRET,
    OPTICS,
    OVERWRITABLE,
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


def _finite(text: str) -> float:
    number = float(text)
    if not math.isfinite(number):
        raise ValueError(f'it holds the number {text}, which is too large')
    return number


def _no_such_number(name: str) -> None:
    raise ValueError(f'it holds {name}, which is no JSON number')


def stated_in(data: bytes) -> dict:
    """What a board's unit file, either one, states.

    Strict JSON: Python's parser takes ``NaN`` and ``Infinity`` and reads a
    number past the largest float as infinity, none of which a board's
    parser reads back once written.

    Raises:
        ValueError: it does not parse, or is not an object.
    """
    stated = json.loads(data, parse_constant=_no_such_number, parse_float=_finite)
    if not isinstance(stated, dict):
        raise ValueError('it is not an object')
    return stated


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

    if IMAGE_CENTER in field:
        center, note = measured_image_center(field[IMAGE_CENTER])
        if center is not None:
            unit[IMAGE_CENTER] = center
        if note is not None:
            notes.append(note)
    if 'LensFocalLength' not in _section(field, OPTICS):
        notes.append("no LensFocalLength: the image scale is the nominal lens's")
    if present['T'] and TURRET not in field:
        notes.append('no TurretPosition: the turret goes to the shipped slots')
    return MigratedUnit(unit, tuple(notes))


def _judge_fan(unit: Mapping) -> None:
    fan = unit.get('Fan')
    if not isinstance(fan, Mapping) or set(fan) != {'HiLo', 'PWM'}:
        raise ValueError('it does not state Fan HiLo and PWM, and those alone')
    if fan['HiLo'] not in ('fitted', 'none'):
        raise ValueError(f"its Fan HiLo is {fan['HiLo']!r}, not 'fitted' or 'none'")
    percent = fan['PWM']
    if percent != 'none' and not (is_integer_number(percent) and 0 <= percent <= 100):
        raise ValueError(f"its Fan PWM is {percent!r}, not 'none' or a whole percent")


def judged(data: bytes) -> dict:
    """What a prepared ``motorconfig2.json`` states, once it is one the board
    takes when written by `unit_file_bytes`.

    Raises:
        ValueError: its words say what is wrong with the file.
    """
    unit = stated_in(data)
    strays = sorted(set(unit) - UNIT_FILE_KEYS)
    if strays:
        raise ValueError(f"it holds {', '.join(strays)}, which a unit's file does not")
    present = _axes_present(unit)
    _offsets(unit, present)
    if present['Z']:
        module = unit.get('Z Module')
        if not isinstance(module, str) or module not in Z_MODULES:
            raise ValueError(f'its Z Module is {module!r}, not one of {sorted(Z_MODULES)}')
    _judge_fan(unit)
    return unit


@dataclass(frozen=True)
class UnitLock:
    """An OEM's lock, as a board's own file states it.

    Attributes:
        file: The file it was read from, by name.
        stated: What that file states.
        damaged: What is wrong with the unit's own file, when the board holds
            one that cannot be read and the field file states the lock in its
            place; None otherwise.
    """

    file: str
    stated: Mapping
    damaged: str | None

    def refusal(self, flag: str) -> str | None:
        """Why what ``flag`` names (``UF2``, ``MAIN``, ``INI_FILES``) may not
        be changed, or None when it may.

        A section or a flag the file lacks locks nothing. One that states
        neither 0 nor 1 refuses: what the OEM meant by it is not known.
        """
        section = self.stated.get(OVERWRITABLE, {})
        if not isinstance(section, Mapping):
            return f"the board's {self.file} states an {OVERWRITABLE} that is not an object"
        value = section.get(flag, 1)
        if not is_integer_number(value) or value not in (0, 1):
            return (
                f"the board's {self.file} states {OVERWRITABLE} {flag} {value!r}, which is not "
                '0 or 1'
            )
        if value == 0:
            return f"the board's {self.file} states {OVERWRITABLE} {flag} 0"
        return None


def lock_of(held: Mapping[str, bytes]) -> UnitLock:
    """The lock of the board holding ``held``, its files by name.

    The unit's file states it, else the field one: a unit whose own file is
    damaged stays as locked as it shipped, and the lock carries what is
    wrong with that file.

    Raises:
        ValueError: neither file can be read, so whether the board is locked
            is not known; its words say what is wrong with each.
    """
    wrong = []
    for name in (MOTOR_UNIT_FILE, FIELD_UNIT_FILE):
        if name not in held:
            wrong.append(f'the board holds no {name}')
            continue
        try:
            stated = stated_in(held[name])
        except ValueError as ex:
            wrong.append(f"the board's {name} cannot be read: {ex}")
            continue
        damaged = wrong[0] if wrong and MOTOR_UNIT_FILE in held else None
        return UnitLock(name, stated, damaged)
    raise ValueError('; '.join(wrong))


def unit_file_bytes(unit: Mapping) -> bytes:
    """``unit`` as the file the board holds, which its ``UNIT`` relays.

    A reply's line is printable ASCII with neither of the language's marks,
    so any other character is written as JSON's own escape, which reads back
    as the character. JSON puts a mark nowhere but inside a string.
    """
    text = json.dumps(unit, indent=2)
    return (text.replace('#', '\\u0023').replace('*', '\\u002a') + '\n').encode('ascii')
