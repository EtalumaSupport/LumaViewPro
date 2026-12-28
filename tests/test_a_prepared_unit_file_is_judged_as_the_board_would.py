# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A prepared ``motorconfig2.json`` is judged before any board is touched
(`unit_file.judged`): whatever passes, the 5.0 motor build takes. An OEM's
lock is read from a board's own files (`unit_file.lock_of`).

The build is the one LumaViewPro carries, booted on the simulated board.
"""

import copy
import json

import pytest

from _lumascope.drivers.board_link import BoardLink
from _lumascope.drivers.exceptions import BoardReportedError
from _lumascope.drivers.sim_wire.backend import MOTOR_DEVICE, MotorBoardSpec, SimWireBackend
from _lumascope.drivers.sim_wire.port import EmulatedBoard
from _lumascope.drivers.unit_file import (
    FIELD_UNIT_FILE,
    INI_FILES,
    MAIN,
    MOTOR_UNIT_FILE,
    UF2,
    judged,
    lock_of,
    unit_file_bytes,
)

# How long a reply may take before a test fails: a bound on a failure, never a
# wait a pass depends on.
_PATIENCE_S = 10.0

_SPEC = MotorBoardSpec('LS850T', frozenset('XYZT'), dialect='5.0')


def _file(without=(), **facts) -> bytes:
    """The simulated unit's file with ``facts`` stated and ``without`` left out."""
    unit = copy.deepcopy(_SPEC.unit_file())
    unit.update({name.replace('_', ' '): fact for name, fact in facts.items()})
    for key in without:
        del unit[key]
    return json.dumps(unit).encode()


_Z_ALONE = {'X': 0, 'Y': 0, 'Z': 1, 'T': 0}

# Files the board takes, each a different shape of what it reads.
_TAKEN = {
    'the unit as it ships': _file(),
    'an EL-1215': _file(Z_Module='EL-1215'),
    'an EL-1225': _file(Z_Module='EL-1225'),
    'Z alone, no offsets': _file(('Axis Offset',), Axis_Present=_Z_ALONE),
    'no Z and no module': _file(('Z Module',), Axis_Present={'X': 1, 'Y': 1, 'Z': 0, 'T': 0}),
    'no fans': _file(Fan={'HiLo': 'none', 'PWM': 'none'}),
    'a PWM fan at a percent': _file(Fan={'HiLo': 'fitted', 'PWM': 100}),
    # Written raw, UNIT could not relay any of these characters.
    'marks and characters outside ASCII': _file(Filterset='#2 * 5 \u00b5m \U0001f52c \x7f'),
    'a byte order mark': b'\xef\xbb\xbf' + _file(),
}

# Files the board cannot take, or whose answers it could not give back.
_REFUSED_BY_THE_BOARD = {
    'cut short': _file()[:-1],
    'not an object': b'[]',
    'NaN': _file(OpticsSN=float('nan')),
    'Infinity': _file(OpticsSN=float('inf')),
    'no axes stated': _file(('Axis Present',)),
    'an axis missing': _file(Axis_Present={'X': 1, 'Y': 1, 'Z': 1}),
    'an axis true': _file(Axis_Present={'X': True, 'Y': 1, 'Z': 1, 'T': 1}),
    'an axis 2': _file(Axis_Present={'X': 2, 'Y': 1, 'Z': 1, 'T': 1}),
    'no offsets': _file(('Axis Offset',)),
    'an offset with a point': _file(Axis_Offset={'X': 1.0, 'Y': 0, 'T': 0}),
    'an axis with no offset': _file(Axis_Offset={'X': 0, 'Y': 0}),
    'no module': _file(('Z Module',)),
    'an unknown module': _file(Z_Module='EL-1200'),
    'a module that is a list': _file(Z_Module=['EL-1210']),
    'no fans stated': _file(('Fan',)),
    'a third fan': _file(Fan={'HiLo': 'none', 'PWM': 'none', 'Third': 'none'}),
    'an on/off fan of 1': _file(Fan={'HiLo': 1, 'PWM': 'none'}),
    'a percent past 100': _file(Fan={'HiLo': 'none', 'PWM': 101}),
    'a percent with a point': _file(Fan={'HiLo': 'none', 'PWM': 50.0}),
}

# Files refused here that the board would take.
_REFUSED_HERE_ALONE = {
    # Written back it would be Infinity, which the board's parser refuses.
    'a number past the largest float': _file(OpticsSN=0).replace(
        b'"OpticsSN": 0', b'"OpticsSN": 1e999'
    ),
    "a part's figure": _file(Axis_Travel_Limit={'X': 5}),
    'a key misspelt': _file(Serial_number='12074'),
}


def _judged_or_none(data: bytes) -> dict | None:
    try:
        return judged(data)
    except ValueError:
        return None


def _the_board_takes(data: bytes) -> bool:
    """Whether the carried motor build, booted with ``data`` as its unit's
    file, has its axes and its fans and gives the file back."""
    image = _SPEC.image()
    image.files[MOTOR_UNIT_FILE] = data
    backend = SimWireBackend(None)
    backend.motor_board = EmulatedBoard(image)
    link = BoardLink(backend, MOTOR_DEVICE, '[unit file]')
    try:
        for command in ('CONFIG', 'FAN'):
            link.ask(command, timeout_s=_PATIENCE_S)
        relayed = link.ask('UNIT', timeout_s=_PATIENCE_S).data
    except BoardReportedError:
        return False
    finally:
        link.close()
    return '\n'.join(relayed) + '\n' == data.decode()


def test_a_file_the_board_could_not_take_or_with_a_key_of_no_units_file_is_refused():
    wrong = {**_REFUSED_BY_THE_BOARD, **_REFUSED_HERE_ALONE}
    assert [name for name, data in wrong.items() if _judged_or_none(data) is not None] == []


@pytest.mark.firmware_tier
def test_every_file_that_passes_is_one_the_board_takes_as_it_is_written():
    passed = {name: _judged_or_none(data) for name, data in _TAKEN.items()}
    assert [name for name, unit in passed.items() if unit is None] == []
    assert [
        name for name, unit in passed.items() if not _the_board_takes(unit_file_bytes(unit))
    ] == []


@pytest.mark.firmware_tier
def test_the_files_refused_for_the_boards_sake_are_ones_it_does_not_take():
    """The table's own claim: the refusals are the board's rules, not rules
    of this side's making."""
    assert [name for name, data in _REFUSED_BY_THE_BOARD.items() if _the_board_takes(data)] == []


# ---------------------------------------------------------------------------
# The lock
# ---------------------------------------------------------------------------

_FLAGS = (UF2, MAIN, INI_FILES)


def _refused(section) -> set[str]:
    """The flags whose change a board stating ``section`` refuses."""
    lock = lock_of({MOTOR_UNIT_FILE: json.dumps({'Overwritable': section}).encode()})
    return {flag for flag in _FLAGS if lock.refusal(flag) is not None}


def test_each_flag_at_0_locks_what_it_names_alone():
    for flag in _FLAGS:
        assert _refused(dict.fromkeys(_FLAGS, 1) | {flag: 0}) == {flag}


def test_a_section_or_a_flag_not_stated_locks_nothing():
    lock = lock_of({MOTOR_UNIT_FILE: b'{}'})
    assert [flag for flag in _FLAGS if lock.refusal(flag) is not None] == []
    assert _refused({}) == set()
    assert _refused({MAIN: 0}) == {MAIN}


def test_a_flag_neither_0_nor_1_refuses_and_a_section_that_is_no_object_refuses_all():
    for wrong in (2, '1', True, False, 1.0, None):
        assert _refused({UF2: wrong}) == {UF2}, wrong
    for wrong in (None, 1, [], 'none'):
        assert _refused(wrong) == set(_FLAGS), wrong


def test_the_lock_is_the_unit_files_else_the_field_ones():
    """A damaged unit file leaves a unit as locked as it shipped, and the
    damage is told with the lock."""
    locked, open_ = b'{"Overwritable": {"Main": 0}}', b'{"Overwritable": {"Main": 1}}'
    read_from = {}
    for name, held in {
        'both': {MOTOR_UNIT_FILE: open_, FIELD_UNIT_FILE: locked},
        'a damaged unit file': {MOTOR_UNIT_FILE: b'[]', FIELD_UNIT_FILE: locked},
        'the field file alone': {FIELD_UNIT_FILE: locked},
    }.items():
        lock = lock_of(held)
        read_from[name] = (lock.file, lock.refusal(MAIN) is not None, lock.damaged)

    assert read_from == {
        'both': (MOTOR_UNIT_FILE, False, None),
        'a damaged unit file': (
            FIELD_UNIT_FILE,
            True,
            f"the board's {MOTOR_UNIT_FILE} cannot be read: it is not an object",
        ),
        'the field file alone': (FIELD_UNIT_FILE, True, None),
    }


def test_a_lock_neither_file_states_is_an_error_that_says_what_is_wrong_with_each():
    with pytest.raises(ValueError) as told:
        lock_of({MOTOR_UNIT_FILE: b'[]'})

    assert f'{MOTOR_UNIT_FILE} cannot be read: it is not an object' in str(told.value)
    assert f'holds no {FIELD_UNIT_FILE}' in str(told.value)
