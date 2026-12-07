# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A simulated motor board on the 5.0 firmware (`MotorBoardSpec`, dialect
'5.0'): the motor build's own files, the unit's file the board reads, and the
model of its two drivers, so the board boots as the unit its spec states.

What the board says is read through the host's link, from the firmware
running in the simulator's MicroPython 1.29.0.
"""

import time

import pytest

from _lumascope.drivers.board_link import BoardLink
from _lumascope.drivers.sim_wire.backend import (
    EL0940_Z_MODULE,
    MOTOR_DEVICE,
    El0940BuildSpec,
    MotorBoardSpec,
)
from _lumascope.drivers.sim_wire.port import EmulatedBoard, EmulatedPort

# How long a reply may take before a test fails: a bound on a failure, never a
# wait a pass depends on.
_PATIENCE_S = 10.0
# The same, for a whole home.
_HOME_PATIENCE_S = 60.0

# POS's flags for an axis whose zero a home has set, and for one in a home.
_HOMED = 0x10
_IN_A_HOME = 0x20


@pytest.fixture
def booted():
    """booted(axes): the link to a 5.0 motor board of a unit with those axes,
    and the spec it was built from."""
    ports = []

    def booted(axes):
        spec = MotorBoardSpec('LS850T', frozenset(axes), dialect='5.0')
        port = EmulatedPort(
            EmulatedBoard(spec.image()), port=MOTOR_DEVICE, baudrate=115200, write_timeout=1
        )
        ports.append(port)
        return BoardLink(port, '[motor 5.0]'), spec

    yield booted
    for port in ports:
        port.close()


def _stated(line):
    """A CONFIG line's axis and its values by name."""
    axis, *values = line.split()
    return axis, dict(value.split('=') for value in values)


@pytest.mark.firmware_tier
def test_the_board_boots_as_the_unit_its_spec_states(booted):
    """The unit file the image carries is one the firmware takes: the board
    finds its four motors and states each axis with the unit's own offset,
    and Z as its module's part."""
    link, spec = booted('XYZT')
    offsets = spec.motorconfig()['Axis Offset']

    info = dict(
        value.split('=') for value in link.ask('INFO', timeout_s=_PATIENCE_S).values.split()
    )
    config = link.ask('CONFIG', timeout_s=_PATIENCE_S)

    assert (info['board'], info['motors']) == ('motor', 'XYZT')
    assert config.values == f'z_module={EL0940_Z_MODULE}'
    stated = dict(_stated(line) for line in config.data)
    assert {axis: values['present'] for axis, values in stated.items()} == dict.fromkeys(
        'XYZT', '1'
    )
    assert {axis: int(stated[axis]['offset']) for axis in 'XYT'} == {
        axis: offsets[axis] for axis in 'XYT'
    }


@pytest.mark.firmware_tier
def test_a_unit_with_z_alone_boots_with_z_alone(booted):
    """An axis the spec's unit lacks is absent in the board's own answer, and
    the unit's file states no offset for it."""
    link, spec = booted('Z')

    config = link.ask('CONFIG', timeout_s=_PATIENCE_S)

    assert spec.unit_file()['Axis Offset'] == {}
    assert {axis: values['present'] for axis, values in map(_stated, config.data)} == {
        'X': '0',
        'Y': '0',
        'Z': '1',
        'T': '0',
    }


@pytest.mark.firmware_tier
def test_a_full_home_ends_with_every_axis_homed_at_its_position_after_home(booted):
    """The stage the drivers' model moves is the one the board's parts are
    for: a home of all four axes finds each flag and ends, in the simulator's
    instant timing, with X, Y and Z where the unit rests after a home."""
    link, spec = booted('XYZT')
    after_home = spec.motorconfig()['Initial Position after home']

    link.ask('HOME', timeout_s=_PATIENCE_S)
    ends = time.monotonic() + _HOME_PATIENCE_S
    while True:
        axes = {
            axis: values.split(',')
            for axis, values in (
                stated.split('=')
                for stated in link.ask('POS', timeout_s=_PATIENCE_S).values.split()
            )
        }
        if not any(int(values[2], 16) & _IN_A_HOME for values in axes.values()):
            break
        assert time.monotonic() < ends, f'the home had not ended: {axes}'

    # Three values an axis: one whose home ended short states why as a fourth.
    assert {axis: (len(values), int(values[2], 16) & _HOMED) for axis, values in axes.items()} == (
        dict.fromkeys('XYZT', (3, _HOMED))
    )
    assert {axis: int(axes[axis][0]) for axis in 'XYZ'} == {
        axis: after_home[axis] for axis in 'XYZ'
    }


def test_a_field_units_config_is_refused_as_a_5_0_boards_unit_file():
    """A unit's motorconfig.json names no Z module, so a 5.0 board is never
    built from one."""
    unit_config = MotorBoardSpec('LS850T', frozenset('XYZT')).motorconfig()

    with pytest.raises(ValueError, match='names no Z module'):
        MotorBoardSpec.for_unit(unit_config, dialect='5.0')


def test_the_motor_build_is_refused_as_a_board_with_no_hardware():
    """The motor build drives its chips at boot, so the spec of a build that
    drives none refuses it and names the spec that gives it its drivers."""
    with pytest.raises(ValueError, match=r"MotorBoardSpec\(dialect='5\.0'\)"):
        El0940BuildSpec('motor')
