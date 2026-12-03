# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A board's own motor-config figure is judged by its section's rule when it is merged.

`MotorConfig.update_from_board` drops a board figure its section's rule in
the figure table refuses, logging it by name, and the shipped figure
answers. Before, only the travel and the travel margin were judged by
their rules; every other section was checked only for being a number, so
a board's microsteps of 0 or an antibacklash of -5 was merged and read as
the unit's own figure. The travel's own cases, through the driver on the
wire: `test_the_el0940_limits_sit_a_margin_inside_the_far_ends.py`.
"""

import logging

from _lumascope.drivers.motorconfig import MotorConfig
from tests.motorconfig_fixtures import SHIPPED_MOTOR_DEFAULTS

# (section, key, a figure its rule refuses, the reader that answers it)
REFUSED_BOARD_FIGURES = (
    ('Axis Microsteps per mm / Objective', 'Z', 0, lambda c: c.usteps_per_mm('Z')),
    ('Axis antibacklash', 'Z', -5, lambda c: c.antibacklash_um('Z')),
    ('Initial Position after home', 'Z', -1, lambda c: c.position_after_home_usteps('Z')),
    ('TurretPosition', '2', 'east', lambda c: c.turret_position_usteps(2)),
    ('Z Focus on Stage Floor', 'Z', 0, lambda c: c.floor_focus_z_um()),
)


def test_a_board_figure_its_sections_rule_refuses_is_dropped_for_the_default(caplog):
    shipped = MotorConfig(SHIPPED_MOTOR_DEFAULTS)
    offenders = []
    for section, key, figure, read in REFUSED_BOARD_FIGURES:
        config = MotorConfig(SHIPPED_MOTOR_DEFAULTS)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            config.update_from_board({section: {key: figure}})
        told = any(
            f'Rejecting board value {section}.{key}=' in r.getMessage() for r in caplog.records
        )
        if read(config) != read(shipped) or not told:
            offenders.append((section, key, figure, read(config), told))

    assert offenders == []


def test_a_board_figure_its_sections_rule_accepts_is_the_units_own():
    config = MotorConfig(SHIPPED_MOTOR_DEFAULTS)

    config.update_from_board(
        {
            'TurretPosition': {'2': 80360},
            'Axis antibacklash': {'Z': 30},
            'Z Focus on Stage Floor': {'Z': 4.5},
        }
    )

    assert (
        config.turret_position_usteps(2),
        config.antibacklash_um('Z'),
        config.floor_focus_z_um(),
    ) == (80360, 30, 4500.0)
