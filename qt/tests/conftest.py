# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt tests' one option: a test that puts a window on the screen runs only when asked.

A test marked ``native_windows`` runs the window on the platform's own
window system, where a person sitting at the machine sees it come and go.
A plain run skips it, naming the flag; ``--native-windows`` runs it, as the
run before each commit does. Every other Qt test draws offscreen: the run
sets ``QT_QPA_PLATFORM=offscreen`` for itself and every process it starts,
so a drive that names no platform never opens a window on the screen; a
``native_windows`` test removes it from its own process's environment.
"""

import os

import pytest

NATIVE_WINDOWS = '--native-windows'


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        NATIVE_WINDOWS,
        action='store_true',
        default=False,
        help='Also run the Qt tests that open a window on the screen.',
    )


def pytest_configure(config: pytest.Config) -> None:
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    config.addinivalue_line(
        'markers', f'native_windows: opens a window on the screen; runs only with {NATIVE_WINDOWS}'
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption(NATIVE_WINDOWS):
        return
    skip = pytest.mark.skip(reason=f'opens a window on the screen: run with {NATIVE_WINDOWS}')
    for item in items:
        if 'native_windows' in item.keywords:
            item.add_marker(skip)
