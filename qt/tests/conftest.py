# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt tests' failure files, and their one option: a test that puts a window on the screen runs only when asked.

A test marked ``native_windows`` runs the window on the platform's own
window system, where a person sitting at the machine sees it come and go.
A plain run skips it, naming the flag; ``--native-windows`` runs it.
Every other Qt test draws offscreen: the run
sets ``QT_QPA_PLATFORM=offscreen`` for itself and every process it starts,
so a drive that names no platform never opens a window on the screen. For a
``native_windows`` test, and every fixture it starts, it is removed here
before the test is set up and put back after, so no such test has to
remember to.
"""

import os

import pytest

from tests.failure_files import pytest_configure_node  # noqa: F401
from tests.failure_files import write_failure_file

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


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    # Not tests/conftest.py's own hook: that file imports the API, which an
    # in-process check's process must first take from its installation.
    outcome = yield
    report = outcome.get_result()
    if report.failed:
        write_failure_file(item, report, call)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    # Before the item's fixtures, a module-scoped one included: the drive
    # each starts copies this process's environment.
    if 'native_windows' in item.keywords:
        os.environ.pop('QT_QPA_PLATFORM', None)


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item) -> None:
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption(NATIVE_WINDOWS):
        return
    skip = pytest.mark.skip(reason=f'opens a window on the screen: run with {NATIVE_WINDOWS}')
    for item in items:
        if 'native_windows' in item.keywords:
            item.add_marker(skip)
