# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Which log a camera driver's line goes to is one rule, held in one place.

Every line goes to ``camera.log``. What the camera is or has become (its
identity, a connect, a configuration) and every fault also go to the main log,
a fault to the errors log besides; the per-command traffic and the debug lines
stay in ``camera.log``. ``CameraLinesForTheMainLog`` holds the rule, so a
driver chooses no file: it writes to the camera logger alone. The rule was a
choice at each call, and the IDS driver's connect was missing from
``camera.log`` and its faults from the main log.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from tests.ast_seams import parse_module
from tests.bench_results import launched_from, linked_checkout

_DRIVERS = 'src/_lumascope/drivers'


def _camera_driver_code():
    """Each camera driver's name and code: its module, or its class where the module holds more."""
    for name in (
        'camera.py',
        'camera_profiles.py',
        'idscamera.py',
        'named_node_camera.py',
        'pyloncamera.py',
        'simulated_camera.py',
    ):
        yield name, parse_module(f'{_DRIVERS}/{name}')
    # The module also holds the USB connection and the LED driver.
    fx2 = parse_module(f'{_DRIVERS}/fx2driver.py')
    (camera,) = (n for n in fx2.body if isinstance(n, ast.ClassDef) and n.name == 'FX2Camera')
    yield 'fx2driver.py FX2Camera', camera


def _main_logger_uses(tree: ast.AST) -> list[int]:
    return [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == 'logger']


def test_a_camera_driver_never_writes_to_the_main_logger_itself():
    offenders = [
        f'{name}:{line}' for name, tree in _camera_driver_code() for line in _main_logger_uses(tree)
    ]
    assert not offenders, (
        'log through log_camera_event (an event) or camera_logger (a command, a fault):\n'
        + '\n'.join(offenders)
    )


def test_the_guard_sees_a_line_written_to_the_main_logger():
    assert _main_logger_uses(ast.parse("def f():\n    logger.info('x')\n")) == [2]


_LINES = """
import sys
import _lumascope.modules.settings_init as settings_init
settings_init.load_debug_setting = lambda directory: False
from _lumascope import lvp_logger
getattr(lvp_logger, sys.argv[1])()
from _lumascope.lib.log_helpers import camera_logger, log_camera_event
camera_logger.info('a command')
log_camera_event('an %s', 'event')
camera_logger.warning('a warning')
camera_logger.error('an error')
import logging
logging.shutdown()
print(lvp_logger.log_dir)
"""


@pytest.mark.parametrize('start', ['start_program_logging', 'start_session_logging'])
def test_events_and_faults_reach_both_logs_once_and_a_command_the_camera_log(tmp_path, start):
    """In a LumaViewPro program and in an integrator's process, which hang the
    main log on different loggers."""
    folder = linked_checkout(tmp_path)
    script = tmp_path / 'camera_lines.py'
    script.write_text(_LINES)
    ran = subprocess.run(
        [sys.executable, str(script), start],
        cwd=str(folder),
        env=launched_from(folder),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert ran.returncode == 0, ran.stderr[-2000:]
    log_dir = Path(ran.stdout.splitlines()[-1])
    lines = ('a command', 'an event', 'a warning', 'an error')
    held = {
        name: [(log_dir / name).read_text(encoding='utf-8').count(line) for line in lines]
        for name in ('camera.log', 'lumaviewpro.log', 'lumaviewpro_errors.log')
    }
    assert held == {
        'camera.log': [1, 1, 1, 1],
        'lumaviewpro.log': [0, 1, 1, 1],
        'lumaviewpro_errors.log': [0, 0, 1, 1],
    }
