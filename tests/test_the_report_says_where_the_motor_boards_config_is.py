# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The support report's logs hold the motor board's config whole, and the report says where.

A motor board states its unit's config at every connect, and ``bringup.log``,
which every support bundle carries, keeps the exchange. The field firmware's
answer was logged as its first 200 characters, so a unit whose file stated a
Z travel of 168 mm sent support a report that did not show it, and the report
said the config was not collected.

Each test reads the log as the report's words tell a person to: from the last
line that opens the window, by the marks ``motor_config.txt`` quotes. A mark
the words name and the log does not hold fails here.
"""

import ast
import copy
import json
import logging

import pytest

from _lumascope.drivers.sim_wire import backend as sim_backend
from _lumascope.lib import log_helpers
from _lumascope.lib.log_helpers import VERBOSE, LogWindow
from _lumascope.modules import tech_support_report
from _lumascope.modules.log_stamp import WINDOW_LAYOUT
from _lumascope.modules.lumascope_api.simulation import SimulatedScope
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.tech_support_report import TechSupportReport
from tests.settings_fixtures import complete_settings


@pytest.fixture
def bringup_log(tmp_path, monkeypatch, caplog):
    """The bring-up window's file, as a process that keeps its logs writes it.

    The suite declines its log files, so the window is hung on the serial
    trace here and the report is told the process keeps logs.
    """
    # a stand-in by design: the suite's process declines its files, and
    # which process kept a log is what the report asks here.
    monkeypatch.setattr(tech_support_report, 'logging_started', lambda: 'lumascope')
    monkeypatch.setattr(log_helpers, '_windows', {})
    path = tmp_path / LogWindow.BRING_UP.value
    file = logging.FileHandler(path, encoding='utf-8')
    file.setFormatter(logging.Formatter(WINDOW_LAYOUT))
    serial = logging.getLogger('LVP.serial')
    caplog.set_level(VERBOSE, logger=serial.name)
    before = list(serial.handlers)
    log_helpers.write_window(
        LogWindow.BRING_UP, file, trace_loggers=(serial,), budget_bytes=1024 * 1024
    )
    yield path
    for handler in set(serial.handlers) - set(before):
        serial.removeHandler(handler)
    file.close()


@pytest.fixture
def bring_up(tmp_path):
    sessions = []

    def _bring_up(simulated_scope=None, **settings):
        session = ScopeSession.create(
            complete_settings(live_folder=str(tmp_path / 'live'), microscope='LS850T', **settings),
            simulate=True,
            simulated_scope=simulated_scope,
        )
        sessions.append(session)
        return session

    yield _bring_up
    for session in sessions:
        session.shutdown()


def _motor_config_words(session, tmp_path) -> str:
    TechSupportReport(session)._step_configbackup(tmp_path)
    return (tmp_path / 'firmware_configs' / 'motor_config.txt').read_text()


def _the_line(words: str, log, mark: str) -> str:
    """This start's one line in ``log`` holding ``mark``, found as ``words`` say to find it."""
    opened = 'bringup.log window opened'
    assert f'"{opened}"' in words and f'"{mark}"' in words, words
    # A start the log rolled over in began in the file before this one.
    assert 'bringup.1.log' in words, words
    lines = log.read_text(encoding='utf-8').splitlines()
    start = max(i for i, line in enumerate(lines) if opened in line)
    (found,) = [line for line in lines[start:] if mark in line]
    return found


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_field_units_whole_config_is_on_the_line_the_report_names(
    bringup_log, bring_up, tmp_path
):
    unit = copy.deepcopy(json.loads(sim_backend._MOTORCONFIG_BASE.read_text()))
    unit['Axis Travel Limit']['Z'] = 168
    session = bring_up(SimulatedScope(unit_config=unit), simulator_tier='firmware')

    line = _the_line(_motor_config_words(session, tmp_path), bringup_log, ' CONFIG -> ')

    logged_reply = line.split(' CONFIG -> ')[1].rpartition(' (')[0]
    assert ast.literal_eval(ast.literal_eval(logged_reply)) == unit


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_5_0_units_file_and_its_travel_are_on_the_lines_the_report_names(
    bringup_log, bring_up, tmp_path
):
    session = bring_up(simulator_tier='firmware', simulator_firmware='5.0')
    words = _motor_config_words(session, tmp_path)

    logged_file = _the_line(words, bringup_log, '>UNIT#').split(" -> '' ")[1].rpartition(' (')[0]
    unit = json.loads('\n'.join(ast.literal_eval(logged_file)))
    assert unit['Serial Number'] == session.scope.diagnostics.motor_info.serial_number

    z_travel_mm = round(session.scope.motion.axis_limits('Z').max_um / 1000)
    assert "'Z present=1 " in (parts := _the_line(words, bringup_log, '>CONFIG#')), parts
    assert f' travel={z_travel_mm} ' in parts.split("'Z present=1 ")[1], parts


def test_a_motor_board_that_did_not_come_up_is_not_blamed_on_a_cable(
    bringup_log, bring_up, tmp_path, monkeypatch
):
    session = bring_up()
    monkeypatch.setattr(type(session.scope), 'motor_connected', property(lambda self: False))

    words = _motor_config_words(session, tmp_path)

    assert words.startswith('Motor board not connected')
    assert 'bring_up.json' in words and 'cable' not in words.lower(), words
