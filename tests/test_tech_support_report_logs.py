# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A support report says when the logs it carries are not its process's.

A process that declined LumaViewPro's log files (``configure_logging(log_files=False)``)
wrote none, so the log folder a report collects, if there is one, is another
LumaViewPro process's. The report states it beside the logs instead of
passing them off as the reporting process's own; a process that started its
files states nothing. The process's folder is the one its logger writes
(``lvp_logger.log_dir``), and a session's installation's logs come too only
when it is not the process's installation.
"""

import pathlib

from _lumascope import lvp_logger
from _lumascope.modules import tech_support_report
from _lumascope.modules.path_utils import get_log_dir, get_source_root
from _lumascope.modules.tech_support_report import TechSupportReport
from tests.installation_fixtures import process_logs_at


def _logs_step(session, tmp_path, monkeypatch, started):
    # a stand-in by design: the process's logging state, which the suite's
    # conftest replaces with a mock and which a test process cannot start twice
    monkeypatch.setattr(tech_support_report, 'logging_started', lambda: started)
    process_log = process_logs_at(monkeypatch, tmp_path / 'process') / 'lumaviewpro.log'
    process_log.write_text('another process\n')
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    TechSupportReport(session=session)._step_logs(bundle)
    return bundle


def test_a_report_from_a_declined_process_says_its_logs_are_another_processs(
    sim_session_on_its_own_installation, tmp_path, monkeypatch
):
    logs = _logs_step(sim_session_on_its_own_installation, tmp_path, monkeypatch, 'declined')
    logs = logs / 'logs'

    assert (logs / 'LVP_Log' / 'lumaviewpro.log').read_text() == 'another process\n'
    assert (logs / 'NOT_THIS_PROCESS.txt').read_text() == (
        'This process started no log files (configure_logging(log_files=False)). '
        "Any logs here are another LumaViewPro process's.\n"
    )


def test_a_report_from_a_process_that_started_its_files_says_nothing_of_it(
    sim_session_on_its_own_installation, tmp_path, monkeypatch
):
    logs = _logs_step(sim_session_on_its_own_installation, tmp_path, monkeypatch, 'lumascope')

    assert not (logs / 'logs' / 'NOT_THIS_PROCESS.txt').exists()


def test_a_session_on_another_installation_brings_that_installations_logs(
    sim_session_on_its_own_installation, tmp_path, monkeypatch
):
    # A characterization run or a probe writes under the session's
    # installation; a script's session can run on one that is not the
    # process's, and the report carries both.
    session = sim_session_on_its_own_installation
    result = get_log_dir(session.scope.installation_path) / 'characterization_results' / 'run.csv'
    result.parent.mkdir(parents=True)
    result.write_text('result\n')

    bundle = _logs_step(session, tmp_path, monkeypatch, 'lumascope')

    carried = bundle / 'session_installation_logs' / 'LVP_Log' / 'characterization_results'
    assert (carried / 'run.csv').read_text() == 'result\n'
    assert (bundle / 'logs' / 'LVP_Log' / 'lumaviewpro.log').read_text() == 'another process\n'


def test_a_suite_report_carries_the_runs_log_folder_and_nothing_of_the_checkouts(
    sim_session, tmp_path
):
    # The suite's session runs on the checkout's installation, as the
    # process does; what that checkout's logs/ holds (a bench's
    # characterization series) never reaches a report the suite makes.
    written = pathlib.Path(lvp_logger.log_dir) / 'written_by_this_run.log'
    written.write_text('this run\n')
    try:
        bundle = tmp_path / 'bundle'
        bundle.mkdir()
        TechSupportReport(session=sim_session)._step_logs(bundle)
    finally:
        written.unlink()

    assert (bundle / 'logs' / 'LVP_Log' / 'written_by_this_run.log').read_text() == 'this run\n'
    assert not (bundle / 'session_installation_logs').exists()
    assert not pathlib.Path(lvp_logger.log_dir).is_relative_to(get_source_root())
