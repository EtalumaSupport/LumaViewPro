# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A support report is a Session member that answers with its ZIP or says why there is none.

The report was a module class only the GUI drove: it caught every failure,
logged it and returned ``None``, and the panel then showed 'Report Failed'
or 'Zip failed' with the reason dropped, on threads of its own. Now
``ScopeSession.make_support_report`` and ``make_logs_zip`` return where the
ZIP is, or raise ``SupportReportNotSavedError`` in the failure's own words,
which the reporter shows; and they run on an executor of their own, so a
Stop never waits behind one. No ``ui`` import here.
"""

from __future__ import annotations

import pathlib
import threading
import zipfile

import pytest

from _lumascope.modules.exceptions import SupportReportNotSavedError
from _lumascope.modules.notification_center import notifications
from _lumascope.modules.tech_support_report import (
    SupportReportKind,
    SupportReportSaved,
    TechSupportReport,
)
from tests.ast_seams import tracked_files

REPO = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture
def session(tmp_path):
    from _lumascope.modules.scope_session import ScopeSession
    from tests.settings_fixtures import complete_settings

    session = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    yield session
    session.shutdown()


def test_a_logs_zip_that_cannot_be_written_says_why(session, monkeypatch, tmp_path):
    # a stand-in by design: a disk that fails the copy, which the simulator
    # cannot produce. A path that cannot be a folder is refused before the
    # zip starts (test_a_path_that_cannot_be_used_is_refused_as_a_request).
    def _fails(self, tmp):
        raise OSError('the disk is full')

    monkeypatch.setattr(TechSupportReport, '_step_logs', _fails)
    with pytest.raises(SupportReportNotSavedError) as raised:
        session.make_logs_zip(output_dir=tmp_path / 'out')
    assert isinstance(raised.value.__cause__, OSError)
    assert str(raised.value).startswith('The logs zip was not saved: the disk is full')


def test_a_zip_that_fails_partway_leaves_no_file_under_its_name(session, monkeypatch, tmp_path):
    # a stand-in by design: a disk that fills while the zip is written, after
    # its first entry, which the simulator cannot produce. A truncated zip
    # under the report's name is taken for the report by whoever finds it.
    def _fills(self, *args, **kwargs):
        raise OSError('the disk is full')

    monkeypatch.setattr(zipfile.ZipFile, 'write', _fills)
    with pytest.raises(SupportReportNotSavedError, match='the disk is full'):
        session.make_logs_zip(output_dir=tmp_path / 'out')
    assert list((tmp_path / 'out').iterdir()) == []


def test_a_support_report_that_fails_says_why(session, monkeypatch, tmp_path):
    def _fails(self, *args):
        raise OSError('the disk is full')

    monkeypatch.setattr(TechSupportReport, '_generate', _fails)
    with pytest.raises(SupportReportNotSavedError, match='the disk is full') as raised:
        session.make_support_report(output_dir=tmp_path / 'out')
    assert raised.value.kind == SupportReportKind.SUPPORT_REPORT
    assert type(raised.value.kind) is SupportReportKind


def test_the_person_is_shown_the_reports_own_words(centre_posts):
    error = SupportReportNotSavedError(SupportReportKind.LOGS_ZIP, OSError('the disk is full'))
    notifications.report_outcome(error, solicited=True, category='ZIP_LOGS')
    shown = [post for post in centre_posts if post.title == 'Support Report Not Saved']
    assert len(shown) == 1
    assert 'the disk is full' in shown[0].message


def test_a_saved_logs_zip_says_where_it_is(session, tmp_path):
    saved = session.make_logs_zip(output_dir=tmp_path / 'out')
    assert saved.path.is_file()
    assert saved.kind == SupportReportKind.LOGS_ZIP
    assert type(saved.kind) is SupportReportKind
    assert saved.title == 'Logs Zip Saved'
    assert str(tmp_path / 'out') in saved.message


def test_a_saved_zip_is_named_by_the_kind_of_work_it_ran_as(session, monkeypatch, tmp_path):
    # A REST client reads one report's kind twice, in the live work while
    # it runs and in the result once it is saved; the two spell it once.
    seen = []
    generate = TechSupportReport.generate_logs_only

    def _read_the_live_work(self, **kwargs):
        seen.extend(item.kind for item in session.live_work.work)
        return generate(self, **kwargs)

    monkeypatch.setattr(TechSupportReport, 'generate_logs_only', _read_the_live_work)
    saved = session.make_logs_zip(output_dir=tmp_path / 'out')

    assert seen == [saved.kind]


def test_a_started_logs_zip_ends_with_where_it_is(session, tmp_path):
    saved = session.start_make_logs_zip(output_dir=tmp_path / 'out').result(timeout=30)

    assert saved.path.is_file()
    assert saved.path.parent == tmp_path / 'out'
    assert saved.kind == SupportReportKind.LOGS_ZIP


def test_a_started_report_returns_before_it_ends_and_its_operation_raises_why(
    session, monkeypatch, tmp_path
):
    # a stand-in by design: a report held, then failing the disk, which the
    # simulator cannot produce (as test_a_support_report_that_fails_says_why).
    started, release = threading.Event(), threading.Event()

    def _held_then_fails(self, *args):
        started.set()
        assert release.wait(timeout=15)
        raise OSError('the disk is full')

    monkeypatch.setattr(TechSupportReport, '_generate', _held_then_fails)
    report = session.start_make_support_report(output_dir=tmp_path / 'out')
    assert started.wait(timeout=5)
    running = report.done()
    release.set()

    with pytest.raises(SupportReportNotSavedError, match='the disk is full') as raised:
        report.result(timeout=15)
    assert running is False
    assert raised.value.kind == SupportReportKind.SUPPORT_REPORT


def test_a_saved_report_names_the_folder_it_is_in_not_the_desktop():
    saved = SupportReportSaved(
        pathlib.Path('/home/someone/SN1-TSR.zip'), SupportReportKind.SUPPORT_REPORT
    )
    assert saved.message.startswith('Saved to /home/someone:')
    assert 'Desktop' not in saved.message


def test_a_stop_does_not_wait_behind_a_report(session):
    # The report holds the diagnostics executor for minutes; a Stop goes
    # through the worker pool, which it does not hold.
    started, release = threading.Event(), threading.Event()

    def _report():
        started.set()
        release.wait(timeout=15)

    bundle = session.executor_bundle
    bundle.diagnostics_executor.put(_task(_report))
    assert started.wait(timeout=5)
    try:
        stopped = threading.Event()
        bundle.worker_pool.put(_task(stopped.set))
        assert stopped.wait(timeout=5), 'a Stop waited behind the support report'
    finally:
        release.set()


def _task(action):
    from _lumascope.modules.sequential_io_executor import IOTask

    return IOTask(action=action)


@pytest.mark.parametrize('words', ['TechSupportReport(', "'Report Failed'", "'Zip failed'"])
def test_the_gui_neither_builds_nor_words_a_report(words):
    # The panel calls the Session's members and shows what they answer; it
    # neither constructs the report nor writes its own failure.
    hits = [
        str(path.relative_to(REPO))
        for path in [REPO / rel for rel in tracked_files(('ui',))]
        if words in path.read_text(encoding='utf-8')
    ]
    assert hits == []


def test_the_diagnostics_executor_is_reported_and_stopped_with_the_bundle(tmp_path):
    from _lumascope.modules.scope_session import ScopeSession
    from tests.settings_fixtures import complete_settings

    session = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    bundle = session.executor_bundle
    try:
        assert 'DIAGNOSTICS' in bundle.snapshot()
    finally:
        session.shutdown()
    assert bundle.diagnostics_executor.pending_shutdown


def test_the_panel_submits_the_report_with_the_members_budget(monkeypatch):
    # The panel names the member it calls, so the task carries that member's
    # declared budget and a report that takes minutes is not a slow task.
    import types

    import _lumascope.modules.app_context as app_context
    import ui.microscope_settings as panel
    import ui.progress_popup as progress_popup

    class _Popup:
        def __init__(self, **kwargs):
            pass

        def open(self):
            pass

        def dismiss(self):
            pass

    submitted = {}
    session = types.SimpleNamespace(
        make_support_report=lambda **kwargs: None,
        executor_bundle=types.SimpleNamespace(diagnostics_executor=object()),
    )
    monkeypatch.setattr(app_context, 'ctx', types.SimpleNamespace(session=session))
    monkeypatch.setattr(progress_popup, 'CustomPopup', _Popup)
    monkeypatch.setattr(
        panel, 'submit_reported', lambda call, redraw, label, **kwargs: submitted.update(kwargs)
    )
    host = types.SimpleNamespace()
    host._make_zip = types.MethodType(panel.MicroscopeSettings._make_zip, host)
    panel.MicroscopeSettings._start_support_report(host)

    assert submitted['budget_of'] is session.make_support_report
    assert submitted['lane'] is session.executor_bundle.diagnostics_executor
