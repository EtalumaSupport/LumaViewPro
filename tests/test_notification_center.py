# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Tests for the centralized notification system."""

import logging
import operator
import threading
import time

import pytest

# Heavy deps are mocked by tests/conftest.py at module-import time.

from _lumascope.modules.notification_center import NotificationCenter, Severity, Notification


class TestNotificationCenter:
    """Core notification bus tests."""

    def test_listener_receives_notification(self):
        nc = NotificationCenter()
        received = []
        nc.add_listener(lambda n: received.append(n), min_severity=Severity.WARNING)
        nc.warning('Test', 'Title', 'Message')
        assert len(received) == 1
        assert received[0].title == 'Title'
        assert received[0].category == 'Test'
        assert received[0].severity == Severity.WARNING

    def test_severity_filter(self):
        nc = NotificationCenter()
        received = []
        nc.add_listener(lambda n: received.append(n), min_severity=Severity.ERROR)
        nc.info('Test', 'Info', 'msg')
        nc.warning('Test', 'Warn', 'msg')
        nc.error('Test', 'Err', 'msg')
        assert len(received) == 1
        assert received[0].severity == Severity.ERROR

    def test_each_severity_is_logged_at_its_logging_level(self, caplog):
        nc = NotificationCenter()
        with caplog.at_level(logging.DEBUG, logger='LVP.notifications'):
            for severity in Severity:
                nc.notify(severity, 'Test', severity.name, 'msg')
        assert [
            (r.getMessage(), r.levelno) for r in caplog.records if r.name == 'LVP.notifications'
        ] == [
            ('[Test] DEBUG: msg', logging.DEBUG),
            ('[Test] INFO: msg', logging.INFO),
            ('[Test] NOTICE: msg', 25),
            ('[Test] WARNING: msg', logging.WARNING),
            ('[Test] ERROR: msg', logging.ERROR),
            ('[Test] CRITICAL: msg', logging.CRITICAL),
        ]

    def test_two_severities_are_ordered_by_their_levels_never_their_names(self):
        assert Severity.INFO.level < Severity.NOTICE.level < Severity.WARNING.level
        for compare in (
            lambda: Severity.INFO < Severity.ERROR,
            lambda: Severity.INFO <= Severity.ERROR,
            lambda: Severity.INFO > Severity.ERROR,
            lambda: Severity.INFO >= Severity.ERROR,
            # A plain string on the left still reaches Severity's own comparison.
            lambda: operator.gt('ERROR', Severity.INFO),
        ):
            with pytest.raises(TypeError, match=r'\.level'):
                compare()

    def test_debug_listener_gets_everything(self):
        nc = NotificationCenter()
        received = []
        nc.add_listener(lambda n: received.append(n), min_severity=Severity.DEBUG)
        nc.debug('A', 'D', 'm')
        nc.info('A', 'I', 'm')
        nc.warning('A', 'W', 'm')
        nc.error('A', 'E', 'm')
        nc.critical('A', 'C', 'm')
        assert len(received) == 5

    def test_dedup_suppresses_within_window(self):
        nc = NotificationCenter(dedup_window_s=1.0)
        received = []
        nc.add_listener(lambda n: n.shown and received.append(n), min_severity=Severity.ERROR)
        nc.error('Motor', 'Timeout', 'msg1')
        nc.error('Motor', 'Timeout', 'msg2')  # same category+title
        nc.error('Motor', 'Timeout', 'msg3')
        assert len(received) == 1  # only first fires

    def test_dedup_allows_after_window(self):
        nc = NotificationCenter(dedup_window_s=0.05)
        received = []
        nc.add_listener(lambda n: received.append(n), min_severity=Severity.ERROR)
        nc.error('Motor', 'Timeout', 'first')
        time.sleep(0.1)  # wait past window
        nc.error('Motor', 'Timeout', 'second')
        assert len(received) == 2

    def test_dedup_different_titles_not_suppressed(self):
        nc = NotificationCenter(dedup_window_s=10.0)
        received = []
        nc.add_listener(lambda n: received.append(n), min_severity=Severity.ERROR)
        nc.error('Motor', 'Timeout', 'msg')
        nc.error('Motor', 'Connection Lost', 'msg')  # different title
        assert len(received) == 2

    def test_remove_listener(self):
        nc = NotificationCenter()
        received = []
        listener = lambda n: received.append(n)
        nc.add_listener(listener, min_severity=Severity.WARNING)
        nc.warning('A', 'B', 'C')
        assert len(received) == 1
        nc.remove_listener(listener)
        nc.warning('A', 'B2', 'C2')
        assert len(received) == 1  # still 1, listener removed

    def test_multiple_listeners(self):
        nc = NotificationCenter()
        r1, r2 = [], []
        nc.add_listener(lambda n: r1.append(n), min_severity=Severity.WARNING)
        nc.add_listener(lambda n: r2.append(n), min_severity=Severity.ERROR)
        nc.warning('A', 'Warn', 'm')
        nc.error('A', 'Err', 'm')
        assert len(r1) == 2  # gets both
        assert len(r2) == 1  # only error

    def test_listener_exception_doesnt_break_others(self):
        nc = NotificationCenter()
        received = []

        def bad_listener(n):
            raise RuntimeError('broken')

        nc.add_listener(bad_listener, min_severity=Severity.WARNING)
        nc.add_listener(lambda n: received.append(n), min_severity=Severity.WARNING)
        nc.warning('A', 'B', 'C')
        assert len(received) == 1  # second listener still called

    def test_thread_safety(self):
        nc = NotificationCenter(dedup_window_s=0.0)  # no dedup for this test
        received = []
        lock = threading.Lock()

        def safe_append(n):
            with lock:
                received.append(n)

        nc.add_listener(safe_append, min_severity=Severity.INFO)

        def producer(category):
            for i in range(20):
                nc.info(category, f'T{i}', 'msg')

        threads = [threading.Thread(target=producer, args=(f'P{i}',)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(received) == 100  # 5 threads x 20

    def test_notification_is_immutable(self):
        nc = NotificationCenter()
        received = []
        nc.add_listener(lambda n: received.append(n), min_severity=Severity.INFO)
        nc.info('A', 'B', 'C')
        n = received[0]
        assert isinstance(n, Notification)
        assert n.severity == Severity.INFO
        assert n.category == 'A'
        assert n.title == 'B'
        assert n.message == 'C'

    def test_clear_resets_state(self):
        nc = NotificationCenter()
        received = []
        nc.add_listener(lambda n: received.append(n), min_severity=Severity.INFO)
        nc.info('A', 'B', 'C')
        assert len(received) == 1
        nc.clear()
        nc.info('A', 'B', 'C')
        assert len(received) == 1  # listener was cleared

    def test_convenience_methods(self):
        nc = NotificationCenter()
        received = []
        nc.add_listener(lambda n: received.append(n), min_severity=Severity.DEBUG)
        nc.debug('A', 'D', 'm')
        nc.info('A', 'I', 'm')
        nc.warning('A', 'W', 'm')
        nc.error('A', 'E', 'm')
        nc.critical('A', 'C', 'm')
        severities = [n.severity for n in received]
        assert severities == [
            Severity.DEBUG,
            Severity.INFO,
            Severity.WARNING,
            Severity.ERROR,
            Severity.CRITICAL,
        ]


class TestShutdownSuppression:
    """Issue #622: during on_stop, queued IO tasks fail en masse as
    hardware disconnects. The 30+ error notifications spam the user
    on close. set_shutting_down(True) should silence listener dispatch
    while still writing to the log."""

    def test_shutting_down_blocks_listeners(self):
        nc = NotificationCenter()
        received = []
        nc.add_listener(lambda n: n.shown and received.append(n))
        nc.set_shutting_down(True)
        nc.error('Task', 'IO Task Failed', 'move_turret failed')
        nc.error('Task', 'IO Task Failed', 'get_xy_targets failed')
        assert received == []

    def test_shutting_down_still_logs(self, caplog):
        nc = NotificationCenter()
        nc.set_shutting_down(True)
        with caplog.at_level('ERROR'):
            nc.error('Task', 'IO Task Failed', 'move_turret failed')
        # Message landed in the log even though listeners didn't fire.
        assert any('IO Task Failed' in rec.message for rec in caplog.records)

    def test_reenable_restores_listeners(self):
        nc = NotificationCenter()
        received = []
        nc.add_listener(lambda n: n.shown and received.append(n))
        nc.set_shutting_down(True)
        nc.error('X', 'Y', 'z')
        assert received == []
        nc.set_shutting_down(False)
        nc.error('X', 'Y', 'z')
        assert len(received) == 1


class TestProtocolSuppression:
    """During an unattended protocol run, NON-FATAL notifications LOG but
    raise no popup -- no one is watching, and a modal could stall the run or
    pile up. FATAL notifications (lost connection, a run-aborting fault) still
    reach listeners. The runner sets the flag at scan start and clears it on
    every cleanup path."""

    def test_nonfatal_suppressed_during_protocol(self):
        nc = NotificationCenter()
        received = []
        nc.add_listener(lambda n: n.shown and received.append(n), min_severity=Severity.WARNING)
        nc.open_run_scope(attended=False)
        nc.warning('Autofocus', 'AF failed', 'curve degenerate')
        nc.error('Camera', 'Frame dropped', 'transient')
        assert received == []

    def test_nonfatal_still_logs_during_protocol(self, caplog):
        nc = NotificationCenter()
        nc.open_run_scope(attended=False)
        with caplog.at_level('ERROR'):
            nc.error('Camera', 'Frame dropped', 'transient')
        # Message landed in the log even though the popup was suppressed.
        assert any('Frame dropped' in rec.message for rec in caplog.records)

    def test_fatal_reaches_listeners_during_protocol(self):
        nc = NotificationCenter()
        received = []
        nc.add_listener(lambda n: received.append(n), min_severity=Severity.WARNING)
        nc.open_run_scope(attended=False)
        nc.error('Motor', 'Connection Lost', 'serial timeout', fatal=True)
        assert len(received) == 1
        assert received[0].title == 'Connection Lost'

    def test_critical_is_fatal_by_default_during_protocol(self):
        nc = NotificationCenter()
        received = []
        nc.add_listener(lambda n: received.append(n), min_severity=Severity.WARNING)
        nc.open_run_scope(attended=False)
        nc.critical('FileIO', 'Disk Full', 'cannot write capture')
        assert len(received) == 1

    def test_clearing_flag_restores_popups(self):
        nc = NotificationCenter()
        received = []
        nc.add_listener(lambda n: n.shown and received.append(n), min_severity=Severity.WARNING)
        nc.open_run_scope(attended=False)
        nc.warning('X', 'Y', 'z')
        assert received == []
        nc.close_run_scope()
        nc.warning('X', 'Y', 'z')
        assert len(received) == 1


class TestConfirmationPopupIsModal:
    """`show_confirmation_popup` callers (notably engineering_tab._prompt_confirm)
    block their worker thread on a threading.Event waiting for one of
    the button callbacks. A click-out dismiss without callback leaves
    the worker hung forever -- bench-confirmed 2026-05-08 Windows
    char run: cap-on prompt dismissed by accidental click-out, char
    tool stopped silently. Static-source asserts (kivy.uix.* is not
    importable in the unit-test env)."""

    def _read_source(self):
        import pathlib

        path = pathlib.Path(__file__).parent.parent / 'ui' / 'notification_popup.py'
        return path.read_text()

    def test_show_confirmation_popup_passes_auto_dismiss_false(self):
        src = self._read_source()
        # Locate the show_confirmation_popup function body and assert
        # the Popup constructor inside it gets auto_dismiss=False.
        marker = 'def show_confirmation_popup('
        start = src.find(marker)
        assert start != -1, 'show_confirmation_popup not found'
        # Body extends to next top-level `def ` or end of file
        next_def = src.find('\ndef ', start + len(marker))
        body = src[start:next_def] if next_def != -1 else src[start:]
        assert 'auto_dismiss=False' in body, (
            'show_confirmation_popup MUST construct Popup with '
            'auto_dismiss=False. Click-outside-popup otherwise dismisses '
            'without firing either callback, leaving worker threads '
            'blocked on done.wait() forever. See engineering_tab.'
            '_prompt_confirm caller.'
        )

    def test_show_confirmation_popup_binds_on_dismiss_handler(self):
        src = self._read_source()
        marker = 'def show_confirmation_popup('
        start = src.find(marker)
        next_def = src.find('\ndef ', start + len(marker))
        body = src[start:next_def] if next_def != -1 else src[start:]
        assert 'on_dismiss=' in body, (
            'show_confirmation_popup MUST bind an on_dismiss handler so '
            'programmatic dismisses (lifecycle / atexit / future Kivy '
            'changes) still release blocked workers via on_cancel.'
        )


class TestEveryHostReadsAnOutcomeAlike:
    """``outcome_of`` is the one reading of what an exception is: the reporter and the REST server both use it."""

    def test_each_kind_is_read_from_its_type(self):
        from _lumascope.modules.exceptions import (
            CaptureFailedError,
            RunWaitExpiredError,
            LiveFolderPathRefusedError,
            RefusalCause,
            SingleScanNotice,
        )
        from _lumascope.modules.notification_center import OutcomeKind, outcome_of

        refusal = outcome_of(LiveFolderPathRefusedError('outside_live_folder', '..', 'Not there.'))
        notice = outcome_of(SingleScanNotice(period_s=0.0, duration_s=0.0))
        quiet = outcome_of(RunWaitExpiredError('run_composite', 5.0, None))
        typed = outcome_of(CaptureFailedError('no_frame'))
        untyped = outcome_of(ValueError('bad shape (3,)'))

        assert (refusal.kind, refusal.title, refusal.reason, refusal.words) == (
            OutcomeKind.REFUSAL,
            'Path Not Available',
            'outside_live_folder',
            'Not there.',
        )
        assert refusal.cause == RefusalCause.REQUEST
        assert (notice.kind, notice.reason, notice.cause) == (
            OutcomeKind.NOTICE,
            'single_scan',
            None,
        )
        assert (quiet.kind, quiet.cause) == (OutcomeKind.QUIET, RefusalCause.STATE)
        assert quiet.for_person
        assert (typed.kind, typed.title, typed.reason, typed.for_person, typed.cause) == (
            OutcomeKind.FAULT,
            'Capture Failed',
            'no_frame',
            True,
            None,
        )
        # A fault whose type writes no words for the person, and no title:
        # each host says so in its own way.
        assert (untyped.kind, untyped.title, untyped.for_person, untyped.words) == (
            OutcomeKind.FAULT,
            None,
            False,
            'bad shape (3,)',
        )

    def test_an_outcome_of_any_kind_with_no_remedy_answers_none(self):
        """``remedy`` is every outcome's field: a fault that never has one answers None, as a refusal does."""
        from _lumascope.modules.exceptions import CaptureFailedError, LiveFolderPathRefusedError
        from _lumascope.modules.notification_center import outcome_of

        fault = CaptureFailedError('no_frame')
        refusal = LiveFolderPathRefusedError('outside_live_folder', '..', 'Not there.')

        assert (fault.remedy, refusal.remedy) == (None, None)
        assert outcome_of(fault).remedy is None
        # Anything the scope does not raise has no remedy to offer.
        assert outcome_of(ValueError('bad shape (3,)')).remedy is None

    def test_a_quiet_kind_crosses_a_wire_as_its_value(self):
        from _lumascope.modules.notification_center import OutcomeKind

        assert OutcomeKind.QUIET.value == 'quiet'


class TestARaiseNobodyWaitsOnIsReportedOnce:
    """``NotificationCenter.reported``: the one routine that runs a call and reports what it raises."""

    def test_a_raise_is_reported_under_the_callers_category_and_answers_false(self):
        from _lumascope.modules.exceptions import LiveFolderPathRefusedError

        nc = NotificationCenter(dedup_window_s=0.0)
        told = []
        nc.add_listener(told.append, min_severity=Severity.INFO)

        def refused():
            raise LiveFolderPathRefusedError('outside_live_folder', '..', 'Not there.')

        def broken():
            raise RuntimeError('broken')

        assert nc.reported(refused, category='UI:SAVE', solicited=True) is False
        assert nc.reported(broken, category='Protocol') is False

        assert [(n.category, n.solicited, n.severity) for n in told] == [
            ('UI:SAVE', True, Severity.WARNING),
            ('Protocol', False, Severity.ERROR),
        ]

    def test_a_call_that_returns_answers_true_and_reports_nothing(self):
        nc = NotificationCenter()
        told = []
        nc.add_listener(told.append, min_severity=Severity.INFO)
        ran = []

        assert nc.reported(lambda: ran.append(1), category='Protocol') is True
        assert ran == [1]
        assert told == []
