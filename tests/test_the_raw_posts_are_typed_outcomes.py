# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The notices, run endings and autofocus faults reach a subscriber typed.

Before, each was a direct post to the notification center: a subscriber got
it as ``unclassified``, with no reason code, a level the poster chose, and
-- for the two run endings that must reach an unattended user -- a ``fatal``
flag passed by hand. Now each is an exception type reported once through
``report_outcome``, which reads its kind, title, words, reason and fatality
from the type. The guard that no direct post remains is
``tests/guards/test_only_the_reporter_posts_to_the_center.py``.
"""

from __future__ import annotations


import pytest

import _lumascope.modules.exceptions as exc
from _lumascope.lib.lumascope_error import NoticeLevel
from _lumascope.modules.notification_center import OutcomeKind, Severity, notifications
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings


_NOTICES = [
    (exc.ExposureAtMaximumNotice(200.0, 20.0), 'exposure_at_maximum'),
    (exc.ExposureAtMinimumNotice(0.05), 'exposure_at_minimum'),
    (exc.CapturePositionNotRecordedNotice(), 'position_not_recorded'),
    (
        exc.RecordingPositionNotRecordedNotice(unknown_axes=['X', 'Z'], has_plate=False),
        'position_not_recorded',
    ),
    (
        exc.DuplicateCaptureFilenamesNotice(colliding_steps=4, shared_names=2),
        'duplicate_capture_filenames',
    ),
    (exc.SlowFileWritesNotice(), 'slow_file_writes'),
    (
        exc.RunBehindScheduleNotice(behind_schedule_s=114_740.0, period_s=1200.0),
        'run_behind_schedule',
    ),
    (
        exc.RecordingSavedLateNotice(save_wait_s=45.0, as_frames=True, protocol_run=False),
        'recording_saved_late',
    ),
    (
        exc.ProtocolStepsInvalidNotice(
            errors=['Step 1 (a): Exposure must be more than 0 ms, got 0.0']
        ),
        'protocol_steps_invalid',
    ),
    (
        exc.SingleScanNotice(period_s=600.0, duration_s=300.0),
        'single_scan',
    ),
    (exc.HyperstacksSavingNotice(), 'hyperstacks_saving'),
    (
        exc.HyperstacksSavedNotice(
            {
                'artifact_paths': ['/data/run/hyperstack.ome.tiff'],
                'nothing_to_combine': False,
                'output_folder': '/data/run',
                'accounting_note': '',
            }
        ),
        'hyperstacks_saved',
    ),
    (
        exc.HyperstacksSavedNotice(
            {'degraded': True, 'message': 'Success with degraded output: 1 tile saved 8-bit.'}
        ),
        'hyperstacks_degraded',
    ),
]

_FAULTS = [
    (exc.AutoGainNotSettledError(), 'auto_gain_not_settled', False),
    (exc.AutofocusFailedError('no_focus_scores'), 'no_focus_scores', False),
    (exc.AutofocusFailedError('unexpected_error'), 'unexpected_error', False),
    (exc.AutofocusZNotRestoredError(), 'z_left_at_search_position', False),
    (
        exc.CompositeFailedError('no_run_dir'),
        'no_run_dir',
        False,
    ),
    (
        exc.RunFailedToStartError(reason='start_failed', message='m'),
        'start_failed',
        False,
    ),
    (
        exc.RunFailedError(reason='position_lost', message='m'),
        'position_lost',
        True,
    ),
]


@pytest.mark.parametrize(('notice', 'reason'), _NOTICES, ids=lambda v: type(v).__name__)
def test_a_notice_arrives_as_a_notice_with_its_reason_and_is_shown_once(
    center_posts, notice, reason
):
    notifications.report_outcome(notice, solicited=False, category='Test')
    notifications.report_outcome(notice, solicited=False, category='Test')

    assert [(n.kind, n.severity, n.title, n.detail, n.reason, n.shown) for n in center_posts] == [
        (OutcomeKind.NOTICE, Severity.NOTICE, notice.title, str(notice), reason, True)
    ]


@pytest.mark.parametrize(('fault', 'reason', 'fatal'), _FAULTS, ids=lambda v: type(v).__name__)
def test_a_fault_arrives_as_a_fault_in_its_own_words_with_its_reason(
    center_posts, fault, reason, fatal
):
    notifications.report_outcome(fault, solicited=False, category='Test')

    assert [(n.kind, n.title, n.detail, n.reason, n.fatal) for n in center_posts] == [
        (OutcomeKind.FAULT, fault.title, str(fault), reason, fatal)
    ]
    assert center_posts[0].severity is (Severity.CRITICAL if fatal else Severity.ERROR)


def test_a_failed_run_is_shown_through_an_unattended_runs_mute_and_a_failed_start_is_not(
    center_posts, unattended_run
):
    notifications.report_outcome(
        exc.RunFailedError(reason='disk_space_critical', message='m'),
        solicited=False,
        category='FileIO',
    )
    notifications.report_outcome(
        exc.RunFailedToStartError(reason='start_failed', message='m'),
        solicited=False,
        category='Protocol',
    )

    assert [(n.title, n.shown) for n in center_posts] == [
        ('Disk Space Critical', True),
        ('Run Failed to Start', False),
    ]


class TestTheAutoGainLimitsAreShown:
    @pytest.fixture
    def session(self, tmp_path):
        s = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
        try:
            yield s
        finally:
            s.shutdown()

    def _lock(self, state, *, resume_after_capture=True):
        from _lumascope.modules.lumascope_api.camera import (
            AutoGainConvergence,
            AutoGainLock,
            AutoGainSettings,
        )

        # A FAILED lock reached no values, so it carries none.
        reached = state != AutoGainConvergence.FAILED
        return AutoGainLock(
            state=state,
            exposure_ms=0.01 if reached else None,
            gain_db=0.0 if reached else None,
            max_exposure_ms=200.0,
            resume_after_capture=resume_after_capture,
            settings=AutoGainSettings(
                target_brightness=0.5,
                min_gain_db=0.0,
                max_gain_db=10.0,
                max_exposure_ms=200.0,
                min_exposure_ms=0.05,
            ),
        )

    def test_a_live_view_lock_at_either_limit_is_a_shown_notice(self, session):
        from _lumascope.modules.lumascope_api.camera import AutoGainConvergence

        heard = []
        session.add_outcome_listener(heard.append)
        camera = session.scope.camera

        camera._notify_auto_gain_outcome(self._lock(AutoGainConvergence.AT_MAXIMUM))
        camera._notify_auto_gain_outcome(self._lock(AutoGainConvergence.AT_MINIMUM))
        camera._notify_auto_gain_outcome(self._lock(AutoGainConvergence.FAILED))

        assert [(n.kind, n.title, n.shown) for n in heard] == [
            (OutcomeKind.NOTICE, 'Exposure at the Maximum', True),
            (OutcomeKind.NOTICE, 'Exposure at the Minimum', True),
            (OutcomeKind.FAULT, 'Auto-Gain Did Not Settle', True),
        ]

    def test_a_protocol_steps_lock_tells_no_one(self, session):
        from _lumascope.modules.lumascope_api.camera import AutoGainConvergence

        heard = []
        session.add_outcome_listener(heard.append)
        camera = session.scope.camera

        camera._notify_auto_gain_outcome(
            self._lock(AutoGainConvergence.AT_MAXIMUM, resume_after_capture=False)
        )

        assert heard == []


def test_a_fault_a_refusal_a_warning_an_offer_and_an_unclassified_post_interrupt(center_posts):
    """Whether a display holds the window until the notification is read is
    the API's answer, read from what the post is: a fault, a refusal, a
    WARNING notice, an offer and an unclassified post hold it; a CAUTION or
    no-level notice does not. Whether someone asked decides nothing."""
    offer = exc.Remedy(exc.RemedyName.RECOVER_FILE_WRITER, 'Recover', 'Leave it')
    notifications.report_outcome(
        exc.RunFailedToStartError(reason='start_failed', message='m'),
        solicited=False,
        category='Test',
    )
    for solicited in (True, False):
        notifications.report_outcome(
            exc.ProtocolRunRefusedError('already_running', 'A run is live.'),
            solicited=solicited,
            category='Test',
        )
    notifications.report_outcome(exc.WindowsUpdateNotice(), solicited=False, category='Test')
    for solicited in (True, False):
        notifications.report_outcome(
            exc.ExposureAtMaximumNotice(200.0, 20.0), solicited=solicited, category='Test'
        )
    notifications.report_outcome(exc.HyperstacksSavingNotice(), solicited=True, category='Test')
    notifications.notice('Test', 'An offer', 'm', remedy=offer)
    notifications.warning('Test', 'A direct warning', 'm')
    notifications.info('Test', 'A direct note', 'm')

    assert [(n.kind, n.notice_level, n.solicited, n.interrupts) for n in center_posts] == [
        (OutcomeKind.FAULT, None, False, True),
        (OutcomeKind.REFUSAL, None, True, True),
        (OutcomeKind.REFUSAL, None, False, True),
        (OutcomeKind.NOTICE, NoticeLevel.WARNING, False, True),
        (OutcomeKind.NOTICE, NoticeLevel.CAUTION, True, False),
        (OutcomeKind.NOTICE, NoticeLevel.CAUTION, False, False),
        (OutcomeKind.NOTICE, NoticeLevel.NONE, True, False),
        (OutcomeKind.NOTICE, None, False, True),
        (OutcomeKind.UNCLASSIFIED, None, False, True),
        (OutcomeKind.NOTICE, None, False, False),
    ]


def test_an_exposure_exactly_at_the_floor_is_not_called_below_it():
    # The lock calls an exposure at the floor AT_MINIMUM (<=); on the
    # simulator a fluorescence channel at its 1 ms slider minimum is
    # exactly the 1 ms floor, and the words must not say "below" it.
    words = str(exc.ExposureAtMinimumNotice(1.0))

    assert 'auto-exposure is at its 1 ms minimum' in words


def test_a_notice_is_headed_by_its_level_under_its_types_title(center_posts):
    """The level is read from the notice's type; the heading puts it before
    the title, and the title stays the type's, so every record that names a
    title reads the same string. A refusal has no level."""
    for outcome in (
        exc.WindowsUpdateNotice(),
        exc.ExposureAtMaximumNotice(200.0, 20.0),
        exc.HyperstacksSavingNotice(),
        exc.ProtocolRunRefusedError('already_running', 'A run is live.'),
    ):
        notifications.report_outcome(outcome, solicited=True, category='Test')

    assert [(n.title, n.notice_level, n.heading) for n in center_posts] == [
        ('Windows Can Stop a Run', NoticeLevel.WARNING, 'Warning: Windows Can Stop a Run'),
        ('Exposure at the Maximum', NoticeLevel.CAUTION, 'Caution: Exposure at the Maximum'),
        ('Saving Hyperstacks', NoticeLevel.NONE, 'Saving Hyperstacks'),
        (
            exc.ProtocolRunRefusedError.titles['already_running'],
            None,
            exc.ProtocolRunRefusedError.titles['already_running'],
        ),
    ]
