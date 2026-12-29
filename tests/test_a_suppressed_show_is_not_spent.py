# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An outcome is shown once means delivered once.

An unsolicited report can be suppressed after the reporter decides to show
it: on shutdown, on an unattended run's mute, or inside the dedup window.
That suppressed post must not spend the object's one show, or the person's
own later request for the same outcome shows nothing at all.
"""

from __future__ import annotations

import pytest

from _lumascope.modules.exceptions import MoveFaultError
from _lumascope.modules.notification_center import NotificationCenter, Severity


@pytest.fixture
def center():
    c = NotificationCenter(dedup_window_s=10.0)
    c.shown = []
    c.add_listener((lambda n: n.shown and c.shown.append(n)), min_severity=Severity.INFO)
    return c


def _fault():
    return MoveFaultError('Z', 'stalled')


def test_a_report_muted_by_an_unattended_run_leaves_it_to_the_request(center):
    fault = _fault()
    center.open_run_scope(attended=False)
    center.report_outcome(fault, solicited=False, category='Motion')
    assert center.shown == []

    center.report_outcome(fault, solicited=True, category='UI:MOVE_Z')

    assert [n.detail for n in center.shown] == [str(fault)]


def test_a_report_inside_the_dedup_window_leaves_it_to_the_request(center):
    earlier, fault = _fault(), _fault()
    center.report_outcome(earlier, solicited=False, category='Motion')
    center.report_outcome(fault, solicited=False, category='Motion')
    assert len(center.shown) == 1

    center.report_outcome(fault, solicited=True, category='Motion')

    assert len(center.shown) == 2


def test_a_report_during_shutdown_is_not_spent(center):
    fault = _fault()
    center.set_shutting_down(True)
    center.report_outcome(fault, solicited=False, category='Motion')
    center.set_shutting_down(False)

    center.report_outcome(fault, solicited=True, category='UI:MOVE_Z')

    assert len(center.shown) == 1


def test_a_delivered_show_is_still_spent(center):
    fault = _fault()
    center.report_outcome(fault, solicited=False, category='Motion')
    center.report_outcome(fault, solicited=True, category='UI:MOVE_Z')

    assert len(center.shown) == 1
