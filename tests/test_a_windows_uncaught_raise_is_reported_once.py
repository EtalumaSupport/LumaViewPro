# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``ScopeSession.report_uncaught``: a window's crash hook reports a raise once.

What escaped a window's callbacks is reported under ``UI:UNCAUGHT``,
unasked: the log has it once with its traceback, the outcome listeners hear
it once, and a second report of the same raise adds nothing.
"""

from __future__ import annotations

import logging

from _lumascope.modules.notification_center import Severity
from _lumascope.modules.scope_session import ScopeSession


def _faults(caplog):
    return [r for r in caplog.records if r.name == 'LVP.outcomes' and r.levelno == logging.ERROR]


def test_an_uncaught_raise_is_logged_once_and_heard_once_unasked(centre_posts, caplog):
    caplog.set_level(logging.DEBUG)
    try:
        raise ValueError('a button handler bug')
    except ValueError as escaped:
        crash = escaped

    ScopeSession.report_uncaught(crash)
    ScopeSession.report_uncaught(crash)

    assert [(n.category, n.solicited, n.severity) for n in centre_posts] == [
        ('UI:UNCAUGHT', False, Severity.ERROR)
    ]
    faults = _faults(caplog)
    assert len(faults) == 1, [r.getMessage() for r in faults]
    assert faults[0].exc_info[1] is crash
    assert faults[0].exc_info[2] is not None
