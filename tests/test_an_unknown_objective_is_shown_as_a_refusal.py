# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An unknown objective answers a click as a refusal, not as an error.

The API raises ObjectiveUnknownError when the objective in the light path is
unknown (a turret in no known slot, an unassigned slot): typed, with its own
reason, and a sentence written for the user. It is not a run refusal, so a
request routine that knew only those would show it as a fault, with a
traceback, for a scope that is working correctly. New Protocol is where it
first surfaces, while the Session assembles the capture config.
"""

from __future__ import annotations

import logging

import pytest

from _lumascope.modules.exceptions import ObjectiveUnknownError
from _lumascope.modules.gui_request import run_reported
from _lumascope.modules.notification_center import REFUSAL_OPERATION_KEY, Severity
from tests.scope_fakes import home_sim_scope


@pytest.mark.parametrize('sim_session', [{'microscope': 'LS850T'}], indirect=True)
def test_a_new_protocol_at_an_unassigned_slot_is_shown_once_as_a_refusal(
    sim_session, center_posts, caplog
):
    home_sim_scope(sim_session.scope)
    with pytest.raises(ObjectiveUnknownError) as refused:
        sim_session.new_protocol()
    assert refused.value.reason == 'slot_unassigned'
    center_posts.clear()

    with caplog.at_level(logging.WARNING):
        run_reported(sim_session.new_shown_protocol, None, 'NEW_PROTOCOL')

    shown = [n for n in center_posts if n.severity in (Severity.WARNING, Severity.ERROR)]
    assert [(n.severity, n.detail) for n in shown] == [(Severity.WARNING, str(refused.value))]
    assert shown[0].solicited is True
    assert shown[0].operation_key == REFUSAL_OPERATION_KEY
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
