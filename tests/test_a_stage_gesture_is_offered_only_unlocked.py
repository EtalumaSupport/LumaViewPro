# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A gesture on the stage map or the live image is offered only on a stage, with the controls unlocked.

The stage map's click and the live image's right-click fire whatever any
widget's disabled state says, so they ask ``qt.gestures.xy_gestures_offered``
first. It answers from the scope's XY capability and the Session's lock
record; the whole surface's lock, so a live recording withholds them as it
greys the stage.
"""

from __future__ import annotations

import pytest

from qt.gestures import xy_gestures_offered
from tests.protocol_drives import run_identity


def test_a_stage_with_the_controls_unlocked_is_offered(sim_session):
    assert xy_gestures_offered(sim_session) is True


@pytest.mark.parametrize('sim_session', [{'microscope': 'LS820'}], indirect=True)
def test_a_scope_with_no_xy_stage_is_not_offered(sim_session):
    assert xy_gestures_offered(sim_session) is False


def test_a_live_recording_withholds_them(sim_session):
    sim_session.manual_recording.start()
    assert sim_session.controls_lock.recording is True
    assert xy_gestures_offered(sim_session) is False


def test_a_run_withholds_them(sim_session):
    held = sim_session._activity_claim.try_claim('protocol', run=run_identity())
    try:
        assert xy_gestures_offered(sim_session) is False
    finally:
        held.release()
    assert xy_gestures_offered(sim_session) is True
