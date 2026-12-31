# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Each GUI hardware write hands its API member to the lane that member dispatches to.

The gating wave moved every LED, motion and camera write the GUI makes onto
``submit_reported(..., lane=...)``: the call runs on its device's lane, where
the member runs inline, and its outcome is reported once. A handler that
quietly stopped submitting, submitted to the wrong lane, or submitted a
different member would still render; these call the real handlers over a
stand-in context and read what reached the boundary.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest


class _Boundary:
    """Records each submit_reported / run_reported and runs its call at once."""

    def __init__(self):
        self.submits = []

    def submit_reported(self, call, redraw, label, *, ahead_of_queue=False, lane=None):
        self.submits.append(SimpleNamespace(call=call, redraw=redraw, label=label, lane=lane))
        call()

    def run_reported(self, call, redraw, label):
        self.submits.append(SimpleNamespace(call=call, redraw=redraw, label=label, lane=None))
        call()


@pytest.fixture
def boundary():
    return _Boundary()


# ---------------------------------------------------------------------------
# Protocol panel
# ---------------------------------------------------------------------------


def test_the_fire_and_forget_led_and_motion_members_are_gone():
    """A GUI write reaches its lane through submit_reported and the blocking
    member, so a failure is reported once; the *_async members queued the
    work and reported it nowhere the caller could see (#792)."""
    from _lumascope.modules.lumascope_api.illumination import IlluminationAPI
    from _lumascope.modules.lumascope_api.motion import MotionAPI

    survivors = [
        f'{api.__name__}.{name}'
        for api in (IlluminationAPI, MotionAPI)
        for name in dir(api)
        if name.endswith('_async')
    ]
    assert survivors == []
