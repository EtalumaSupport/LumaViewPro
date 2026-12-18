# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The stored z-stack's slice count is the session's answer, in-process and over REST.

``ScopeSession.zstack_slice_count`` answers how many slices the stored
stack lays down at each position, so no caller builds its own
``ZStackConfig`` from the settings to draw the count: both GUIs did, and
an L2 caller had nothing to read. The count itself (a slice at each end,
counted in Z precision units) is pinned in
``tests/test_a_zstack_has_a_slice_at_each_end.py``; this file pins that the
session's read is the count a stacked build takes.
"""

from __future__ import annotations

import collections

from fastapi.testclient import TestClient

from _lumascope.rest.app import build_app
from tests.scope_fakes import home_sim_scope


def test_the_shipped_stack_takes_no_slices(sim_session):
    """The shipped step size is 0: no stack, which a stacked build refuses."""
    assert sim_session.zstack_slice_count == 0


def test_the_count_is_the_slices_a_stacked_build_lays_down_at_each_position(sim_session):
    # 0.3 / 0.1 divides to 2.999... in floating point: a count of its own
    # that divided as floats would answer 3 where the build lays down 4.
    home_sim_scope(sim_session.scope)
    sim_session.set_setting('zstack.range_um', 0.3)
    sim_session.set_setting('zstack.step_size_um', 0.1)
    sim_session.set_channel_settings('BF', acquire='image')

    protocol = sim_session.new_protocol(use_zstacking=True)

    per_stack = collections.Counter(step.zstack_group_id for step in protocol.step_records)
    assert set(per_stack.values()) == {4}
    assert sim_session.zstack_slice_count == 4


def test_rest_serves_the_count(sim_session):
    sim_session.set_setting('zstack.range_um', 20.0)
    sim_session.set_setting('zstack.step_size_um', 5.0)

    with TestClient(build_app(sim_session)) as client:
        answer = client.get('/api/v1/zstack_slice_count')

    assert answer.status_code == 200
    assert answer.json() == 5
