# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A start that reads the scope asks whether a run may start before it reads.

``start_zstack``, ``start_composite`` and ``start_autofocus`` read the
stage's position to build their protocol before the run's ``prepare``.
They asked only the control session at their entry, so during a live run
the position read answered first: ``axis_moving`` while the run's stage
moved, which is most of a run, and ``already_running`` only otherwise. The
run is what stands in the caller's way, and it is told first, whatever the
stage is doing.
"""

from __future__ import annotations

from _lumascope.lib.lumascope_error import LumascopeError
from tests.protocol_drives import run_identity
from tests.test_a_saved_position_is_a_settled_one import (  # noqa: F401 -- session is a fixture
    _arrive,
    _held_move,
    session,
)


def test_a_start_during_a_live_run_is_refused_already_running_while_an_axis_moves(session):
    runner = session.protocol_runner()
    starts = {
        'start_zstack': lambda: runner.start_zstack('BF'),
        'start_composite': runner.start_composite,
        'start_autofocus': lambda: runner.start_autofocus('BF'),
    }
    move = _held_move(session, 'X')
    # A run between taking the scope and setting its state: the claim's
    # holder is the run, as prepare's gate reads it.
    run = session._activity_claim.try_claim('protocol', run=run_identity())
    answered = {}
    try:
        for name, start in starts.items():
            try:
                start()
            except LumascopeError as refused:
                answered[name] = refused.reason
            else:
                answered[name] = 'started'
    finally:
        run.release()
        _arrive(session, move)

    assert answered == dict.fromkeys(starts, 'already_running')
