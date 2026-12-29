# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A z-stack puts the stage back where the stack was centered once it ends.

``ProtocolRunner.start_zstack``: a stack leaves Z at whichever end it
finished on, so the run's cleanup sends every axis back to the position the
stack was built around.

Driven end to end on the simulated scope: a real session, runner, run loop
and cleanup.
"""

from __future__ import annotations

import pytest

from tests.test_composite_run_e2e import headless_settings, open_composite_session

WAIT_S = 60


def test_the_stage_ends_where_the_stack_was_centered(tmp_path):
    settings = headless_settings(tmp_path)
    settings['zstack'] = {'step_size_um': 2, 'range_um': 10, 'position': 'center'}
    with open_composite_session(settings) as (session, runner):
        motion = session.scope.motion
        center = dict(motion.target_positions)

        outcome = runner.start_zstack('BF', enable_image_saving=False).result(timeout=WAIT_S)

        assert outcome.status == 'completed', outcome
        ended = motion.target_positions
    # The return is sent at the stage's 0.1 um resolution, so a center read
    # between two of its steps comes back at the nearer one.
    for axis in ('X', 'Y', 'Z'):
        assert ended[axis] == pytest.approx(center[axis], abs=0.1), (axis, center, ended)
