# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A real PostProcessingAPI on its own started lane, for a test that builds without a Session."""

import contextlib
import pathlib
from collections.abc import Iterator

from _lumascope.modules.channel_record import release_colors
from _lumascope.modules.post_processing_api import PostProcessingAPI
from _lumascope.modules.executor_registry import session_lane_closed
from _lumascope.modules.sequential_io_executor import SequentialIOExecutor
from tests.installation_fixtures import shipped_grids

REPO = pathlib.Path(__file__).resolve().parents[1]


@contextlib.contextmanager
def a_post_processing_api() -> Iterator[PostProcessingAPI]:
    """The session's builds on a lane of their own, shut down on exit.

    No scope holds anything and no run's files drain, so a caller's build is
    never refused for them.
    """
    lane = SequentialIOExecutor(closed_answer=session_lane_closed, name='POSTPROC_TEST')
    lane.start()
    try:
        yield PostProcessingAPI(
            on_saved=lambda folder: None,
            lane=lane,
            tiling_grids=shipped_grids(),
            has_turret=lambda: False,
            settings_snapshot=dict,
            channel_colors=release_colors,
            scope_holder=lambda: None,
            files_still_writing=lambda before: None,
            claim=lambda: None,
            plugins=lambda: None,
        )
    finally:
        lane.shutdown()
