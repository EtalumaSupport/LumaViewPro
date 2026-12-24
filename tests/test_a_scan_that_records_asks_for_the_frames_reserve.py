# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A scan's own free-space check keeps the reserve a recording's frames keep.

The free-space owner row: every start or pre-check of work that records asks
for the frames' reserve (``common_utils.recording_write_mb``), so nothing it
admits is stopped by its own first check. A scan with a video step that its
check admitted without the reserve went on to capture, then was failed by the
video step's own check partway through the scan.
"""

import pytest

import _lumascope.modules.common_utils as common_utils
from tests.disk_fakes import the_start_finds_room
from tests.test_a_run_reports_what_it_captured import _run, _video
from tests.test_a_late_write_records_its_frame import _step
from tests.test_composite_run_e2e import headless_settings, open_composite_session

# Free space after the start: room for the scan's frames plus the per-write
# headroom, short of the frames' reserve, so only a check asking for the
# reserve refuses it.
FREE_MB = common_utils.MIN_REQUIRED_DISK_MB


@pytest.mark.slow
def test_a_scan_with_a_video_step_is_refused_before_its_first_capture(tmp_path, monkeypatch):
    with open_composite_session(headless_settings(tmp_path)) as (_session, runner):
        # The start finds room; the disk then holds FREE_MB, as when another
        # program fills it between the start and the scan.
        monkeypatch.setattr(
            common_utils,
            'check_disk_space_ok',
            the_start_finds_room(lambda path, mb: (mb <= FREE_MB, FREE_MB)),
        )
        outcome = _run(
            runner, tmp_path / 'runs', [_step('C1', 0, x=20.0, gain=1.0), _video('V1', 1)]
        )
    assert (outcome.status, outcome.reason) == ('failed', 'disk_space_critical'), outcome
    assert 'a scan of 2 steps' in outcome.message, outcome.message
    assert outcome.captures.captured == 0, outcome.captures
