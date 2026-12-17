# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A scope with no XY stage names no well.

The well label was read from the X and Y targets one axis at a time, and a
single-axis read of an axis the scope does not have answers 0 -- so a
still on an LS820 was named after whatever well sits at plate (0, 0), and
the file claimed a place the scope cannot know. When the label was None,
the still told the user to home the scope, which gives a scope with no
stage no position either.

Driven through the Session on the simulator: an LS820 (Z only) against an
LS850 (X, Y and Z) as the control.
"""

import tifffile

from _lumascope.modules.lumascope_api.runtime_state import NoWell, NoWellReason
from _lumascope.modules.notification_center import Severity
from tests.test_manual_capture_member import (
    _files,
    _open_session,
    _settings,
    over_the_first_well,
)


def _session(tmp_path, microscope):
    settings = _settings(tmp_path)
    settings['microscope'] = microscope
    return _open_session(settings)


def _warnings(centre_posts):
    return [n.title for n in centre_posts if n.severity == Severity.WARNING]


def _description(path):
    with tifffile.TiffFile(str(path)) as tf:
        return tf.shaped_metadata[0]


class TestAZOnlyScope:
    def test_the_target_well_is_no_stage(self, tmp_path):
        with _session(tmp_path, 'LS820') as session:
            assert not session.scope.capabilities.has_xy_stage
            assert session.scope.runtime_state.target_well().well == NoWell(NoWellReason.NO_STAGE)

    def test_a_still_is_saved_without_a_well_and_says_nothing(self, tmp_path, centre_posts):
        with _session(tmp_path, 'LS820') as session:
            (path,) = _files(session, bullseye=False, crosshairs=False)

        assert path.name == 'live_BF_000001.tiff'
        # No well is stated, not an empty one: a stand-in label in a file
        # reads downstream as the instrument's own report.
        assert 'WellLabel' not in _description(path)['Plate']
        assert _warnings(centre_posts) == []


class TestAnXYScope:
    def test_a_homed_stage_names_its_well(self, tmp_path, centre_posts):
        with _session(tmp_path, 'LS850') as session:
            assert session.scope.capabilities.has_xy_stage
            label = over_the_first_well(session)
            (path,) = _files(session, bullseye=False, crosshairs=False)

        assert path.name == f'live_{label}_BF_000001.tiff'
        assert _description(path)['Plate']['WellLabel'] == label
        assert _warnings(centre_posts) == []
