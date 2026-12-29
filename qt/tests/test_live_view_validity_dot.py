# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt live view's frame-validity dot says whether a frame counts yet, in engineering mode alone.

The clause pinned: a dot at the live image's top right corner, green when
``imaging.changes_in_force`` answers yes at the paint of a new live frame and
red while a change is settling; a frozen picture keeps the dot it was drawn
with; a held picture and a window out of engineering mode have none. Driven
by ``live_view_validity_dot_drive`` in a process of its own, from an
installation of its own, in a native window: the GL live view does not paint
offscreen.
"""

import pytest

from qt.testing import drive_report, make_installation

pytestmark = [pytest.mark.slow, pytest.mark.native_windows]

REPORT_MARK = 'LIVE_VIEW_VALIDITY_DOT_REPORT '
NO_DOT = [0, 0, 0]


@pytest.fixture(scope='module')
def report() -> dict:
    installation = make_installation(prefix='lvp_qt_live_validity_dot_')
    try:
        done = installation.run_drive('live_view_validity_dot_drive', str(installation.root))
        return drive_report(done, REPORT_MARK)
    finally:
        installation.remove()


def _is_green(rgb: list[int]) -> bool:
    return rgb[1] > 150 and rgb[0] < 60 and rgb[2] < 60


def _is_red(rgb: list[int]) -> bool:
    return rgb[0] > 150 and rgb[1] < 60 and rgb[2] < 60


def test_the_dot_is_red_while_a_change_settles_and_green_once_it_is_in_force(report):
    assert _is_green(report['in_force']), report['in_force']
    assert report['froze_while_settling'] is True
    assert _is_red(report['settling']), report['settling']
    assert _is_green(report['let_go']), report['let_go']
    assert report['records'] == ['valid', 'settling', 'valid']
    assert report['outcomes'] == []


def test_a_frozen_picture_keeps_the_dot_it_was_drawn_with(report):
    assert report['in_force_since'] is True
    assert _is_red(report['frozen_once_in_force']), report['frozen_once_in_force']


def test_there_is_no_dot_outside_engineering_mode_or_on_a_held_picture(report):
    assert report['outside_engineering_mode'] == NO_DOT
    assert report['held_picture'] == NO_DOT
