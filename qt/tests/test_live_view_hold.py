# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A hold on the live view ends on time with no live frame to repaint it, and every new hold is drawn.

``LiveView.show_held`` shows an image in place of the live picture for its
seconds. Its end is a paint, so with no live frame arriving (a camera lost
mid-hold, a derived image shown with none) the hold asks for that paint at
its own end. Each hold is its own image: a hold replacing another is
uploaded, even one built where an earlier, freed hold was. Driven by
``live_view_hold_drive`` in a process of its own, from an installation of
its own, in a native window: the GL live view does not paint offscreen.
"""

import pytest

from qt.testing import drive_report, make_installation

pytestmark = [pytest.mark.slow, pytest.mark.native_windows]

REPORT_MARK = 'LIVE_VIEW_HOLD_REPORT '


@pytest.fixture(scope='module')
def report() -> dict:
    installation = make_installation(prefix='lvp_qt_live_hold_')
    try:
        done = installation.run_drive('live_view_hold_drive', str(installation.root))
        return drive_report(done, REPORT_MARK)
    finally:
        installation.remove()


def test_a_hold_ends_on_time_with_no_live_frame_arriving(report):
    assert report['held_drawn']
    assert report['live_again_after_the_hold']


def test_each_hold_replacing_another_is_uploaded(report):
    # Two uploads a round: the first hold, and the last, even where it was
    # built in place of the first, freed by then.
    assert report['uploads'] == 2 * report['rounds']
