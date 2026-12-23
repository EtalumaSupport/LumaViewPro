# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Live contrast stretching stretches the Qt live view's frames, as Kivy's does, and not while a run holds the scope.

Kivy's Live Image Contrast Stretching passes each live frame, at 8 bits,
through one ``ContrastStretcher`` before it is drawn, and turns the
stretch off while a run, a home or a diagnostic holds the scope
(``ui_helpers.live_histo_off``), so a run's frames are shown as they are
saved. The Qt view uploads every frame as it is and the shader stretches
it between the stretcher's black and white points. Pinned on the paint:
the frame's own pixels uploaded in every state; off, during a home and off
again, drawn between 0 and full scale; on and after the home, between two
points inside it, which stretches the frame. Driven by
``live_view_stretch_drive`` in a process of its own, from an installation of
its own, in a native window:
the GL live view does not paint offscreen. The scope is an LS720, whose
simulated home takes its time on every computer; on one with no runtime for
the boards' firmware the other scopes' homes end before a frame is drawn.
"""

import pytest

from qt.testing import drive_report, make_installation

pytestmark = [pytest.mark.slow, pytest.mark.native_windows]

REPORT_MARK = 'LIVE_VIEW_STRETCH_REPORT '


@pytest.fixture(scope='module')
def report() -> dict:
    installation = make_installation(microscope='LS720', prefix='lvp_qt_live_stretch_')
    try:
        done = installation.run_drive('live_view_stretch_drive', str(installation.root))
        return drive_report(done, REPORT_MARK)
    finally:
        installation.remove()


def test_the_stretch_is_on_live_frames_while_ticked_and_off_while_a_run_holds_the_scope(report):
    for state in ('off', 'on', 'on_while_homing', 'on_after_home', 'off_again'):
        assert report[state]['own_pixels'], state
    for unstretched in ('off', 'on_while_homing', 'off_again'):
        assert report[unstretched]['points'] == [0.0, 1.0], unstretched
    for stretched in ('on', 'on_after_home'):
        drawn = report[stretched]
        black, white = drawn['points']
        # Narrower than full scale, so the frame is drawn spread wider than it is.
        assert 0.0 <= black < white <= 1.0 and white - black < 1.0, stretched
    assert report['outcomes'] == []


def test_the_bullseye_map_is_drawn_in_place_of_live_frames_while_on(report):
    """Enable Bullseye Mode draws the API's map of each live frame, RGB, as Kivy's; off, the frame's own pixels."""
    assert report['bullseye']['is_the_map']
    assert report['bullseye']['shape'][2:] == [3]
    assert report['bullseye_off']['own_pixels']
