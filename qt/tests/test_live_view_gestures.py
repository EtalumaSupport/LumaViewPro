# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The live image's motion gestures are Kivy's: Ctrl+wheel focuses, Ctrl+Shift+wheel coarsely, a right click
centers, none while locked; and its Freeze is Kivy's.

Driven by ``live_view_gestures_drive`` in a process of its own, from an
installation of its own, in a native window: the GL live view does not draw
offscreen.
"""

import json
import os
import subprocess
import sys

import pytest

from qt.testing import make_installation

pytestmark = [pytest.mark.slow, pytest.mark.native_windows]

REPORT_MARK = 'LIVE_VIEW_GESTURES_REPORT '


@pytest.fixture(scope='module')
def report() -> dict:
    installation = make_installation(prefix='lvp_qt_live_gestures_')
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.live_view_gestures_drive', str(installation.root)],
            cwd=installation.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert done.returncode == 0, done.stderr[-4000:]
        line = next(line for line in done.stdout.splitlines() if line.startswith(REPORT_MARK))
        return json.loads(line[len(REPORT_MARK) :])
    finally:
        installation.remove()


def test_ctrl_wheel_focuses_a_right_click_centers_and_neither_moves_while_locked(report):
    free = report['free']
    z0, z_up, z_down = free['z']
    # A notch away jogs Z up, a notch back jogs it down again.
    assert z_up > z0 + 0.05
    assert z_down == pytest.approx(z0, abs=0.05)
    # The plain wheel zooms, and moves nothing.
    zoom_before, zoomed, z_after_zoom = free['zoom']
    assert zoomed > zoom_before
    assert z_after_zoom == pytest.approx(z_down, abs=0.01)
    # The zoom is told as a change of where the image is drawn, and the image is drawn larger.
    told, width_before, width_after = free['placement']
    assert told == 1
    assert width_after == pytest.approx(width_before * zoomed / zoom_before)
    # A right click right of the center moves the stage in X, recorded with where it fell on
    # the image, which is fitted whole in the view, centered.
    assert free['xy_after'][0] != pytest.approx(free['xy_before'][0], abs=1)
    (view_w, view_h), (image_w, image_h) = free['view'], free['image']
    shown_w = min(view_w, view_h * image_w / image_h)
    x_fraction = 0.5 + (round(view_w * 0.75) - view_w / 2) / shown_w
    # Each settled notch is recorded once, as the jog it sends, the notch away up.
    focus_up, focus_down, (name, fractions) = free['records']
    assert [focus_up[0], focus_down[0]] == ['SCROLL_FOCUS', 'SCROLL_FOCUS']
    assert focus_up[1].startswith('+') and focus_down[1].startswith('-')
    assert name == 'SCOPE_CLICK_TO_CENTER'
    shown_x, shown_y = (float(part.split('=')[1]) for part in fractions.split())
    assert shown_x == pytest.approx(x_fraction, abs=0.005) and shown_y == pytest.approx(
        0.5, abs=0.005
    )

    locked = report['locked']
    assert locked['z'][1] == pytest.approx(locked['z'][0], abs=0.01)
    assert locked['z'][2] == pytest.approx(locked['z'][0], abs=0.01)
    assert locked['xy_after'] == pytest.approx(locked['xy_before'], abs=0.01)
    # A locked person's notch is still their press, recorded; the move it asks is not sent.
    assert [record[0] for record in locked['records'][:2]] == ['SCROLL_FOCUS', 'SCROLL_FOCUS']
    assert locked['records'][2:] == [
        ['SCOPE_CLICK_TO_CENTER', 'unavailable: no XY stage or controls locked']
    ]
    assert report['outcomes'] == []


def test_one_to_one_shows_one_camera_pixel_on_one_screen_pixel(report):
    """1:1, as Kivy's: the image drawn as many device pixels wide as the camera's frame."""
    one = report['one_to_one']
    assert one['image_w'] > 0
    assert one['shown_device_w'] == pytest.approx(one['image_w'], rel=1e-6)


def test_a_zoom_keys_step_keeps_the_views_centre_and_out_ends_fitted(report):
    """A zoom key steps as one wheel notch, about the view's centre: the image point there stays
    there, in and out; zoomed out as far as it goes, the image is fitted, centred."""
    steps = report['zoom_steps']
    zooms = [zoom for zoom, _at in steps]
    assert zooms[:4] == pytest.approx([1.1, 1.21, 1.331, 1.0648])
    first_middle = steps[0][1]
    assert first_middle != pytest.approx([0.5, 0.5])
    for _zoom, middle in steps[1:4]:
        assert middle == pytest.approx(first_middle, abs=1e-6)
    assert steps[4] == [1.0, pytest.approx([0.5, 0.5])]


def test_a_swipe_zooms_a_step_per_whole_notch_not_per_event(report):
    """A trackpad sends a notch in parts: eight 15-eighth events are one notch, so one zoom
    step, taken on the eighth; as ``test_armed_slider.py`` pins for the slider."""
    zooms = report['swipe_zooms']
    assert zooms[:8] == [zooms[0]] * 8
    assert zooms[8] == pytest.approx(zooms[0] * 1.1)


def test_ctrl_shift_wheel_focuses_coarsely_with_the_roll_macos_sends_sideways(report):
    """macOS sends a Shift-held roll as the horizontal part, with the sign the roll has unshifted:
    the notch away jogs Z up by the coarse step, more than Ctrl+wheel's fine one, and back down."""
    z0, z_up, _z_down = report['free']['z']
    before, up, back = report['free']['coarse']
    assert up - before > (z_up - z0) + 0.05
    assert back == pytest.approx(before, abs=0.05)
    locked = report['locked']['coarse']
    assert locked == pytest.approx([locked[0]] * 3, abs=0.01)


def test_a_frozen_picture_draws_no_new_frame_and_keeps_a_held_still_until_let_go(report):
    """Kivy's Freeze is the display's: frames go on arriving and none is drawn; a still held while
    frozen stays past its time, as nothing live replaces it; let go, frames are drawn again (W19).

    A frame drawn again is judged only with the window on the screen, where Qt paints it; so is
    none drawn while frozen: the view drew before the freeze and was on the screen over the
    frozen second, so its none is the freeze's, not a window Qt does not paint."""
    freeze = report['freeze']
    assert freeze['drew_at_start'] is True
    assert freeze['exposed']['when_frozen'] is True, f'window exposed: {freeze["exposed"]}'
    assert freeze['exposed']['after_the_frozen_second'] is True, (
        f'window exposed: {freeze["exposed"]}'
    )
    assert freeze['heard'] > 5
    assert freeze['drawn'] == 0
    assert freeze['held_past_its_time'] is True
    assert freeze['exposed']['when_let_go'] is True, (
        'the window is not on the screen: whether a frame is drawn again cannot be judged'
    )
    assert freeze['drawn_again'] is True, f'window exposed: {freeze["exposed"]}'
    assert freeze['live_after'] is True
    # The shown channel switched while frozen: the frozen brightfield picture stays gray.
    frozen_rgb, switched_rgb = freeze['color_through_switch']
    assert frozen_rgb[0] == frozen_rgb[1] == frozen_rgb[2] > 0
    assert switched_rgb == frozen_rgb
    # Let go, the newest frame is drawn, not one heard before the freeze, and the
    # freeze is not counted as one long frame: nothing near its 3 s.
    assert freeze['longest_arrival_to_swap_ms'] < 2000
    assert freeze['longest_interval_ms'] < 2000
