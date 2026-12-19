# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The live view listens to the camera again after the API removed its listener.

The API removes a frame listener by itself, after a run of raises or of
calls over its time budget, and says so once; whether the view is
listening is the API's alone, so the window's camera follow adds it again
at its next tick, and the picture is live again rather than the last frame
left up as if it were. The view is built over a simulated session,
offscreen: what it hears is counted whether or not it draws.

The module enters an installation at import, so it runs in a pytest process
of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_live_view_listener_')
testing.enter(_INSTALLATION)

from qt.tests.in_process import pump_for, pump_until, started_session  # noqa: E402


def test_a_listener_the_api_removed_is_added_again_at_the_next_camera_follow():
    from qt.live_view import LiveView

    with started_session(_INSTALLATION) as (app, session):
        live_view = LiveView(session)
        try:
            live_view.start()
            pump_until(app, lambda: live_view.stats().frames_heard > 0)
            # The registry as the API's own removal leaves it: the removal's
            # trigger, a handler raising or overrunning 30 frames running, is
            # not one the view's handler can be made to meet.
            session.scope.imaging.remove_frame_listener(live_view._on_frame)
            pump_for(app, 0.3)
            removed_at = live_view.stats().frames_heard
            pump_for(app, 0.5)
            assert live_view.stats().frames_heard == removed_at
            live_view.follow_camera()
            pump_until(app, lambda: live_view.stats().frames_heard > removed_at, 10)
        finally:
            live_view.stop()
