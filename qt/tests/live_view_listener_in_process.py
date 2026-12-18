# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The live view listens to the camera again after the API removed its listener.

The API removes a frame listener by itself, after a run of raises or of
calls over its time budget, and says so once; whether the view is
listening is the API's alone, so the window's camera follow adds it again
at its next tick, and the picture is live again rather than the last frame
left up as if it were. The view is built over a simulated session,
offscreen: what it hears is counted whether or not it draws.

The module enters an installation at import, so it runs in a pytest process
of its own, started by ``test_live_view_listener``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_live_view_listener_')
testing.enter(_INSTALLATION)

import time  # noqa: E402

from PySide6.QtWidgets import QApplication  # noqa: E402

from qt.dispatch import install_ui_dispatcher  # noqa: E402


def _pumped_until(app, done, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        if done():
            return True
        time.sleep(0.01)
    return False


def test_a_listener_the_api_removed_is_added_again_at_the_next_camera_follow():
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    from _lumascope.modules.scope_session import ScopeSession

    from qt.live_view import LiveView

    with testing.isolated_session(_INSTALLATION) as session:
        install_ui_dispatcher()
        live_view = LiveView(session)
        try:
            live_view.start()
            assert _pumped_until(app, lambda: live_view.stats().frames_heard > 0, 20)
            # The registry as the API's own removal leaves it: the removal's
            # trigger, a handler raising or overrunning 30 frames running, is
            # not one the view's handler can be made to meet.
            session.scope.imaging.remove_frame_listener(live_view._on_frame)
            _pumped_until(app, lambda: False, 0.3)
            removed_at = live_view.stats().frames_heard
            _pumped_until(app, lambda: False, 0.5)
            heard_while_removed = live_view.stats().frames_heard - removed_at
            live_view.follow_camera()
            heard_again = _pumped_until(
                app, lambda: live_view.stats().frames_heard > removed_at, 10
            )
        finally:
            live_view.stop()
            ScopeSession.set_ui_dispatcher(None)
    assert (heard_while_removed, heard_again) == (0, True)
