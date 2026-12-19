# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A held frame is one state, as Kivy's ``ScopeDisplay.post_held_frame``: the newest waiting replaces the one before it.

Pins ``qt.panels.held_frames.hold``: frames posted from a run's thread
faster than the UI thread draws are shown once, the newest, so a run that
captures faster than a held-up window draws never queues every frame. A
run's ``frame_captured`` handler (``hold_brief``) holds each frame for
``BRIEF_HOLD_S`` in its channel's color at the frame's own depth. No
window: the offscreen platform carries the event loop, and the live view's
one member the hold calls is recorded.
"""

import threading
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from _lumascope.modules import ui_queue
from _lumascope.modules.run_events import FrameCaptured
from _lumascope.modules.scope_session import ScopeSession
from qt.dispatch import install_ui_dispatcher
from qt.panels.held_frames import BRIEF_HOLD_S, hold, hold_brief


class _Shown:
    """The live view's ``show_held``, recorded: a stand-in by design, the hold's subject is what it posts."""

    def __init__(self) -> None:
        self.held: list[tuple[int, int, float, str | None]] = []

    def show_held(self, image, significant_bits, *, seconds, channel, label) -> None:
        self.held.append((int(image[0, 0]), significant_bits, seconds, channel))


def test_frames_posted_faster_than_the_window_draws_are_held_once_the_newest():
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    install_ui_dispatcher()
    shown = _Shown()
    brief = hold_brief(shown)

    def a_run_and_a_still() -> None:
        # A run's three frames, a sum of 4 among them, then a still, all
        # before the UI thread runs.
        for value in (1, 2, 3):
            brief(FrameCaptured(np.full((2, 2), value, np.uint16), 4, 12, 'BF'))
        hold(
            shown,
            np.full((2, 2), 9, np.uint16),
            12,
            5.0,
            'Red',
            label='the captured still',
            reported_as=None,
        )
        ui_queue.schedule_ui(lambda dt: app.quit())

    try:
        # Every frame is posted, from the run's thread, before the loop
        # starts: the UI thread draws nothing until all four wait, the case
        # the hold is for. Posted while the loop ran, a loaded machine drew
        # the first before the rest arrived.
        worker = threading.Thread(target=a_run_and_a_still)
        worker.start()
        worker.join()
        QTimer.singleShot(5000, app.quit)
        app.exec()
        assert shown.held == [(9, 12, 5.0, 'Red')]

        # One run frame alone: held briefly, at the frame's depth, in its channel.
        def one_frame() -> None:
            brief(FrameCaptured(np.full((2, 2), 7, np.uint16), 4, 12, 'BF'))
            ui_queue.schedule_ui(lambda dt: app.quit())

        shown.held.clear()
        worker = threading.Thread(target=one_frame)
        QTimer.singleShot(5000, app.quit)
        QTimer.singleShot(0, worker.start)
        app.exec()
        worker.join()
        assert shown.held == [(7, 12, BRIEF_HOLD_S, 'BF')]
    finally:
        ScopeSession.set_ui_dispatcher(None)


def test_a_folder_enhances_images_posted_faster_than_the_window_draws_are_held_once_the_newest():
    """Quick Enhance's derived images are held as a run's frames are: briefly, unnamed, the newest only."""
    from qt.panels.post_processing import PostProcessingPanel

    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    install_ui_dispatcher()
    shown = _Shown()
    # A stand-in by design: the subject is what the panel's derived-image
    # handler posts, which reads only the context's live view.
    panel = SimpleNamespace(context=SimpleNamespace(live_view=shown))

    def a_folder() -> None:
        for value in (1, 2, 3):
            PostProcessingPanel._derived(panel, np.full((2, 2), value, np.uint8), 8)
        ui_queue.schedule_ui(lambda dt: app.quit())

    try:
        worker = threading.Thread(target=a_folder)
        worker.start()
        worker.join()
        QTimer.singleShot(5000, app.quit)
        app.exec()
        assert shown.held == [(3, 8, BRIEF_HOLD_S, None)]
    finally:
        ScopeSession.set_ui_dispatcher(None)
