# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Captured frames held on the live view: a run's briefly, a still or composite for the person's time.

Every run's ``frame_captured`` arrives on the run's thread; the hold is
drawn on the UI thread. A held frame is one state, as Kivy's
``ScopeDisplay.post_held_frame``: a frame posted while another waits to be
drawn replaces it, so a run that captures faster than a held-up window
draws has only its newest frame shown, and never queues every frame.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from _lumascope.modules.scope_session import ScopeSession

if TYPE_CHECKING:
    import numpy as np

    from _lumascope.modules.run_events import FrameCaptured
    from qt.live_view import LiveView

# How long a run's captured frame stays on the live view before live frames
# come back: long enough to see, short against a run's step. The Kivy
# window's figure.
BRIEF_HOLD_S = 1.0


def hold(
    live_view: LiveView,
    image: np.ndarray,
    significant_bits: int,
    seconds: float,
    channel: str | None,
) -> None:
    """Show ``image`` on the live view for ``seconds``; from any thread, drawn on the UI thread, newest only."""
    ScopeSession.post_state_to_ui(
        (live_view, 'held'),
        lambda: live_view.show_held(image, significant_bits, seconds=seconds, channel=channel),
    )


def hold_brief(live_view: LiveView):
    """A run's ``frame_captured`` handler: each frame held ``BRIEF_HOLD_S`` in its channel's color.

    A sum is shown against one frame's white, as its file renders it, so the
    depth handed on is the frame's, not the sum's.
    """

    def held(frame: FrameCaptured) -> None:
        hold(live_view, frame.image, frame.frame_significant_bits, BRIEF_HOLD_S, frame.channel)

    return held
