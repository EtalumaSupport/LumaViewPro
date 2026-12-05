# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A person's motion gestures, from any widget: the one funnel, as Kivy's (``ui/ui_helpers.py``).

The jog buttons, Ctrl+wheel on the live image, a click on the plate map and
a right click on the live image each start a move here. The funnel obeys
the Session's lock record itself, once for every gesture: a widget's
disabled state stops only the widgets it greys, and the live image greys
for nothing. It decides nothing else: the step size, the bounds and every
refusal are the API's, reported once at the GUI boundary.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

from _lumascope.modules import gui_request

if TYPE_CHECKING:
    from _lumascope.modules.scope_session import ScopeSession

logger = logging.getLogger('LVP')


def motion_locked(session: ScopeSession, what: str) -> bool:
    """True while the Session's lock record locks the whole control surface; the gesture is logged as blocked."""
    lock = session.controls_lock
    if not lock.controls_locked:
        return False
    logger.info(f'[UI] {what} move blocked: controls locked ({lock.named})')
    return True


def xy_gestures_offered(session: ScopeSession) -> bool:
    """Whether a gesture on the plate map or the live image is offered: an XY stage, and the controls not locked."""
    return session.scope.capabilities.has_xy_stage and not session.controls_lock.controls_locked


def submit_move(
    session: ScopeSession,
    label: str,
    call: Callable[[], object],
    redraw: Callable[[], None] | None = None,
) -> None:
    """Start a person's move ``call`` on the motion lane, reported under ``label``; nothing while locked."""
    if motion_locked(session, label):
        return
    gui_request.submit_reported(call, redraw, label, lane=session.motion_executor)


def jog(
    session: ScopeSession,
    axis: str,
    steps: float,
    coarse: bool,
    redraw: Callable[[], None] | None = None,
) -> None:
    """Start ``axis`` jogging by ``steps`` objective steps; started, not waited."""
    motion = session.scope.motion
    submit_move(
        session, f'JOG_{axis}', lambda: motion.start_jog(axis, steps, coarse=coarse), redraw
    )
