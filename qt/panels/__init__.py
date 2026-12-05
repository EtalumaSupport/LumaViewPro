# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The panel contract: what a tool panel of the Qt window is, and what the window gives it.

A panel is a ``Panel`` subclass in a module of its own under ``qt/panels/``,
named by one line in ``qt/panels/registry.py``. The window builds every
registered panel once the session is up, on the UI thread, handing each a
``PanelContext``; it puts the panel in the dock its ``dock`` names, as a tab
titled ``title``, in ``order``.

What a panel may do, and how (``qt/README.md`` has the example):

- Read state from the API on the UI thread: ``context.session`` members and
  ``context.session.scope.<api>``. Never a store of its own: a widget shows
  what the API answers, read again at each redraw.
- Send a request through ``gui_request``, Kivy's own routine: ``run_reported(call,
  redraw, label)`` where Kivy runs the call here, ``submit_reported(call, redraw,
  label, lane=...)`` where it waits on a lane; either reports its outcome as the
  person's answer, and the redraw runs on the UI thread. No range check, pre-check or refusal in the
  panel: the API refuses, and the window shows it.
- Hear the API's events (``session.add_status_listener``,
  ``add_settings_listener``, ``add_shown_channel_listener``,
  ``scope.<api>.add_*_listener``): they are called on the thread that changed
  the state, so a listener only posts its redraw to the UI thread, with
  ``ui_queue.schedule_ui_latest((self, '<what>'), lambda dt: self.redraw())``
  for a state or ``ui_queue.schedule_ui(lambda dt: ...)`` for an event.
  Every listener added is removed in ``close_panel``.
- Log each widget action once, at its handler, through
  ``_lumascope.modules.gui_logger`` (``button``, ``toggle``, ``slider``,
  ``select``, ``text_input``) before calling ``submit``.
- Grey its controls from the session's lock record on each status edge:
  ``session.controls_lock.run_lockout`` for the run surface,
  ``controls_locked`` for the whole surface.
"""

from __future__ import annotations

import dataclasses
import enum
from typing import TYPE_CHECKING, ClassVar

from PySide6.QtWidgets import QWidget

if TYPE_CHECKING:
    from _lumascope.modules.scope_session import ScopeSession
    from qt.dispatch import QtScheduler
    from qt.live_view import LiveView
    from qt.objective_question import ObjectiveAsker


class Dock(enum.StrEnum):
    """Where a panel goes in the window."""

    # The right-hand tool tabs, as the Kivy window's right-hand accordion.
    RIGHT = 'right'
    # The tabs under the live image.
    BOTTOM = 'bottom'


@dataclasses.dataclass(frozen=True)
class PanelContext:
    """What the window hands every panel.

    Attributes:
        session: The session, brought up and started; the panel's one way
            to the instrument (its members, and ``session.scope.<api>``).
        live_view: The live image, for a panel that shows a held frame
            (``show_held``) or toggles its crosshair.
        scheduler: The Qt-clock scheduler for a panel's periodic redraw on
            the UI thread (``schedule_interval(callback, seconds)``, handle
            to ``unschedule``); a tick's raise is reported and the schedule
            goes on.
        objective: The window's one objective question, for a panel whose
            press Kivy follows with it (``ask``, ``ask_to_assign``).
    """

    session: ScopeSession
    live_view: LiveView
    scheduler: QtScheduler
    objective: ObjectiveAsker


class Panel(QWidget):
    """A tool panel: a QWidget built over the session.

    Subclasses set ``title`` and may set ``dock`` and ``order``; they build
    their widgets and add their listeners in ``__init__``, after calling
    ``super().__init__(context)``.
    """

    # The tab's words.
    title: ClassVar[str] = ''
    # Which dock it goes in.
    dock: ClassVar[Dock] = Dock.RIGHT
    # Its place among the dock's tabs, lowest first; ties keep registry order.
    order: ClassVar[int] = 100

    def __init__(self, context: PanelContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.context = context
        self.session = context.session

    def started(self) -> None:
        """Called once, on the UI thread, when the startup motion has ended and the scope is free.

        A panel whose first draw needs the scope's position or its homed
        state draws it here. The default does nothing.
        """

    def start_questions_settled(self) -> None:
        """Called once, on the UI thread, when the start's questions are settled, answered or cancelled.

        A panel whose first act depends on the scope's configuration (the
        saved protocol, judged against what the turret carries) does it here.
        The default does nothing.
        """

    def commit_typed_edits(self) -> None:
        """Commit what the person typed in this panel's fields and has not left, as a close asks; on the UI thread.

        A value typed and not yet committed is an edit the person made, so a
        close commits it first, inside the close's own input; one the API
        refuses is shown by its commit, and the close stops
        (``gui_request.refused_in_this_input``). The default has nothing typed.
        """

    def unsaved_changes_text(self) -> str | None:
        """The words naming what a close would discard from this panel; None when it would discard nothing.

        The close's question names them beside the session's live work. The
        default holds nothing unsaved.
        """
        return None

    def close_panel(self) -> None:
        """Called once, on the UI thread, as the window closes, before the session shuts down.

        Remove every listener and schedule the panel added. The default does
        nothing.
        """
