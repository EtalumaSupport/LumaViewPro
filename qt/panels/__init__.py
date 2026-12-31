# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The panel contract: what a tool panel of the Qt window is, and what the window gives it.

A panel is a ``Panel`` subclass in a module of its own under ``qt/panels/``,
named by one line in ``qt/panels/registry.py``. The window builds every
registered panel once the session is up, on the UI thread, handing each a
``PanelContext``; it puts the panel where its ``place`` names, as Kivy's
window does: a section of the left panel's accordion (``Place.LEFT``,
titled ``title``, recorded as ``log_item``, in ``order``), the right panel
(``Place.RIGHT``), or the camera row over the image's bottom
(``Place.CAMERA_ROW``). A panel whose Kivy counterpart is two accordion
sections gives both (``sections``).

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
  ``ScopeSession.post_state_to_ui((self, '<what>'), lambda: self.redraw())``
  for a state or ``ScopeSession.post_to_ui(lambda: ...)`` for an event.
  Every listener added is removed in ``close_panel``.
- Log each widget action once, at its handler, through
  ``_lumascope.modules.gui_logger`` (``button``, ``toggle``, ``slider``,
  ``select``, ``text_input``) before calling ``submit``.
- Name each control as it is built, for what a person does with it
  (``qt.control_names``).
- Gray its controls from the session's lock record on each status edge:
  ``session.controls_lock.run_lockout`` for the run surface,
  ``controls_locked`` for the whole surface.
"""

from __future__ import annotations

import dataclasses
import enum
from typing import TYPE_CHECKING, ClassVar

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QWidget

from qt.control_names import name_control

if TYPE_CHECKING:
    from collections.abc import Callable

    from _lumascope.modules.scope_session import ScopeSession
    from _lumascope.rest.served import ServedBeside
    from qt.calibration_steps import CalibrationSteps
    from qt.dispatch import QtScheduler
    from qt.live_view import LiveView
    from qt.objective_question import ObjectiveAsker
    from qt.panels.motion_stage_map import StageMap
    from qt.panels.protocol import ProtocolPanel


class Place(enum.StrEnum):
    """Where a panel goes in the window, as Kivy's."""

    # A section of the left panel's accordion (Kivy's ``MotionSettings``).
    LEFT = 'left'
    # The right panel (Kivy's ``ImageSettings``), the one panel there.
    RIGHT = 'right'
    # The row of buttons over the image's bottom center (Kivy's ``toolbar_id``).
    CAMERA_ROW = 'camera_row'


@dataclasses.dataclass(frozen=True)
class Section:
    """One section of the left panel's accordion.

    Attributes:
        title: The section's title bar words.
        log_item: The item a person's open of it is recorded as, under
            ``SETTINGS_SECTION`` (Kivy's ``LoggedAccordionItem.log_item``).
        widget: What the section shows when open.
        map_holder: Where the window puts its plate map while this section
            is open, or None for a section that shows no map.
        footer: What stays in view under the section's scrolled part, or
            None: Kivy's Protocol run buttons, outside its scroll so a
            run's Stop is always reachable.
    """

    title: str
    log_item: str
    widget: QWidget
    map_holder: QWidget | None = None
    footer: QWidget | None = None


@dataclasses.dataclass(frozen=True)
class PanelContext:
    """What the window hands every panel.

    Attributes:
        session: The session, brought up and started; the panel's one way
            to the instrument (its members, and ``session.scope.<api>``).
        live_view: The live image, for a panel that shows a held frame
            (``show_held``), toggles its crosshair (``set_crosshairs``) or
            reads it (``crosshairs_shown``), toggles its contrast stretch
            (``set_contrast_stretch``), or toggles or reads its bullseye map
            (``set_bullseye``, ``bullseye_shown``).
        scheduler: The Qt-clock scheduler for a panel's periodic redraw on
            the UI thread (``schedule_interval(callback, seconds)``, handle
            to ``unschedule``); a tick's raise is reported and the schedule
            goes on.
        objective: The window's one objective question, shown when the
            Session tells it; a panel's Assign Objective asks it
            (``ask_to_assign``).
        calibration_steps: The window's Calibrate XY steps, which the XY
            Stage Control's button opens (``open``); None on a scope whose
            owner does not calibrate its stage
            (``capabilities.has_xy_calibration``).
        stage_map: The window's one plate map, which the window moves into
            the open section's ``map_holder``, as Kivy moves its one stage
            widget; a panel hears its presses (``plate_clicked``).
        open_channel_panel: Opens the right panel, the channel drawers, if
            it is folded, unrecorded, as Kivy's app opens it after a
            person's go-to-step.
        protocol_editor: The window's protocol panel, read when called: the
            protocol open in it (``protocol``) and the redraw of its steps
            once another panel has written them (``steps_changed``), as
            Kivy's channel drawer reaches its protocol settings.
        rest: The window's REST server beside it, whose ``line`` Advanced
            Settings shows.
    """

    session: ScopeSession
    live_view: LiveView
    scheduler: QtScheduler
    objective: ObjectiveAsker
    calibration_steps: CalibrationSteps | None
    stage_map: StageMap
    open_channel_panel: Callable[[], None]
    protocol_editor: Callable[[], ProtocolPanel]
    rest: ServedBeside


class Panel(QWidget):
    """A tool panel: a QWidget built over the session.

    Subclasses set ``title`` and may set ``place``, ``log_item`` and
    ``order``; they build their widgets and add their listeners in
    ``__init__``, after calling ``super().__init__(context)``.
    """

    # The section's title.
    title: ClassVar[str] = ''
    # Where it goes in the window.
    place: ClassVar[Place] = Place.LEFT
    # What a person's open of its section is recorded as (``SETTINGS_SECTION``).
    log_item: ClassVar[str] = ''
    # Its place among the left panel's sections, lowest first; ties keep registry order.
    order: ClassVar[int] = 100

    def __init__(self, context: PanelContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.context = context
        self.session = context.session

    def sections(self) -> list[Section]:
        """The accordion sections a left panel gives, in order; the default is the panel itself, as one."""
        return [Section(self.title, self.log_item, self)]

    def started(self) -> None:
        """Called once, on the UI thread, when the startup motion has ended and the scope is free.

        A panel whose first draw needs the scope's position or its homed
        state draws it here. The default does nothing.
        """

    def start_questions_settled(self) -> None:
        """Called once, on the UI thread, when the start's questions are settled, answered or canceled.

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

    def save_then(self, then: Callable[[], None]) -> None:
        """Save what ``unsaved_changes_text`` names, as the panel's own Save does, then ``then``; on the UI thread.

        Asked when the person answers Save to the close's question. A save
        the person cancels or the API refuses runs nothing more, so the
        close does not go on. The default has nothing to save.
        """
        then()

    def close_panel(self) -> None:
        """Called once, on the UI thread, as the window closes, before the session shuts down.

        Remove every listener and schedule the panel added. The default does
        nothing.
        """


def show_kept_dialog(dialog: QDialog, size: QSize | None = None) -> None:
    """Show ``dialog``, a panel's window kept between openings, in front.

    One already on the screen is only raised. One shown again opens neither
    maximized nor minimized, at ``size``, or with None fitted to its
    contents as they stand now: a kept window keeps the state it was closed
    in, so without this a window closed maximized would open maximized every
    time after.
    """
    if not dialog.isVisible():
        dialog.setWindowState(Qt.WindowState.WindowNoState)
        if size is None:
            dialog.adjustSize()
        else:
            dialog.resize(size)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()


def close_row(dialog: QDialog, name: str) -> QDialogButtonBox:
    """The row of a panel's kept window that closes it: one Close button, which rejects ``dialog``.

    Its Close, Escape and the window's close all end the dialog through
    ``reject``, so ``finished`` is emitted once however it ends.

    Args:
        dialog: The window its Close closes.
        name: The Close button's name (``qt.control_names``).
    """
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
    # Return in a typed box commits the box, as Kivy's Enter does: a
    # button in a dialog is auto-default, so a Return the box passes on
    # would press Close.
    close = name_control(buttons.button(QDialogButtonBox.StandardButton.Close), name)
    close.setAutoDefault(False)
    buttons.rejected.connect(dialog.reject)
    return buttons
