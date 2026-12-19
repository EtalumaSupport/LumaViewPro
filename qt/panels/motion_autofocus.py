# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Objective Control's two focus buttons, Autofocus and Find Focus: one autofocus on the shown channel, or the Stop of the one it started.

Kivy's ``autofocus_id`` and ``find_focus_id``, side by side under the focus
block (``ui/lumaviewpro.kv``), with its table of the two (``_FocusButton``
in ``ui/vertical_control.py``): the run is ``ProtocolRunner.start_autofocus``
either way, started where the stage stands (Autofocus) or from the stage
floor (Find Focus). Each frame it captures is held briefly on the live view.
Its press, Stop and enabling are every run button's (``RunButton``); the
other button's run holds the scope like any other activity.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QPushButton

from _lumascope.modules import gui_logger
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.scope_session import ScopeSession
from qt.panels.held_frames import hold_brief
from qt.panels.run_button import RunButton

if TYPE_CHECKING:
    from _lumascope.modules.operation import Operation
    from _lumascope.modules.run_outcome import RunOutcome
    from qt.panels import PanelContext


@dataclass(frozen=True)
class FocusKind:
    """One of the two focus buttons: its words, its record and where its sweep starts."""

    idle_text: str
    tooltip: str
    # The press's record, its request's label and its display record's stem.
    record: str
    from_the_floor: bool


AUTOFOCUS = FocusKind(
    'Autofocus',
    'Autofocus live image, make sure objective is set correctly and the starting focus '
    'is within a reasonable range of the true focus',
    'AUTOFOCUS',
    from_the_floor=False,
)
FIND_FOCUS = FocusKind(
    'Find Focus',
    "Find focus from the stage floor up\nto the objective's safe height,\nthen autofocus there",
    'FIND_FOCUS',
    from_the_floor=True,
)
FOCUS_KINDS = (AUTOFOCUS, FIND_FOCUS)


class FocusButton(QPushButton):
    """A focus button's press and its run; built by Objective Control, released with it."""

    def __init__(self, context: PanelContext, kind: FocusKind) -> None:
        super().__init__(kind.idle_text)
        self.kind = kind
        self.setToolTip(kind.tooltip)
        # As wide as its widest words, so the row does not shift as it changes.
        self.setMinimumWidth(self.fontMetrics().horizontalAdvance('Stopping...') + 32)
        self._context = context
        self._session = context.session
        self._run = RunButton(
            self,
            self._session,
            label=kind.record,
            starter=kind.idle_text,
            display=f'{kind.record}_BUTTON',
            redraw=self.redraw,
        )
        self.clicked.connect(self._pressed)
        self._session.add_status_listener(self._status_edge)
        self.redraw()

    @property
    def run(self) -> Operation[RunOutcome] | None:
        """The run this button last started; None before one."""
        return self._run.run

    def release(self) -> None:
        """Stop hearing the session; as the panel closes."""
        self._session.remove_status_listener(self._status_edge)

    def _status_edge(self) -> None:
        ScopeSession.post_state_to_ui((self, 'draw'), lambda: self.redraw())

    def _pressed(self) -> None:
        kind = self.kind
        session = self._session

        def prepare() -> Callable[[], Operation[RunOutcome]]:
            channel = session.shown_channel.channel
            events = RunEvents(
                frame_captured=hold_brief(self._context.live_view),
                run_ended=lambda _ended: self.redraw(),
                on_ui_thread=True,
            )
            return lambda: session.protocol_runner.start_autofocus(
                channel=channel,
                from_the_floor=kind.from_the_floor,
                events=events,
            )

        self._run.press(prepare, lambda _did: gui_logger.button(kind.record))

    def redraw(self) -> None:
        """Draw the button from its run's progress now; on the UI thread."""
        progress = self._run.progress
        if not self._run.live:
            text = self.kind.idle_text
        elif progress.is_stopping:
            text = 'Stopping...'
        else:
            text = 'Focusing...'
        self._run.draw(text)
