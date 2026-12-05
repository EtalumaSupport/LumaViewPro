# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Objective Control's two focus buttons, Autofocus and Find Focus: one autofocus on the shown channel, or the Stop of the one it started.

Kivy's ``autofocus_id`` and ``find_focus_id``, side by side under the focus
block (``ui/lumaviewpro.kv``), with its table of the two (``_FocusButton``
in ``ui/vertical_control.py``): the run is ``ProtocolRunner.start_autofocus``
either way, started where the stage stands (Autofocus) or from the stage
floor (Find Focus). Each frame it captures is held briefly on the live view.
Whether a press means Stop is the API's answer (is this button's run still
live), never the button's checked state, which Qt flips on the click. A
button is disabled from a press until that request's redraw, so a second
press cannot race the first to the worker, and while another activity holds
the scope, the other button's run among them; it stays pressable under the
controls lock otherwise, so its own run can be stopped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QPushButton

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.ui_queue import schedule_ui_latest
from qt.panels.held_frames import hold_brief

if TYPE_CHECKING:
    from _lumascope.modules.operation import Operation
    from _lumascope.modules.run_outcome import RunOutcome
    from qt.panels import PanelContext

# How often the button redraws from its run: Focusing..., then Stopping....
REDRAW_TICK_S = 0.2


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
        self.setCheckable(True)
        self.setToolTip(kind.tooltip)
        # As wide as its widest words, so the row does not shift as it changes.
        self.setMinimumWidth(self.fontMetrics().horizontalAdvance('Stopping...') + 32)
        self._context = context
        self._session = context.session
        self.run: Operation[RunOutcome] | None = None
        self._pending = False
        self.clicked.connect(self._pressed)
        self._session.add_status_listener(self._status_edge)
        self._tick = context.scheduler.schedule_interval(self.redraw, REDRAW_TICK_S)
        self.redraw()

    def release(self) -> None:
        """Stop hearing the session and the clock; as the panel closes."""
        self._session.remove_status_listener(self._status_edge)
        self._context.scheduler.unschedule(self._tick)

    def _status_edge(self) -> None:
        schedule_ui_latest((self, 'draw'), lambda dt: self.redraw())

    def _pressed(self) -> None:
        kind = self.kind
        gui_logger.button(kind.record)
        session = self._session
        run = self.run
        self._pending = True
        self.redraw()
        if run is not None and run.progress().is_live:
            gui_request.submit_reported(
                run.stop,
                self._done,
                kind.record,
                lane=session.executor_bundle.worker_pool,
                stop=True,
            )
            return
        if gui_request.start_pressed_off_a_refused_edit(kind.idle_text, self._done):
            return
        channel = session.shown_channel.channel
        engineering_mode = session.engineering_mode
        events = RunEvents(
            frame_captured=hold_brief(self._context.live_view),
            run_ended=lambda *_ended: self.redraw(),
            on_ui_thread=True,
        )

        def start() -> None:
            self.run = session.protocol_runner().start_autofocus(
                channel=channel,
                save_characterization_data=engineering_mode,
                from_the_floor=kind.from_the_floor,
                events=events,
            )

        gui_request.submit_reported(
            start, self._done, kind.record, lane=session.executor_bundle.worker_pool
        )

    def _done(self) -> None:
        self._pending = False
        self.redraw()

    def redraw(self) -> None:
        """Draw the button from its run's progress now; on the UI thread."""
        held = self._session.held_by_other(self.run)
        progress = None if self.run is None else self.run.progress()
        focusing = progress is not None and progress.is_live
        if not focusing:
            text = self.kind.idle_text
        elif progress.is_stopping:
            text = 'Stopping...'
        else:
            text = 'Focusing...'
        self.setChecked(focusing)
        self.setText(text)
        self.setEnabled(not (held or self._pending))
        gui_logger.display(f'{self.kind.record}_BUTTON', f'{text} held={held}')
