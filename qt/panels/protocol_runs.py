# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The protocol panel's three runs: Run One Scan, Run Full Protocol, Autofocus All Steps.

Each button starts its run through the runner member a script or REST
calls (``ScopeSession.protocol_runner``), or stops the run it started.
Whether a press means Stop is the engine's answer -- is the run this button
started still live (``Operation.progress()``) -- and every refusal is the
engine's ``prepare()``, raised and reported by the executor; the buttons
only show what the engine reports. Four looks, each read from the API at
each draw: running, stopping, writing the finished run's files, idle. A
full protocol's scans left and the time to its next scan are a status line
under its button while it runs.

A run's events (``RunEvents``) draw it here: each step it reaches moves the
panel's step pointer, and each frame it captures is held on the live view
briefly. How a run ended is the engine's notification, as in Kivy.

The buttons are Kivy's run footer, stacked, narrow and one height:
Autofocus All Steps, the Execute Protocol heading (the left panel's one
heading style), Run One Scan, and Run Full Protocol with its status line.
The panel gives them to the window as its section's footer, in view
whatever the section's scroll, so a run's Stop is always reachable.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from _lumascope.lib.build_files import build_file
from _lumascope.modules import gui_logger, gui_request, wall_time
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.timedelta_formatter import strfdelta
from qt.panels.held_frames import hold_brief
from qt.panels.rows import heading, narrow
from qt.style import kivy_padded

if TYPE_CHECKING:
    from _lumascope.modules.operation import Operation
    from _lumascope.modules.protocol import Protocol
    from qt.panels.protocol import ProtocolPanel

# A running scan's or protocol's background, as Kivy's.
_ABORT_BACKGROUND = Path(build_file('data/icons/abort_protocol_background.png')).as_posix()

# How often the buttons are redrawn while one of this panel's runs is live
# or its files drain: the countdown's and the pending count's tick.
_TICK_S = 0.5


@dataclasses.dataclass(frozen=True)
class _RunButton:
    trigger: str
    label: str  # the executor's task label and the outcome's category
    log_start: str  # the protocol_action for a start
    log_stop: str  # the protocol_action for a stop
    idle_text: str
    running_text: str
    tooltip: str
    abort_background: bool  # drawn red while running, as Kivy's abort texture


# In Kivy's footer order, top to bottom; the Execute Protocol heading goes above Run One Scan.
_BUTTONS = (
    _RunButton(
        'autofocus_scan',
        'PROTOCOL_AF_SCAN',
        'AF_SCAN',
        'ABORT_AF_SCAN',
        'Autofocus All Steps',
        'Running Autofocus Scan',
        'Perform autofocus on all Steps\nand save focus for each Step\nno images are saved ',
        False,
    ),
    _RunButton(
        'scan',
        'PROTOCOL_SCAN',
        'SCAN',
        'ABORT_SCAN',
        'Run One Scan',
        'Abort One Scan',
        'Acquire one Interval of data',
        True,
    ),
    _RunButton(
        'protocol',
        'PROTOCOL_RUN',
        'RUN',
        'ABORT_PROTOCOL',
        'Run Full Protocol',
        'Abort Full Protocol',
        'Initiate complete Protocol for the full Duration',
        True,
    ),
)


def _protocol_status_text(run: Operation | None) -> tuple[str, str]:
    """The Full Protocol's status line, from the run's own record, and its stage.

    The line is empty unless the run is live with a count. The stage is what
    the record compares (``gui_logger.display``): the count and whether a
    scan runs, so each scan is a line and the countdown's seconds are not.
    """
    progress = None if run is None else run.progress()
    if progress is None or not progress.is_live or progress.is_stopping:
        return '', ''
    scans_remaining = progress.scans_remaining
    if scans_remaining is None:
        return '', ''
    parts = [f'{scans_remaining} {"scan" if scans_remaining == 1 else "scans"} remaining']
    stage = f'{parts[0]}, {"scanning" if progress.is_scanning else "waiting"}'
    if progress.is_scanning:
        parts.append('Scanning')
    elif progress.next_scan_at is not None:
        # Whole seconds up: the words reach 0 only when the instant has come.
        left_s = math.ceil((progress.next_scan_at - wall_time.now()).total_seconds())
        if left_s > 0:
            fmt = '{H}h {M:02}m' if left_s >= 3600 else '{M}m {S:02}s'
            parts.append(f'Next scan in {strfdelta(tdelta=left_s, fmt=fmt, inputtype="seconds")}')
        else:
            parts.append('Next scan starting now')
    return ', '.join(parts), stage


def _running_text(run: Operation | None, look: _RunButton) -> str | None:
    """What a button says while its run is live; None when it is not."""
    progress = None if run is None else run.progress()
    if progress is None or not progress.is_live:
        return None
    if progress.is_stopping:
        return 'Stopping...'
    return look.running_text


class ProtocolRuns(QWidget):
    """The run buttons and the run's progress, for one protocol panel: its section's footer."""

    def __init__(self, panel: ProtocolPanel) -> None:
        super().__init__(panel)
        self._panel = panel
        self.session = panel.session
        # The handle each button's last start returned: what its Stop names.
        self._started: dict[str, Operation] = {}
        # The buttons whose own request is on its way to the engine; each is
        # disabled until that request's redraw, so a second press cannot race
        # the first to the pool.
        self._pending: set[str] = set()
        self._tick = None
        self._closed = False

        column = kivy_padded(QVBoxLayout(self))
        self._buttons: dict[str, QPushButton] = {}
        for look in _BUTTONS:
            if look.trigger == 'scan':
                column.addWidget(heading('Execute Protocol'))
            button = QPushButton(look.idle_text)
            button.setCheckable(True)
            button.setToolTip(look.tooltip)
            button.setFixedHeight(30)
            if look.abort_background:
                # Checked is running: Kivy's red abort texture behind the words.
                button.setStyleSheet(
                    f'QPushButton:checked {{ border-image: url({_ABORT_BACKGROUND}); }}'
                )
            button.clicked.connect(lambda _checked=False, look=look: self._pressed(look))
            self._buttons[look.trigger] = button
            column.addWidget(narrow(button))
        # Under Run Full Protocol, shown only while it says something.
        self.protocol_status = QLabel()
        self.protocol_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.protocol_status.setWordWrap(True)
        self.protocol_status.hide()
        column.addWidget(self.protocol_status)

    # ---- presses ----

    def _pressed(self, look: _RunButton) -> None:
        run = self._started.get(look.trigger)
        progress = None if run is None else run.progress()
        if progress is not None and progress.is_live:
            gui_logger.protocol_action(look.log_stop)
            self._submit(look, run.stop, ahead_of_queue=True)
            return
        if gui_request.start_pressed_off_a_refused_edit(look.idle_text, self.redraw):
            gui_logger.protocol_action(look.log_start, 'not started: the press left a refused edit')
            return
        gui_logger.protocol_action(look.log_start, '')
        self._submit(look, self._start_call(look))

    def press(self, trigger: str) -> None:
        """Press the button of ``trigger`` (``'scan'``, ``'protocol'``, ``'autofocus_scan'``), as a click does."""
        self._buttons[trigger].click()

    def hide_button(self, trigger: str) -> None:
        """Take the button of ``trigger`` off the panel: a run the scope's hardware cannot offer."""
        self._buttons[trigger].parentWidget().hide()

    def _submit(
        self, look: _RunButton, call: Callable[[], object], *, ahead_of_queue: bool = False
    ) -> None:
        self._pending.add(look.trigger)
        self.redraw()
        gui_request.submit_reported(
            call,
            lambda: self._done(look.trigger),
            look.label,
            lane=self.session.executor_bundle.worker_pool,
            ahead_of_queue=ahead_of_queue,
        )

    def _done(self, trigger: str) -> None:
        self._pending.discard(trigger)
        self.redraw()

    def _start_call(self, look: _RunButton) -> Callable[[], None]:
        """Read the run's inputs on the UI thread; return the call the worker runs to start it."""
        panel = self._panel
        runner = self.session.protocol_runner
        trigger = look.trigger
        if trigger == 'autofocus_scan':
            # The scan writes each step's focus into the panel's own protocol.
            protocol = panel.protocol
            events = self._events(trigger, protocol)

            def _start_autofocus() -> None:
                self._started[trigger] = runner.start_autofocus_all_steps(protocol, events=events)

            return _start_autofocus

        # The run's own copy, taken at the press: the run starts on a worker,
        # so it runs what was shown when pressed; the panel's protocol is the
        # person's, and is not the run's to change.
        protocol = panel.protocol.copy_for_run()
        events = self._events(trigger, protocol)
        start = runner.start_single_scan if trigger == 'scan' else runner.start_protocol
        enable_image_saving = not panel.saving_disabled

        def _start_run() -> None:
            self._started[trigger] = start(
                protocol,
                enable_image_saving=enable_image_saving,
                events=events,
            )

        return _start_run

    # ---- the run's events ----

    def _events(self, trigger: str, protocol: Protocol) -> RunEvents:
        return RunEvents(
            frame_captured=hold_brief(self._panel.context.live_view),
            scan_started=lambda _scan: self._run_drawn(),
            scan_ended=lambda _scan: self._run_drawn(),
            step_started=lambda started: self._step_started(protocol, started.step_index),
            run_ended=lambda _ended: self._run_ended(trigger),
            on_ui_thread=True,
        )

    def _step_started(self, protocol: Protocol, step_index: int) -> None:
        if self._closed:
            return
        self._panel.show_run_step(protocol, step_index)
        self.redraw()

    def _run_drawn(self) -> None:
        if not self._closed:
            self.redraw()

    def _run_ended(self, trigger: str) -> None:
        if self._closed:
            return
        if trigger == 'autofocus_scan':
            # The scan wrote each step's Z into the panel's protocol.
            self._panel.steps_changed()
        self.redraw()

    # ---- drawing ----

    def redraw(self) -> None:
        """Show each run as the engine reports it; keep the tick going while one is live or draining."""
        if self._closed:
            return
        session = self.session
        any_live = False
        draining = False
        for look in _BUTTONS:
            button = self._buttons[look.trigger]
            run = self._started.get(look.trigger)
            held = session.held_by_other(run)
            running = _running_text(run, look)
            progress = None if run is None else run.progress()
            if running is not None:
                any_live = True
                text = running
                stage = text
            elif progress is not None and progress.files_left is not None:
                # A finished run's own writes still going, read at each tick;
                # the count is progress, so the stage is the writing.
                draining = True
                stalled = progress.files_stuck_write is not None
                text = (
                    'File writer stalled'
                    if stalled
                    else f'Writing Files... ({progress.files_left})'
                )
                stage = text if stalled else 'Writing Files...'
            else:
                text = look.idle_text
                stage = text
            button.setChecked(running is not None)
            if button.text() != text:
                button.setText(text)
            gui_logger.display(
                f'RUN_BUTTON_{look.trigger.upper()}',
                f'{text} held={held}',
                stage=f'{stage} held={held}',
            )
            button.setEnabled(not held and look.trigger not in self._pending)
        status, stage = _protocol_status_text(self._started.get('protocol'))
        if self.protocol_status.text() != status:
            self.protocol_status.setText(status)
            self.protocol_status.setVisible(bool(status))
            gui_logger.display('RUN_STATUS_PROTOCOL', status, stage=stage)
        self._keep_ticking(any_live or draining)

    def _keep_ticking(self, wanted: bool) -> None:
        scheduler = self._panel.context.scheduler
        if wanted and self._tick is None:
            self._tick = scheduler.schedule_interval(self.redraw, _TICK_S)
        elif not wanted and self._tick is not None:
            scheduler.unschedule(self._tick)
            self._tick = None

    def live_runs(self) -> list[str]:
        """The triggers whose run, started here, is live now."""
        return [
            trigger
            for trigger, run in self._started.items()
            if (progress := run.progress()) is not None and progress.is_live
        ]

    def close_runs(self) -> None:
        """Stop drawing: no tick, and a run's late events draw nothing."""
        self._closed = True
        self._keep_ticking(False)
