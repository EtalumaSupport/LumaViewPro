# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The protocol panel's three runs: Run One Scan, Run Full Protocol, Autofocus All Steps.

Each button starts its run through the runner member a script or REST
calls (``ScopeSession.protocol_runner``), or stops the run it started, as
every run button does (``RunButton``); every refusal is the engine's
``prepare()``, raised and reported by the executor. Four looks, each read
from the API at each draw: running, stopping, writing the finished run's
files, idle. A full protocol's scans left, the time to its next scan
and how far it is behind its schedule are a status line under its button while
it runs.

A run's events (``RunEvents``) draw it here: each step it reaches moves the
panel's step pointer, and each frame it captures is held on the live view
briefly. How a run ended is the engine's notification, as in Kivy.

The buttons are Kivy's run footer, stacked, centered and one height:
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
from _lumascope.modules import gui_logger, wall_time
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.timedelta_formatter import short_duration, strfdelta
from qt.control_names import name_control
from qt.panels.held_frames import hold_brief
from qt.panels.rows import centered, heading, stacked
from qt.panels.run_button import Press, RunButton
from qt.style import kivy_padded
from qt.widths import WordsButton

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
class _RunLook:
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
    _RunLook(
        'autofocus_scan',
        'PROTOCOL_AF_SCAN',
        'AF_SCAN',
        'ABORT_AF_SCAN',
        'Autofocus All Steps',
        'Running Autofocus Scan',
        'Perform autofocus on all Steps\nand save focus for each Step\nno images are saved ',
        False,
    ),
    _RunLook(
        'scan',
        'PROTOCOL_SCAN',
        'SCAN',
        'ABORT_SCAN',
        'Run One Scan',
        'Abort One Scan',
        'Acquire one Interval of data',
        True,
    ),
    _RunLook(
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
    the record compares (``gui_logger.display``): the count, whether a scan
    runs and whether the run is behind its schedule, so each scan is a line
    and the countdown's seconds are not.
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
    if progress.behind_schedule_s is not None:
        parts.append(f'{short_duration(progress.behind_schedule_s)} behind schedule')
        stage += ', behind schedule'
    return ', '.join(parts), stage


def _running_text(run: Operation | None, look: _RunLook) -> str | None:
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
        self._tick = None
        self._closed = False

        column = kivy_padded(QVBoxLayout(self))
        self._buttons: dict[str, QPushButton] = {}
        self._runs: dict[str, RunButton] = {}
        for look in _BUTTONS:
            button = WordsButton(
                look.idle_text,
                look.running_text,
                'Stopping...',
                'Writing Files... (999)',
                'File writer stalled',
            )
            name_control(button, f'RUN_{look.trigger.upper()}')
            button.setToolTip(look.tooltip)
            if look.abort_background:
                # Checked is running: Kivy's red abort texture behind the words.
                button.setStyleSheet(
                    f'QPushButton:checked {{ border-image: url({_ABORT_BACKGROUND}); }}'
                )
            button.clicked.connect(lambda _checked=False, look=look: self._pressed(look))
            self._buttons[look.trigger] = button
            self._runs[look.trigger] = RunButton(
                button,
                self.session,
                label=look.label,
                starter=look.idle_text,
                display=f'RUN_BUTTON_{look.trigger.upper()}',
                redraw=self.redraw,
            )
        self._autofocus_row = centered(self._buttons['autofocus_scan'])
        column.addWidget(self._autofocus_row)
        column.addWidget(heading('Execute Protocol'))
        column.addWidget(stacked(self._buttons['scan'], self._buttons['protocol']))
        # Under Run Full Protocol, shown only while it says something.
        self.protocol_status = QLabel()
        self.protocol_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.protocol_status.setWordWrap(True)
        self.protocol_status.hide()
        column.addWidget(self.protocol_status)

    # ---- presses ----

    def _pressed(self, look: _RunLook) -> None:
        def record(did: Press) -> None:
            if did == 'stop':
                gui_logger.protocol_action(look.log_stop)
            elif did == 'refused':
                gui_logger.protocol_action(
                    look.log_start, 'not started: the press left a refused edit'
                )
            else:
                gui_logger.protocol_action(look.log_start, '')

        self._runs[look.trigger].press(lambda: self._start_call(look), record)

    def press(self, trigger: str) -> None:
        """Press the button of ``trigger`` (``'scan'``, ``'protocol'``, ``'autofocus_scan'``), as a click does."""
        self._buttons[trigger].click()

    def hide_autofocus(self) -> None:
        """Take Autofocus All Steps off the panel: a scope with no focus motor cannot run it."""
        self._autofocus_row.hide()

    def run(self, trigger: str) -> Operation | None:
        """The run the button of ``trigger`` last started; None before one."""
        return self._runs[trigger].run

    def _start_call(self, look: _RunLook) -> Callable[[], Operation]:
        """Read the run's inputs on the UI thread; return the call the worker runs to start it."""
        panel = self._panel
        runner = self.session.protocol_runner
        trigger = look.trigger
        if trigger == 'autofocus_scan':
            # The scan writes each step's focus into the panel's own protocol.
            protocol = panel.protocol
            events = self._events(trigger, protocol)

            return lambda: runner.start_autofocus_all_steps(protocol, events=events)

        # The run's own copy, taken at the press: the run starts on a worker,
        # so it runs what was shown when pressed; the panel's protocol is the
        # person's, and is not the run's to change.
        protocol = panel.protocol.copy_for_run()
        events = self._events(trigger, protocol)
        start = runner.start_single_scan if trigger == 'scan' else runner.start_protocol
        enable_image_saving = not panel.saving_disabled

        return lambda: start(protocol, enable_image_saving=enable_image_saving, events=events)

    # ---- the run's events ----

    def _events(self, trigger: str, protocol: Protocol) -> RunEvents:
        return RunEvents(
            frame_captured=hold_brief(self._panel.context.live_view),
            scan_started=lambda _scan: self._run_drawn(),
            scan_ended=lambda _scan: self._run_drawn(),
            step_started=lambda started: self._step_started(started.step_index),
            run_ended=lambda _ended: self._run_ended(trigger),
            on_ui_thread=True,
        )

    def _step_started(self, step_index: int) -> None:
        if self._closed:
            return
        self._panel.show_run_step(step_index)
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
        any_live = False
        draining = False
        for look in _BUTTONS:
            run_button = self._runs[look.trigger]
            running = _running_text(run_button.run, look)
            progress = run_button.progress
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
            run_button.draw(text, stage=stage)
        status, stage = _protocol_status_text(self.run('protocol'))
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

    def close_runs(self) -> None:
        """Stop drawing: no tick, and a run's late events draw nothing."""
        self._closed = True
        self._keep_ticking(False)
