# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The protocol panel's three runs: Run One Scan, Run Full Protocol, Autofocus All Steps.

Each button starts its run through the runner member a script or REST
calls (``ScopeSession.protocol_runner()``), or stops the run it started.
Whether a press means Stop is the engine's answer -- is the run this button
started still live (``Operation.progress()``) -- and every refusal is the
engine's ``prepare()``, raised and reported by the executor; the buttons
only show what the engine reports. Four looks, each read from the API at
each draw: running (with the step, the scans left and the time to the next
scan), stopping, writing the finished run's files, idle.

A run's events (``RunEvents``) draw it here: each step it reaches moves the
panel's step pointer, each frame it captures is held on the live view
briefly, and its end shows its outcome under the buttons. The outcome's
notification is the engine's own; the line here is a record of the last run.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QGridLayout, QLabel, QPushButton, QWidget

from _lumascope.modules import gui_logger, gui_request, live_work, wall_time
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.timedelta_formatter import strfdelta
from _lumascope.modules.ui_queue import schedule_ui_latest

if TYPE_CHECKING:
    import pathlib

    import numpy as np

    from _lumascope.modules.operation import Operation
    from _lumascope.modules.protocol import Protocol
    from _lumascope.modules.run_outcome import RunOutcome
    from _lumascope.modules.sequenced_capture_runner import RunProgress
    from qt.panels.protocol import ProtocolPanel

# How long a run's captured frame stays on the live view before live frames
# are drawn again: the Kivy window's brief hold.
CAPTURED_FRAME_HOLD_S = 1.0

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


_BUTTONS = (
    _RunButton('scan', 'PROTOCOL_SCAN', 'SCAN', 'ABORT_SCAN', 'Run One Scan', 'Abort One Scan'),
    _RunButton('protocol', 'PROTOCOL_RUN', 'RUN', 'ABORT_PROTOCOL', 'Run Full Protocol', ''),
    _RunButton(
        'autofocus_scan',
        'PROTOCOL_AF_SCAN',
        'AF_SCAN',
        'ABORT_AF_SCAN',
        'Autofocus All Steps',
        'Running Autofocus Scan',
    ),
)


def _protocol_remaining_text(progress: RunProgress) -> str | None:
    """The Full Protocol button's running words, from the run's own record; None without a count."""
    scans_remaining = progress.scans_remaining
    if scans_remaining is None:
        return None
    lines = [f'{scans_remaining} {"scan" if scans_remaining == 1 else "scans"} remaining']
    if progress.is_scanning:
        lines.append('Scanning')
    elif progress.next_scan_at is not None:
        # Whole seconds up: the words reach 0 only when the instant has come.
        left_s = math.ceil((progress.next_scan_at - wall_time.now()).total_seconds())
        if left_s > 0:
            fmt = '{H}h {M:02}m' if left_s >= 3600 else '{M}m {S:02}s'
            lines.append(f'Next scan in {strfdelta(tdelta=left_s, fmt=fmt, inputtype="seconds")}')
        else:
            lines.append('Next scan starting now')
    lines.append('Press to ABORT')
    return '\n'.join(lines)


def _running_text(run: Operation | None, look: _RunButton) -> str | None:
    """What a button says while its run is live; None when it is not."""
    progress = None if run is None else run.progress()
    if progress is None or not progress.is_live:
        return None
    if progress.is_stopping:
        return 'Stopping...'
    if look.trigger == 'protocol':
        return _protocol_remaining_text(progress)
    if progress.step_index is not None and progress.num_steps is not None:
        return f'{look.running_text}\nStep {progress.step_index + 1}/{progress.num_steps}'
    return look.running_text


def _outcome_text(look: _RunButton, outcome: RunOutcome, run_dir: pathlib.Path | None) -> str:
    """The last run's line: which button's run it was, then the engine's own words for how it ended.

    The run is named because the three runs share one line, and the engine
    titles each of them the same way (an autofocus scan's end is also
    "Protocol Complete").
    """
    ended = outcome.title or str(outcome.status)
    words = f'{look.idle_text}: {ended}'
    if outcome.message:
        words += f'\n{outcome.message}'
    if run_dir is not None:
        words += f'\nSaved in {run_dir}'
    return words


class ProtocolRuns(QWidget):
    """The run buttons, the run's progress and the last run's outcome, for one protocol panel."""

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

        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._buttons: dict[str, QPushButton] = {}
        for column, look in enumerate(_BUTTONS):
            button = QPushButton(look.idle_text)
            button.setCheckable(True)
            button.setMinimumHeight(48)
            button.clicked.connect(lambda _checked=False, look=look: self._pressed(look))
            self._buttons[look.trigger] = button
            layout.addWidget(button, 0, column)
        self._outcome = QLabel('')
        self._outcome.setWordWrap(True)
        self._outcome.setObjectName('protocol_run_outcome')
        # Shown only once a run has ended, so an empty line takes no room.
        self._outcome.hide()
        layout.addWidget(self._outcome, 1, 0, 1, len(_BUTTONS))

    # ---- presses ----

    def _pressed(self, look: _RunButton) -> None:
        run = self._started.get(look.trigger)
        progress = None if run is None else run.progress()
        if progress is not None and progress.is_live:
            gui_logger.protocol_action(look.log_stop)
            self._submit(look, run.stop, stop=True)
            return
        if gui_request.start_pressed_off_a_refused_edit(look.idle_text, self.redraw):
            gui_logger.protocol_action(look.log_start, 'not started: the press left a refused edit')
            return
        gui_logger.protocol_action(look.log_start, '')
        # The line is the last run's: a new start clears it, so an earlier
        # run's end is not read as this one's while it runs.
        self._outcome.setText('')
        self._outcome.hide()
        self._submit(look, self._start_call(look))

    def press(self, trigger: str) -> None:
        """Press the button of ``trigger`` (``'scan'``, ``'protocol'``, ``'autofocus_scan'``), as a click does."""
        self._buttons[trigger].click()

    def hide_button(self, trigger: str) -> None:
        """Take the button of ``trigger`` off the panel: a run the scope's hardware cannot offer."""
        self._buttons[trigger].hide()

    def _submit(self, look: _RunButton, call: Callable[[], object], *, stop: bool = False) -> None:
        self._pending.add(look.trigger)
        self.redraw()
        gui_request.submit_reported(
            call,
            lambda: self._done(look.trigger),
            look.label,
            lane=self.session.executor_bundle.worker_pool,
            stop=stop,
        )

    def _done(self, trigger: str) -> None:
        self._pending.discard(trigger)
        self.redraw()

    def _start_call(self, look: _RunButton) -> Callable[[], None]:
        """Read the run's inputs on the UI thread; return the call the worker runs to start it."""
        panel = self._panel
        runner = self.session.protocol_runner()
        trigger = look.trigger
        if trigger == 'autofocus_scan':
            # The scan writes each step's focus into the panel's own protocol.
            protocol = panel.protocol
            events = self._events(trigger, protocol)

            def _start_autofocus() -> None:
                self._started[trigger] = runner.start_autofocus_all_steps(protocol, events=events)

            return _start_autofocus

        # The run's own copy: the panel's protocol is the person's, and is
        # not the run's to change.
        protocol = panel.protocol.copy_for_execution()
        events = self._events(trigger, protocol)
        start = runner.start_single_scan if trigger == 'scan' else runner.start_protocol
        # The panel's protocol's file names the run; the copy has none.
        shown = panel.protocol.file_path
        sequence_name = '' if shown is None else shown.name

        def _start_run() -> None:
            self._started[trigger] = start(
                protocol,
                sequence_name=sequence_name,
                enable_image_saving=True,
                events=events,
            )

        return _start_run

    # ---- the run's events ----

    def _events(self, trigger: str, protocol: Protocol) -> RunEvents:
        return RunEvents(
            frame_captured=self.frame_captured,
            scan_started=lambda *_scan: self._run_drawn(),
            scan_ended=lambda *_scan: self._run_drawn(),
            step_started=lambda step_index: self._step_started(protocol, step_index),
            run_ended=lambda outcome, run_dir, _protocol: self._run_ended(
                trigger, outcome, run_dir
            ),
            on_ui_thread=True,
        )

    def frame_captured(
        self, image: np.ndarray, frames_summed: int, frame_bits: int, channel: str
    ) -> None:
        # On the run's thread, which waits for it: the frame is posted, newest
        # only, and held on the live view on the UI thread.
        schedule_ui_latest(
            (self, 'captured'),
            lambda dt: self._hold_captured(image, frames_summed, frame_bits, channel),
        )

    def _hold_captured(
        self, image: np.ndarray, frames_summed: int, frame_bits: int, channel: str
    ) -> None:
        if self._closed:
            return
        if frames_summed > 1:
            from _lumascope.modules.image_utils import convert_sum_to_8bit

            # A sum is shown against one frame's white, brighter, as its file renders.
            image, frame_bits = convert_sum_to_8bit(image, frames_summed, frame_bits), 8
        self._panel.context.live_view.show_held(
            image, frame_bits, seconds=CAPTURED_FRAME_HOLD_S, channel=channel
        )

    def _step_started(self, protocol: Protocol, step_index: int) -> None:
        if self._closed:
            return
        self._panel.show_run_step(protocol, step_index)
        self.redraw()

    def _run_drawn(self) -> None:
        if not self._closed:
            self.redraw()

    def _run_ended(self, trigger: str, outcome: RunOutcome, run_dir: pathlib.Path | None) -> None:
        if self._closed:
            return
        look = next(look for look in _BUTTONS if look.trigger == trigger)
        self._outcome.setText(_outcome_text(look, outcome, run_dir))
        self._outcome.show()
        gui_logger.display('PROTOCOL_RUN_OUTCOME', f'{trigger} {outcome.status} {outcome.reason}')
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
        files = next(
            (item for item in session.live_work.work if item.kind == live_work.WorkKind.RUN_FILES),
            None,
        )
        any_live = False
        for look in _BUTTONS:
            button = self._buttons[look.trigger]
            run = self._started.get(look.trigger)
            held = session.held_by_other(run)
            running = _running_text(run, look)
            if running is not None:
                any_live = True
                text = running
            elif files is not None and run is not None and run.progress().is_last_run:
                text = (
                    'File writer stalled'
                    if files.stuck_write is not None
                    else f'Writing Files... ({files.left})'
                )
            else:
                text = look.idle_text
            button.setChecked(running is not None)
            if button.text() != text:
                button.setText(text)
                gui_logger.display(f'RUN_BUTTON_{look.trigger.upper()}', f'{text} held={held}')
            button.setEnabled(not held and look.trigger not in self._pending)
        self._keep_ticking(any_live or files is not None)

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
