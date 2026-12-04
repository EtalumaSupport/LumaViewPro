# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Capture panel: the Kivy window's camera row under the live image, and its one-shot autofocus.

What it offers, each a request to the API and nothing decided here:

- Capture: a still of the shown channel (``session.manual_capture``), held
  on the live view for the user's ``capture_shown_s`` once its file is
  written.
- Composite: a composite run (``ProtocolRunner.start_composite``), or the
  Stop of the one this button started; each captured frame is held briefly,
  the merged composite for ``capture_shown_s`` once the run has merged it.
- Record: a manual recording (``session.manual_recording``), or its Stop.
- Autofocus: one autofocus on the shown channel
  (``ProtocolRunner.start_autofocus``), or the Stop of the one this button
  started.
- The save folder: shown, chosen (``session.set_live_folder``), and the last
  save's folder opened in the system's file browser.
- Fit: the whole frame in the live view.
- STOP: ``stop_motion``, lit while the session says a press has something
  to stop, shown on a scope with a motorised axis.

The Take back control banner is the window's (``qt.panels.settings_window``),
shown over every tab while a client holds the control session.

Whether a press means Stop is the API's answer (is this button's run still
live, is a recording open), never the button's checked state, which Qt
flips on the click: every button is drawn again from the API afterwards.
Composite and Autofocus are disabled from their press until their own
request's redraw, so a second press cannot race the first to the worker.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from _lumascope.modules import gui_logger, gui_request, image_utils
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.ui_queue import schedule_ui, schedule_ui_latest
from qt.panels import Dock, Panel, PanelContext

if TYPE_CHECKING:
    import numpy as np

    from _lumascope.modules.operation import Operation
    from _lumascope.modules.run_outcome import RunOutcome

logger = logging.getLogger('LVP.qt.panels.capture')

# How long a run's captured frame stays on the live view before live frames
# come back: long enough to see, short against a run's step. The Kivy
# window's figure.
BRIEF_HOLD_S = 1.0

# How often the panel redraws from the API: the recording's elapsed time, and
# STOP, which follows every move and home as well as the run-state edges.
REDRAW_TICK_S = 0.2

STOP_STYLE = (
    'QPushButton { background: #d91a1a; color: white; font-weight: bold;'
    ' border-radius: 20px; min-width: 40px; min-height: 40px; }'
    'QPushButton:pressed { background: #990d0d; }'
    'QPushButton:disabled { background: #737373; color: #cccccc; }'
)


class CapturePanel(Panel):
    title = 'Capture'
    dock = Dock.BOTTOM
    order = 10

    def __init__(self, context: PanelContext) -> None:
        super().__init__(context)
        # The operations this panel's own buttons started: what their Stop
        # names. The engine answers whether each is still live.
        self._composite_run: Operation[RunOutcome] | None = None
        self._autofocus_run: Operation[RunOutcome] | None = None
        # True from a press until that request's redraw.
        self._composite_pending = False
        self._autofocus_pending = False
        # The last drawing of each button, so the interaction log records a
        # change once rather than at every tick.
        self._logged: dict[str, str] = {}

        self._open_folder = QPushButton('Open Last Save Folder')
        self._open_folder.clicked.connect(self._open_last_save_folder)
        self._choose_folder = QPushButton('Save Folder...')
        self._choose_folder.clicked.connect(self._choose_save_folder)
        self._folder = QLabel()
        self._folder.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._folder.setToolTip('Where stills, composites, recordings and runs are saved')

        self._capture = QPushButton('Capture')
        self._capture.setToolTip('Save a still of the shown channel')
        self._capture.clicked.connect(self._capture_still)
        self._composite = QPushButton('Composite', checkable=True)
        self._composite.setToolTip(
            'Acquire a composite image of the channels set to acquire,\n'
            'including either bright field or phase contrast'
        )
        self._composite.clicked.connect(self._composite_pressed)
        self._record = QPushButton('Record', checkable=True)
        self._record.setToolTip(
            'Record the live image as an mp4 video or as individual frames\n'
            '(time limit set in the video settings)'
        )
        self._record.clicked.connect(self._record_pressed)
        self._autofocus = QPushButton('Autofocus', checkable=True)
        self._autofocus.setToolTip(
            'Autofocus on the shown channel; set the objective first, and start\n'
            'within a reasonable range of the true focus'
        )
        self._autofocus.clicked.connect(self._autofocus_pressed)
        self._fit = QPushButton('Fit')
        self._fit.setToolTip('Fit the live image to the window')
        self._fit.clicked.connect(self._fit_image)
        self._stop = QPushButton('STOP')
        self._stop.setStyleSheet(STOP_STYLE)
        self._stop.setToolTip('Stop the stage and whatever is driving it')
        self._stop.clicked.connect(self._stop_pressed)

        # Each button as wide as its widest words, so the row does not shift
        # as a recording's seconds count up or a run's button turns to Stop.
        for button, widest in (
            (self._composite, 'Stop Composite'),
            (self._record, 'Stop (999.9 s)'),
            (self._autofocus, 'Stopping...'),
        ):
            button.setMinimumWidth(button.fontMetrics().horizontalAdvance(widest) + 32)
        row = QHBoxLayout()
        for widget in (self._capture, self._composite, self._record, self._autofocus):
            row.addWidget(widget)
        row.addSpacing(16)
        row.addWidget(self._fit)
        row.addStretch(1)
        row.addWidget(self._stop)
        folder_row = QHBoxLayout()
        folder_row.addWidget(self._open_folder)
        folder_row.addWidget(self._choose_folder)
        folder_row.addWidget(self._folder, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(row)
        layout.addLayout(folder_row)
        layout.addStretch(1)

        self.session.add_status_listener(self._status_edge)
        self.session.add_settings_listener(self._settings_written)
        self._tick = context.scheduler.schedule_interval(self.redraw, REDRAW_TICK_S)
        self.redraw()

    # ---- the API's events, posted to the UI thread ----

    def _status_edge(self) -> None:
        schedule_ui_latest((self, 'draw'), lambda dt: self.redraw())

    def _settings_written(self, paths: tuple[str, ...]) -> None:
        if 'live_folder' in paths:
            schedule_ui_latest((self, 'draw'), lambda dt: self.redraw())

    # ---- held frames ----

    def _hold(
        self, image: np.ndarray, significant_bits: int, seconds: float, channel: str | None
    ) -> None:
        """Show ``image`` on the live view for ``seconds``; from any thread, drawn on the UI thread."""
        live_view = self.context.live_view
        schedule_ui(
            lambda dt: live_view.show_held(
                image, significant_bits, seconds=seconds, channel=channel
            )
        )

    def _hold_still(
        self, image: np.ndarray, frames_summed: int, significant_bits: int, channel: str
    ) -> None:
        """The still's ``frame_captured``, on the camera lane: hold it for the user's time.

        A sum is shown against one frame's white, as its file renders it, so
        the depth handed on is the frame's, not the sum's.
        """
        self._hold(image, significant_bits, float(self.session.setting('capture_shown_s')), channel)

    def _hold_brief(
        self, image: np.ndarray, frames_summed: int, significant_bits: int, channel: str
    ) -> None:
        """A run's ``frame_captured``, on the run's thread: hold each frame briefly in its channel's colour."""
        self._hold(image, significant_bits, BRIEF_HOLD_S, channel)

    def _show_merged_composite(self, run: Operation[RunOutcome]) -> None:
        """The composite's done-callback, on the operations' callback thread: hold the merge it saved.

        The merge is an 8-bit colour TIFF, read as the colour image it is,
        so a composite whose other channels were dark is not collapsed to
        its one populated plane. A run that merged nothing shows nothing:
        its outcome is the engine's to report.
        """
        outcome = run.result()
        if outcome.artifact_path is None:
            return
        image, significant_bits, _white = image_utils.load_pixels(
            outcome.artifact_path, collapse_legacy_false_color=False
        )
        self._hold(image, significant_bits, float(self.session.setting('capture_shown_s')), None)

    # ---- the buttons ----

    def _capture_still(self) -> None:
        gui_logger.button('LIVE_CAPTURE')
        if gui_request.start_pressed_off_a_refused_edit('Still', None):
            return
        session = self.session

        def start() -> None:
            still = session.manual_capture.start_save_still(
                events=RunEvents(frame_captured=self._hold_still)
            )
            still.add_done_callback(self._still_settled)

        gui_request.submit_reported(
            start, self.redraw, 'LIVE_CAPTURE', lane=session.executor_bundle.worker_pool
        )

    def _still_settled(self, done: Operation) -> None:
        """Read the settled still as the request it is: a failure is reported as the person's answer.

        On the operations' callback thread; the still is done, so its read
        returns at once on the worker.
        """
        gui_request.submit_reported(
            done.result, self.redraw, 'LIVE_CAPTURE', lane=self.session.executor_bundle.worker_pool
        )

    def _composite_pressed(self) -> None:
        gui_logger.button('COMPOSITE_CAPTURE')
        session = self.session
        run = self._composite_run
        self._composite_pending = True
        self.redraw()
        if run is not None and run.progress().is_live:
            gui_request.submit_reported(
                run.stop,
                self._composite_done,
                'COMPOSITE_CAPTURE',
                lane=session.executor_bundle.worker_pool,
                stop=True,
            )
            return
        if gui_request.start_pressed_off_a_refused_edit('Composite', self._composite_done):
            return
        events = RunEvents(frame_captured=self._hold_brief)

        def start() -> None:
            started = session.protocol_runner().start_composite(
                sequence_name='composite', events=events
            )
            self._composite_run = started
            started.add_done_callback(self._show_merged_composite)

        gui_request.submit_reported(
            start,
            self._composite_done,
            'COMPOSITE_CAPTURE',
            lane=session.executor_bundle.worker_pool,
        )

    def _composite_done(self) -> None:
        self._composite_pending = False
        self.redraw()

    def _record_pressed(self) -> None:
        gui_logger.button('RECORD')
        session = self.session
        recording = session.manual_recording
        if recording.is_recording:
            gui_request.submit_reported(
                recording.stop,
                self.redraw,
                'RECORD',
                lane=session.executor_bundle.worker_pool,
                stop=True,
            )
            return
        if gui_request.start_pressed_off_a_refused_edit('Recording', self.redraw):
            return

        def start() -> None:
            started = recording.start()
            started.add_done_callback(
                lambda _done: schedule_ui_latest((self, 'draw'), lambda dt: self.redraw())
            )

        # On the worker pool: the start opens the encoder and probes the disk.
        gui_request.submit_reported(
            start, self.redraw, 'RECORD', lane=session.executor_bundle.worker_pool
        )

    def _autofocus_pressed(self) -> None:
        gui_logger.button('AUTOFOCUS')
        session = self.session
        run = self._autofocus_run
        self._autofocus_pending = True
        self.redraw()
        if run is not None and run.progress().is_live:
            gui_request.submit_reported(
                run.stop,
                self._autofocus_done,
                'AUTOFOCUS',
                lane=session.executor_bundle.worker_pool,
                stop=True,
            )
            return
        if gui_request.start_pressed_off_a_refused_edit('Autofocus', self._autofocus_done):
            return
        channel = session.shown_channel.channel
        engineering_mode = session.engineering_mode
        events = RunEvents(
            frame_captured=self._hold_brief,
            run_ended=lambda *_ended: self.redraw(),
            on_ui_thread=True,
        )

        def start() -> None:
            self._autofocus_run = session.protocol_runner().start_autofocus(
                channel=channel,
                save_characterization_data=engineering_mode,
                events=events,
            )

        gui_request.submit_reported(
            start, self._autofocus_done, 'AUTOFOCUS', lane=session.executor_bundle.worker_pool
        )

    def _autofocus_done(self) -> None:
        self._autofocus_pending = False
        self.redraw()

    def _fit_image(self) -> None:
        gui_logger.button('FIT_IMAGE')
        self.context.live_view.fit()

    def _stop_pressed(self) -> None:
        """A press of STOP: ``stop_motion`` at once, on a thread of its own.

        Not the UI thread: on a board that has stopped answering, a STOP
        holds its exchange for seconds. Not the IO lane or the worker pool:
        either may be held by the very work the person is stopping. Every
        press sends; the API decides what a press stops and what it refuses.
        A raise is reported as the person's answer, under ``UI:STOP``, before
        the window's start has finished too.
        """
        gui_logger.button('STOP')
        gui_request.press_stop(self.session.scope.motion.stop_motion)

    def _choose_save_folder(self) -> None:
        gui_logger.button('FOLDER_CHOOSE_OPEN', 'context=live_folder')
        chosen = QFileDialog.getExistingDirectory(
            self, 'Save folder', str(self.session.setting('live_folder'))
        )
        if not chosen:
            gui_logger.select('FOLDER_CHOOSE', 'context=live_folder canceled')
            return
        gui_logger.select('FOLDER_CHOOSE', f'context=live_folder path={chosen}')
        session = self.session
        gui_request.submit_reported(
            lambda: session.set_live_folder(chosen),
            self.redraw,
            'FOLDER_CHOOSE',
            lane=session.executor_bundle.worker_pool,
        )

    def _open_last_save_folder(self) -> None:
        gui_logger.button('OPEN_SAVE_FOLDER')
        folder = self.session.last_save_folder
        if folder is None:
            folder = self.session.setting('live_folder')
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    # ---- drawing ----

    def _log_drawn(self, name: str, drawn: str) -> None:
        if self._logged.get(name) != drawn:
            self._logged[name] = drawn
            gui_logger.display(name, drawn)

    def redraw(self) -> None:
        """Draw every control from the API's answers now; on the UI thread."""
        session = self.session
        lock = session.controls_lock
        locked = lock.controls_locked

        self._capture.setEnabled(not locked)
        self._choose_folder.setEnabled(not locked)
        self._folder.setText(str(session.setting('live_folder')))

        composite_held = session.held_by_other(self._composite_run)
        run = self._composite_run
        live = run is not None and run.progress().is_live
        self._composite.setChecked(live)
        self._composite.setText('Stop Composite' if live else 'Composite')
        self._composite.setEnabled(not (composite_held or self._composite_pending))
        self._log_drawn(
            'COMPOSITE_BUTTON', f'{"Stop" if live else "Composite"} held={composite_held}'
        )

        recording = session.manual_recording
        recording_now = recording.is_recording
        self._record.setChecked(recording_now)
        self._record.setText(f'Stop ({recording.elapsed_s:.1f} s)' if recording_now else 'Record')
        self._record.setEnabled(not lock.run_lockout)
        self._log_drawn(
            'RECORD_BUTTON', f'{"Stop" if recording_now else "Record"} held={lock.named}'
        )

        autofocus_held = session.held_by_other(self._autofocus_run)
        progress = None if self._autofocus_run is None else self._autofocus_run.progress()
        focusing = progress is not None and progress.is_live
        if not focusing:
            text = 'Autofocus'
        elif progress.is_stopping:
            text = 'Stopping...'
        else:
            text = 'Focusing...'
        self._autofocus.setChecked(focusing)
        self._autofocus.setText(text)
        self._autofocus.setEnabled(not (autofocus_held or self._autofocus_pending))
        self._log_drawn('AUTOFOCUS_BUTTON', f'{text} held={autofocus_held}')

        capabilities = session.scope.capabilities
        motors = capabilities.has_xy_stage or capabilities.has_focus or capabilities.has_turret
        self._stop.setVisible(motors)
        lit = motors and session.something_to_stop
        self._stop.setEnabled(lit)
        self._log_drawn('STOP_BUTTON', 'lit' if lit else 'grayed')

    def close_panel(self) -> None:
        self.session.remove_status_listener(self._status_edge)
        self.session.remove_settings_listener(self._settings_written)
        self.context.scheduler.unschedule(self._tick)
