# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Capture panel: the Kivy window's camera row, one centered row of icons over the live image.

What it offers, each a request to the API and nothing decided here:

- Capture: a still of the shown channel (``session.manual_capture``), held
  on the live view for the user's ``capture_shown_s`` once its file is
  written.
- Composite: a composite run (``ProtocolRunner.start_composite``), or the
  Stop of the one this button started; each captured frame is held briefly,
  the merged composite for ``capture_shown_s`` once the run has merged it.
- Record: a manual recording (``session.manual_recording``), or its Stop.
- The save folder: chosen (``session.set_live_folder``), and the last
  save's folder opened in the system's file browser.
- Freeze: the live picture held on its last frame, or let go
  (``LiveView.set_frozen``); the display's alone, so never locked.
- Fit: the whole frame in the live view.
- The zoom keys, the common viewer's: Ctrl+0 (Cmd on macOS) is Fit, Ctrl+1
  is 1:1, Ctrl+= (or Ctrl++) and Ctrl+- zoom in and out about the view's
  centre by one wheel notch (``LiveView.zoom_step``).
- STOP: ``stop_motion``, lit while the session says a press has something
  to stop, shown on a scope with a motorised axis: with the row, and on its
  own while lit, when the rest of the row hides.

The row is drawn over the picture's bottom, where the scale bar and its
label are, so its controls show while the mouse moves over the window and
hide 3 s after it rests, never while the mouse is on the row or a
recording or composite runs (its button is the way to stop it). A press
where the hidden row is shows it and does nothing else. The row widget
itself stays, so a lit STOP keeps its place and the zoom keys stay live.

The Take back control banner is the window's (``qt.control_banner``), over
the image's top center while a client holds the control session.

Whether a press means Stop is the API's answer (is this button's run still
live, is a recording open), never the button's checked state, which Qt
flips on the click: every button is drawn again from the API afterwards.
Composite is disabled from its press until its own request's redraw, so a
second press cannot race the first to the worker.

The row is Kivy's ``toolbar_id`` (``ui/lumaviewpro.kv``): its order, its
40 dp icons from ``data/icons`` (each with its pressed image, a toggle's
shown while it is on), its tooltips, and a 30 dp gap before STOP.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, QTimer, QUrl
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QInputDevice,
    QKeySequence,
    QPainter,
    QPaintEvent,
    QPen,
    QPolygonF,
    QShortcut,
)
from PySide6.QtWidgets import QApplication, QFileDialog, QHBoxLayout, QPushButton

from _lumascope.modules import gui_logger, gui_request, image_utils
from _lumascope.modules.run_events import FrameCaptured, RunEvents
from _lumascope.modules.scope_session import ScopeSession
from qt import modality
from qt.icon_button import ICON_SIZE, icon_button
from qt.panels import Panel, PanelContext, Place
from qt.panels.held_frames import hold, hold_brief
from qt.style import kivy_font, kivy_padded

if TYPE_CHECKING:
    from _lumascope.modules.operation import Operation
    from _lumascope.modules.run_outcome import RunOutcome

logger = logging.getLogger('LVP.qt.panels.capture')

# Kivy's row: 40 dp buttons, 5 dp apart and padded 5 dp, a 30 dp gap before STOP.
STOP_GAP = 30

# How often the panel redraws from the API: Record as a recording ends, and
# STOP, which follows every move and home as well as the run-state edges.
REDRAW_TICK_S = 0.2

# How long the row's controls stay shown after the mouse last moved.
ROW_IDLE_S = 3.0

# What a mouse does over the window: a move shows the row; a press shows it
# and, on the hidden row, is taken there.
_MOVES = (QEvent.Type.MouseMove,)
_PRESSES = (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick)

# Kivy's STOP colours: its fill lit, pressed and with nothing to stop, and
# its words, at Kivy's disabled 30% when grey.
_STOP_LIT = QColor.fromRgbF(0.85, 0.1, 0.1)
_STOP_PRESSED = QColor.fromRgbF(0.6, 0.05, 0.05)
_STOP_GREY = QColor.fromRgbF(0.45, 0.45, 0.45)
_STOP_WORDS = QColor.fromRgbF(1.0, 1.0, 1.0)
_STOP_WORDS_GREY = QColor.fromRgbF(1.0, 1.0, 1.0, 0.3)


def _octagon(bounds: QRectF) -> QPolygonF:
    # Kivy's 8-segment ellipse from 22.5 degrees: the vertices on the
    # ellipse inside ``bounds``, so a flat side is up.
    centre = bounds.center()
    rx, ry = bounds.width() / 2, bounds.height() / 2
    return QPolygonF(
        [
            QPointF(centre.x() + rx * math.sin(angle), centre.y() - ry * math.cos(angle))
            for angle in (math.radians(22.5 + 45 * k) for k in range(8))
        ]
    )


class StopSign(QPushButton):
    """The camera row's STOP, drawn as Kivy's: a red octagon, flat side up, a white octagon edge 2 px inside it.

    Darker red while pressed, grey while there is nothing to stop. A press
    anywhere in its square is a press, as on Kivy's button. A Qt style
    sheet draws only rounded rectangles, so it paints itself.
    """

    def __init__(self) -> None:
        super().__init__('STOP')
        self.setFixedSize(ICON_SIZE)
        font = kivy_font(11)
        font.setBold(True)
        self.setFont(font)

    def paintEvent(self, event: QPaintEvent) -> None:
        if not self.isEnabled():
            fill = _STOP_GREY
        elif self.isDown():
            fill = _STOP_PRESSED
        else:
            fill = _STOP_LIT
        bounds = QRectF(self.rect())
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill)
        painter.drawPolygon(_octagon(bounds))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(_STOP_WORDS, 1.2))
        painter.drawPolygon(_octagon(bounds.adjusted(2, 2, -2, -2)))
        painter.setPen(_STOP_WORDS if self.isEnabled() else _STOP_WORDS_GREY)
        painter.drawText(bounds, Qt.AlignmentFlag.AlignCenter, self.text())
        painter.end()


class CapturePanel(Panel):
    title = 'Capture'
    place = Place.CAMERA_ROW

    def __init__(self, context: PanelContext) -> None:
        super().__init__(context)
        # The operations this panel's own buttons started: what their Stop
        # names. The engine answers whether each is still live.
        self._composite_run: Operation[RunOutcome] | None = None
        # True from a press until that request's redraw.
        self._composite_pending = False

        self._open_folder = icon_button('photos', 'Open Last Save Folder')
        self._open_folder.clicked.connect(self._open_last_save_folder)
        self._choose_folder = icon_button(
            'folder', 'Set destination folder for image & video files'
        )
        self._choose_folder.clicked.connect(self._choose_save_folder)
        self._freeze = icon_button('pause', 'Freeze live image', toggle=True, down='play')
        self._freeze.clicked.connect(self._freeze_pressed)
        self._capture = icon_button('capture', 'Snap live image')
        self._capture.clicked.connect(self._capture_still)
        self._composite = icon_button(
            'composite',
            'Acquire composite fluorescence image for channels set to acquire\n'
            'including either bright field or phase contrast',
            toggle=True,
        )
        self._composite.clicked.connect(self._composite_pressed)
        self._record = icon_button(
            'record',
            'Record live image stream as an mp4 video or as individual frames\n'
            '(time limit set in Advanced Settings)',
            toggle=True,
            down='stop',
        )
        self._record.clicked.connect(self._record_pressed)
        self._fit = icon_button('fit', 'Fit live image to window')
        self._fit.clicked.connect(self._fit_image)
        self._one_to_one = icon_button(
            'one2one', 'Show live image as\n1 camera pixel to 1 screen pixel'
        )
        self._one_to_one.clicked.connect(self._one_to_one_image)
        # Qt names the Command key Ctrl on macOS. The shortcuts are the
        # window's, live while no box holds it.
        live_view = context.live_view
        for keys, action in (
            (['Ctrl+0'], self._fit_image),
            (['Ctrl+1'], self._one_to_one_image),
            (['Ctrl+=', QKeySequence.StandardKey.ZoomIn], lambda: live_view.zoom_step(True)),
            ([QKeySequence.StandardKey.ZoomOut], lambda: live_view.zoom_step(False)),
        ):
            shortcut = QShortcut(self)
            shortcut.setKeys([QKeySequence(key) for key in keys])
            shortcut.activated.connect(action)
        self._stop = StopSign()
        self._stop.setToolTip('Stop the stage and whatever is driving it')
        self._stop.clicked.connect(self._stop_pressed)
        # Live behind every box that holds the window, whenever it is lit.
        modality.keep_live(self._stop)

        # Every control the row hides as the mouse rests: all but STOP.
        self._controls = (
            self._open_folder,
            self._choose_folder,
            self._freeze,
            self._capture,
            self._composite,
            self._record,
            self._fit,
            self._one_to_one,
        )
        row = kivy_padded(QHBoxLayout(self))
        # Packed at its own width, as Kivy's minimum_width row, whatever width it is given.
        row.addStretch(1)
        for widget in self._controls:
            # A hidden control keeps its width, so a lit STOP stays in its place.
            policy = widget.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            widget.setSizePolicy(policy)
            row.addWidget(widget)
        row.addSpacing(STOP_GAP)
        row.addWidget(self._stop)
        row.addStretch(1)

        # Whether the row's controls are shown: the one store of it.
        self.row_shown = True
        self._pointer_over_row = False
        self._row_idle = QTimer(self)
        self._row_idle.setSingleShot(True)
        self._row_idle.setInterval(int(ROW_IDLE_S * 1000))
        self._row_idle.timeout.connect(self._row_idle_ended)
        self._row_idle.start()
        # The application's filter sees every move over the window, with no
        # widget tracking the mouse.
        QApplication.instance().installEventFilter(self)

        self.session.add_status_listener(self._status_edge)
        self._tick = context.scheduler.schedule_interval(self.redraw, REDRAW_TICK_S)
        self.redraw()

    # ---- shown while the mouse moves ----

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """The window's mouse: a mouse's move or any press shows the row; a press on the hidden row goes no further.

        Read on the window's own surface, which every move and press over it
        reaches once, before any widget under the mouse is chosen: a press
        let through after the row is shown would reach the control just shown.
        """
        kind = event.type()
        if kind not in _MOVES and kind not in _PRESSES and kind != QEvent.Type.Leave:
            return False
        window = self.window().windowHandle()
        if window is None or watched is not window:
            return False
        if kind == QEvent.Type.Leave:
            # No move comes once the mouse has left the window, so the last
            # one would hold the row shown for good.
            self._pointer_over_row = False
            return False
        if kind in _MOVES and event.pointingDevice().type() == QInputDevice.DeviceType.TouchScreen:
            # A finger's tap reaches the window as a move to its spot, then
            # a press: shown on that move, the row would take the press.
            return False
        at = self.mapFrom(self.window(), event.position().toPoint())
        self._pointer_over_row = self.rect().contains(at)
        on_hidden_row = (
            kind in _PRESSES
            and not self.row_shown
            and self._pointer_over_row
            and not (self._stop.isVisible() and self._stop.geometry().contains(at))
        )
        self._show_row()
        return on_hidden_row

    def _show_row(self) -> None:
        # The idle time counts from this move.
        self._row_idle.start()
        if not self.row_shown:
            self._set_row_shown(True)

    def _row_idle_ended(self) -> None:
        # Kept while the mouse is on it, and while a recording or a composite
        # runs, since its button is the way to stop it; asked again a delay
        # later, so no end-of-recording edge is needed.
        if (
            self._pointer_over_row
            or self.session.manual_recording.is_recording
            or self._composite_live()
        ):
            self._row_idle.start()
            return
        self._set_row_shown(False)

    def _set_row_shown(self, shown: bool) -> None:
        self.row_shown = shown
        for control in self._controls:
            control.setVisible(shown)
        self.redraw()

    # ---- the API's events, posted to the UI thread ----

    def _status_edge(self) -> None:
        ScopeSession.post_state_to_ui((self, 'draw'), lambda: self.redraw())

    # ---- held frames ----

    def _hold_still(self, frame: FrameCaptured) -> None:
        """The still's ``frame_captured``, on the camera lane: hold it for the user's time.

        A sum is shown against one frame's white, as its file renders it, so
        the depth handed on is the frame's, not the sum's.
        """
        seconds = float(self.session.setting('capture_shown_s'))
        hold(
            self.context.live_view,
            frame.image,
            frame.frame_significant_bits,
            seconds,
            frame.channel,
            label='the captured still',
            reported_as=None,
        )

    def _show_merged_composite(self, run: Operation[RunOutcome]) -> None:
        """The composite's done-callback, on the operations' callback thread: hold the merge it saved.

        The merge is an 8-bit color TIFF, read as the color image it is,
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
        seconds = float(self.session.setting('capture_shown_s'))
        hold(
            self.context.live_view,
            image,
            significant_bits,
            seconds,
            None,
            label='the composite',
            reported_as='COMPOSITE_SHOWN',
        )

    # ---- the buttons ----

    def _capture_still(self) -> None:
        gui_logger.button('LIVE_CAPTURE')
        if gui_request.start_pressed_off_a_refused_edit('Still', None):
            return
        session = self.session
        # Read at the press, on this thread: the still's marked copy carries
        # what the person saw.
        bullseye = self.context.live_view.bullseye_shown
        crosshairs = self.context.live_view.crosshairs_shown

        def start() -> Operation:
            # Returned, so the request reports what the still settles with.
            still = session.manual_capture.start_save_still(
                bullseye=bullseye,
                crosshairs=crosshairs,
                events=RunEvents(frame_captured=self._hold_still),
            )
            still.add_done_callback(
                lambda _done: ScopeSession.post_state_to_ui((self, 'draw'), lambda: self.redraw())
            )
            return still

        gui_request.submit_reported(
            start, self.redraw, 'LIVE_CAPTURE', lane=session.executor_bundle.worker_pool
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
                ahead_of_queue=True,
            )
            return
        if gui_request.start_pressed_off_a_refused_edit('Composite', self._composite_done):
            return
        events = RunEvents(frame_captured=hold_brief(self.context.live_view))

        def start() -> None:
            started = session.protocol_runner.start_composite(events=events)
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
                ahead_of_queue=True,
            )
            return
        if gui_request.start_pressed_off_a_refused_edit('Recording', self.redraw):
            return

        def start() -> None:
            started = recording.start()
            started.add_done_callback(
                lambda _done: ScopeSession.post_state_to_ui((self, 'draw'), lambda: self.redraw())
            )

        # On the worker pool: the start opens the encoder and probes the disk.
        gui_request.submit_reported(
            start, self.redraw, 'RECORD', lane=session.executor_bundle.worker_pool
        )

    def _freeze_pressed(self) -> None:
        logger.info('[LVP Main  ] MainDisplay.cam_toggle()')
        live_view = self.context.live_view
        # Recorded as Kivy's: whether the picture was frozen as it was pressed.
        gui_logger.toggle('CAM_PLAY', live_view.frozen)
        live_view.set_frozen(not live_view.frozen)
        self.redraw()

    def _fit_image(self) -> None:
        gui_logger.button('FIT_IMAGE')
        self.context.live_view.fit()

    def _one_to_one_image(self) -> None:
        gui_logger.button('ONE_TO_ONE_IMAGE')
        self.context.live_view.one_to_one()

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

    def redraw(self) -> None:
        """Draw every control from the API's answers now; on the UI thread."""
        session = self.session
        lock = session.controls_lock
        locked = lock.controls_locked

        # Qt flips a toggle on the click: drawn from the live view's freeze.
        self._freeze.setChecked(self.context.live_view.frozen)
        self._capture.setEnabled(not locked)
        self._choose_folder.setEnabled(not locked)

        composite_held = session.held_by_other(self._composite_run)
        live = self._composite_live()
        self._composite.setChecked(live)
        self._composite.setEnabled(not (composite_held or self._composite_pending))
        gui_logger.display(
            'COMPOSITE_BUTTON', f'{"Stop" if live else "Composite"} held={composite_held}'
        )

        recording = session.manual_recording
        recording_now = recording.is_recording
        self._record.setChecked(recording_now)
        self._record.setEnabled(not lock.run_lockout)
        gui_logger.display(
            'RECORD_BUTTON', f'{"Stop" if recording_now else "Record"} held={lock.named}'
        )

        capabilities = session.scope.capabilities
        motors = capabilities.has_xy_stage or capabilities.has_focus or capabilities.has_turret
        lit = motors and session.something_to_stop
        self._stop.setVisible(motors and (self.row_shown or lit))
        self._stop.setEnabled(lit)
        gui_logger.display('STOP_BUTTON', 'lit' if lit else 'grayed')

    def _composite_live(self) -> bool:
        """Whether the composite this panel's button started is still live."""
        run = self._composite_run
        return run is not None and run.progress().is_live

    def close_panel(self) -> None:
        QApplication.instance().removeEventFilter(self)
        self._row_idle.stop()
        self.session.remove_status_listener(self._status_edge)
        self.context.scheduler.unschedule(self._tick)
