# Copyright Etaluma, Inc.
"""
MainDisplay -- primary application display (recording, camera, fit/zoom)
extracted from lumaviewpro.py.
"""

import logging

from kivy.clock import Clock
from kivy.core.window import Window
from kivy.metrics import dp
from kivy.properties import BooleanProperty, NumericProperty

import _lumascope.modules.app_context as _app_ctx
from _lumascope.modules import gui_logger
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.gui_request import (
    run_reported,
    start_pressed_off_a_refused_edit,
    submit_reported,
)
from ui.ui_helpers import schedule_ui_interval
from ui.composite_capture import CompositeCapture

logger = logging.getLogger('LVP.ui.main_display')

# How long the camera toolbar stays shown after the mouse last moved.
TOOLBAR_IDLE_S = 3.0


class MainDisplay(CompositeCapture):  # i.e. global lumaview
    # The status line's height, along the bottom of the window: the live view,
    # the panels and the camera buttons all sit on top of it.
    status_line_height = NumericProperty(dp(22))
    # Whether the scope has a motorised axis, which the red STOP is shown for:
    # the capability the motion controls are shown by, set with them.
    stage_has_motors = BooleanProperty(False)
    # Whether a press of STOP has anything to stop, as the Session answers
    # it (``something_to_stop``); the button is grayed while it is False.
    something_to_stop = BooleanProperty(False)
    # Whether the camera toolbar is shown: it is drawn over the picture's
    # bottom, where the scale bar and its label are, so it shows while the
    # mouse moves and hides once it rests. A lit STOP shows regardless (kv).
    toolbar_shown = BooleanProperty(True)

    def __init__(self, scope, **kwargs):
        # The scope is the session's, handed in. It goes on the widget
        # BEFORE the widget's own init builds the kv tree, because every
        # reader of `lumaview.scope` expects it there from construction.
        self.scope = scope
        super().__init__(**kwargs)
        # Manual recording lives in the session's ManualRecordingController;
        # this widget keeps only button wiring, the status poll, and titles.
        self._recording_poll = None
        self._pointer_over_toolbar = False
        self._toolbar_idle = Clock.create_trigger(self._toolbar_idle_ended, TOOLBAR_IDLE_S)
        Window.bind(mouse_pos=self._pointer_moved, on_cursor_leave=self._pointer_left)
        self._toolbar_idle()

    def _pointer_moved(self, _window, pos):
        self._pointer_over_toolbar = _under(self.ids['toolbar_id'], pos)
        self._show_the_toolbar()

    def _pointer_left(self, _window):
        # The window sends no position once the pointer has left it, so the
        # last one it sent would hold the toolbar shown for good.
        self._pointer_over_toolbar = False

    def _show_the_toolbar(self):
        self.toolbar_shown = True
        # A trigger already pending keeps its first deadline; the idle time
        # counts from this move.
        self._toolbar_idle.cancel()
        self._toolbar_idle()

    def _toolbar_idle_ended(self, _dt=None):
        # Kept while the mouse is on it, and while a recording or a composite
        # runs, since its button is the way to stop it; asked again a delay
        # later, so no end-of-recording edge is needed.
        recording = _app_ctx.ctx.session.manual_recording.is_recording
        if self._pointer_over_toolbar or recording or self.composite_live():
            self._toolbar_idle()
            return
        self.toolbar_shown = False

    def on_toolbar_shown(self, _display, shown):
        # Every control of the row but STOP, whose kv shows it while lit.
        stop = self.ids['stop_button_id']
        for control in self.ids['toolbar_id'].children:
            if control is not stop:
                control.opacity = 1 if shown else 0

    def on_touch_down(self, touch):
        """A touch shows the toolbar; a press on its hidden buttons does nothing else.

        A see-through button still takes a press, so a press where the
        hidden row is would act on a control nobody could see; a lit STOP is
        shown, and its press goes through.
        """
        stop = self.ids['stop_button_id']
        on_hidden_row = (
            not self.toolbar_shown
            and _under(self.ids['toolbar_id'], touch.pos)
            and not (stop.opacity and _under(stop, touch.pos))
        )
        self._show_the_toolbar()
        if on_hidden_row:
            return True
        return super().on_touch_down(touch)

    def cam_toggle(self):
        """Freeze the live picture, or unfreeze it.

        A freeze is the display's alone: the LEDs, captures, recordings and
        runs carry on as they were, and no camera is needed. The display
        thread's pause is the one store; the button is drawn from it.
        """
        logger.info('[LVP Main  ] MainDisplay.cam_toggle()')
        thread = _app_ctx.ctx.scope_display_thread
        gui_logger.toggle('CAM_PLAY', thread.is_paused)
        if thread.is_paused:
            thread.resume()
        else:
            thread.pause()
        self.draw_live_button()

    def draw_live_button(self):
        """Show the live picture's pause as the display thread holds it.

        The only code that sets the Freeze toggle's state: Kivy flips a
        ToggleButton on touch-down, and a touch ending off the button flips
        it with no handler run, so the state is redrawn from the store.
        """
        paused = _app_ctx.ctx.scope_display_thread.is_paused
        self.ids['live_btn'].state = 'down' if paused else 'normal'

    def record_button(self):
        """Start a manual recording, or stop the one that is recording.

        Whether the press means Stop is the API's answer -- is a recording
        open -- never the toggle's, which Kivy has already flipped. Start and
        Stop go through the boundary, which shows a refusal once; the button
        changes nothing ahead of the answer, and draw_record_button shows it.
        """
        gui_logger.button('RECORD')
        ctx = _app_ctx.ctx
        controller = ctx.session.manual_recording

        if controller.is_recording:
            run_reported(controller.stop, self.draw_record_button, 'RECORD')
            return
        if start_pressed_off_a_refused_edit('Recording', self.draw_record_button):
            return

        def _start():
            recording = controller.start()
            recording.add_done_callback(self._on_recording_complete)

        # On the worker pool: the controller's start opens the encoder and
        # probes disk, which must not stall the GUI thread.
        submit_reported(
            _start, self._recording_request_done, 'RECORD', lane=_app_ctx.ctx.worker_pool
        )

    def _recording_request_done(self):
        self.draw_record_button()

    def draw_record_button(self):
        """Show the manual recording as the API reports it.

        The only code that styles the Record toggle: after each of its own
        requests, from the status poll, at the recording's finish and on
        every run-state edge. The first time it sees a recording open it
        starts the status poll, which owns the titles from there.
        """
        controller = _app_ctx.ctx.session.manual_recording
        button = self.ids['record_btn']
        # Greyed by the run lockout (kv: disabled: app.lock.run_lockout).
        gui_logger.display(
            'RECORD_BUTTON',
            f'{"Stop" if controller.is_recording else "Record"} '
            f'held={_app_ctx.ctx.session.controls_lock.named}',
        )
        if not controller.is_recording:
            button.state = 'normal'
            return
        button.state = 'down'
        if self._recording_poll is None:
            self._recording_poll = schedule_ui_interval(
                self._poll_recording_state, 0.1, 'RECORDING_POLL'
            )

    def _poll_recording_state(self, dt=None):
        """Main-thread poll: the Record button, once the recording stops.

        The controller owns the recording AND its health bounds (the
        duration cap and camera-death detection arm themselves on the
        session's scheduler); what it is doing is on the status line, from
        the session's live work. This poll only redraws the button when the
        selection closes (Stop, the duration cap, or the budget full).
        """
        if _app_ctx.ctx.session.manual_recording.is_recording:
            return
        self.draw_record_button()

    def _on_recording_complete(self, _recording):
        """The recording's done-callback, on the callback thread; dispatch to GUI."""
        ScopeSession.post_to_ui(lambda: self._finish_recording_ui())

    def _finish_recording_ui(self):
        """Main thread: drain + finish done -- clear the poll, redraw the button."""
        if self._recording_poll is not None:
            Clock.unschedule(self._recording_poll)
            self._recording_poll = None
        self.draw_record_button()
        logger.info('[LVP Main  ] Manual recording UI cleanup complete')

    def stop_the_stage(self):
        gui_logger.button('STOP')
        from ui.ui_helpers import stop_the_stage

        stop_the_stage()

    def draw_stop_button(self):
        """Show STOP lit while the Session says a press has something to stop.

        Drawn on every run-state edge and on every position and turret
        change: the edges on which the answer changes.
        """
        lit = _app_ctx.ctx.session.something_to_stop
        if lit != self.something_to_stop:
            gui_logger.display('STOP_BUTTON', 'lit' if lit else 'grayed')
            self.something_to_stop = lit

    def take_back_control(self):
        gui_logger.button('TAKE_BACK_CONTROL')
        from ui.ui_helpers import take_back_control

        take_back_control()

    def open_save_folder_button(self):
        gui_logger.button('OPEN_SAVE_FOLDER')
        from ui.post_processing import open_last_save_folder

        open_last_save_folder()

    def fit_image(self):
        gui_logger.button('FIT_IMAGE')
        logger.info('[LVP Main  ] MainDisplay.fit_image()')
        if not self.scope.camera.active:
            return
        self.ids['viewer_id'].scale = 1
        self.ids['viewer_id'].pos = (0, self.status_line_height)

    def one2one_image(self):
        gui_logger.button('ONE_TO_ONE_IMAGE')
        logger.info('[LVP Main  ] MainDisplay.one2one_image()')
        frame = self.scope.camera.frame_size
        if not self.scope.camera.active or frame is None:
            return
        # The viewer's own size: the status line below it takes a line of the window.
        w, h = self.ids['viewer_id'].size
        # The size the camera delivers, held, not a live read (read above):
        # a live read waits on the camera, which a grab stop can hold for
        # seconds.
        scale_hor = float(frame.width) / float(w)
        scale_ver = float(frame.height) / float(h)
        scale = max(scale_hor, scale_ver)
        self.ids['viewer_id'].scale = scale
        self.ids['viewer_id'].pos = (
            int((w - scale * w) / 2),
            self.status_line_height + int((h - scale * h) / 2),
        )


def _under(widget, pos) -> bool:
    """Whether the window point ``pos`` is on ``widget``."""
    return widget.collide_point(*widget.to_widget(*pos))
