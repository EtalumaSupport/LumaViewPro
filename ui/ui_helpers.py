# Copyright Etaluma, Inc.
"""
UI helper functions -- manipulate Kivy widgets, the status line, LED buttons.

Moved from src/_lumascope/modules/ui_helpers.py to ui/ because this is GUI code (imports
Kivy Window). A compatibility shim at src/_lumascope/modules/ui_helpers.py
re-exports everything for existing callers.
"""

import datetime
import decimal
import logging
import time
import typing

from kivy.clock import Clock
from kivy.properties import AliasProperty, StringProperty
from kivy.uix.accordion import AccordionItem
from kivy.uix.textinput import TextInput
from _lumascope.modules import gui_logger, gui_request, live_work, wall_time
from _lumascope.modules.acquire_mode import AcquireMode
from _lumascope.modules.run_events import FrameCaptured
from _lumascope.modules.scope_session import ScopeSession
from ui.scope_display import HeldFrame
from ui.setting_controls import SettingControl, Toggle

import _lumascope.modules.app_context as _app_ctx
import _lumascope.modules.common_utils as common_utils
import _lumascope.modules.config_helpers as config_helpers

if typing.TYPE_CHECKING:
    from _lumascope.modules.coord_transformations import PlateLocation
    from _lumascope.modules.operation import Operation
    from _lumascope.modules.sequential_io_executor import SequentialIOExecutor

logger = logging.getLogger('LVP.modules.ui_helpers')

# How often the UI thread's Clock looks at its own gap, and the gap it reports.
UI_HOLD_TICK_S = 0.25
UI_HOLD_REPORT_S = 1.0


def report_ui_thread_hold(dt: float) -> None:
    """The Clock's interval callback: say once, on return, that the UI thread was held.

    Kivy hands an interval callback the time from the start of the frame it
    last ran in to the start of this one, so a gap over ``UI_HOLD_REPORT_S``
    is a hold of that length, read with no state of its own. The hold ended
    when this frame started, which can be well before this line is written
    (the frame's earlier callbacks run first), so the line states the
    window's own start and end: read from the line's stamp, two windows
    seem to overlap. The first window counts from the Clock's last tick
    before ``build()`` scheduled this. A field bundle's 9-10 s protocol
    loads froze the GUI with no line saying so; the watchdog's UI probe
    sees only a hold of a minute or more, and dumps the stack it is in.

    A stretch in which no thread of the process ran is not the thread's:
    a field bundle's standby read as an hour's hold. The session's
    heartbeat says such a stretch, and this line gives the thread only the
    rest of its window, saying nothing when the rest is under the report's
    threshold.
    """
    if dt <= UI_HOLD_REPORT_S:
        return
    since_frame_s = Clock.time() - Clock.get_time()
    ended = wall_time.now() - datetime.timedelta(seconds=since_frame_s)
    began = ended - datetime.timedelta(seconds=dt)
    window_ended = time.monotonic() - since_frame_s
    stopped_s = process_stopped_s(window_ended - dt, window_ended)
    if dt - stopped_s <= UI_HOLD_REPORT_S:
        return
    stopped = f'; for {stopped_s:.1f} s of it no LVP thread ran' if stopped_s else ''
    logger.warning(
        f'[UI        ] The UI thread was held {dt - stopped_s:.1f} s, '
        f'{began.time().isoformat(timespec="milliseconds")} - '
        f'{ended.time().isoformat(timespec="milliseconds")}{stopped}'
    )


def process_stopped_s(began: float, ended: float) -> float:
    """The seconds of ``began`` to ``ended`` (``time.monotonic``) in which no thread of the process ran.

    The GUI's one read of the session's heartbeat, for every line that
    would otherwise give such a stretch to the UI thread or the live view.
    Zero before the session exists, when no heartbeat runs.
    """
    session = _app_ctx.ctx.session if _app_ctx.ctx is not None else None
    if session is None:
        return 0.0
    return session.metrics_logger.stopped_within(began, ended)


def take_back_control() -> None:
    """A press of Take back control: the person at the scope takes control back.

    Whatever session is held when the press lands is ended, the one the
    banner showed or one taken since, since control back is what was asked
    for; with none held, nothing is ended and nothing is said.
    """
    gui_request.submit_reported(
        _app_ctx.ctx.session.take_back_control,
        None,
        'TAKE_BACK_CONTROL',
        lane=_app_ctx.ctx.worker_pool,
    )


def stop_the_stage() -> None:
    """A press of the red STOP: ``stop_motion`` at once, reported as any request is.

    Sent on a thread of its own. Not the GUI thread: on a board that has
    stopped answering a STOP holds its exchange for seconds, and the window
    would freeze for them. Not the MOTION lane or the worker pool: either may
    be held by the very work the person is stopping. Every press sends; the API
    decides what a press stops and what it refuses.
    """

    gui_request.press_stop(_app_ctx.ctx.scope.motion.stop_motion)


def schedule_ui_interval(
    callback: typing.Callable[[float], object], interval_s: float, label: str
) -> object:
    """Run *callback* every *interval_s* seconds on the UI thread; a raise is reported, and the schedule goes on.

    Kivy ends a repeating schedule whose callback raised, whatever the
    application's exception handler answers, so a display drawn by one
    would stop at its first fault and go on showing its last value as if
    it were live. Every repeating GUI callback is scheduled here instead:
    a raise is reported unasked under *label*, as ``run_unasked`` reports
    it, and the next tick runs again. A tick that returned answers what
    *callback* answered, so a callback still ends its own schedule by
    returning False.

    Returns the Kivy event, the one handle that cancels the schedule. The
    schedule holds *callback*, and the object it is bound to, until that
    handle is canceled.
    """

    def _tick(dt: float) -> object:
        answered = []
        gui_request.run_unasked(lambda: answered.append(callback(dt)), label)
        return answered[0] if answered else None

    return Clock.schedule_interval(_tick, interval_s)


class CommitInput(TextInput):
    """A text box that commits what the person typed, and nothing else.

    It fires ``on_commit`` when the person leaves it edited, or presses
    Enter in it whatever it holds. A click in and out with nothing typed
    commits nothing: the box's text when it gained focus is compared with
    its text when it lost it, so a focus loss alone -- which moved Z to the
    number a moving Z box showed -- is never taken for a request.

    That comparison holds only while nothing but the person writes the box,
    so the box is never written from code while it has focus. ``text`` is
    redefined over Kivy's own getter with a setter that, while focused,
    holds the newest value instead of showing it: a writer's assignment, a
    kv ``text:`` binding and a put-back alike. Kivy applies the person's
    keystrokes, deletions and pastes through ``_set_line_text``, never this
    setter, so typing is untouched. Left unedited, the box then shows the
    held value; left edited, it drops it, since the commit's own redraw
    runs after the unfocus and writes the box.

    The getter and setter are Kivy's private ``_get_text`` / ``_set_text``
    (Kivy is pinned in requirements.txt); a real-Kivy test fails if either
    moves (tests/test_a_box_commits_an_edit.py).

    Enter reaches the commit through Kivy's unfocus: ``on_text_validate``
    is dispatched, then ``focus`` is cleared, in one call. The note the
    validate leaves is what makes an unchanged Enter a commit, so a box
    that turns ``text_validate_unfocus`` off would leave a stale note for
    the next click away; the guard refuses it
    (tests/test_text_input_single_commit.py).
    """

    __events__ = ('on_commit',)

    def __init__(self, **kwargs):
        self._text_at_focus: str | None = None
        self._held_text: str | None = None
        self._entered = False
        super().__init__(**kwargs)

    def _shown_text(self) -> str:
        return TextInput._get_text(self)

    def _show_unless_focused(self, text: str) -> None:
        if self.focus:
            self._held_text = text
            return
        TextInput._set_text(self, text)

    text = AliasProperty(_shown_text, _show_unless_focused, bind=('_lines',), cache=True)

    def on_text_validate(self) -> None:
        self._entered = True

    def on_focus(self, _instance, focused: bool) -> None:
        if focused:
            self._text_at_focus = self.text
            self._held_text = None
            self._entered = False
            return
        held, self._held_text = self._held_text, None
        entered, self._entered = self._entered, False
        if entered or self.text != self._text_at_focus:
            self.dispatch('on_commit')
        elif held is not None:
            self.text = held

    def on_commit(self) -> None:
        """The person's entry, bound in the kv; one call per entry."""


def slider_value(slider) -> float:
    """The value a slider is at, as its step states it.

    Kivy snaps a drag onto the step in binary floats, so a 0.1 step lands
    on 2.5000000000000004; the step's own decimal places read it back as
    2.5. A whole-number step answers an int, and a step of 0, Kivy's
    unstepped slider, the value as it is.
    """
    if not slider.step:
        return slider.value
    places = -decimal.Decimal(repr(float(slider.step))).normalize().as_tuple().exponent
    if places <= 0:
        return round(slider.value)
    return round(slider.value, places)


def show_on_slider(slider, value: float) -> None:
    """Show *value* on a slider a redraw writes, unless the operator is dragging it.

    Under the finger the store lags the drag -- its writes go through a lane
    -- so a redraw would pull the slider back to an older value; the drag's
    own last write is redrawn once it lands.
    """
    if getattr(slider, 'user_interacting', False):
        return
    slider.value = value


class SettingControls:
    """A panel's setting toggles and pickers, from its rows in ``ui/setting_controls.py``.

    The panel names its rows in ``setting_controls``; its kv binds a
    toggle's release to ``toggle_control`` and a picker's text to
    ``pick_control``, each with the widget's id. What follows a stored
    change -- a redraw elsewhere, the stage's step locations, the tooltips
    -- is the settings follower's (``ui/listener_bridge.py``), whoever
    wrote it, so nothing here repeats it.
    """

    setting_controls: typing.ClassVar[tuple[SettingControl, ...]] = ()

    def toggle_control(self, widget_id: str) -> None:
        """Record and write the toggle a person released."""
        control = self._setting_control(widget_id)
        enabled = self.ids[widget_id].state == 'down'
        gui_logger.toggle(control.record, enabled)
        self._write_setting_control(control, enabled, control.record)

    def pick_control(self, widget_id: str) -> None:
        """Write the choice a picker shows, unless it shows the stored value.

        Bound to the text, which a show sets as well as a pick, so the
        stored value's label is no pick and writes nothing; and nothing is
        recorded here, since a value change is not a person's: the
        PickSpinner records the pick itself.
        """
        control = self._setting_control(widget_id)
        widget = self.ids[widget_id]
        if widget.text == control.label(_app_ctx.ctx.session.setting(control.path)):
            return
        self._write_setting_control(control, control.value_of(widget.text), widget.log_name)

    def show_controls(self) -> None:
        """Show each row's stored value: a toggle's state, a picker's choices then its text.

        The choices go first: a picker's text set from the store is the
        stored value's label, which ``pick_control`` takes as no pick.
        """
        session = _app_ctx.ctx.session
        for control in self.setting_controls:
            widget = self.ids[control.widget]
            stored = session.setting(control.path)
            if isinstance(control, Toggle):
                widget.state = 'down' if stored else 'normal'
            else:
                widget.values = [control.label(choice) for choice in control.choices]
                widget.text = control.label(stored)

    def _setting_control(self, widget_id: str) -> SettingControl:
        return next(c for c in self.setting_controls if c.widget == widget_id)

    def _write_setting_control(self, control: SettingControl, value: object, label: str) -> None:
        """Hand the value to the settings writer; the controls then show what is stored."""
        ctx = _app_ctx.ctx
        gui_request.run_reported(
            lambda: ctx.set_setting(control.path, value), self.show_controls, label
        )


def typed_number(
    text: str, cast: typing.Callable[[str], float], put_back: typing.Callable[[], None]
) -> float | None:
    """The number a typed box committed, or None with the box put back.

    The kv float and int filters admit entries that are not numbers -- '',
    '.', '-', '-.' -- and a box that commits on focus loss hands them over
    as typed. Such an entry is not a request: nothing moves, no setting
    changes, and *put_back* shows the box what the API or the settings hold
    again. The caller then records what the box went back to under its own
    ``<NAME>_APPLIED``, written at the call site so the interaction census
    can read the name. One parse for every typed-number box, so they cannot
    each choose their own failure.
    """
    try:
        return cast(text)
    except ValueError:
        put_back()
        return None


# ============================================================================
# Saved-folder helper
# ============================================================================


# How long a run's saved frame, and Enhance's preview, stay on screen
# before live view comes back: long enough to see, short against a run's
# step.
BRIEF_HOLD_S = 1.0


def show_captured_frame(captured: FrameCaptured) -> None:
    """Every GUI run's ``frame_captured``: hold the frame a run just captured on screen.

    On the run's thread, where the engine delivers the event; the display
    renders the frame on its own thread, so the run does not wait for it,
    and draws it in its own channel's color. The display is looked up when
    the frame arrives, not when the run starts.
    """
    _app_ctx.ctx.scope_display.hold_protocol_saved_image(
        captured.image,
        captured.frames_summed,
        captured.frame_significant_bits,
        held=HeldFrame(BRIEF_HOLD_S, captured.channel, label=None),
    )


def show_captured_still(captured: FrameCaptured) -> None:
    """The Capture button's ``frame_captured``: hold the still just saved on screen.

    For the user's ``capture_shown_s`` seconds, then live view comes back by
    itself. On the camera lane, where the still sends it; the display renders
    the still on its own thread, so the lane does not wait for it. The still
    is shown as its file renders it: a sum against one frame's white,
    brighter.
    """
    ctx = _app_ctx.ctx
    ctx.scope_display.hold_protocol_saved_image(
        captured.image,
        captured.frames_summed,
        captured.frame_significant_bits,
        held=HeldFrame(
            ctx.session.setting('capture_shown_s'), captured.channel, label='the captured still'
        ),
    )


def restore_display_after_run() -> None:
    """Put the display back on the user's settings once a run has ended.

    A run shows each step in the channel panel and in the shader's false
    color without writing the user's settings; this puts every channel's
    widgets back on the settings and the shader back on the shown channel's
    channel.
    """
    sync_channel_widgets_from_settings()
    ctx = _app_ctx.ctx
    ctx.image_settings.channel_control_lookup(
        channel=ctx.session.shown_channel.channel
    ).update_shader(dt=0)


# ============================================================================
# Protocol nav helpers
# ============================================================================


def sync_channel_widgets_from_settings():
    """Every channel's panel shows its stored settings again.

    The run-end callback: a run moves only the step pointer and writes no
    channel setting, and its end restores the camera from the settings; this
    shows every channel's stored settings once the run has let go. One call
    per run, every channel.
    """
    ctx = _app_ctx.ctx
    for channel in common_utils.get_channels():
        ctx.image_settings.channel_control_lookup(channel=channel).sync_widgets_from_settings()


def find_nearest_step(x, y, protocol):
    return config_helpers.find_nearest_step(x, y, protocol)


# ============================================================================
# Protocol Step Navigation Helpers
# ============================================================================


# ============================================================================
# Motion Helpers
# ============================================================================


def _handle_ui_update_for_axis(axis: str):
    ctx = _app_ctx.ctx
    axis = axis.upper()
    if axis == 'Z':
        ctx.motion_settings.ids['verticalcontrol_id'].update_gui()
    elif axis in ('X', 'Y', 'XY'):
        ctx.motion_settings.update_xy_stage_control_gui()
    elif axis == 'ALL':
        # A full home moves every axis the scope has, the turret included.
        ctx.motion_settings.ids['verticalcontrol_id'].update_gui()
        ctx.motion_settings.update_xy_stage_control_gui()
        if ctx.scope.capabilities.has_turret:
            ctx.motion_settings.ids['verticalcontrol_id'].show_turret_state()


def _user_motion_locked(axis: str) -> bool:
    """True while the Session's lock record locks the whole control surface.

    kv ``disabled:`` reaches widgets, but bound input observers (the
    viewer's right-click-to-center, scroll-to-focus) fire before any
    widget's disabled state is consulted -- so the user-gesture motion
    funnel obeys the lock (``app.lock``) itself, once, for every gesture
    path; it decides nothing of its own. Headless callers run without a
    Kivy app and are never locked here.
    """
    from kivy.app import App

    app = App.get_running_app()
    if app is None or not app.lock.controls_locked:
        return False
    logger.info(f'[UI] {axis} move blocked: controls locked ({app.lock.named})')
    return True


def xy_gestures_offered() -> bool:
    """Whether a gesture on the stage map or the viewer is offered: the scope has an XY stage and the controls are not locked.

    Read from the scope's capability and the lock record (``app.lock``); a
    move asked anyway meets the funnel and the API.
    """
    from kivy.app import App

    return (
        _app_ctx.ctx.scope.capabilities.has_xy_stage
        and not App.get_running_app().lock.controls_locked
    )


def move_z(position: float) -> 'Operation | None':
    """Start Z moving to a place for a person's gesture, keeping the gesture lock in one place.

    Started, not waited: a gesture returns at once, and a move that fails
    on the way is the motion monitor's to report. The approach is the
    API's (``MotionAPI.start_move_z``).

    Returns:
        The request ``submit_reported`` returned, settled when the start
        has answered, so the Z slider can hold the person's value until
        then; None when the controls are locked and nothing was submitted.
    """
    ctx = _app_ctx.ctx

    if _user_motion_locked('Z'):
        return None

    return gui_request.submit_reported(
        lambda: ctx.scope.motion.start_move_z(position),
        lambda: _handle_ui_update_for_axis(axis='Z'),
        'MOVE_Z',
        lane=ctx.motion_executor,
    )


def move_to_plate(label: str, at: 'PlateLocation') -> None:
    """Start X and Y moving to a plate position a person gave, in plate mm; started, not waited.

    The API converts and bounds the number the person typed
    (``MotionAPI.start_move_to_plate``), so a refusal names it in mm; an
    axis left None is not moved and not redrawn.
    """
    ctx = _app_ctx.ctx
    submit_move(
        label,
        axes=_plate_axes(at),
        call=lambda: ctx.scope.motion.start_move_to_plate(at),
        lane=ctx.motion_executor,
    )


def move_to_plate_nearest(label: str, at: 'PlateLocation') -> None:
    """Start X and Y moving to a point a person picked on the plate, or as near it as the stage reaches; started, not waited.

    As ``move_to_plate``, but a point past the stage's travel is moved to
    by the API as near as it reaches, not refused
    (``MotionAPI.start_move_to_plate_nearest``): the plate is drawn wider
    than the stage reaches.
    """
    ctx = _app_ctx.ctx
    submit_move(
        label,
        axes=_plate_axes(at),
        call=lambda: ctx.scope.motion.start_move_to_plate_nearest(at),
        lane=ctx.motion_executor,
    )


def _plate_axes(at: 'PlateLocation') -> tuple[str, ...]:
    """The axes a plate move of ``at`` moves and redraws: X and Y, each that is given."""
    return tuple(axis for axis, mm in (('X', at.x_mm), ('Y', at.y_mm)) if mm is not None)


def go_to_bookmark(label: str, axes: tuple[str, ...]) -> None:
    """Start ``axes`` moving to the bookmark for a go-to-bookmark button; started, not waited."""
    ctx = _app_ctx.ctx
    submit_move(
        label,
        axes=axes,
        call=lambda: ctx.session.start_go_to_bookmark(axes),
        lane=ctx.motion_executor,
    )


def go_to_channel_focus(label: str, channel: str) -> None:
    """Start Z moving to ``channel``'s saved focus for its Go To Focus button; started, not waited."""
    ctx = _app_ctx.ctx
    submit_move(
        label,
        axes=('Z',),
        call=lambda: ctx.session.start_go_to_channel_focus(channel),
        lane=ctx.motion_executor,
    )


def jog(axis: str, steps: float, coarse: bool):
    """Start ``axis`` jogging by ``steps`` objective steps for a person's gesture; started, not waited, as ``move_z``.

    The gesture goes to the API whole: the step size, and which refusal
    answers first, are the API's.
    """
    if _user_motion_locked(axis):
        return
    ctx = _app_ctx.ctx
    gui_request.submit_reported(
        lambda: ctx.scope.motion.start_jog(axis, steps, coarse=coarse),
        lambda: _handle_ui_update_for_axis(axis='Z' if axis == 'Z' else 'XY'),
        f'JOG_{axis}',
        lane=ctx.motion_executor,
    )


def submit_move(
    label: str,
    *,
    axes: typing.Iterable[str],
    call: typing.Callable[[], 'Operation | None'],
    lane: 'SequentialIOExecutor',
    on_moved: typing.Callable[[], None] | None = None,
) -> None:
    """Run a person's move, redraw its axes, then its GUI work.

    For a move an API member composes itself (a several-axis one asking
    about its axes once, ``MotionAPI.one_command``): the control-surface lock is
    enforced here, *call* runs as one task on *lane* (``submit_reported``'s:
    the MOTION lane for a call of motion members alone, the worker pool when
    the call also waits on another lane), the axes are redrawn once the
    task has ended whatever its outcome, and *on_moved* runs on the GUI
    thread only when *call* returned. A gesture's moves are started, never
    waited on, so the task holds the lane only for the commands; *call*
    returns the move's ``Operation``, whose end the request reports.
    """
    axes = tuple(axes)
    if _user_motion_locked(label):
        return
    # Written on the lane, read by the redraw, which submit_reported runs
    # once after the task has ended: the one thing the redraw needs to know
    # about the outcome the reporter has already shown.
    moved = False

    def moving() -> 'Operation | None':
        nonlocal moved
        started = call()
        moved = True
        return started

    def redraw() -> None:
        _redraw_gesture_axes(axes)
        if moved and on_moved is not None:
            on_moved()

    gui_request.submit_reported(moving, redraw, label, lane=lane)


def _redraw_gesture_axes(axes: tuple[str, ...]) -> None:
    ctx = _app_ctx.ctx
    vertical_control = ctx.motion_settings.ids['verticalcontrol_id']
    if 'X' in axes or 'Y' in axes:
        ctx.motion_settings.update_xy_stage_control_gui()
    if 'Z' in axes:
        vertical_control.update_gui()
    if 'T' in axes:
        vertical_control.show_turret_state()


def move_home(axis: str):
    """Home an axis from a Home button, without blocking the UI thread.

    The API starts the home and answers at once: a home asked while one is
    in flight is refused then, and shown, rather than queued behind it. The
    home's outcome is reported by the request, which follows the home's
    ``Operation`` to its end; the axis is redrawn on the Kivy thread when it
    settles.
    """
    if _user_motion_locked(axis):
        return
    ctx = _app_ctx.ctx

    def start() -> 'Operation':
        homing = ctx.scope.motion.start_home(axis)
        homing.add_done_callback(lambda _done: ScopeSession.post_to_ui(lambda: move_home_cb(axis)))
        return homing

    gui_request.run_reported(start, None, f'HOME_{axis}')


def move_home_cb(axis):
    _handle_ui_update_for_axis(axis=axis)


# ============================================================================
# Histogram / Contrast Helpers
# ============================================================================


def live_histo_off():
    ctx = _app_ctx.ctx
    if ctx.live_histo_setting and ctx.scope_display.use_live_image_histogram_equalization:
        ctx.scope_display.use_live_image_histogram_equalization = False
        logger.info('[LVP Main  ] Live Histogram Equalization] False')
        gui_logger.display('LIVE_EQUALIZATION', 'off while the scope is held')


def live_histo_reverse():
    ctx = _app_ctx.ctx
    if ctx.live_histo_setting and not ctx.scope_display.use_live_image_histogram_equalization:
        ctx.scope_display.use_live_image_histogram_equalization = True
        logger.info('[LVP Main  ] Live Histogram Equalization] True')
        gui_logger.display('LIVE_EQUALIZATION', 'on')


def work_item_text(item: live_work.WorkItem) -> str:
    """One piece of the session's live work, as the status line and the close's popups show it.

    Its figures unpadded: the work follows the line's fixed-width readouts,
    so a count changing moves only what comes after it.
    """
    if item.elapsed_s is not None:
        elapsed = f'{item.elapsed_s:.1f}'
        if item.total_s is not None:
            return f'{item.name} ({elapsed}s of {item.total_s:.0f}s)'
        return f'{item.name} ({elapsed}s)'
    if item.progress_pct is not None:
        return f'{item.name} ({item.progress_pct:.0f}%)'
    if item.left is not None:
        return f'{item.name} ({item.left} left)'
    return item.name


def draw_shared_run_displays(lock, work) -> None:
    """Draw the displays every run shares -- equalization and the LED toggles.

    Their only writer. Each run control redraws on every run-state edge,
    including the edge where ANOTHER run takes the scope, so a control
    that wrote these while drawing its own idle state would undo the live
    run's display. These are drawn from the edge's lock record (``lock``,
    a ``ControlsLock``) and live work (``work``, a ``LiveWork``), never
    from any one control's run.

    The LED toggles are reconciled only once nothing holds the scope, after
    the run's hardware restore has settled and with no diagnostic lighting
    the LEDs underneath them. A run still
    unwinding at its release edge holds it here; the idle edge that
    follows draws the same.
    """
    if lock.run_named is not None:
        live_histo_off()
    else:
        live_histo_reverse()
    if any(work.has(kind) for kind in live_work.SCOPE_HOLDERS):
        return
    _app_ctx.ctx.ui_listener_bridge.reconcile_led_buttons()


# ============================================================================
# UI State Helpers
# ============================================================================


def reset_acquire_ui():
    ctx = _app_ctx.ctx
    for channel in common_utils.get_channels():
        channel_control = ctx.image_settings.channel_control_lookup(channel=channel)
        channel_control._initializing = True
        try:
            if ctx.settings[channel]['acquire'] == AcquireMode.IMAGE:
                channel_control.ids['acquire_image'].active = True
            elif ctx.settings[channel]['acquire'] == AcquireMode.VIDEO:
                channel_control.ids['acquire_video'].active = True
            else:
                channel_control.ids['acquire_none'].active = True
        finally:
            channel_control._initializing = False


class LoggedAccordionItem(AccordionItem):
    """An accordion item that records a person opening it.

    Kivy expands a collapsed item in one place, its touch handler; the app's
    own expands (start-up, a step's channel, a model swap, a resort) write
    ``collapse`` directly and never pass through it. So the record is written
    here, before the expand and whatever it causes, and only for a person.
    ``on_collapse`` cannot carry it: it fires for both and does not say which.

    Every item sets both names in the kv; the GUI-logging census refuses an
    item that does not (tests/gui_logging_census.py).

    ``person_opened``, when the panel owning the item sets it, is called
    after the record, for a person's open only: a channel drawer asks the
    Session to show its channel there, and the app's own expands, which draw
    what the Session already shows, ask nothing.
    """

    log_group = StringProperty('')
    log_item = StringProperty('')
    person_opened: typing.Callable[[], None] | None = None

    def on_touch_down(self, touch):
        if self.collapse and not self.disabled and self.collide_point(*touch.pos):
            gui_logger.select(self.log_group, self.log_item)
            if self.person_opened is not None:
                self.person_opened()
        return super().on_touch_down(touch)


def resort_accordion(accordion, items: typing.Sequence[tuple[object | None, bool]]) -> None:
    """Put an accordion's items back in canonical order, the one way both panels do it.

    An item added after the kv build (the XY stage panel) lands wherever
    add_widget puts it, and a channel's drawer is shown only when the unit
    has the channel. This takes every child out and adds back, in *items* order, each widget whose
    flag says it is shown, then any child *items* does not name (a plugin's
    tab, registered after the kv build) below them, in the order they had.

    Kivy renders children[0] last, at the bottom, and add_widget with no
    index prepends, so walking *items* forward puts the first at the top.
    Items are matched by ``uid``: ``ids.get`` returns a WeakProxy whose
    Python id is not the widget's. An item's open or closed state lives on
    the widget, so taking it out and adding it back keeps it.

    Args:
        accordion: The Accordion whose children are reordered.
        items: (widget, shown) pairs in canonical order, top first. A widget
            that is None, or not shown, is left out.
    """
    tracked = {widget.uid for widget, _shown in items if widget is not None}
    untracked = [w for w in reversed(accordion.children) if w.uid not in tracked]
    for widget in list(accordion.children):
        accordion.remove_widget(widget)
    for widget, shown in items:
        if widget is None or not shown:
            continue
        # A shown item still attached elsewhere is detached first: add_widget
        # refuses a widget that has a parent.
        if widget.parent is not None:
            widget.parent.remove_widget(widget)
        accordion.add_widget(widget)
    for widget in untracked:
        accordion.add_widget(widget, 0)
