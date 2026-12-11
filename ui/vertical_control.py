# Copyright Etaluma, Inc.
import logging
from collections.abc import Callable
from dataclasses import dataclass

from kivy.clock import Clock
from kivy.properties import BooleanProperty
from kivy.uix.boxlayout import BoxLayout

import _lumascope.modules.app_context as _app_ctx
from _lumascope.modules import gui_logger
from _lumascope.modules.debounce import debounce
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from _lumascope.modules.operation import Operation
    from _lumascope.modules.scope_session import ObjectiveQuestionChanged
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.gui_request import (
    run_reported,
    run_unasked,
    start_pressed_off_a_refused_edit,
    submit_reported,
)
from ui.ui_helpers import go_to_bookmark, jog, move_home, move_z, show_captured_frame, typed_number

logger = logging.getLogger('LVP.ui.vertical_control')


# ============================================================================
# VerticalControl -- Z-Axis, Objectives, Turret, and Autofocus
# ============================================================================


@dataclass(frozen=True)
class _FocusButton:
    """One of the panel's two focus buttons: one autofocus run, started from where the stage stands or from the floor.

    ``key`` names what the button keeps on the panel, one spelling for
    all three: its kv id ``<key>_id``, its pending and held flags
    ``<key>_pending`` / ``<key>_held``, and its run handle ``_<key>_run``.
    """

    key: str
    idle_text: str
    record: str
    from_the_floor: bool

    @property
    def widget_id(self) -> str:
        return f'{self.key}_id'

    @property
    def run_attr(self) -> str:
        return f'_{self.key}_run'

    @property
    def pending_attr(self) -> str:
        return f'{self.key}_pending'

    @property
    def held_attr(self) -> str:
        return f'{self.key}_held'


AUTOFOCUS = _FocusButton('autofocus', 'Autofocus', 'AUTOFOCUS', from_the_floor=False)
FIND_FOCUS = _FocusButton('find_focus', 'Find Focus', 'FIND_FOCUS', from_the_floor=True)
FOCUS_BUTTONS = (AUTOFOCUS, FIND_FOCUS)


class VerticalControl(BoxLayout):
    # True while a focus button's own request is on its way to the engine;
    # that button is disabled until the request's redraw.
    autofocus_pending = BooleanProperty(False)
    find_focus_pending = BooleanProperty(False)
    # True while anything but a focus button's own run holds the scope --
    # another run (the other focus button's among them), a recording, a
    # diagnostic -- as the Session answers; greys the button, and its own
    # run leaves it live as that run's Stop.
    autofocus_held = BooleanProperty(False)
    find_focus_held = BooleanProperty(False)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        logger.debug('[LVP Main  ] VerticalControl.__init__()')

        # boolean describing whether the scope is currently in the process of autofocus
        self.is_autofocus = False
        self.record_autofocus_to_file = False
        # The Z a person released or typed, gathering in the trigger until
        # its move is submitted; then that move's request, until it answers.
        # The slider is held at the person's value through both.
        self._next_pos = None
        self._z_request: Operation | None = None
        # The handle each focus button's last start returned: what its Stop
        # names. The engine answers whether it is live.
        self._autofocus_run: Operation | None = None
        self._find_focus_run: Operation | None = None
        # The objective question the Session told last, as its event record:
        # None until the first tell. The startup's step waiting on the
        # objective, None until the startup has ended; nothing is shown
        # before then.
        self._objective_question_told: ObjectiveQuestionChanged | None = None
        self._on_objective_settled: Callable[[], None] | None = None

        self.queue_slider_position_trigger = Clock.create_trigger(
            lambda dt: self.queue_slider_position(), 0.1
        )

    def update_gui(self):
        # The reads are cache reads -- no lane, no serial I/O. Every caller
        # is on the UI thread; the draw is deferred to its next frame. A
        # redraw no person asked for: a raise is reported as unasked.
        Clock.schedule_once(lambda dt: run_unasked(self.redraw_z, 'Z_POSITION'), 0)

    def _write_z_text(self, pos):
        """Write a Z read-back into its box.

        While the user is in the box it holds the read-back and shows it once
        left unedited (``CommitInput``), so a click in and out moves nothing
        and a part-typed entry is never written over. ``pos`` None, a Z the
        API does not know (homing, or lost), is shown as ``--``; committed
        from the box, it moves nothing.
        """
        # The figures are a readout; whether the API knows Z is the change.
        gui_logger.display('Z_POSITION_KNOWN', pos is not None)
        self.ids['z_position_id'].text = '--' if pos is None else format(pos, '.2f')

    def redraw_z(self):
        """Draw the Z panel as the API answers it now: the slider at the target, the text where Z is.

        The text is the position the API knows, never the target: while Z
        homes or is lost the target still answers the last number Z
        reported, and the box would show a Z nobody established. A scope
        without Z is left as it is.
        """
        scope = _app_ctx.ctx.lumaview.scope
        if not scope.capabilities.has_focus:
            return
        self.show_z(scope.motion.axis_positions['Z'].position_um)

    def show_z_travel(self) -> None:
        """Span the focus slider over the scope's Z travel.

        The travel is ``MotionAPI.axis_limits('Z')``, the one owner of
        it; the slider's kv range is a placeholder until this runs at
        bring-up. The range is display: a move past travel is the API's
        refusal, whatever the slider offers.
        """
        scope = _app_ctx.ctx.lumaview.scope
        if not scope.capabilities.has_focus:
            return
        travel = scope.motion.axis_limits('Z')
        slider = self.ids['obj_position']
        slider.min = travel.min_um
        slider.max = travel.max_um

    def show_z(self, polled):
        """Show a Z position change: the slider at the API's Z target, the text at ``polled``.

        ``polled`` is None while Z's position is not known, and the text
        then says so rather than showing the last number Z reported.

        The listener bridge calls this, on the UI thread, for every Z move,
        run or not: a step's move, each autofocus sample, the restore when
        an autofocus gives up; ``redraw_z`` calls it for every other redraw.
        The slider is where Z is going and the text where it is. The slider
        is left alone while the user holds it, as the text is while the box
        has focus, so a drag is not overwritten, and from a release or a
        typed Z until the move it asked for has answered
        (``_z_move_asked``), so an earlier move's position events do not
        pull the handle back to that move's target.
        """
        slider = self.ids['obj_position']
        target = _app_ctx.ctx.lumaview.scope.motion.target_positions.get('Z')
        if target is not None and not slider.user_interacting and not self._z_move_asked():
            slider.value = target
        self._write_z_text(polled)

    def _z_move_asked(self) -> bool:
        """Whether a person's Z move is on its way: gathering in the trigger, or submitted and not answered.

        Until the move is written, the API's target is the earlier move's.
        ``submit_reported`` settles the request's ``Operation`` before it
        posts the request's redraw to this thread, so on this thread an
        unanswered request is one whose redraw is still to come, and that
        redraw draws the target it answered: the person's, or the one that
        stood when the move was refused.
        """
        request = self._z_request
        return self._next_pos is not None or (request is not None and not request.done())

    def _z_jog(self, direction: int, coarse: bool):
        """Shared Z-axis jog handler.

        Args:
            direction: +1 for up, -1 for down.
            coarse: True for coarse step, False for fine step.
        """
        label = f'Z_{"COARSE" if coarse else "FINE"}_{"UP" if direction > 0 else "DOWN"}'
        gui_logger.button(label)
        logger.info(f'[LVP Main  ] VerticalControl._z_jog({label})')
        jog('Z', direction, coarse)

    @debounce(0.2)
    def coarse_up(self):
        self._z_jog(+1, coarse=True)

    @debounce(0.2)
    def fine_up(self):
        self._z_jog(+1, coarse=False)

    @debounce(0.2)
    def fine_down(self):
        self._z_jog(-1, coarse=False)

    @debounce(0.2)
    def coarse_down(self):
        self._z_jog(-1, coarse=True)

    def _queue_z_move(self, pos: float) -> None:
        """Queue the move to a committed Z value.

        The slider and the text box share the move but not the record. The
        slider reports the value it resolved to; the box reports what the user
        typed, before anything parsed it. A drag and a keystroke have to stay
        distinguishable in the bundle, so each caller writes its own line and
        only the move lives here.
        """
        logger.info('[LVP Main  ] VerticalControl.set_position()')
        self._next_pos = pos
        self.queue_slider_position_trigger()

    def set_position(self, pos):
        """The SLIDER's commit -- the kv binds this to its on_release."""
        self._queue_z_move(pos)
        gui_logger.slider('Z_POSITION', pos)

    def set_position_text(self, text):
        """The BOX's commit -- what was typed is recorded before the move.

        Separate from ``set_position`` so a typed commit does not report
        itself as a drag; the record name is shared because it is the same
        setting, and the verb is what tells them apart.
        """
        gui_logger.text_input('Z_POSITION', text)
        pos = typed_number(text, float, self.redraw_z)
        if pos is None:
            gui_logger.text_input('Z_POSITION_APPLIED', self.ids['z_position_id'].text)
            return
        self._queue_z_move(pos)

    def queue_slider_position(self):
        # Cleared before the move is asked: a raise from it, or the locked
        # redraw below, must not find the slider still held by the trigger.
        pos, self._next_pos = self._next_pos, None
        self._z_request = move_z(pos)
        if self._z_request is None:
            # Locked, nothing submitted, so no request's redraw will come:
            # the slider leaves the value nobody moved to now.
            self.update_gui()

    def set_bookmark(self):
        gui_logger.button('SET_Z_BOOKMARK')
        logger.info('[LVP Main  ] VerticalControl.set_bookmark()')
        run_reported(self.ex_set_bookmark, None, 'SET_Z_BOOKMARK')

    def ex_set_bookmark(self):
        _app_ctx.ctx.session.save_bookmark(('Z',))

    def set_all_bookmarks(self):
        gui_logger.button('SET_ALL_BOOKMARKS')
        logger.info('[LVP Main  ] VerticalControl.set_all_bookmarks()')
        run_reported(self.ex_set_all_bookmarks, None, 'SET_ALL_BOOKMARKS')

    def ex_set_all_bookmarks(self):
        # Also writes every channel's focus from the Z.
        _app_ctx.ctx.session.save_all_bookmarks()

    def goto_bookmark(self):
        gui_logger.button('GOTO_Z_BOOKMARK')
        logger.info('[LVP Main  ] VerticalControl.goto_bookmark()')
        go_to_bookmark('GOTO_Z_BOOKMARK', ('Z',))

    @debounce(1.0)
    def home(self):
        gui_logger.button('HOME_Z')
        logger.info('[LVP Main  ] VerticalControl.home()')
        run_reported(lambda: move_home(axis='Z'), None, 'HOME_Z')

    def show_turret_state(self):
        """Show what the API says: the turret slot in the light path, each
        slot's assignment, and the active objective.

        Every turret action ends here, a failed one included -- a press,
        a home, a run's step, startup, an objective answer -- because only
        the API knows where the turret is. The button down is the slot the
        API reports and none is down while that slot is unknown, so the
        working objective is the name on the pressed button; each button
        names the objective assigned to its slot. On a scope without a
        turret, Assign Objective names the active objective. It asks
        nothing: the objective question is the Session's event, shown by
        ``show_objective_question``.
        """
        ctx = _app_ctx.ctx
        turret = ctx.scope.motion.turret_status
        slot = turret.slot if turret is not None else None
        for position, assigned in ctx.scope.runtime_state.turret_config().items():
            button = self.ids[f'turret_pos_{position}_btn']
            button.state = 'down' if position == slot else 'normal'
            # A name outside the catalogue is shown as assigned, because it
            # is; the active objective there is unknown.
            button.text = f'< {position} >' if assigned is None else assigned

        # The objective, or the refusal that says why it is unknown.
        objective = ctx.scope.runtime_state.optics_status.objective
        objective_id = objective if isinstance(objective, str) else None
        # The turret's buttons name each slot's objective, so on a turret
        # scope the button says only what it does.
        has_turret = ctx.scope.capabilities.has_turret
        self.ids['assign_objective_btn'].text = (
            'Assign Objective' if has_turret else objective_id or 'Assign Objective'
        )
        shown = objective_id or f'Unknown ({objective.reason})'
        if has_turret:
            # The turret row is shown only on a scope that has one.
            slots = ' '.join(
                f'{position}={self.ids[f"turret_pos_{position}_btn"].text}'
                for position in ctx.scope.runtime_state.turret_config()
            )
            shown += f' slot={slot} turret=[{slots}]'
        gui_logger.display('OBJECTIVE', shown)

    def run_autofocus_from_ui(self):
        """Autofocus on the open channel around the stage's Z, or stop the autofocus this button started."""
        gui_logger.button('AUTOFOCUS')
        self._press_focus_button(AUTOFOCUS)

    def find_focus_from_ui(self):
        """Find focus on the open channel from the stage floor up, or stop the run this button started."""
        gui_logger.button('FIND_FOCUS')
        self._press_focus_button(FIND_FOCUS)

    def _press_focus_button(self, focus: _FocusButton) -> None:
        """Start ``focus``'s run on the open channel, or stop the run that button started.

        The run is ProtocolRunner.start_autofocus, the one a script or REST
        calls: everything about it -- the objective, the capture, every
        refusal -- is the member's, and the boundary shows a refusal once.
        The button states only what a running GUI knows: the open drawer
        and the live engineering flag, which is also whether the sweep's
        characterization data is saved, and whether its sweep starts from
        the floor. The run records the GUI as its starter from the host's
        stamp on the worker that starts it. Each button's own handler
        records the press, under the name the GUI log's census reads there.

        Whether the press means Stop is the engine's answer -- is the run
        this button started still live -- never the toggle's, which Kivy has
        already flipped. The button changes nothing ahead of the engine's
        answer; draw_focus_button shows it.
        """
        logger.info(f'[LVP Main  ] VerticalControl pressed {focus.idle_text}')
        ctx = _app_ctx.ctx
        run = getattr(self, focus.run_attr)
        if run is not None and run.progress().is_live:
            self._submit_focus_request(focus, run.stop, ahead_of_queue=True)
            return
        if start_pressed_off_a_refused_edit(focus.idle_text, lambda: self.draw_focus_button(focus)):
            return

        member = ctx.session.protocol_runner
        channel = ctx.session.shown_channel.channel
        events = RunEvents(
            frame_captured=show_captured_frame,
            run_ended=lambda _ended: self._focus_run_ended(channel),
            on_ui_thread=True,
        )

        def _start():
            started = member.start_autofocus(
                channel=channel,
                from_the_floor=focus.from_the_floor,
                events=events,
            )
            setattr(self, focus.run_attr, started)

        self._submit_focus_request(focus, _start)

    def _submit_focus_request(
        self, focus: _FocusButton, call, ahead_of_queue: bool = False
    ) -> None:
        # The button is disabled until this request's own redraw, so a
        # second press cannot race the first one to the pool.
        setattr(self, focus.pending_attr, True)

        def _done():
            setattr(self, focus.pending_attr, False)
            self.draw_focus_button(focus)

        submit_reported(
            call, _done, focus.record, ahead_of_queue=ahead_of_queue, lane=_app_ctx.ctx.worker_pool
        )

    def draw_focus_buttons(self) -> None:
        """Draw each focus button from its own run, on the run-state edge."""
        for focus in FOCUS_BUTTONS:
            self.draw_focus_button(focus)

    def draw_focus_button(self, focus: _FocusButton) -> None:
        """Show the run ``focus``'s button started, as the engine reports it.

        The only code that styles a focus button: after each of its own
        requests and on every run-state edge -- including the run's return
        to idle. It draws that button's own run and nothing else; a
        protocol's autofocus steps, and the other focus button's run, are
        not this button's to show.
        """
        ctx = _app_ctx.ctx
        run = getattr(self, focus.run_attr)
        held = ctx.session.held_by_other(run)
        setattr(self, focus.held_attr, held)
        button = self.ids[focus.widget_id]
        progress = None if run is None else run.progress()
        if progress is None or not progress.is_live:
            button.state = 'normal'
            button.text = focus.idle_text
        else:
            button.state = 'down'
            button.text = 'Stopping...' if progress.is_stopping else 'Focusing...'
        gui_logger.display(f'{focus.record}_BUTTON', f'{button.text} held={held}')

    def _focus_run_ended(self, channel: str | None) -> None:
        """Show the camera settings of the channel a focus button's run focused, as the run left them.

        ``channel`` is the drawer open when the button was pressed, which is
        the channel the run focused, whatever is open now. The run itself
        saved the Z it chose as that channel's focus (``start_autofocus``),
        before it let go of the scope; this handler displays.
        """
        ctx = _app_ctx.ctx
        if channel is None:
            return
        # AF restored the camera from committed settings; an uncommitted
        # text edit (typed, no Enter) would keep showing a value the
        # hardware no longer has. Re-point the widgets at the truth. Not
        # conditional on a result: the camera restore happens on every
        # terminal path, and these widgets show illumination, gain and
        # exposure, not focus.
        ctx.image_settings.channel_control_lookup(channel=channel).sync_widgets_from_settings()

    def reset_turret_objective(self):
        """Clear the assignment of the slot in the light path.

        The Session clears the slot the API reports and refuses while that
        slot is unknown; the refusal is shown, and the display follows the
        API either way.
        """
        gui_logger.button('RESET_TURRET_OBJECTIVE')
        run_reported(
            _app_ctx.ctx.session.clear_current_turret_objective,
            redraw=self.show_turret_state,
            label='RESET_TURRET_OBJECTIVE',
        )

        # The slot cleared is unassigned, so the Session tells the question
        # for it, and Cancel keeps it empty.

    def assign_objective(self):
        """Ask which objective is in the light path, a person's request at any time.

        On a turret scope it asks about the slot in the light path, assigned
        or not, so a person who canceled the owed question can still answer
        it.

        The question is the Session's, asked whether or not one is owed,
        and is shown by the one objective popup; its answer and its
        Cancel go where the owed question's do. A refusal is shown.
        """
        gui_logger.button('ASSIGN_OBJECTIVE')
        # The popup is opened inside the reported call: run_reported drops
        # the call's return, and the question is that return.
        run_reported(
            lambda: self._render_objective_question(
                _app_ctx.ctx.session.current_slot_objective_question
            ),
            redraw=None,
            label='ASSIGN_OBJECTIVE',
        )

    def start_asking(self, on_settled: Callable[[], None]) -> None:
        """Show the objective question from the startup's end on, the one told last first.

        Called once, by the startup motion's continuation, after it has set
        ``ctx.ready``. A question told before then waits for it: the first
        tell and that continuation reach this thread from two threads, so the
        tell can come first, and a saved protocol adopted before ``ctx.ready``
        would leave its panels unredrawn, since the settings redraws are
        dropped until then.

        Args:
            on_settled: The startup's step waiting on the objective, run each
                time the objective settles: the box answered or canceled,
                or None told while no settings file is set aside. The
                startup hangs the saved protocol's load on it, latched there,
                because what the turret carries decides whether that protocol
                can be performed at all.
        """
        self._on_objective_settled = on_settled
        if self._objective_question_told is not None:
            self._show_the_told_question()

    def show_objective_question(self, changed: 'ObjectiveQuestionChanged') -> None:
        """Show what ``add_objective_question_listener`` told: the one asker.

        The Session decides when a question is owed and tells each change of
        the answer; this shows the one told last. A question opens the box,
        in place of any box on screen: the turret moved to another
        unassigned slot, and the box now asks about that one. None closes
        a box on screen unanswered, since an answer sent then would be
        refused or stale. Before the startup has ended (``start_asking``)
        the answer is only kept.
        """
        self._objective_question_told = changed
        if self._on_objective_settled is not None:
            self._show_the_told_question()

    def _show_the_told_question(self) -> None:
        on_settled = self._on_objective_settled
        question = self._objective_question_told.question

        def _ask():
            if question is not None:
                self._render_objective_question(question, on_resolved=on_settled)
                return
            from ui.notification_popup import close_objective_popup

            close_objective_popup()
            # While a settings file is set aside the question is owed but
            # withheld: its answer could not be kept. The startup step waits
            # for the question told once the file is retired.
            if _app_ctx.ctx.session.bring_up_record.settings_set_aside is None:
                self._resolve_objective(on_settled)

        # Runs only when the box could not be shown. A continuation that ran
        # inside and raised was contained by _resolve_objective, so it is
        # never run twice.
        if not run_unasked(_ask, 'OBJECTIVE_QUESTION'):
            self._resolve_objective(on_settled)

    def _resolve_objective(self, on_resolved) -> None:
        """Run the continuation through the boundary; a raise is reported, not raised.

        This runs on a Clock callback, which nothing waits on, and
        after a question that raised, where it would replace one reported
        failure with another. Nothing waits on the step it runs, so its
        failure is shown as one.
        """
        if on_resolved is None:
            return
        run_unasked(on_resolved, 'OBJECTIVE_CONTINUATION')

    def _render_objective_question(self, question, on_resolved=None):
        """The one popup for the objective question; the answer applies below."""
        if question.turret_slot is not None:
            first_line = (
                f'Please confirm the objective installed at turret position {question.turret_slot}.'
            )
        else:
            first_line = 'Please confirm the installed objective.'
        message = f'{first_line}\nThis sets the image scale recorded with every capture.'

        from ui.notification_popup import show_objective_selection_popup

        show_objective_selection_popup(
            title='Objective',
            message=message,
            objectives=[_app_ctx.ctx.session.scope.objective(o) for o in question.choices],
            current_objective_id=question.proposed,
            on_confirm=lambda chosen: self._apply_objective_answer(
                chosen, question.turret_slot, on_resolved=on_resolved
            ),
            on_cancel=lambda: self._resolve_objective(on_resolved),
        )

    def _apply_objective_answer(self, chosen, slot, on_resolved=None):
        """Hand the answer to the Session and render what it did."""

        def _redraw():
            try:
                self.show_turret_state()
            finally:
                # Whatever the rendering above did, the objective question
                # is answered and the Session has it. A startup step waiting
                # on that must not be stranded by a widget write that failed.
                self._resolve_objective(on_resolved)

        run_reported(
            lambda: _app_ctx.ctx.session.confirm_objective(chosen, slot=slot),
            redraw=_redraw,
            label='OBJECTIVE_ANSWER',
        )

    @debounce(0.5)
    def turret_gesture(self, selected_position):
        """A person pressed a turret position button.

        Absorbing a double-press and recording a press are properties of
        the GESTURE, not of the turret move, so they live here and not on
        turret_select. While they sat on turret_select, the debounce keyed
        on the instance plus the method name, which is ONE window shared by
        these four buttons, the step-navigation path, the XY home and the
        protocol lane: a click within half a second of a run's turret move
        silently dropped the run's move while X, Y and Z went on to the
        step's coordinates. The record had the matching fault in the other
        direction, naming program-initiated moves as presses nobody made.
        """
        gui_logger.button(f'TURRET_POS_{selected_position}')
        self.turret_select(selected_position)

    def turret_select(self, selected_position):
        """Ask the API to turn the turret to a slot, then show where it is.

        The gesture above and step navigation reach this. It is therefore
        not debounced and writes no interaction record -- a program-initiated
        move is neither a double-press to absorb nor a press to report. The
        API refuses a slot that is not one and a turret that is not homed;
        the display runs after the move either way, so a failed move shows
        the turret in no known slot rather than in the one that was asked for.
        """
        ctx = _app_ctx.ctx
        motion = ctx.lumaview.scope.motion
        submit_reported(
            lambda: motion.move_turret(selected_position),
            self.show_turret_state,
            f'TURRET_POS_{selected_position}',
            lane=ctx.motion_executor,
        )
