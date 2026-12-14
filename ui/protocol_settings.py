# Copyright Etaluma, Inc.
import logging
import math
import os
import typing

from kivy.clock import Clock
from kivy.properties import BooleanProperty

from kivy.uix.floatlayout import FloatLayout

from _lumascope.lib.build_files import build_file
import _lumascope.modules.app_context as _app_ctx
import _lumascope.modules.common_utils as common_utils
from _lumascope.modules.labware_loader import CENTER_PLATE
from _lumascope.modules.protocol import Protocol, schedule_from_units
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from _lumascope.modules.operation import Operation
    from _lumascope.modules.sequenced_capture_runner import RunProgress
from ui.step_navigation import go_to_step
from _lumascope.modules.timedelta_formatter import strfdelta
from _lumascope.modules import gui_logger, live_work, wall_time
from _lumascope.modules.run_events import RunEnded, RunEvents, ScanEnded, ScanStarted
from _lumascope.modules.gui_request import (
    refused_in_this_input,
    run_reported,
    run_unasked,
    submit_reported,
)
from ui.ui_helpers import (
    reset_acquire_ui,
    restore_display_after_run,
    schedule_ui_interval,
    show_captured_frame,
    sync_channel_widgets_from_settings,
    typed_number,
)

logger = logging.getLogger('LVP.ui.protocol_settings')


_ABORT_BACKGROUND = build_file('data/icons/abort_protocol_background.png')


class _PanelRunButton(typing.NamedTuple):
    button_id: str
    held_flag: str  # the panel property that greys the button while another holds the scope
    label: str  # the boundary's category for this button's requests
    idle_text: str
    running_text: str
    running_background: str | None
    idle_background: str | None


# The protocol panel's three run buttons, by the trigger each starts its run
# with -- the key its run's handle is kept under.
_PANEL_RUN_BUTTONS = {
    'scan': _PanelRunButton(
        'run_scan_btn',
        'scan_held',
        'PROTOCOL_SCAN',
        'Run One Scan',
        'Abort One Scan',
        _ABORT_BACKGROUND,
        None,
    ),
    'protocol': _PanelRunButton(
        'run_protocol_btn',
        'protocol_held',
        'PROTOCOL_RUN',
        'Run Full Protocol',
        '',
        _ABORT_BACKGROUND,
        'atlas://data/images/defaulttheme/button_pressed',
    ),
    'autofocus_scan': _PanelRunButton(
        'run_autofocus_btn',
        'autofocus_scan_held',
        'PROTOCOL_AF_SCAN',
        'Autofocus All Steps',
        'Running Autofocus Scan',
        None,
        None,
    ),
}


def _running_label(run: 'Operation | None', trigger: str, look: _PanelRunButton) -> str | None:
    """What a panel button says while its run is live; None when it is not."""
    progress = None if run is None else run.progress()
    if progress is None or not progress.is_live:
        return None
    if progress.is_stopping:
        return 'Stopping...'
    if trigger == 'protocol':
        return _protocol_remaining_text(progress)
    return look.running_text


def _protocol_remaining_text(progress: 'RunProgress') -> str | None:
    """The Full Protocol button's running label, from the run's own record; None without a count.

    The scans remaining, then what the run is doing: a scan running, the
    time to the next one the run's schedule names, or that one starting at
    once. The time is counted down to the record's instant; nothing here
    decides when a scan starts.
    """
    scans_remaining = progress.scans_remaining
    if scans_remaining is None:
        return None
    scan_word = 'scan' if scans_remaining == 1 else 'scans'
    lines = [f'{scans_remaining} {scan_word} remaining']
    if progress.is_scanning:
        lines.append('Scanning')
    elif progress.next_scan_at is not None:
        # Whole seconds up: the label reaches 0 only when the instant has come.
        left_s = math.ceil((progress.next_scan_at - wall_time.now()).total_seconds())
        if left_s > 0:
            fmt = '{H}h {M:02}m' if left_s >= 3600 else '{M}m {S:02}s'
            lines.append(f'Next scan in {strfdelta(tdelta=left_s, fmt=fmt, inputtype="seconds")}')
        else:
            lines.append('Next scan starting now')
    lines.append('Press to ABORT')
    return '\n'.join(lines)


class ProtocolSettings(FloatLayout):
    done = BooleanProperty(False)
    # Drives the advisory label's height and opacity in the kv. Display state
    # only -- whether a protocol IS large is the session's answer, not this
    # flag's.
    protocol_size_advisory_active = BooleanProperty(False)
    # True while that run button's own request is on its way to the engine;
    # the button is disabled until the request's redraw.
    scan_pending = BooleanProperty(False)
    protocol_pending = BooleanProperty(False)
    autofocus_scan_pending = BooleanProperty(False)
    # Each True while anything but that button's own run holds the scope --
    # another run, a recording, a diagnostic -- as the Session answers; greys
    # the button, and its own run leaves it live as that run's Stop.
    scan_held = BooleanProperty(False)
    protocol_held = BooleanProperty(False)
    autofocus_scan_held = BooleanProperty(False)

    def __init__(self, **kwargs):

        super().__init__(**kwargs)
        logger.info('[LVP Main  ] ProtocolSettings.__init__()')

        # Create trigger for debounced UI updates to prevent memory leaks
        self._update_step_ui_trigger = Clock.create_trigger(self._do_update_step_ui, 0.05)

        # The handle each of this panel's run buttons' last start returned,
        # by trigger: what that button's Stop names. The engine answers
        # whether it is still the live run.
        self._runs_started_here: dict[str, Operation] = {}
        # The drain display's tick: one pending at a time, however many
        # redraws ask for it.
        self._drain_tick_trigger = Clock.create_trigger(self._drain_tick, 0.5)
        # The countdown's tick while the Full Protocol run is live: nothing
        # else redraws the button while a run waits between scans. None
        # while it is not live.
        self._countdown_tick = None

        # Set directly: the panel is built before the session exists, so no
        # protocol is shown yet for the pointer to name.
        self._step_pointer: tuple[Protocol | None, int] = (None, -1)

        self.exposures = 1  # 1 indexed
        self._init_ui_retries = 0
        Clock.schedule_once(self._init_ui, 0)

    def _do_update_step_ui(self, *args):
        """The trigger's frame: nobody asked for it, so a raise is reported, not raised."""
        run_unasked(self.update_step_ui_immediate, 'STEP_UI')

    def update_step_ui(self):
        """Triggered version - debounces rapid calls."""
        self._update_step_ui_trigger()

    def update_step_ui_immediate(self):
        """Non-triggered version for immediate updates."""
        num_steps = self._protocol.num_steps

        # Only update if values changed to prevent unnecessary layout recalculation
        new_step_num = str(self.curr_step + 1)
        if self.ids['step_number_input'].text != new_step_num:
            self.ids['step_number_input'].text = new_step_num

        new_total = str(num_steps)
        if self.ids['step_total_input'].text != new_total:
            self.ids['step_total_input'].text = new_total

        self.generate_step_name_input()
        self._update_step_focus_readout(num_steps=num_steps)
        self._update_protocol_size_advisory()
        # A run moves the pointer as it goes, so each step it reaches is a line.
        name_box = self.ids['step_name_input']
        gui_logger.display(
            'STEP_POINTER', f'{new_step_num}/{new_total} {name_box.text or name_box.hint_text}'
        )

    def _update_step_focus_readout(self, num_steps: int):
        """Show the selected step's Z in the step editor."""
        label = self.ids.get('step_focus_z_label')
        if label is None:
            return
        if num_steps <= 0 or self.curr_step < 0:
            label.text = ''
            return
        step = self._protocol.step_row(step_index=self.curr_step)
        # A step recorded without Z has no focus to show.
        label.text = '' if step['Z'] is None else f'{float(step["Z"]):.0f} um'

    def _update_protocol_size_advisory(self):
        """Show the session's size advisory for this protocol, if it has one.

        Renders only. Whether a protocol is large enough to warn about, what
        the sentence says and which settings the estimate needs are all the
        session's answer -- this asks and displays what comes back.
        """
        label = self.ids.get('protocol_size_advisory_label')
        if label is None:
            return

        ctx = _app_ctx.ctx
        # A run cannot change the protocol: the editing surface is locked for
        # its duration and the run mutates its own copy, not this one. Without
        # this the estimate would recompute at the step-navigation refresh rate
        # for the whole length of every run. The label keeps its last text,
        # which stays correct.
        if ctx.session.controls_lock.run_named is not None:
            return

        advisory = ctx.session.protocol_size_advisory(self._protocol)
        self.protocol_size_advisory_active = advisory is not None
        label.text = advisory.message if advisory is not None else ''
        gui_logger.display('PROTOCOL_SIZE_ADVISORY', label.text or None)

    @property
    def tiling_config(self):
        """The installation's tiling grids, asked of the session at each use.

        The panel is built before the session exists, so it cannot hold its
        own copy from construction; it never reads tiling.json itself.
        """
        return _app_ctx.ctx.session.tiling_config

    @property
    def _protocol(self) -> Protocol:
        """The protocol the person has open, asked of the session at each use.

        The Session's (``ScopeSession.shown_protocol``): New, Load and the
        start-up open replace it there, and the panel draws what it holds.
        """
        return _app_ctx.ctx.session.shown_protocol

    @property
    def curr_step(self) -> int:
        """The current step's index in the shown protocol; -1 for none.

        Kept with the protocol it was set against: a Load, New or the
        start-up open replaces the Session's protocol a frame before the
        panel draws it, and in that frame the index would name a step of a
        protocol the person has not seen. It names no step instead, so a
        press on the current step is refused by the API rather than acting
        on that one.
        """
        protocol, index = self._step_pointer
        if protocol is None or protocol is not self._protocol:
            return -1
        return index

    @curr_step.setter
    def curr_step(self, index: int) -> None:
        self._step_pointer = (self._protocol, index)

    def _init_ui(self, dt=0):
        ctx = _app_ctx.ctx
        if ctx is None:
            self._init_ui_retries += 1
            if self._init_ui_retries > 50:
                logger.error(
                    '[LVP Main  ] ProtocolSettings._init_ui: ctx still None after 50 retries, giving up'
                )
                return
            Clock.schedule_once(self._init_ui, 0.1)
            return

        # Four writers name the panel's protocol (startup, load, new, save);
        # every one reaches the box, so its text change is the record.
        self.ids['protocol_filename'].bind(
            text=lambda _box, name: gui_logger.display('PROTOCOL_FILE', name or None)
        )

        tiling_config = self.tiling_config
        self.ids['tiling_size_spinner'].values = tiling_config.available
        self.ids['tiling_size_spinner'].text = tiling_config.default

        # The persisted protocol is NOT loaded here. Whether the scope can
        # perform it depends on the turret, and on a turreted scope the
        # objective at the current slot is not known until the startup
        # question has been answered -- which happens later, in on_start.
        # Loading first meant judging a protocol against a turret
        # configuration that was about to change. The startup sequence
        # calls load_persisted_protocol() once the question resolves. Until
        # then the panel shows the empty protocol bring-up made.
        self._show_schedule()

        # The plate is not selected here: bring-up put the scope on the stored
        # plate, and the scope's visibility restore shows it in the spinner.
        self.update_step_ui()

    # Update Protocol Period
    def update_period(self):
        logger.info('[LVP Main  ] ProtocolSettings.update_period()')
        text = self.ids['capture_period'].text
        gui_logger.text_input('PROTOCOL_PERIOD', text)
        self._edit_schedule('period', text, 'PROTOCOL_PERIOD')

    # Update Protocol Duration
    def update_duration(self):
        logger.info('[LVP Main  ] ProtocolSettings.update_duration()')
        text = self.ids['capture_dur'].text
        gui_logger.text_input('PROTOCOL_DURATION', text)
        self._edit_schedule('duration', text, 'PROTOCOL_DURATION')

    def _edit_schedule(self, key: str, text: str, label: str) -> None:
        """Hand a typed period or duration to the protocol; show what it holds.

        Committed when the field loses focus, which Kivy does before the
        touch that took the focus reaches its button. The protocol takes the
        value or refuses it; either way the fields then show its schedule.
        """

        def _edit():
            # The field's minutes or hours, in the API's seconds; the
            # Session judges whether the protocol can run it.
            schedule = {
                'period_s': self._protocol.period_s,
                'duration_s': self._protocol.duration_s,
            }
            schedule[f'{key}_s'] = schedule_from_units(key, text, judged=False).total_seconds()
            _app_ctx.ctx.session.set_protocol_schedule(self._protocol, **schedule)

        run_reported(_edit, self._show_schedule, label)

    def _show_schedule(self) -> None:
        """Show the protocol's period in minutes and duration in hours.

        Six decimals, matching the file, so a short schedule does not show
        as 0.0: one second is 0.000278 hours. Decimal units stay awkward for
        short values; H:M:S entry is the tracked follow-up.
        """
        for field, seconds, unit in (
            ('capture_period', self._protocol.period_s, 60),
            ('capture_dur', self._protocol.duration_s, 3600),
        ):
            shown = 0 if seconds is None else seconds / unit
            self.ids[field].text = str(round(shown, 6))

    def step_name_validation(self, text: str):
        # What the user typed, before the sanitiser and the rename decide what
        # to make of it. RENAME_STEP below reports the name that took effect;
        # without this line a name the sanitiser changed, or a blank entry that
        # kept the old name, leaves nothing saying what was actually entered.
        gui_logger.text_input('STEP_NAME', text)
        new_name = common_utils.resolve_step_rename(text)
        if new_name is None:
            # Blank field = keep the existing name. The field shows what the
            # step holds: its own label, or the auto name as the hint.
            self.generate_step_name_input()
            return
        # The redraw shows the label the protocol kept, or after a refusal
        # the one it still has.
        run_reported(
            lambda: self.step_name_validation_ex(new_name),
            self._draw_protocol_steps,
            'RENAME_STEP',
        )

    def step_name_validation_ex(self, new_name: str) -> None:
        """Rename the current step."""
        _app_ctx.ctx.session.rename_step(self._protocol, self.curr_step, new_name)
        label = self._protocol.step_row(step_index=self.curr_step)['Label']
        gui_logger.protocol_action('RENAME_STEP', f'step={self.curr_step} name={label!r}')

    def update_capture_root(self, text: str):
        # The protocol keeps the root as typed; the filename prefix it makes
        # of it is the protocol's (capture_prefix), so the field shows the text.
        gui_logger.text_input('CAPTURE_ROOT', text)
        run_reported(
            lambda: _app_ctx.ctx.session.set_protocol_file_name_prefix(self._protocol, text),
            self._show_capture_root,
            'CAPTURE_ROOT',
        )

    def _show_capture_root(self) -> None:
        """Show the capture root the protocol holds."""
        self.ids['capture_root'].text = self._protocol.file_name_prefix

    # Labware Selection
    def select_labware(self):
        """Put the scope and the panel's protocol on the plate the spinner shows.

        The spinner is the protocol's plate, so the two move together: the
        protocol takes the plate only once the scope has, and a refusal --
        a plate change while a recording holds the scope, or a name the
        catalog no longer has -- leaves both where they were. The spinner
        then shows the Session's plate, so it never names one the scope is
        not on.
        """
        ctx = _app_ctx.ctx
        logger.info('[LVP Main  ] ProtocolSettings.select_labware()')
        spinner = self.ids['labware_spinner']
        spinner.values = [plate.id for plate in ctx.scope.all_labware]

        # An empty spinner (not yet populated at startup) names no plate, so
        # there is nothing to select; bring-up already put the stored plate
        # in place and it stays there. The stored plate is no pick either: a
        # redraw set the spinner to it, after a change another writer made,
        # and the panel's protocol stays on its own plate -- the protocol is
        # the operator's document, and a run on a plate it disagrees with is
        # its prepare()'s to answer.
        selected = spinner.text
        if selected and selected != ctx.settings['protocol']['labware']:
            run_reported(lambda: self.select_labware_ex(selected), self.show_labware, 'LABWARE')
        ctx.stage.full_redraw()

    def show_labware(self) -> None:
        """Show the Session's plate on the spinner, so it never names one the scope is not on.

        Setting it dispatches ``select_labware``, which takes the stored
        plate as no pick and redraws the stage.
        """
        plate = _app_ctx.ctx.settings['protocol']['labware']
        if self.ids['labware_spinner'].text != plate:
            self.ids['labware_spinner'].text = plate

    def select_labware_ex(self, selected: str) -> None:
        ctx = _app_ctx.ctx
        ctx.session.select_labware(selected)
        ctx.session.set_protocol_labware(self._protocol, selected)

    def set_focus_control_visibility(self, visible: bool) -> None:
        for focus_id in (
            'step_focus_row_id',
            'protocol_zstacking_box_layout_id',
            'protocol_acquire_zstack_box_id',
            'run_autofocus_btn',
        ):
            self.ids[focus_id].visible = visible

    def set_labware_selection_visibility(self, visible):
        labware_spinner = self.ids['labware_spinner']
        labware_spinner.visible = visible
        labware_spinner.size_hint_y = None if visible else 0
        labware_spinner.height = '30dp' if visible else 0
        labware_spinner.opacity = 1 if visible else 0
        labware_spinner.disabled = not visible

        if not visible:
            # The app hides the choice and parks the spinner.
            labware_spinner.text = CENTER_PLATE
        else:
            # When labware selection comes back after a scope switch (e.g.
            # LS620 -> LS850), the spinner is still parked on Center Plate:
            # restore the full plate list and the saved labware.
            ctx = _app_ctx.ctx
            saved_labware = ctx.settings['protocol']['labware']
            labware_spinner.values = [plate.id for plate in ctx.scope.all_labware]
            if saved_labware and saved_labware in labware_spinner.values:
                labware_spinner.text = saved_labware

    def apply_tiling(self) -> None:
        # At entry, not on success: the protocol can refuse the grid, and a
        # record conditional on success would make that refusal
        # indistinguishable from the user never pressing the button.
        gui_logger.button('APPLY_TILING')
        run_reported(self._apply_tiling, None, 'APPLY_TILING')

    def _apply_tiling(self) -> None:
        """Ask the Session for the chosen grid, then show the steps it built.

        Every refusal (an unknown grid, a protocol with no untiled step, an
        unknown objective, a scope with no X/Y motor, a tile outside the
        stage's travel) is the API's, raised before any step changes; the boundary
        reports it, so nothing here decides it.
        """
        ctx = _app_ctx.ctx

        logger.info('[LVP Main  ] Apply tiling to protocol')

        ctx.session.apply_tiling(self._protocol, self.ids['tiling_size_spinner'].text)

        ctx.stage.set_protocol_steps(self._protocol)
        self.update_step_ui()
        self.go_to_step(step_index=self.curr_step)

    def apply_zstacking(self) -> None:
        # At entry, not on success: the protocol can refuse the stack, and a
        # record conditional on success would make that refusal
        # indistinguishable from the user never pressing the button.
        gui_logger.button('APPLY_ZSTACKING')
        run_reported(self._apply_zstacking, None, 'APPLY_ZSTACKING')

    def _apply_zstacking(self) -> None:
        """Ask the Session for the stored z-stack, then show the steps.

        Every refusal (a range or step size not greater than zero, a scope
        with no Z motor, a slice outside the Z travel) is the API's, raised
        before any step changes; the boundary reports it, so nothing here
        decides it.
        """
        ctx = _app_ctx.ctx

        logger.info('[LVP Main  ] Apply Z-Stacking to protocol')

        ctx.session.apply_zstacking(self._protocol)

        ctx.stage.set_protocol_steps(self._protocol)
        self.update_step_ui()
        self.go_to_step(step_index=self.curr_step)

    def generate_step_name_input(self):
        num_steps = self._protocol.num_steps
        if num_steps > 0:
            step = self.get_curr_step()
            if step['Auto_Named'] or step['Label'] == '':
                # A step still on its auto-generated name shows the rendered
                # default as a placeholder hint and leaves the field blank,
                # so the user can type over it; blank means "keep".
                new_text = ''
                new_hint = self.get_default_name_for_curr_step()
            else:
                # A user-labeled step shows its label -- the user's own text,
                # not the rendered name it decorates.
                new_text = step['Label']
                new_hint = self.ids['step_name_input'].hint_text  # Keep existing hint

        else:
            new_text = ''
            new_hint = 'Step Name'

        # Only update if changed to prevent unnecessary ScrollView layout recalculation
        if self.ids['step_name_input'].text != new_text:
            self.ids['step_name_input'].text = new_text
        if self.ids['step_name_input'].hint_text != new_hint:
            self.ids['step_name_input'].hint_text = new_hint

    def new_protocol(self):
        logger.info('[LVP Main  ] ProtocolSettings.new_protocol()')

        # The click, before any of the ways this returns without building
        # anything. Every refusal below does notify, but the notification text
        # is shared -- the builder's refusal is shared by nine callers -- so
        # without this line the bundle shows a refusal and no way to tell
        # which button provoked it. Recorded once at the top rather than at
        # each return: one line gives the attribution, and the reason arrives
        # in the notification that follows.
        gui_logger.button('NEW_PROTOCOL')
        self.ask_before_replacing(self._new_protocol)

    def _new_protocol(self) -> None:
        """Build a protocol from the panel's choices and the session's settings, and adopt it."""
        ctx = _app_ctx.ctx

        # New Protocol resets each step to its channel's saved focus baseline.
        # A per-(well, channel) Z carry-over from the prior in-memory protocol
        # used to run here, but it harvested autofocus-refined Z along with
        # user-tuned Z and so overrode a freshly-saved focus; it is no longer
        # the default. Per-well focus is re-established on demand via
        # "Autofocus All Steps". Protocol.from_config still honors an explicit
        # previous_well_z map (left dormant) so this can return as an opt-in
        # setting without re-plumbing.

        # The two authoring choices live only in this panel's widgets, so the
        # panel states them; the Session assembles everything else. Left to
        # the member's defaults they read 1x1 and no z-stack, and the built
        # protocol silently loses the user's choice.
        tiling = self.ids['tiling_size_spinner'].text
        use_zstacking = self.ids['acquire_zstack_id'].active
        built = []

        def _build():
            # The Session refuses a build with no channel set to acquire, and
            # raises while the active objective is unknown (a turret move in
            # flight, an unassigned slot); the boundary shows its reason. A
            # build it takes is the person's protocol from here, and the next
            # start opens no file.
            built.append(
                ctx.session.new_shown_protocol(
                    tiling=tiling,
                    use_zstacking=use_zstacking,
                    period_s=self._protocol.period_s,
                    duration_s=self._protocol.duration_s,
                )
            )

        # Inline, so the lines below see what the build produced; a refused
        # or failed build has been shown by the boundary and built nothing.
        run_reported(_build, self.update_step_ui, 'NEW_PROTOCOL')
        if not built:
            return
        protocol = built[0]

        if protocol.num_steps == 0:
            # A build with no acquiring channel was refused by the Session,
            # so zero steps here means the labware has no wells (Blank, a
            # 0x0 plate): an empty protocol the user builds up with Add at
            # the current stage position.
            logger.info(
                '[LVP Main  ] new_protocol: labware has no wells; created '
                'empty protocol (use Add to insert steps)'
            )

        # Recorded like LOAD and SAVE: creating a protocol replaces the whole
        # step table, so it is one of the few actions that changes what every
        # later step value means. Without it the interaction log shows a run
        # starting over steps that appear from nowhere, and reconstructing a
        # field report costs an investigation.
        gui_logger.protocol_action('NEW', f'steps={protocol.num_steps}')

        # A new protocol has no file: the panel is showing it from here.
        self.ids['protocol_filename'].text = ''
        self.ids['capture_root'].text = ''
        run_reported(self.new_protocol_ex, self._draw_protocol_steps, 'NEW_PROTOCOL')

    def new_protocol_ex(self):
        """Draw the protocol New made the person's, and go to its first step.

        It names only the objective in the light path, which this scope can
        address; the Session refuses the build while that objective is
        unknown, so there is nothing to ask here. The move to the first step
        comes last.
        """
        self._show_schedule()
        self.curr_step = 0
        self.go_to_step(step_index=0)

    def shown_protocol(self) -> Protocol:
        """The protocol the panel shows: the person's, which New, Load and Save act on."""
        return self._protocol

    def unsaved_changes_text(self) -> str | None:
        """'<name> has changes that are not saved.' when the panel's protocol has; else None.

        The protocol answers whether it has (``has_unsaved_changes``); the
        name is its file's, or "The new protocol" for one with no file.
        """
        protocol = self._protocol
        if not protocol.has_unsaved_changes:
            return None
        name = 'The new protocol' if protocol.file_path is None else protocol.file_path.name
        return f'{name} has changes that are not saved.'

    def ask_before_replacing(self, replace: typing.Callable[[], None]) -> None:
        """Run ``replace``, a New or a Load, once the person agrees to lose any unsaved changes.

        Asked only when the panel's protocol has unsaved changes; Cancel
        leaves everything as it was.
        """
        unsaved = self.unsaved_changes_text()
        if unsaved is None:
            replace()
            return
        from ui.notification_popup import show_confirmation_popup

        show_confirmation_popup(
            title='Unsaved Changes',
            message=f'{unsaved} Discard them?',
            confirm_text='Discard',
            cancel_text='Cancel',
            on_confirm=replace,
        )

    def commit_typed_edits(self) -> bool:
        """Commit what the person typed in the protocol's own boxes and left; False when one was refused.

        The period, the duration, the capture root and the step name: a value
        typed and not yet committed is an edit the person made, so a close
        asks about it. Only these: a Z, X or Y left in its box would move the
        stage. Leaving a box commits it inline (``CommitInput``), and the
        refusal is shown by its commit.
        """
        for box in ('capture_period', 'capture_dur', 'capture_root', 'step_name_input'):
            if self.ids[box].focus:
                self.ids[box].focus = False
        return not refused_in_this_input()

    def _draw_protocol_steps(self) -> None:
        """Show the panel's protocol: its steps on the stage and in the step editor."""
        _app_ctx.ctx.stage.set_protocol_steps(self._protocol)
        self.update_step_ui()

    def load_persisted_protocol(self) -> None:
        """Adopt the protocol the last session left behind, once, at startup.

        Called by the startup sequence after the objective question has
        been answered or found not to be owed, because the answer decides
        what the turret carries and therefore whether the saved protocol
        can be performed at all.

        The Session opens it and decides whether the remembered path is
        kept (``ScopeSession.open_remembered_protocol``): a refusal keeps
        it, a missing or unreadable file forgets it. The panel shows what
        the Session answered: the protocol, or the kept file's name over an
        empty protocol, so the person can see which protocol to come back
        to; the reporter shows why it was not loaded.

        Non-navigating, as the startup load has always been: it adopts the
        protocol and fills the panel without driving the stage. The
        Session's open waits on the camera lane, so it runs on a worker and
        the panel is drawn from its answer on the GUI thread.
        """
        ctx = _app_ctx.ctx
        opened = []

        def _open():
            # Shown, though nobody asked for this load: the panel shows only
            # the kept file's name, and this is the one place the person
            # learns why their protocol did not load, or was forgotten.
            run_unasked(
                lambda: opened.append(ctx.session.open_remembered_protocol()), 'LOAD_PROTOCOL'
            )

        def _show():
            # The answer, drawn: the protocol opened, or the kept file's name.
            if opened and opened[0] is not None:
                self._adopt_protocol(opened[0], navigate=False)
                return
            filepath = ctx.settings['protocol']['filepath']
            if filepath:
                # Refused and kept: the name on screen is the only thing telling
                # the person which protocol to come back to, and the adoption
                # writes it only for a protocol it adopts.
                self.ids['protocol_filename'].text = os.path.basename(filepath)
                logger.info(
                    f'[LVP Main  ] Saved protocol {filepath} was not adopted at startup; '
                    'its path is kept so it can be reloaded once the scope can perform it'
                )
            else:
                logger.info(
                    '[LVP Main  ] No saved protocol loaded at startup -- using empty protocol'
                )

            # Nothing opened: the Session made the person's protocol an empty
            # one, on the plate the scope is on.
            self._show_schedule()
            self.update_step_ui()

        submit_reported(_open, _show, 'LOAD_PROTOCOL', lane=_app_ctx.ctx.worker_pool)

    # Load Protocol from File
    def load_protocol(self, filepath: str, *, navigate: bool) -> None:
        """Load a protocol from disk through the Session, then fill the panel.

        The Session's open waits on the camera lane (the protocol's Layer
        Settings go on the shown channel), so it runs on a worker and the
        panel is drawn from its answer on the GUI thread.

        ``navigate`` says whether a person asked for this load, and so
        whether the stage may drive to the current step. Required rather
        than defaulted: a default is what let the startup adoption inherit
        an answer nobody chose for it.
        """
        gui_logger.protocol_action('LOAD', filepath)
        ctx = _app_ctx.ctx

        logger.info('[LVP Main  ] ProtocolSettings.load_protocol()')

        # The Session opens the file: the scope on its plate, its Layer
        # Settings in the channel controls, its path remembered -- or a refusal,
        # with none of them changed. The panel is drawn only from its answer,
        # and a failure drawing it (the spinners, the move to the first step)
        # is reported by the redraw, not raised out of the file dialog's callback.
        opened = []

        def _adopt():
            if opened:
                self._adopt_protocol(opened[0], navigate=navigate)

        submit_reported(
            lambda: opened.append(ctx.session.open_protocol(filepath)),
            _adopt,
            'LOAD_PROTOCOL',
            lane=_app_ctx.ctx.worker_pool,
        )

    def _adopt_protocol(self, protocol: Protocol, *, navigate: bool) -> None:
        """Draw ``protocol``, loaded from its file and made the person's by the Session.

        Display only: the Session has already made it the person's
        protocol, put the scope on its plate, its Layer Settings in the
        channel controls and its path in the settings, so a failure drawing
        the panel leaves nothing half-written.
        """
        ctx = _app_ctx.ctx
        self._show_schedule()

        self.ids['protocol_filename'].text = protocol.file_path.name

        num_steps = self._protocol.num_steps
        if num_steps < 1:
            self.curr_step = -1
        else:
            self.curr_step = 0

        labware = self._protocol.labware_id

        # The spinner shows the plate the Session put the scope on. A changed
        # text dispatches its select_labware, which re-selects that plate (a
        # no-op at the Session).
        if self.ids['labware_spinner'].text != labware:
            self.ids['labware_spinner'].text = labware
        self._show_capture_root()

        reset_acquire_ui()

        # Make steps available for drawing locations, and draw them: outside a
        # run the stage redraws only on XY motion, and a load need not move.
        ctx.stage.set_protocol_steps(self._protocol)
        ctx.stage.full_redraw()

        # Restore the tiling selection. Tiling is baked into the steps as
        # expanded tile positions (one row per tile), not stored as a
        # scalar, so the spinner otherwise stays at its 1x1 default and
        # misrepresents an already-tiled protocol. A protocol tiled in no
        # grid on offer shows no selection.
        self.ids['tiling_size_spinner'].text = self._protocol.tiling or ''

        self.update_step_ui()
        # Only a load a person asked for may drive the stage. The startup
        # adoption happens before anyone has asked for anything, so it fills
        # the panel and stops there -- no stage move, no LED change until
        # their first explicit navigation. This used to read "am I still
        # booting?", which answered the same way only while the load ran
        # inside the constructor; once it moved behind the objective
        # question it was answering a question it could no longer see.
        # The turret slot questions come first either way: the first step
        # may be one the API refuses to go to until they are answered.
        self._ask_turret_slots(
            protocol,
            then=(lambda: self.go_to_step(step_index=self.curr_step)) if navigate else None,
        )

    def _ask_turret_slots(self, protocol: Protocol, then) -> None:
        """Ask each turret slot question the API has about ``protocol``, in turn; then ``then``.

        Display only: the API names the steps and the slots, and takes the
        answer. A question answered later leaves its steps for the run and
        the step navigation to refuse, naming them.
        """
        from ui.notification_popup import show_choice_popup

        questions = list(_app_ctx.ctx.session.turret_slot_questions(protocol))

        def ask_next():
            if not questions:
                if then is not None:
                    then()
                return
            question = questions.pop(0)
            which = ', '.join(str(idx + 1) for idx in question.step_indexes)
            slots = ' and '.join(str(slot) for slot in question.choices)
            if question.reassigned_step_indexes:
                first = (
                    f'Steps {which} use {question.objective_id}. The turret slot some of them '
                    f'were made at now holds another objective; {question.objective_id} is in '
                    f'slot {slots}.'
                )
            else:
                first = (
                    f'Steps {which} use {question.objective_id}, which is in turret slots '
                    f'{slots}, and this protocol does not record which.'
                )
            show_choice_popup(
                title='Turret Slot',
                message=f'{first}\nWhich slot do these steps use?',
                choices=[f'Slot {slot}' for slot in question.choices],
                on_choice=lambda index, q=question: run_reported(
                    lambda: _app_ctx.ctx.session.point_steps_at_turret_slot(
                        protocol, q.objective_id, q.choices[index]
                    ),
                    redraw=ask_next,
                    label='TURRET_SLOT_ANSWER',
                ),
                on_later=ask_next,
            )

        ask_next()

    def get_default_name_for_curr_step(self):
        step = self.get_curr_step()
        return common_utils.build_step_name(common_utils.step_components(step))

    # Save Protocol to File
    def save_protocol(self) -> None:
        """Save: to the file the protocol was loaded from or last saved to; with none, Save As."""
        logger.info('[LVP Main  ] ProtocolSettings.save_protocol()')

        # The click that left a refused edit: saving would write the schedule
        # the person just tried to change.
        if refused_in_this_input():
            gui_logger.protocol_action('SAVE', '')
            return

        protocol = self._protocol
        if protocol.file_path is None:
            gui_logger.protocol_action('SAVE', '')
            from ui.file_dialogs import FileSaveBTN

            FileSaveBTN().choose('saveas_protocol')
            return
        self.save_protocol_as(protocol, str(protocol.file_path))

    def save_protocol_as(self, protocol: Protocol, filepath: str) -> None:
        """Save ``protocol`` to ``filepath``: Save, or the Save As dialog's answer.

        ``protocol`` is the one the dialog was opened for, which a New made
        while it was open may since have replaced; it is saved all the same,
        and the Session decides whether its file is the one the next start
        opens (``ScopeSession.save_protocol``).
        """
        gui_logger.protocol_action('SAVE', filepath)

        def _save():
            _app_ctx.ctx.session.save_protocol(protocol, filepath)

        run_reported(_save, self._show_protocol_file, 'SAVE_PROTOCOL')

    def _show_protocol_file(self) -> None:
        """Name the shown protocol's file on the panel, when it has one.

        A shown protocol with no file leaves the box as it is: empty after a
        New, or the remembered file's name a start-up kept after a refusal,
        the only thing telling the person which protocol to come back to.
        """
        file_path = self._protocol.file_path
        if file_path is not None:
            self.ids['protocol_filename'].text = file_path.name

    #
    # Multiple Exposures
    # ------------------------------
    #
    # # increase exposure count
    # def exposures_down_button(self):
    #     logger.info('[LVP Main  ] ProtocolSettings.exposures_up_button()')
    #     self.exposures = max(self.exposures-1,1)
    #     self.ids['exposures_number_input'].text = str(self.exposures)

    # # increase exposure count
    # def exposures_up_button(self):
    #     logger.info('[LVP Main  ] ProtocolSettings.exposures_up_button()')
    #     self.exposures = self.exposures+1
    #     self.ids['exposures_number_input'].text = str(self.exposures)

    #
    # Edit steps
    # ------------------------------
    #
    def handle_step_ui_input_change(self) -> None:
        obj = self.ids['step_number_input']
        typed = obj.text
        gui_logger.text_input('STEP_NUMBER', typed)
        val = typed_number(typed, int, self.update_step_ui_immediate)
        if val is None:
            gui_logger.text_input('STEP_NUMBER_APPLIED', obj.text)
            return
        # The box shows the current step until the move has landed, as it
        # does after Prev and Next; a number the protocol has no step for is
        # the Session's refusal, shown, and the box is already put back.
        self.update_step_ui()
        self.go_to_step(step_index=val - 1)

    def go_to_step(self, step_index: int):
        # step_index is required so every caller states its target instead of
        # pre-writing curr_step: the navigation module detects a real step
        # change by comparing the target against curr_step, and a caller
        # that writes the store first makes that comparison read itself --
        # the LED preview then never fires. List-bookkeeping writes (load /
        # new / insert / delete keeping the pointer valid) stay with the
        # callers and legitimately compare equal here: protocol edits do
        # not drive the LEDs, user navigation does.
        go_to_step(
            protocol=self._protocol,
            step_index=step_index,
            include_move=True,
        )

    # Goto to Previous Step
    def prev_step(self) -> None:
        gui_logger.button('PREV_STEP')
        logger.info('[LVP Main  ] ProtocolSettings.prev_step()')
        num_steps = self._protocol.num_steps
        if num_steps <= 0:
            self.curr_step = -1
            self.update_step_ui()
            return

        self.update_step_ui()
        self.go_to_step(step_index=max(self.curr_step - 1, 0))

    # Go to Next Step
    def next_step(self) -> None:
        gui_logger.button('NEXT_STEP')
        logger.info('[LVP Main  ] ProtocolSettings.next_step()')
        num_steps = self._protocol.num_steps
        if num_steps <= 0:
            return

        self.update_step_ui()
        self.go_to_step(step_index=min(self.curr_step + 1, num_steps - 1))

    # Delete Current Step of Protocol
    def delete_step(self):
        gui_logger.protocol_action('DELETE_STEP', f'curr_step={self.curr_step}')
        logger.info('[LVP Main  ] ProtocolSettings.delete_step()')
        run_reported(self.delete_step_ex, self._draw_protocol_steps, 'DELETE_STEP')

    def delete_step_ex(self) -> None:
        """Remove the current step and go to the one that takes its place.

        The move is a navigation that belongs only to a list the protocol
        has changed, so it is the last call, never reached on a refusal.
        """
        _app_ctx.ctx.session.delete_step(self._protocol, self.curr_step)

        if self._protocol.num_steps <= 0:
            self.curr_step = -1
        else:
            self.curr_step = max(self.curr_step - 1, 0)

        self.go_to_step(step_index=self.curr_step)

    def modify_step(self):
        logger.info('[LVP Main  ] ProtocolSettings.modify_step()')

        gui_logger.protocol_action('MODIFY_STEP', f'curr_step={self.curr_step}')
        ctx = _app_ctx.ctx
        shown_channel = ctx.session.shown_channel.channel
        name_field = self.ids['step_name_input'].text
        run_reported(
            lambda: self.modify_step_ex(shown_channel, name_field),
            self._draw_protocol_steps,
            'MODIFY_STEP',
        )

    def modify_step_ex(self, active_channel: str, name_field: str) -> None:
        """Change the current step to the shown channel, renamed as the name field says."""
        # A non-blank name field is a user rename; blank keeps the step's
        # existing label and auto/user flag. The rendered Name re-derives
        # from the updated columns inside modify_step, so an auto-named
        # step's channel token tracks a channel change and a user label
        # rides along untouched -- no name branching needed here.
        label = common_utils.resolve_step_rename(name_field)
        name = _app_ctx.ctx.session.update_step(
            self._protocol, self.curr_step, channel=active_channel, label=label
        )
        logger.info(
            "[LVP Main  ] modify_step_ex: channel -> %s; step name -> '%s'",
            self._protocol.step_row(step_index=self.curr_step)['channel'],
            name,
        )

    # add_step
    def insert_step(self, after_current_step: bool = True):
        gui_logger.protocol_action(
            'INSERT_STEP', f'after_current={after_current_step} curr_step={self.curr_step}'
        )
        logger.info('[LVP Main  ] ProtocolSettings.insert_step()')
        run_reported(
            lambda: self.insert_step_ex(after_current_step),
            self._draw_protocol_steps,
            'INSERT_STEP',
        )

    def insert_step_ex(self, after_current_step: bool = True) -> None:
        """Add a step at the current stage position, beside the current step, and go to it.

        Of the steps added, one per acquiring channel, it goes to the one for
        the channel being viewed, so adding changes nothing on screen; when
        that channel acquires nothing, to the first added. With Enable
        Z-Stack ticked each step is added as a stack, and of the viewed
        channel's slices it goes to the one nearest the stage's Z, for the
        same reason.

        The move to the new step is a navigation that belongs only to a step
        the API accepted, so it is the last call, never reached on a refusal.
        """
        if after_current_step:
            after_step_index = self.curr_step
            before_step_index = None
        else:
            after_step_index = None
            before_step_index = self.curr_step

        session = _app_ctx.ctx.session
        added = session.add_step(
            self._protocol,
            before_step_index=before_step_index,
            after_step_index=after_step_index,
            use_zstacking=self.ids['acquire_zstack_id'].active,
        )

        shown = session.shown_channel.channel
        of_shown = [idx for idx in added if self._protocol.step_row(idx)['channel'] == shown]
        if len(of_shown) > 1:
            # A stack's slices: the one nearest where Z stands, so the move to
            # it is the shortest. A choice of which step to show, not a saved
            # position, so it reads the snapshot, which never refuses: the
            # steps are already added, and a refusal now would report a
            # failed add for one that succeeded.
            z = _app_ctx.ctx.scope.motion.axis_positions['Z'].position_um
            if z is not None:
                of_shown.sort(key=lambda idx: abs(self._protocol.step_row(idx)['Z'] - z))
        self.curr_step = of_shown[0] if of_shown else added[0]

        self.go_to_step(step_index=self.curr_step)

    def update_acquire_zstack(self):
        gui_logger.toggle('ACQUIRE_ZSTACK', bool(self.ids['acquire_zstack_id'].active))

    @property
    def saving_disabled(self) -> bool:
        """True when the user ticked "Disable image saving".

        The box is shown only in engineering mode, and only a user tick sets
        it, so its state is the choice; a run passes it on as its
        ``enable_image_saving`` argument, the one REST and the SDK pass.
        """
        return bool(self.ids['protocol_disable_image_saving_id'].active)

    def log_disable_image_saving(self) -> None:
        """Record the disable-image-saving checkbox.

        The control is collapsed to zero height unless a caller opens it, so
        it is reachable only in that configuration -- which is the reason a
        gesture on it is worth a line: a bundle from a run that saved nothing
        otherwise gives no sign the box was ever touched.
        """
        gui_logger.toggle('PROTOCOL_DISABLE_IMAGE_SAVING', self.saving_disabled)

    def get_curr_step(self):
        if self._protocol.num_steps == 0:
            return None

        return self._protocol.step_row(step_index=self.curr_step)

    def draw_protocol_buttons(self) -> None:
        """Show each of the panel's three runs as the engine reports it.

        The only code that styles the Scan, Protocol and Autofocus Scan
        buttons: after each of their own requests, on every run-state edge
        -- including a run's return to idle and the end of its file drain --
        while a finished run's files drain, on a half-second tick for the
        pending count, and while the Full Protocol run is live, on a
        one-second tick for the time to its next scan. Four states, each
        read from the API: running; stopping (a Stop accepted, the teardown
        still going); writing the finished run's files; idle.
        """
        ctx = _app_ctx.ctx
        session = ctx.session
        # A finished run's writes still going, read from the Session at each
        # draw, since the half-second tick redraws the count between edges.
        # A start pressed now is the engine's to refuse; the button that
        # started the run shows the count.
        files = next(
            (item for item in session.live_work.work if item.kind == live_work.WorkKind.RUN_FILES),
            None,
        )

        protocol_live = False
        for trigger, look in _PANEL_RUN_BUTTONS.items():
            button = self.ids[look.button_id]
            run = self._runs_started_here.get(trigger)
            held = session.held_by_other(run)
            setattr(self, look.held_flag, held)
            label = _running_label(run, trigger, look)
            if trigger == 'protocol':
                protocol_live = label is not None
            if label is not None:
                button.state = 'down'
                button.text = label
                if look.running_background is not None:
                    button.background_down = look.running_background
                # A protocol's scans remaining are progress; its stage is running.
                stage = label if label in ('Stopping...', look.running_text) else 'running'
            else:
                button.state = 'normal'
                if files is not None and run is not None and run.progress().is_last_run:
                    stalled = files.stuck_write is not None
                    button.text = (
                        'File writer stalled' if stalled else f'Writing Files... ({files.left})'
                    )
                    stage = button.text if stalled else 'Writing Files...'
                else:
                    button.text = look.idle_text
                    stage = button.text
                if look.idle_background is not None:
                    button.background_down = look.idle_background
            gui_logger.display(
                f'RUN_BUTTON_{trigger.upper()}',
                f'{button.text} held={held}',
                stage=f'{stage} held={held}',
            )

        if files is not None:
            self._drain_tick_trigger()

        if protocol_live and self._countdown_tick is None:
            self._countdown_tick = schedule_ui_interval(
                self._countdown_redraw, 1.0, 'PROTOCOL_COUNTDOWN'
            )
        elif not protocol_live and self._countdown_tick is not None:
            Clock.unschedule(self._countdown_tick)
            self._countdown_tick = None

    def _countdown_redraw(self, dt) -> None:
        """While the Full Protocol run is live, keep the time to its next scan current."""
        self.draw_protocol_buttons()

    def _drain_tick(self, dt) -> None:
        """While a finished run's files drain, keep the count on the button current.

        A stalled writer is the run engine's to report, with its recovery;
        the button only says so.
        """
        self.draw_protocol_buttons()

    def _press_panel_run(
        self,
        trigger: str,
        log_start: typing.Callable[[str], None],
        log_stop: typing.Callable[[], None],
        build_start: typing.Callable[[], typing.Callable[[], None]],
    ) -> None:
        """Start this button's run, or stop the one it started.

        Whether the press means Stop is the engine's answer -- is the run
        this button started still live -- never the toggle's, which Kivy
        has already flipped. The button changes nothing ahead of the
        engine's answer; draw_protocol_buttons shows it. Every refusal is
        the engine's to raise and the boundary's to show, once. The press
        is recorded once, as what it did, after that answer.
        """
        run = self._runs_started_here.get(trigger)
        if run is not None and run.progress().is_live:
            log_stop()
            self._submit_panel_request(trigger, run.stop, ahead_of_queue=True)
            return
        # The click that left a refused edit: starting would run the value
        # the person just tried to change. The toggle Kivy flipped is put back.
        if refused_in_this_input():
            log_start('not started: the press left a refused edit')
            self.draw_protocol_buttons()
            return

        log_start('')
        self._submit_panel_request(trigger, build_start())

    def _submit_panel_request(
        self, trigger: str, call: typing.Callable[[], None], ahead_of_queue: bool = False
    ) -> None:
        # The button is disabled until this request's own redraw, so a
        # second press cannot race the first one to the pool.
        setattr(self, f'{trigger}_pending', True)
        submit_reported(
            call,
            lambda: self._panel_request_done(trigger),
            _PANEL_RUN_BUTTONS[trigger].label,
            ahead_of_queue=ahead_of_queue,
            lane=_app_ctx.ctx.worker_pool,
        )

    def _panel_request_done(self, trigger: str) -> None:
        setattr(self, f'{trigger}_pending', False)
        self.draw_protocol_buttons()

    def debug_func(self):
        pass

    def run_autofocus_scan_from_ui(self):
        self._press_panel_run(
            'autofocus_scan',
            lambda detail: gui_logger.protocol_action('AF_SCAN', detail),
            lambda: gui_logger.protocol_action('ABORT_AF_SCAN'),
            self._autofocus_scan_start,
        )

    def _autofocus_scan_start(self) -> typing.Callable[[], None]:
        """Return the call that starts the autofocus scan of this panel's protocol.

        The scan and the focus it writes into the protocol are
        ProtocolRunner.start_autofocus_all_steps, the one a script or REST
        calls; this panel passes its protocol and its own event handlers.
        """
        ctx = _app_ctx.ctx
        member = ctx.session.protocol_runner
        button = 'autofocus_scan'
        protocol = self._protocol

        def _ended(_ended: RunEnded):
            self.reset_autofocus_ui()
            sync_channel_widgets_from_settings()
            # The scan wrote each step's Z into the panel's protocol before
            # run_ended, so the stage and the step editor show the new focus.
            self._draw_protocol_steps()

        events = RunEvents(
            frame_captured=show_captured_frame,
            scan_started=lambda _started: self._run_scan_pre_callback(),
            scan_ended=lambda _ended: self.draw_protocol_buttons(),
            step_started=lambda started: go_to_step(
                protocol, started.step_index, include_move=False
            ),
            run_ended=_ended,
            on_ui_thread=True,
        )

        def _start():
            self._runs_started_here[button] = member.start_autofocus_all_steps(
                protocol,
                events=events,
            )

        return _start

    def run_scan_from_ui(self):
        self._press_panel_run(
            'scan',
            lambda detail: gui_logger.protocol_action('SCAN', detail),
            lambda: gui_logger.protocol_action('ABORT_SCAN'),
            self._scan_start,
        )

    def _scan_start(self) -> typing.Callable[[], None]:
        ctx = _app_ctx.ctx
        return self._sequenced_capture_start(
            start_run=ctx.session.protocol_runner.start_single_scan,
            button='scan',
            protocol=self._protocol.copy_for_execution(),
            scan_started=lambda _started: self._run_scan_pre_callback(),
            scan_ended=lambda _ended: self.draw_protocol_buttons(),
        )

    def run_protocol_from_ui(self):
        self._press_panel_run(
            'protocol',
            lambda detail: gui_logger.protocol_action('RUN', detail),
            lambda: gui_logger.protocol_action('ABORT_PROTOCOL'),
            self._protocol_start,
        )

    def _protocol_start(self) -> typing.Callable[[], None]:
        ctx = _app_ctx.ctx
        # The run's own copy, taken at the press: the run starts on a worker,
        # so it runs what was shown when pressed; the panel's protocol is the
        # person's, and is not the run's to change.
        protocol = self._protocol.copy_for_execution()

        def _scan_started(_started: ScanStarted):
            self.draw_protocol_buttons()
            self._run_scan_pre_callback()

        return self._sequenced_capture_start(
            start_run=ctx.session.protocol_runner.start_protocol,
            button='protocol',
            protocol=protocol,
            scan_started=_scan_started,
        )

    def reset_autofocus_ui(self, **kwargs):
        settings = _app_ctx.ctx.settings
        ctx = _app_ctx.ctx

        for channel in common_utils.get_channels():
            channel_control = ctx.image_settings.channel_control_lookup(channel=channel)
            channel_control._initializing = True
            try:
                channel_control.ids['autofocus'].state = (
                    'down' if settings[channel]['autofocus'] else 'normal'
                )
            finally:
                channel_control._initializing = False

    def _run_scan_pre_callback(self):
        Clock.schedule_once(lambda dt: self.update_step_ui(), 0)

    def _sequenced_capture_start(
        self,
        start_run: typing.Callable[..., 'Operation'],
        button: str,
        protocol: Protocol,
        *,
        scan_started: typing.Callable[[ScanStarted], object],
        scan_ended: typing.Callable[[ScanEnded], object] | None = None,
    ) -> typing.Callable[[], None]:
        """Read a Scan or Protocol run's inputs from the panel; return the call that starts it.

        Runs on the GUI thread, so every value a widget holds is read here
        and closed over. The call it returns is what the worker pool runs --
        the runner member a script calls, the handle this button's Stop
        names (kept under *button*, the panel's own key), and the save
        folder -- and touches no widget. The run's
        events show the run on the panel: the scan handlers are the
        starter's own, the rest every Scan and Protocol run shares.
        """
        logger.info('[LVP Main  ] ProtocolSettings._sequenced_capture_start()')

        def _ended(_ended: RunEnded):
            self.reset_autofocus_ui()
            restore_display_after_run()

        events = RunEvents(
            frame_captured=show_captured_frame,
            scan_started=scan_started,
            scan_ended=scan_ended,
            step_started=lambda started: go_to_step(
                protocol, started.step_index, include_move=False
            ),
            run_ended=_ended,
            on_ui_thread=True,
        )

        enable_image_saving = not self.saving_disabled

        def _start():
            started = start_run(
                protocol,
                enable_image_saving=enable_image_saving,
                events=events,
            )
            self._runs_started_here[button] = started

        return _start
