# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""Advanced Settings modal.

A single popup that houses power-user / rarely-touched settings (sensor
low-noise toggles, video limits, motion tuning, output options, scope
identity) so the main Microscope Settings panel stays focused on
everyday controls. Each row reads and writes the shared settings store
and applies through the imaging / motion APIs -- this component owns the
rows, rather than the popup being driven from the panel.

The popup is created fresh each time it opens, so ``on_open`` is the load
path: it populates every row from the settings store. There is no
persistent startup-load for these rows.
"""

import typing

from kivy.clock import Clock
from kivy.lang import Builder
from kivy.app import App
from kivy.properties import BooleanProperty, StringProperty
from kivy.uix.popup import Popup

import _lumascope.modules.app_context as _app_ctx
from _lumascope.lib.fans import Fan, FanSpeed
from _lumascope.lvp_logger import logger
from _lumascope.modules import gui_logger
from _lumascope.modules.config_helpers import get_manual_video_max_duration
from _lumascope.modules.settings_paths import LIVE_VIEW_FPS_LIMIT, VIDEO_MAX_FPS_LIMIT
from ui.setting_controls import ADVANCED_SETTINGS
from _lumascope.modules.gui_request import refused_in_this_input, run_reported, submit_reported
from ui.notification_popup import show_confirmation_popup
from ui.ui_helpers import SettingControls, schedule_ui_interval, show_on_slider, typed_number


class AdvancedSettings(Popup, SettingControls):
    """Modal container for the advanced settings rows.

    Opened from a button in the Microscope Settings panel. Rows are grouped
    under Camera / Protocol / General headers; each group is a two-column
    sub-grid inside the vertical ``advanced_sections`` box. The popup
    auto-sizes its height to that box so it grows as settings are added, with
    no scroll bar.
    """

    # Mirror the camera low-noise capabilities so each toggle hides when the
    # camera lacks the node (Pylon Bsl features). Set on open from
    # scope.capabilities; default hidden so a toggle never flashes before the
    # probe result is read.
    conversion_gain_supported = BooleanProperty(False)
    line_noise_reduction_supported = BooleanProperty(False)

    # The acceleration limit applies to the X-Y stage, so the row shows only
    # when an X-Y stage is actually present. Gated on the capabilities probe
    # (the single source of truth for present hardware), not the scope-model
    # config -- the config only says the model can ship with a stage, not that
    # one is connected. Set on open; default hidden so the row never flashes
    # before the capability is read.
    xy_stage_supported = BooleanProperty(False)

    # Mirrors the LED firmware's stim capability so the row hides when the
    # firmware cannot drive stimulation. Set on open from the scope's
    # has_firmware_stim capability; default hidden so the row never flashes
    # before the capability is read.
    stim_supported = BooleanProperty(False)

    # Whether the picker offers a choice of model: not on a scope whose
    # board names its own, which runs as that model at every start. Set on
    # open from the scope's identity, which holds the answer.
    model_choice_offered = BooleanProperty(True)

    # Where the REST server serves, as the application holds it; read on open.
    rest_reach = StringProperty('')

    # The LED board firmware row, filled from the session's offer on open:
    # shown when the session makes one; Update offered
    # unless the offer states a refusal, whose words are then shown;
    # Withdraw offered while an update waits for the next start.
    firmware_offered = BooleanProperty(False)
    firmware_text = StringProperty('')
    firmware_status = StringProperty('')
    firmware_update_offered = BooleanProperty(False)
    firmware_waiting = BooleanProperty(False)
    _firmware_offer = None

    # The fans row: a control for each fan the unit has, as
    # scope.capabilities.fans states them on open; nothing for a unit with
    # none or whose fans are not known. What each shows is the board's own
    # answer to read_fans, read once a second while the modal is open. Named fan_*
    # first, never on_*: Kivy reads an on_ name as an event, and a kv rule
    # bound to such a property is never run again when it changes.
    fan_on_off_fitted = BooleanProperty(False)
    fan_pwm_fitted = BooleanProperty(False)
    fan_on_off_text = StringProperty('')
    fan_pwm_text = StringProperty('')
    fans_text = StringProperty('')

    # The board turns its tachometer's edges into rpm once a second, so a
    # faster read answers the same count, and a slower one trails a fan
    # spinning up after a set.
    _FAN_READ_INTERVAL_S = 1.0
    # The fans' refresh while it runs, the event that cancels it; and
    # whether a read is out, so a slow board never has reads stacked behind it.
    _fan_refresh = None
    _fan_read_out = False

    # True while the modal is open: closed, it needs no redraw, since it
    # fills from the store when it opens.
    shown = False

    setting_controls = ADVANCED_SETTINGS

    def on_open(self):
        """Populate every row from the settings store when the modal opens."""
        self.shown = True
        self.show_settings()
        self._start_fan_refresh()

    def on_dismiss(self):
        self.shown = False
        self._stop_fan_refresh()

    def show_settings(self):
        """Show every row's stored setting: on open, and on a change to one while open."""
        ctx = _app_ctx.ctx
        settings = ctx.settings

        self.rest_reach = App.get_running_app().rest.line

        caps = ctx.lumaview.scope.capabilities
        # Shown unless the camera lacks it: a None (its probe failed at
        # bring-up) is offered, and a press asks the API, which probes live.
        self.conversion_gain_supported = caps.camera_supports_high_conversion_gain is not False
        self.line_noise_reduction_supported = caps.camera_supports_line_noise_reduction is not False
        self.xy_stage_supported = caps.has_xy_stage
        self._show_camera_modes()

        for slider_id in self._FPS_LIMITS:
            self._show_fps_limit(slider_id)
        self._show_capture_shown()
        self.ids['video_max_duration_input'].text = str(get_manual_video_max_duration(settings))
        self.show_controls()

        # Setting the slider value drives the text via the kv binding
        # (text: format(acceleration_pct_slider.value)).
        show_on_slider(
            self.ids['acceleration_pct_slider'], settings['motion']['acceleration_max_pct']
        )

        # Populate the dropdown values BEFORE setting the text. The spinner
        # keeps text_autoupdate at its default (False); were it True,
        # reassigning .values would reset .text to the alphabetically-first
        # entry.
        self.load_scopes()
        self._show_scope_model()

        self.stim_supported = _app_ctx.ctx.scope.capabilities.has_firmware_stim

        run_reported(self._show_firmware_offer, None, 'FIRMWARE_OFFER')

        # None, the fans not known, draws no control: the bring-up already
        # told why, and every fan member would refuse it.
        fitted = caps.fans or ()
        self.fan_on_off_fitted = Fan.ON_OFF in fitted
        self.fan_pwm_fitted = Fan.PWM in fitted

    # The on/off fan's speeds as the row's picker names them.
    _FAN_SPEED_WORDS: typing.ClassVar[dict[FanSpeed, str]] = {
        FanSpeed.HIGH: 'High',
        FanSpeed.LOW: 'Low',
        FanSpeed.OFF: 'Off',
    }

    def _start_fan_refresh(self) -> None:
        """Read the fans now, and once a second after while the modal is shown.

        On open and as each set's redraw, so a set is shown at once. Nothing
        when the modal is closed or the unit has no fan: a set's redraw that
        lands after the modal closed starts nothing. One schedule however
        often it is called.
        """
        if not self.shown or not (self.fan_on_off_fitted or self.fan_pwm_fitted):
            return
        if self._fan_refresh is None:
            self._fan_refresh = schedule_ui_interval(
                self._read_fans, self._FAN_READ_INTERVAL_S, 'FAN_READ'
            )
        self._read_fans()

    def _stop_fan_refresh(self) -> None:
        if self._fan_refresh is not None:
            Clock.unschedule(self._fan_refresh)
            self._fan_refresh = None

    def _read_fans(self, _dt: float = 0) -> None:
        """Ask the board how its fans are driven, then show its answer.

        On the diagnostics executor, never the motion lane, which a home or a
        run holds: read_fans answers off the lane, and the GUI thread does not
        wait on the serial exchange. No person asked for it, so a failed read
        is reported unasked; it ends the refresh, which a set or the next
        open starts again.
        """
        if self._fan_read_out:
            return
        self._fan_read_out = True
        ctx = _app_ctx.ctx
        motion = ctx.scope.motion
        read = {}
        submit_reported(
            lambda: read.update(state=motion.read_fans()),
            lambda: self._fans_read(read.get('state')),
            'FAN_READ',
            lane=ctx.session.executor_bundle.diagnostics_executor,
            unasked=True,
        )

    def _fans_read(self, state) -> None:
        """A read has come back: shown while the modal is, and a failed one ends the refresh."""
        self._fan_read_out = False
        if not self.shown:
            return
        self._show_fans(state)
        if state is None:
            self._stop_fan_refresh()

    def _show_fans(self, state) -> None:
        """Show the fans as the board stated them; '--' where the read failed, whose
        failure was reported."""
        if state is None:
            self.fan_on_off_text = '--'
            self.fan_pwm_text = '--'
            self.fans_text = 'The fans cool the electronics.'
            return
        if state.on_off_fan is not None:
            self.fan_on_off_text = self._FAN_SPEED_WORDS[state.on_off_fan]
        if state.pwm_fan_pct is not None:
            self.fan_pwm_text = str(state.pwm_fan_pct)
            show_on_slider(self.ids['pwm_fan_slider'], state.pwm_fan_pct)
        self.fans_text = (
            f'The fans cool the electronics. Tachometer: {self._tachometer_words(state)}'
        )

    @staticmethod
    def _tachometer_words(state) -> str:
        """The count as far as the line can say it: with both fans fitted their
        pulses merge, so only whether pulses arrive is shown, never a speed."""
        if not state.tachometer_rpm:
            return 'no pulses'
        if _app_ctx.ctx.scope.capabilities.tachometer_shared:
            return 'pulses arriving (both fans share its line, so no speed is shown)'
        return f'{state.tachometer_rpm} rpm'

    def pick_on_off_fan(self, word: str) -> None:
        """Set the on/off fan to the speed picked; the row then shows what the board states."""
        ctx = _app_ctx.ctx
        motion = ctx.scope.motion
        speed = next(s for s, shown in self._FAN_SPEED_WORDS.items() if shown == word)
        submit_reported(
            lambda: motion.set_on_off_fan(speed),
            self._start_fan_refresh,
            'ON_OFF_FAN',
            lane=ctx.motion_executor,
        )

    def pwm_fan_slider(self) -> None:
        """Set the PWM fan to the percent the slider was released at."""
        ctx = _app_ctx.ctx
        motion = ctx.scope.motion
        pct = int(self.ids['pwm_fan_slider'].value)
        gui_logger.slider('PWM_FAN_PCT', pct)
        submit_reported(
            lambda: motion.set_pwm_fan_pct(pct),
            self._start_fan_refresh,
            'PWM_FAN_PCT',
            lane=ctx.motion_executor,
        )

    def _show_firmware_offer(self) -> None:
        """Show what an update of the LED board would install, as the session offers it.

        The row is shown only once an offer is read: a scope the session
        offers nothing has no row, and an offer that raised leaves none.
        """
        self.firmware_offered = False
        self._firmware_offer = None
        self.firmware_update_offered = False
        self.firmware_waiting = False
        self.firmware_text = 'LED Board Firmware'
        self.firmware_status = ''
        offer = _app_ctx.ctx.session.firmware_offer('led')
        if offer is None:
            return
        self.firmware_offered = True
        self._firmware_offer = offer
        self.firmware_text = (
            f'LED Board Firmware: {offer.installed or "no firmware running"}; '
            f'this LumaViewPro carries {offer.package_build}'
        )
        self.firmware_update_offered = offer.refusal is None
        self.firmware_waiting = offer.waiting is not None
        if offer.refusal is not None:
            self.firmware_status = str(offer.refusal)
        elif offer.waiting is not None:
            self.firmware_status = (
                f'Build {offer.waiting.build} installs when LumaViewPro next starts.'
            )

    def ask_firmware_update(self) -> None:
        """Ask the person to confirm the LED board's update, naming the LumaViewPro it will need."""
        gui_logger.button('FIRMWARE_UPDATE')
        offer = self._firmware_offer
        show_confirmation_popup(
            title='Update LED Board Firmware',
            message=(
                f'LumaViewPro installs LED board firmware build {offer.package_build} '
                'when it next starts. The board then needs LumaViewPro '
                f'{offer.needs_lvp} or newer.\n\n'
                'LumaViewPro now closes and starts again to install it.'
            ),
            confirm_text='Update and Restart',
            cancel_text='Cancel',
            on_confirm=lambda: self._request_firmware_update(offer.needs_lvp),
        )

    def _request_firmware_update(self, needs_lvp: str) -> None:
        """Record the update the person confirmed, then close and start again to install it."""
        ctx = _app_ctx.ctx
        run_reported(
            lambda: ctx.session.request_firmware_update('led', confirmed_needs_lvp=needs_lvp),
            self._show_firmware_offer,
            'FIRMWARE_UPDATE',
        )
        if refused_in_this_input():
            return
        self.dismiss()
        App.get_running_app().close_to_update()

    def withdraw_firmware_update(self) -> None:
        """Withdraw the update waiting for the next start."""
        gui_logger.button('FIRMWARE_WITHDRAW')
        run_reported(
            _app_ctx.ctx.session.withdraw_firmware_update,
            self._show_firmware_offer,
            'FIRMWARE_WITHDRAW',
        )

    def _show_camera_modes(self):
        """Show the stored conversion gain and line-noise filter, where the camera has them."""
        camera_settings = _app_ctx.ctx.settings['camera']
        self.ids['high_conversion_gain'].active = bool(
            self.conversion_gain_supported and camera_settings['high_conversion_gain']
        )
        self.ids['line_noise_reduction'].active = bool(
            self.line_noise_reduction_supported and camera_settings['line_noise_reduction']
        )

    def update_high_conversion_gain(self):
        ctx = _app_ctx.ctx
        state = self.ids['high_conversion_gain'].active
        gui_logger.select('HIGH_CONVERSION_GAIN', state)
        camera = ctx.scope.camera
        submit_reported(
            lambda: camera.set_high_conversion_gain(state),
            self._show_camera_modes,
            'HIGH_CONVERSION_GAIN',
            lane=ctx.camera_executor,
        )

    def update_line_noise_reduction(self):
        ctx = _app_ctx.ctx
        state = self.ids['line_noise_reduction'].active
        gui_logger.select('LINE_NOISE_REDUCTION', state)
        camera = ctx.scope.camera
        submit_reported(
            lambda: camera.set_line_noise_reduction(state),
            self._show_camera_modes,
            'LINE_NOISE_REDUCTION',
            lane=ctx.camera_executor,
        )

    # The two rate caps, by slider: the setting each writes and the highest cap
    # it offers. The slider's top position, one past that cap, is no cap,
    # stored as 0.
    _FPS_LIMITS: typing.ClassVar[dict[str, tuple[str, int]]] = {
        'recording_max_fps_slider': ('video.max_fps', VIDEO_MAX_FPS_LIMIT),
        'display_max_fps_slider': ('live_view_fps', LIVE_VIEW_FPS_LIMIT),
    }

    def recording_max_fps_slider(self):
        # Caps the frames a recording keeps, manual or a protocol's video
        # step; the camera itself runs free.
        value = self._fps_limit_released('recording_max_fps_slider')
        gui_logger.slider('RECORDING_MAX_FPS', value)
        self._store_fps_limit('recording_max_fps_slider', value, 'RECORDING_MAX_FPS')

    def display_max_fps_slider(self):
        # Caps only how often the live view redraws; the running display
        # follows the store (ui/listener_bridge.py).
        value = self._fps_limit_released('display_max_fps_slider')
        gui_logger.slider('DISPLAY_MAX_FPS', value)
        self._store_fps_limit('display_max_fps_slider', value, 'DISPLAY_MAX_FPS')

    def _fps_limit_released(self, slider_id: str) -> int:
        """The cap a rate-cap slider was released at: 0 at the top position."""
        _path, limit = self._FPS_LIMITS[slider_id]
        value = int(self.ids[slider_id].value)
        return 0 if value > limit else value

    def _store_fps_limit(self, slider_id: str, value: int, label: str) -> None:
        """Hand a rate cap to the settings writer; the slider then shows what is stored."""
        ctx = _app_ctx.ctx
        path, _limit = self._FPS_LIMITS[slider_id]
        run_reported(
            lambda: ctx.set_setting(path, value),
            lambda: self._show_fps_limit(slider_id),
            label,
        )

    def _show_fps_limit(self, slider_id: str) -> None:
        path, limit = self._FPS_LIMITS[slider_id]
        stored = _app_ctx.ctx.session.setting(path)
        show_on_slider(self.ids[slider_id], limit + 1 if stored == 0 else stored)

    def capture_shown_slider(self):
        # How long a still or a composite stays on screen once taken, before
        # live view comes back by itself.
        ctx = _app_ctx.ctx
        value = int(self.ids['capture_shown_slider'].value)
        gui_logger.slider('CAPTURE_SHOWN_S', value)
        run_reported(
            lambda: ctx.set_setting('capture_shown_s', value),
            self._show_capture_shown,
            'CAPTURE_SHOWN_S',
        )

    def _show_capture_shown(self) -> None:
        stored = _app_ctx.ctx.session.setting('capture_shown_s')
        show_on_slider(self.ids['capture_shown_slider'], stored)

    def update_video_max_duration(self):
        # Bounds the recording's frame budget (fps * duration); the
        # record start's disk floor check guards feasibility.
        widget = self.ids['video_max_duration_input']
        gui_logger.text_input('VIDEO_MAX_DURATION_S', widget.text)
        if self._commit_video_limit(
            widget,
            'video.max_duration_s',
            get_manual_video_max_duration,
            'VIDEO_MAX_DURATION_S',
        ):
            gui_logger.text_input('VIDEO_MAX_DURATION_S_APPLIED', widget.text)

    @staticmethod
    def _commit_video_limit(widget, path: str, stored, label: str) -> bool:
        """Hand a typed video limit to the settings writer; True when the box went back.

        The writer owns the limit's range and refuses a value outside it; the
        box then shows what is stored. A refused or unparseable entry is still
        a user action, and the box going back would otherwise leave no trace
        of it, so the caller records what the box shows as well as what was
        typed. Assigning .text does not dispatch the focus event the handlers
        are bound to, so the redraw cannot come back as a record.
        """
        ctx = _app_ctx.ctx
        typed = widget.text

        def show_stored():
            widget.text = str(stored(ctx.settings))

        value = typed_number(typed, int, show_stored)
        if value is not None:
            run_reported(lambda: ctx.set_setting(path, value), show_stored, label)
        return widget.text != typed

    def load_scopes(self):
        # The scope's own model catalogue, read once at its construction.
        self.ids['scope_spinner'].values = [
            model.id for model in _app_ctx.ctx.session.scope.all_scope_models
        ]

    def select_scope(self, model: str) -> None:
        """Save the model a person picked; the picker shows what the session then holds."""
        ctx = _app_ctx.ctx
        run_reported(
            lambda: ctx.session.select_model(model),
            self._show_saved_model,
            'SCOPE',
        )

    def _show_scope_model(self) -> None:
        """Show the board's model on a scope whose board names it, else the saved one."""
        ctx = _app_ctx.ctx
        identity = ctx.session.scope.channel_identity
        self.model_choice_offered = not identity.model_named_by_board
        self.ids['scope_spinner'].text = (
            identity.model if identity.model_named_by_board else ctx.session.selected_model
        )

    def _show_saved_model(self) -> None:
        """Show the model after a pick; the session says when it waits for the next start."""
        self._show_scope_model()
        _app_ctx.ctx.motion_settings.ids['microscope_settings_id'].show_scope_model()

    def acceleration_pct_slider(self):
        acc_val = self.ids['acceleration_pct_slider'].value
        gui_logger.slider('ACCELERATION', acc_val)
        self.set_acceleration_limit_pct(limit_pct=acc_val)

    def acceleration_pct_text(self):
        typed = self.ids['acceleration_pct_text'].text
        # Before the parse: the twin slider emits SLIDER ACCELERATION, so
        # without a line of its own a typed limit showed up in the bundle as
        # a limit that changed with nothing saying a user set it.
        gui_logger.text_input('ACCELERATION', typed)
        acc_val = typed_number(typed, int, self._show_acceleration_limit)
        if acc_val is None:
            gui_logger.text_input('ACCELERATION_APPLIED', self.ids['acceleration_pct_text'].text)
            return
        # As typed: the motion API owns the range and refuses outside it; the
        # redraw then shows the limit that is stored.
        self.set_acceleration_limit_pct(limit_pct=acc_val)

    def _show_acceleration_limit(self):
        """Show the box the limit its slider holds, as its kv binding does."""
        self.ids['acceleration_pct_text'].text = format(self.ids['acceleration_pct_slider'].value)

    def _show_stored_acceleration_limit(self):
        """Show the slider and the box the stored limit, taken or refused.

        The box is set as well as the slider: a refused entry leaves the
        slider where it was, so its kv binding would not fire and the box
        would keep the number the API refused.
        """
        self.ids['acceleration_pct_slider'].value = _app_ctx.ctx.settings['motion'][
            'acceleration_max_pct'
        ]
        self._show_acceleration_limit()

    _ACCELERATION_DEBOUNCE_S = 0.10
    _acceleration_dispatch_trigger = None
    _pending_acceleration_pct = None

    def set_acceleration_limit_pct(self, limit_pct):
        """Hand the acceleration limit to the Session, which commands the motors and stores it.

        The motor serial write goes through ``motion_executor`` instead of running
        synchronously on MainThread. The slider's ``on_value`` event can fire at
        up to 60 Hz on a smooth drag -- without the executor route, every tick
        blocks the UI on a serial write.

        The 100 ms ``Clock.create_trigger`` debounce coalesces rapid slider
        ticks into one motor write per debounce window. Final settle of the
        slider always lands on the last value the user picked.
        """
        # Stash the most recent value; the trigger reads it when it fires.
        self._pending_acceleration_pct = int(limit_pct)
        if self._acceleration_dispatch_trigger is None:
            self._acceleration_dispatch_trigger = Clock.create_trigger(
                lambda dt: self._dispatch_acceleration_to_motor(),
                self._ACCELERATION_DEBOUNCE_S,
            )
        self._acceleration_dispatch_trigger()

    def _dispatch_acceleration_to_motor(self):
        """Send the most-recent acceleration value to the motor on the motion lane.

        Reads ``self._pending_acceleration_pct`` (latest stash from
        ``set_acceleration_limit_pct``) and submits the Session member on the motion
        lane. If the slider moved again while the trigger was
        pending, only the latest value reaches the motor -- no queued command
        burst.
        """
        ctx = _app_ctx.ctx
        if ctx is None or self._pending_acceleration_pct is None:
            return
        limit_pct = self._pending_acceleration_pct
        session = ctx.session
        submit_reported(
            lambda: session.set_acceleration_limit_pct(limit_pct),
            self._show_stored_acceleration_limit,
            'ACCELERATION_LIMIT',
            lane=ctx.motion_executor,
        )

    def close(self):
        logger.debug('[Advanced ] AdvancedSettings closed')
        self.dismiss()


kv = Builder.load_string(
    """
#:import build_file _lumascope.lib.build_files.build_file
#:import LIVE_VIEW_FPS_LIMIT _lumascope.modules.settings_paths.LIVE_VIEW_FPS_LIMIT
#:import CAPTURE_SHOWN_S_RANGE _lumascope.modules.settings_paths.CAPTURE_SHOWN_S_RANGE
#:import VIDEO_MAX_FPS_LIMIT _lumascope.modules.settings_paths.VIDEO_MAX_FPS_LIMIT
#:import PWM_PERCENT_RANGE _lumascope.lib.fans.PWM_PERCENT_RANGE
#:import ACCELERATION_PCT_MIN _lumascope.modules.lumascope_api._constants.ACCELERATION_PCT_MIN
#:import ACCELERATION_PCT_MAX _lumascope.modules.lumascope_api._constants.ACCELERATION_PCT_MAX

<SectionHeader@Label>:
    font_size: '13sp'
    bold: True
    color: 0.55, 0.78, 1, 1
    halign: 'left'
    valign: 'bottom'
    text_size: self.width, None
    size_hint_y: None
    height: '24dp'
    padding: dp(4), 0

<AdvancedSettings>:
    size_hint_x: .35
    size_hint_y: None
    height: advanced_sections.minimum_height + dp(108)
    auto_dismiss: True
    title: 'Advanced Settings'

    BoxLayout:
        orientation: 'vertical'
        spacing: dp(6)

        # Sectioned settings: a vertical stack of Camera / Protocol / General
        # groups, each a full-width header over its own two-column sub-grid (no
        # full-width controls inside a grid -- Kivy GridLayout has no colspan,
        # so the header lives outside the grid). No ScrollView: the bars read as
        # nearly invisible in this theme, so the popup just grows with content.
        # Within a sub-grid, like-gated rows are kept in the same grid row so a
        # hidden pair collapses its whole row cleanly (Camera: the two
        # camera-gated toggles; Protocol: the two stage-gated rows).
        BoxLayout:
            id: advanced_sections
            orientation: 'vertical'
            size_hint_y: None
            height: self.minimum_height
            spacing: dp(4)

            SectionHeader:
                text: 'General'
            GridLayout:
                cols: 2
                size_hint_y: None
                height: self.minimum_height
                padding: dp(6), dp(2)
                spacing: dp(16), dp(6)

                BoxLayout:
                    orientation: 'horizontal'
                    size_hint_y: None
                    height: '30dp'
                    Label:
                        text: 'Lumascope Model'
                        tooltip_text: 'This microscope reports its own model' if not root.model_choice_offered else 'The model of a microscope that does not report its own;\\nit takes effect at its next start'
                        size_hint_x: None
                        width: '110dp'
                        font_size: '12sp'
                    PickSpinner:
                        id: scope_spinner
                        disabled: app.lock.run_lockout or not root.model_choice_offered
                        sync_height: True
                        text: 'Select'
                        font_size: '12sp'
                        option_cls: 'SpinnerOption0'
                        on_release: root.load_scopes()
                        log_name: 'SCOPE'
                        on_pick: root.select_scope(args[1])

                BoxLayout:
                    orientation: 'horizontal'
                    size_hint_y: None
                    height: '30dp' if root.xy_stage_supported else 0
                    opacity: 1 if root.xy_stage_supported else 0
                    disabled: not root.xy_stage_supported
                    Label:
                        id: acceleration_pct_label
                        text: 'Acceleration Max (%)'
                        tooltip_text: 'Maximum acceleration percentage for X-Y stage'
                        halign: 'left'
                        valign: 'middle'
                        text_size: self.size
                        font_size: '12sp'
                    ModSlider:
                        id: acceleration_pct_slider
                        disabled: app.lock.run_lockout
                        min: ACCELERATION_PCT_MIN
                        max: ACCELERATION_PCT_MAX
                        value: 100
                        step: 1
                        cursor_size: '20dp','20dp'
                        cursor_image: build_file('data/icons/slider_cursor.png')
                        value_track: True
                        value_track_width: dp(5)
                        on_release: root.acceleration_pct_slider()
                    CommitInput:
                        id: acceleration_pct_text
                        disabled: app.lock.run_lockout
                        size_hint_x: None
                        width: '40dp'
                        multiline: False
                        font_size: '12sp'
                        padding: ['4dp', (self.height-self.line_height)/2]
                        halign: 'right'
                        input_filter: 'int'
                        text: format(acceleration_pct_slider.value)
                        on_commit: root.acceleration_pct_text()

                BoxLayout:
                    orientation: 'horizontal'
                    size_hint_y: None
                    height: '30dp'
                    Label:
                        text: 'Restore Focus and Objective After Home'
                        tooltip_text: 'After a home, turn the turret back to its objective\\nand return the focus to where it was.\\nOff: the focus stays at the bottom and the turret on position 1.'
                        halign: 'left'
                        valign: 'middle'
                        text_size: self.size
                        font_size: '12sp'
                    CheckBox:
                        id: restore_after_home_id
                        disabled: app.lock.run_lockout
                        size_hint_x: None
                        width: '25dp'
                        active: False
                        on_release: root.toggle_control('restore_after_home_id')

                # Hidden when firmware lacks stim. The toggle's OWN height
                # collapses with the row, so the invisible button cannot overlap
                # a neighbor and, as a disabled ButtonBehavior, swallow that
                # neighbor's click.
                BoxLayout:
                    id: stim_settings_box
                    orientation: 'horizontal'
                    size_hint_y: None
                    height: '30dp' if root.stim_supported else 0
                    opacity: 1 if root.stim_supported else 0
                    disabled: not root.stim_supported
                    Label:
                        font_size: '12sp'
                        text: 'Stimulation Settings'
                        tooltip_text: 'Enable stimulation features globally'
                        halign: 'left'
                        valign: 'middle'
                        text_size: self.size
                    ToggleButton:
                        id: stimulation_settings_btn
                        disabled: app.lock.run_lockout
                        size_hint: None, None
                        tooltip_text: 'Enable stimulation features globally'
                        width: '45dp'
                        height: '30dp' if root.stim_supported else 0
                        border: 0, 0, 0, 0
                        valign: 'middle'
                        background_normal: build_file('data/icons/ToggleL.png')
                        background_down: build_file('data/icons/ToggleRW.png')
                        on_release: root.toggle_control('stimulation_settings_btn')
                        state: 'normal'

            # Full width, outside the two-column grid: an address and its
            # guard need the room.
            Label:
                id: rest_reach_id
                text: 'REST server: ' + root.rest_reach
                tooltip_text: 'Set by rest_api in the settings file, with LumaViewPro closed'
                font_size: '12sp'
                halign: 'left'
                valign: 'middle'
                text_size: self.size
                size_hint_y: None
                height: '24dp'
                padding: dp(10), 0

            # Full width as well: the offer and a refusal's words need the
            # room. Collapsed while the session makes no offer, its buttons
            # with it, so an invisible button cannot take a neighbor's click.
            BoxLayout:
                id: firmware_box
                orientation: 'vertical'
                size_hint_y: None
                height: (dp(30) + (dp(36) if root.firmware_status else 0)) if root.firmware_offered else 0
                opacity: 1 if root.firmware_offered else 0
                disabled: not root.firmware_offered
                padding: dp(10), 0
                BoxLayout:
                    orientation: 'horizontal'
                    size_hint_y: None
                    height: '30dp' if root.firmware_offered else 0
                    spacing: dp(6)
                    Label:
                        text: root.firmware_text
                        tooltip_text: 'The firmware the LED board stated when the scope came up,\\nand the firmware this LumaViewPro installs on it'
                        font_size: '12sp'
                        halign: 'left'
                        valign: 'middle'
                        text_size: self.size
                    Button:
                        id: firmware_update_btn
                        text: 'Update'
                        font_size: '12sp'
                        size_hint_x: None
                        width: '70dp'
                        disabled: not root.firmware_update_offered
                        on_release: root.ask_firmware_update()
                    Button:
                        id: firmware_withdraw_btn
                        text: 'Withdraw'
                        font_size: '12sp'
                        size_hint_x: None
                        width: '70dp' if root.firmware_waiting else 0
                        opacity: 1 if root.firmware_waiting else 0
                        disabled: not root.firmware_waiting
                        on_release: root.withdraw_firmware_update()
                Label:
                    text: root.firmware_status
                    font_size: '11sp'
                    halign: 'left'
                    valign: 'top'
                    text_size: self.width, None
                    size_hint_y: None
                    height: '36dp' if root.firmware_status and root.firmware_offered else 0

            # Full width, below the LED board's: a row for each fan the unit
            # has. Each row collapses with its control when the unit lacks
            # that fan, and the box when it has neither, so an invisible
            # control cannot take a neighbor's click.
            BoxLayout:
                id: fan_box
                orientation: 'vertical'
                size_hint_y: None
                height: self.minimum_height
                padding: dp(10), 0
                BoxLayout:
                    orientation: 'horizontal'
                    size_hint_y: None
                    height: '30dp' if root.fan_on_off_fitted else 0
                    opacity: 1 if root.fan_on_off_fitted else 0
                    disabled: not root.fan_on_off_fitted
                    spacing: dp(6)
                    Label:
                        text: 'Fan'
                        tooltip_text: 'The on/off fan, as the board drives it now.\\nThe setting is kept and set again at each start.'
                        font_size: '12sp'
                        halign: 'left'
                        valign: 'middle'
                        text_size: self.size
                    PickSpinner:
                        id: on_off_fan_spinner
                        disabled: app.lock.run_lockout or not root.fan_on_off_fitted
                        sync_height: True
                        size_hint_x: None
                        width: '100dp'
                        text: root.fan_on_off_text
                        values: list(root._FAN_SPEED_WORDS.values())
                        font_size: '12sp'
                        option_cls: 'SpinnerOption0'
                        log_name: 'ON_OFF_FAN'
                        on_pick: root.pick_on_off_fan(args[1])
                BoxLayout:
                    orientation: 'horizontal'
                    size_hint_y: None
                    height: '30dp' if root.fan_pwm_fitted else 0
                    opacity: 1 if root.fan_pwm_fitted else 0
                    disabled: not root.fan_pwm_fitted
                    spacing: dp(6)
                    Label:
                        text: 'PWM Fan (%)'
                        tooltip_text: 'The PWM fan, as the board drives it now.\\nThe setting is kept and set again at each start.'
                        size_hint_x: None
                        width: '80dp'
                        font_size: '12sp'
                        halign: 'left'
                        valign: 'middle'
                        text_size: self.size
                    ModSlider:
                        id: pwm_fan_slider
                        disabled: app.lock.run_lockout or not root.fan_pwm_fitted
                        min: PWM_PERCENT_RANGE[0]
                        max: PWM_PERCENT_RANGE[1]
                        value: PWM_PERCENT_RANGE[1]
                        step: 1
                        cursor_size: '20dp','20dp'
                        cursor_image: build_file('data/icons/slider_cursor.png')
                        value_track: True
                        value_track_width: dp(5)
                        on_release: root.pwm_fan_slider()
                    TextInput:
                        size_hint_x: None
                        width: '40dp'
                        multiline: False
                        font_size: '12sp'
                        padding: ['4dp', (self.height-self.line_height)/2]
                        halign: 'right'
                        text: root.fan_pwm_text
                        readonly: True
                Label:
                    text: root.fans_text
                    font_size: '11sp'
                    halign: 'left'
                    valign: 'top'
                    text_size: self.width, None
                    size_hint_y: None
                    height: '24dp' if root.fan_on_off_fitted or root.fan_pwm_fitted else 0
                    opacity: 1 if root.fan_on_off_fitted or root.fan_pwm_fitted else 0

            SectionHeader:
                text: 'Camera'
            GridLayout:
                cols: 2
                size_hint_y: None
                height: self.minimum_height
                padding: dp(6), dp(2)
                spacing: dp(16), dp(6)

                BoxLayout:
                    orientation: 'horizontal'
                    size_hint_y: None
                    height: '30dp' if root.conversion_gain_supported else 0
                    opacity: 1 if root.conversion_gain_supported else 0
                    disabled: not root.conversion_gain_supported
                    Label:
                        font_size: '12sp'
                        text: 'High Conversion Gain'
                        tooltip_text: 'Sensor low-noise mode: lower read noise for dim/fluorescence imaging,\\nat the cost of dynamic range'
                        halign: 'left'
                        valign: 'middle'
                        text_size: self.size
                    CheckBox:
                        id: high_conversion_gain
                        disabled: app.lock.run_lockout
                        size_hint_x: None
                        width: '25dp'
                        active: False
                        on_release: root.update_high_conversion_gain()

                BoxLayout:
                    orientation: 'horizontal'
                    size_hint_y: None
                    height: '30dp' if root.line_noise_reduction_supported else 0
                    opacity: 1 if root.line_noise_reduction_supported else 0
                    disabled: not root.line_noise_reduction_supported
                    Label:
                        font_size: '12sp'
                        text: 'Line Noise Reduction'
                        tooltip_text: 'Camera filter that smooths horizontal stripe artifacts in the sensor readout'
                        halign: 'left'
                        valign: 'middle'
                        text_size: self.size
                    CheckBox:
                        id: line_noise_reduction
                        disabled: app.lock.run_lockout
                        size_hint_x: None
                        width: '25dp'
                        active: False
                        on_release: root.update_line_noise_reduction()

                BoxLayout:
                    orientation: 'horizontal'
                    size_hint_y: None
                    height: '30dp'
                    Label:
                        text: 'Recording max FPS'
                        tooltip_text: 'Most frames per second a recording keeps: manual recordings\\nand protocol video steps. Max keeps every frame the camera\\ndelivers. The camera and the live view are not slowed.'
                        halign: 'left'
                        valign: 'middle'
                        text_size: self.size
                        font_size: '12sp'
                    ModSlider:
                        id: recording_max_fps_slider
                        disabled: app.lock.run_lockout
                        min: 1
                        max: VIDEO_MAX_FPS_LIMIT + 1
                        value: VIDEO_MAX_FPS_LIMIT + 1
                        step: 1
                        cursor_size: '20dp','20dp'
                        cursor_image: build_file('data/icons/slider_cursor.png')
                        value_track: True
                        value_track_width: dp(5)
                        on_release: root.recording_max_fps_slider()
                    TextInput:
                        size_hint_x: None
                        width: '40dp'
                        multiline: False
                        font_size: '12sp'
                        padding: ['4dp', (self.height-self.line_height)/2]
                        halign: 'right'
                        text: 'Max' if recording_max_fps_slider.value > VIDEO_MAX_FPS_LIMIT else format(int(recording_max_fps_slider.value))
                        readonly: True

                BoxLayout:
                    orientation: 'horizontal'
                    size_hint_y: None
                    height: '30dp'
                    Label:
                        text: 'Video Time Limit (s)'
                        tooltip_text: 'Global maximum video length, in seconds.\\nManual recording auto-stops at this limit (press Record\\nagain to stop sooner).'
                        halign: 'left'
                        valign: 'middle'
                        text_size: self.size
                        font_size: '12sp'
                    CommitInput:
                        id: video_max_duration_input
                        disabled: app.lock.run_lockout
                        size_hint_x: None
                        width: '45dp'
                        multiline: False
                        font_size: '12sp'
                        padding: ['4dp', (self.height-self.line_height)/2]
                        halign: 'right'
                        input_filter: 'int'
                        text: '30'
                        on_commit: root.update_video_max_duration()

                BoxLayout:
                    orientation: 'horizontal'
                    size_hint_y: None
                    height: '30dp'
                    Label:
                        text: 'Display max FPS'
                        tooltip_text: 'Most frames per second the live view draws. Lower uses less CPU.\\nRecordings and captures are not affected.'
                        halign: 'left'
                        valign: 'middle'
                        text_size: self.size
                        font_size: '12sp'
                    ModSlider:
                        id: display_max_fps_slider
                        disabled: app.lock.run_lockout
                        min: 1
                        max: LIVE_VIEW_FPS_LIMIT + 1
                        value: LIVE_VIEW_FPS_LIMIT + 1
                        step: 1
                        cursor_size: '20dp','20dp'
                        cursor_image: build_file('data/icons/slider_cursor.png')
                        value_track: True
                        value_track_width: dp(5)
                        on_release: root.display_max_fps_slider()
                    TextInput:
                        size_hint_x: None
                        width: '40dp'
                        multiline: False
                        font_size: '12sp'
                        padding: ['4dp', (self.height-self.line_height)/2]
                        halign: 'right'
                        text: 'Max' if display_max_fps_slider.value > LIVE_VIEW_FPS_LIMIT else format(int(display_max_fps_slider.value))
                        readonly: True

                BoxLayout:
                    orientation: 'horizontal'
                    size_hint_y: None
                    height: '30dp'
                    Label:
                        text: 'Capture shown (s)'
                        tooltip_text: 'Seconds a captured still or composite stays on screen\\nbefore live view comes back.'
                        halign: 'left'
                        valign: 'middle'
                        text_size: self.size
                        font_size: '12sp'
                    ModSlider:
                        id: capture_shown_slider
                        disabled: app.lock.run_lockout
                        min: CAPTURE_SHOWN_S_RANGE[0]
                        max: CAPTURE_SHOWN_S_RANGE[1]
                        value: 2
                        step: 1
                        cursor_size: '20dp','20dp'
                        cursor_image: build_file('data/icons/slider_cursor.png')
                        value_track: True
                        value_track_width: dp(5)
                        on_release: root.capture_shown_slider()
                    TextInput:
                        size_hint_x: None
                        width: '40dp'
                        multiline: False
                        font_size: '12sp'
                        padding: ['4dp', (self.height-self.line_height)/2]
                        halign: 'right'
                        text: format(int(capture_shown_slider.value))
                        readonly: True

                BoxLayout:
                    orientation: 'horizontal'
                    size_hint_y: None
                    height: '30dp'
                    Label:
                        text: 'Video Timestamp Overlay'
                        tooltip_text: 'Burn the capture timestamp into each video frame.\\nApplies to manual recordings and protocol video steps.'
                        halign: 'left'
                        valign: 'middle'
                        text_size: self.size
                        font_size: '12sp'
                    CheckBox:
                        id: video_timestamp_overlay_id
                        disabled: app.lock.run_lockout
                        size_hint_x: None
                        width: '25dp'
                        active: True
                        on_release: root.toggle_control('video_timestamp_overlay_id')

            SectionHeader:
                text: 'Protocol'
            GridLayout:
                cols: 2
                size_hint_y: None
                height: self.minimum_height
                padding: dp(6), dp(2)
                spacing: dp(16), dp(6)

                BoxLayout:
                    orientation: 'horizontal'
                    size_hint_y: None
                    height: '30dp'
                    Label:
                        font_size: '12sp'
                        text: 'Preview LED when stepping'
                        tooltip_text: "Keep the step's LED on while manually navigating through protocol steps so you can preview the illumination. Does not affect LED behavior during a protocol scan."
                        halign: 'left'
                        valign: 'middle'
                        text_size: self.size
                    ToggleButton:
                        id: protocol_led_on_btn
                        disabled: app.lock.run_lockout
                        size_hint: None, None
                        tooltip_text: "Keep the step's LED on while manually navigating through protocol steps so you can preview the illumination. Does not affect LED behavior during a protocol scan."
                        size: '45dp', '30dp'
                        border: 0, 0, 0, 0
                        valign: 'middle'
                        background_normal: build_file('data/icons/ToggleL.png')
                        background_down: build_file('data/icons/ToggleRW.png')
                        on_release: root.toggle_control('protocol_led_on_btn')

                BoxLayout:
                    orientation: 'horizontal'
                    size_hint_y: None
                    height: '30dp'
                    Label:
                        font_size: '12sp'
                        text: 'Keep LED on across moves'
                        tooltip_text: "During a protocol scan, keep the LED on while the stage moves between steps instead of switching it off and back on. Speeds up brightfield scans; off by default."
                        halign: 'left'
                        valign: 'middle'
                        text_size: self.size
                    ToggleButton:
                        id: keep_led_between_steps_btn
                        disabled: app.lock.run_lockout
                        size_hint: None, None
                        tooltip_text: "During a protocol scan, keep the LED on while the stage moves between steps instead of switching it off and back on. Speeds up brightfield scans; off by default."
                        size: '45dp', '30dp'
                        border: 0, 0, 0, 0
                        valign: 'middle'
                        background_normal: build_file('data/icons/ToggleL.png')
                        background_down: build_file('data/icons/ToggleRW.png')
                        on_release: root.toggle_control('keep_led_between_steps_btn')

                BoxLayout:
                    orientation: 'horizontal'
                    size_hint_y: None
                    height: '30dp' if root.xy_stage_supported else 0
                    opacity: 1 if root.xy_stage_supported else 0
                    disabled: not root.xy_stage_supported
                    Label:
                        text: 'Tiling Overlap'
                        tooltip_text: 'Tile overlap percentage for acquisition tiling'
                        halign: 'left'
                        valign: 'middle'
                        text_size: self.size
                        font_size: '12sp'
                    PickSpinner:
                        id: tiling_overlap_spinner
                        disabled: app.lock.run_lockout
                        sync_height: True
                        text: '0%'
                        font_size: '12sp'
                        size_hint_y: None
                        height: '30dp' if root.xy_stage_supported else 0
                        size_hint_x: None
                        width: '100dp'
                        option_cls: 'SpinnerOption0'
                        log_name: 'TILING_OVERLAP'
                        text_follows_pick: True
                        on_text: root.pick_control('tiling_overlap_spinner')
                    # Kivy sizes a Spinner's dropdown to the Spinner itself, so
                    # the 65dp this carried clipped the option list rather than
                    # the closed control. The sibling scope spinner above sets
                    # no width at all; this keeps a fixed one so the row still
                    # reads as a compact value field next to its label.

                BoxLayout:
                    orientation: 'horizontal'
                    size_hint_y: None
                    height: '30dp' if root.xy_stage_supported else 0
                    opacity: 1 if root.xy_stage_supported else 0
                    disabled: not root.xy_stage_supported
                    Label:
                        text: 'Show step locations'
                        tooltip_text: 'Display yellow cross for each Step'
                        halign: 'left'
                        valign: 'middle'
                        text_size: self.size
                        font_size: '12sp'
                    CheckBox:
                        id: show_step_locations_id
                        size_hint_x: None
                        width: '30dp'
                        active: False
                        tooltip_text: 'Display yellow cross for each Step'
                        on_release: root.toggle_control('show_step_locations_id')

                BoxLayout:
                    orientation: 'horizontal'
                    size_hint_y: None
                    height: '30dp'
                    Label:
                        text: 'Save channels in separate folders'
                        tooltip_text: "Save each channels' images in separate folders"
                        font_size: '12sp'
                        halign: 'left'
                        valign: 'middle'
                        text_size: self.size
                    ToggleButton:
                        id: separate_folder_per_channel_id
                        disabled: app.lock.run_lockout
                        size_hint: None, None
                        tooltip_text: "Save each channels' images in separate folders"
                        size: '45dp', '30dp'
                        border: 0, 0, 0, 0
                        valign: 'middle'
                        background_normal: build_file('data/icons/ToggleL.png')
                        background_down: build_file('data/icons/ToggleRW.png')
                        on_release: root.toggle_control('separate_folder_per_channel_id')
                        state: 'normal'

        Button:
            text: 'Close'
            size_hint_y: None
            height: '36dp'
            on_release: root.close()
"""
)
