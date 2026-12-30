# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Advanced Settings dialog: the scope model, motion, the camera's low-noise modes, the rate and length caps, the protocol options, the boards' firmware.

The Kivy popup's rows (``ui/advanced_settings.py``), in its General /
Camera / Protocol sections, in a non-modal dialog opened from the settings
panel or Settings... in the macOS application menu. A row the attached hardware lacks is hidden,
read from the scope's capabilities: the low-noise modes where the camera
answered it has none, acceleration and the stage rows with no XY stage,
stimulation with no firmware stimulation, each fan the motor board does not
drive.

Each row shows what is stored, read again at each redraw, and a change
goes to its writer: ``set_setting`` for a plain setting, the camera's
members for the low-noise modes, the session's for the model and the
acceleration limit. Slider travel is the store's range, for display; the
store or the member judges what is written and the redraw shows what it
kept. Two parts show no stored value. The fans' rows show what the board
says the fans are doing, from the session's fan watch, which runs while the
dialog is open. The Firmware section, in engineering mode alone, shows what
the session offers to install on each board.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QRegularExpressionValidator
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from _lumascope.lib.fans import PWM_PERCENT_RANGE, Fan, FanSpeed
from _lumascope.lib.real_numbers import whole_number_in
from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.exceptions import FirmwareUpdateRecordError
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.scope_session import ScopeSession
from qt.armed_slider import ArmedSlider
from qt.control_names import name_control
from qt.panels import close_row
from qt.panels.rows import WrappedText
from qt.panels.settings_controls import (
    GENERAL_ROWS,
    PROTOCOL_ROWS,
    SEPARATE_FOLDERS_ROW,
    SHOW_STEP_LOCATIONS,
    STAGE_ROWS,
    STIMULATION_ROW,
    VIDEO_TIMESTAMP_ROW,
    SettingRows,
    show_row,
    slider_ends,
)
from qt.widths import TextBox

if TYPE_CHECKING:
    from _lumascope.rest.served import ServedBeside
    from _lumascope.modules.lumascope_api.firmware import FirmwareOffer
    from _lumascope.modules.lumascope_api.motion import FanState
    from _lumascope.modules.operation import Operation
    from lumascope import SettingsChanged


_DIGITS = r'\d{0,6}'


class _CapSlider(QWidget):
    """A rate cap: a slider from 1 to ``limit``, whose position one past ``limit`` is no cap, stored as 0."""

    def __init__(self, limit: int) -> None:
        super().__init__()
        self.limit = limit
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.slider = ArmedSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(1, limit + 1)
        self.value_label = QLabel()
        self.value_label.setMinimumWidth(32)
        self.slider.valueChanged.connect(lambda v: self.value_label.setText(self._words(v)))
        row.addWidget(self.slider, 1)
        row.addWidget(self.value_label)

    def _words(self, position: int) -> str:
        return 'Max' if position > self.limit else str(position)

    def released_cap(self) -> int:
        position = self.slider.value()
        return 0 if position > self.limit else position

    def show_cap(self, stored: int) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(self.limit + 1 if stored == 0 else int(stored))
        self.slider.blockSignals(False)
        self.value_label.setText(self._words(self.slider.value()))


# The on/off fan's speeds as its picker names them, in its order.
_FAN_SPEED_WORDS = {FanSpeed.HIGH: 'High', FanSpeed.LOW: 'Low', FanSpeed.OFF: 'Off'}


def tachometer_words(state: FanState | None, shared: bool | None) -> str:
    """The tachometer as the board counts it: a speed for one fan, and only whether pulses arrive for two sharing its line."""
    if state is None:
        return '--'
    if shared:
        return 'Pulses arriving' if state.tachometer_rpm else 'No pulses'
    return f'{state.tachometer_rpm} rpm'


class _FanRows:
    """The on/off fan's picker, the PWM fan's slider and the tachometer, as the board states them while watched.

    ``open`` starts the session's fan watch and ``close`` stops it. A set
    starts a new watch once it is answered, taken or refused, so the board
    is read at once rather than at the running watch's next second. A
    control the person is moving, or whose set is not answered yet, is left
    as they put it: a read made before the set would put it back.
    """

    def __init__(self, session: ScopeSession) -> None:
        self._session = session
        self._open = False
        self._sets_out = 0
        self._state: FanState | None = None
        # The request that started the running watch, and the mark its answers
        # carry: one from a watch since replaced or stopped is not shown.
        self._request: Operation | None = None
        self._mark: object = None

        self.on_off = name_control(QComboBox(), 'ON_OFF_FAN')
        self.on_off.addItems(list(_FAN_SPEED_WORDS.values()))
        self.on_off.setPlaceholderText('--')
        self.on_off.activated.connect(self._speed_picked)
        self.pwm = QWidget()
        row = QHBoxLayout(self.pwm)
        row.setContentsMargins(0, 0, 0, 0)
        self.pwm_slider = name_control(ArmedSlider(Qt.Orientation.Horizontal), 'PWM_FAN_PCT')
        self.pwm_slider.setRange(*PWM_PERCENT_RANGE)
        self.pwm_slider.set_by_hand.connect(self._percent_released)
        self.pwm_value = QLabel()
        self.pwm_value.setMinimumWidth(32)
        self.pwm_slider.valueChanged.connect(lambda v: self.pwm_value.setText(str(v)))
        row.addWidget(self.pwm_slider, 1)
        row.addWidget(self.pwm_value)
        self.tachometer = QLabel()
        self._draw()

    def open(self) -> None:
        self._open = True
        self._watch()

    def close(self) -> None:
        self._open = False
        self._stop()

    def show_fitted(self) -> None:
        """Show a row for each fan the unit has: none where it has none, or its fans are not known."""
        fitted = self._session.scope.capabilities.fans or ()
        show_row(self.on_off, Fan.ON_OFF in fitted)
        show_row(self.pwm, Fan.PWM in fitted)
        show_row(self.tachometer, bool(fitted))

    # ---- the watch ----

    def _watch(self) -> None:
        self._stop()
        session = self._session
        if not session.scope.capabilities.fans:
            return
        self._mark = mark = object()
        # Not drawn until the watch answers or its start fails.
        self._state = None

        def shown(state: FanState | None) -> None:
            ScopeSession.post_state_to_ui((mark, 'fans'), lambda: self._answered(mark, state))

        def start() -> Operation[None]:
            watch = session.start_fan_watch(shown)
            watch.add_done_callback(lambda _ended: shown(None))
            return watch

        # On the diagnostics executor, never the motion lane, which a home
        # holds: the read answers off the lane, and the window does not wait
        # on the board's exchange.
        self._request = gui_request.submit_reported(
            start, self._draw, 'FAN_WATCH', lane=session.executor_bundle.diagnostics_executor
        )

    def _stop(self) -> None:
        request, self._request, self._mark = self._request, None, None
        if request is not None:
            request.stop()

    def _answered(self, mark: object, state: FanState | None) -> None:
        if mark is self._mark:
            self._state = state
            self._draw()

    # ---- what a person does ----

    def _speed_picked(self, index: int) -> None:
        speed, word = list(_FAN_SPEED_WORDS.items())[index]
        gui_logger.select('ON_OFF_FAN', word)
        motion = self._session.scope.motion
        self._set(lambda: motion.set_on_off_fan(speed), 'ON_OFF_FAN')

    def _percent_released(self) -> None:
        pct = self.pwm_slider.value()
        gui_logger.slider('PWM_FAN_PCT', pct)
        motion = self._session.scope.motion
        self._set(lambda: motion.set_pwm_fan_pct(pct), 'PWM_FAN_PCT')

    def _set(self, call: Callable[[], object], label: str) -> None:
        self._sets_out += 1
        gui_request.submit_reported(
            call, self._set_answered, label, lane=self._session.motion_executor
        )

    def _set_answered(self) -> None:
        self._sets_out -= 1
        if self._open and not self._sets_out:
            self._watch()

    # ---- drawing ----

    def _draw(self) -> None:
        state = self._state
        shared = self._session.scope.capabilities.tachometer_shared
        self.tachometer.setText(tachometer_words(state, shared))
        if self._sets_out:
            return
        speed = None if state is None else state.on_off_fan
        self.on_off.setCurrentIndex(-1 if speed is None else list(_FAN_SPEED_WORDS).index(speed))
        if self.pwm_slider.isSliderDown():
            return
        pct = None if state is None else state.pwm_fan_pct
        if pct is None:
            self.pwm_value.setText('--')
            return
        self.pwm_slider.blockSignals(True)
        self.pwm_slider.setValue(pct)
        self.pwm_slider.blockSignals(False)
        self.pwm_value.setText(str(pct))


def firmware_words(offer: FirmwareOffer) -> str:
    """What an update would install on a board, and what waits or stands in its way, as its line says it."""
    lines = []
    # A board that is gone states nothing, which is not a board running nothing.
    if offer.installed is not None or offer.refusal is None:
        lines.append(f'On the board: {offer.installed or "no firmware running"}.')
    lines.append(
        f'This LumaViewPro carries build {offer.package_build}. '
        f'On it, the board needs LumaViewPro {offer.needs_lvp} or newer.'
    )
    if offer.waiting is not None and offer.waiting.begun:
        lines.append(
            'Its update was begun and did not finish. Update asks for it again, to finish it; '
            'Withdraw forgets it.'
        )
    elif offer.waiting is not None:
        lines.append(
            f'Build {offer.waiting.build} installs the next time LumaViewPro starts. Leave the '
            'microscope on and its USB cable connected.'
        )
    if offer.refusal is not None:
        lines.append(str(offer.refusal))
    return '\n'.join(lines)


class _FirmwareSection:
    """A line for each board of the scope LumaViewPro's firmware runs on, one Update and one Withdraw for them all.

    In engineering mode alone: outside it no board is looked for and there is
    no section. The boards' offers are read as the dialog opens and again
    once an Update or a Withdraw is answered, never at a redraw, since
    finding the motor board can read every drive of this computer. Each line
    is drawn from the request that read its board's offer, and stays as it
    was while the offer is read again.
    """

    def __init__(self, session: ScopeSession) -> None:
        self._session = session
        # Each board's read, whose answer is its offer: None for a board the
        # scope does not have.
        self._reads: dict[Board, Operation[FirmwareOffer | None]] = {}
        # The calls of an Update or a Withdraw not answered yet.
        self._calls_out = 0

        self.box = QGroupBox('Firmware')
        self.box.setVisible(False)
        # Words of the API's, a refusal's among them.
        self.lines = {Board.LED: WrappedText(), Board.MOTOR: WrappedText()}
        self.looking = QLabel('Looking for the boards...')
        self.update_button = name_control(QPushButton('Update'), 'FIRMWARE_UPDATE')
        self.update_button.setToolTip(
            'Install the firmware this LumaViewPro carries on each board that can be\n'
            'updated now, the next time LumaViewPro starts'
        )
        self.update_button.clicked.connect(self._update_pressed)
        self.withdraw_button = name_control(QPushButton('Withdraw'), 'FIRMWARE_WITHDRAW')
        self.withdraw_button.setToolTip('Withdraw every update that waits, so none is installed')
        self.withdraw_button.clicked.connect(self._withdraw_pressed)
        self.actions = QWidget()
        row = QHBoxLayout(self.actions)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.looking)
        row.addStretch(1)
        for button in (self.update_button, self.withdraw_button):
            # A button in a dialog is auto-default, so a Return a typed box
            # passes on would press Update.
            button.setAutoDefault(False)
            row.addWidget(button)

    def open(self) -> None:
        """Look for the boards, as the dialog opens; what was shown when it last closed is not shown again."""
        for line in self.lines.values():
            show_row(line, False)
        self._read()

    # ---- the offers ----

    def _read(self) -> None:
        session = self._session
        self._reads = {}
        if session.engineering_mode:
            # On the diagnostics executor: a slow drive holds the read for as
            # long as it takes, and neither the window nor a Stop waits on it.
            self._reads = {
                board: gui_request.submit_reported(
                    lambda board=board: session.firmware_offer(board),
                    self._draw,
                    'FIRMWARE_OFFER',
                    lane=session.executor_bundle.diagnostics_executor,
                )
                for board in self.lines
            }
        self._draw()

    def _offers(self) -> dict[Board, FirmwareOffer]:
        """The offer of each board that has one, of the reads answered."""
        answered = {
            board: read.result()
            for board, read in self._reads.items()
            if read.done() and read.exception() is None
        }
        return {board: offer for board, offer in answered.items() if offer is not None}

    def _unreadable(self) -> list[Board]:
        """The boards whose waiting update's record cannot be read."""
        return [
            board
            for board, read in self._reads.items()
            if read.done() and isinstance(read.exception(), FirmwareUpdateRecordError)
        ]

    def _updatable(self) -> dict[Board, str]:
        """The boards that can be updated now, each with the version its offer names."""
        return {
            board: offer.needs_lvp
            for board, offer in self._offers().items()
            if offer.refusal is None
        }

    def _to_withdraw(self) -> list[Board]:
        """The boards with an update to withdraw, one that did not finish or cannot be read among them."""
        waiting = [board for board, offer in self._offers().items() if offer.waiting is not None]
        return waiting + self._unreadable()

    # ---- what a person does ----

    def _update_pressed(self) -> None:
        gui_logger.button('FIRMWARE_UPDATE')
        session, asked = self._session, self._updatable()
        self._send('FIRMWARE_UPDATE', [lambda: session.request_firmware_updates(asked)])

    def _withdraw_pressed(self) -> None:
        gui_logger.button('FIRMWARE_WITHDRAW')
        session = self._session
        self._send(
            'FIRMWARE_WITHDRAW',
            [
                lambda board=board: session.withdraw_firmware_update(board)
                for board in self._to_withdraw()
            ],
        )

    def _send(self, label: str, calls: list[Callable[[], object]]) -> None:
        self._calls_out = len(calls)
        self._draw()
        for call in calls:
            gui_request.submit_reported(
                call, self._answered, label, lane=self._session.executor_bundle.worker_pool
            )

    def _answered(self) -> None:
        self._calls_out -= 1
        if not self._calls_out:
            self._read()

    # ---- drawing ----

    def _draw(self) -> None:
        words = {board: firmware_words(offer) for board, offer in self._offers().items()}
        for board in self._unreadable():
            words[board] = 'Its waiting update cannot be read. Withdraw removes it.'
        reading = False
        for board, read in self._reads.items():
            if not read.done():
                reading = True
                continue
            show_row(self.lines[board], board in words)
            self.lines[board].setText(words.get(board, ''))
        self.box.setVisible(reading or bool(words))
        self.looking.setVisible(reading)
        idle = not reading and not self._calls_out
        self.update_button.setEnabled(idle and bool(self._updatable()))
        self.withdraw_button.setEnabled(idle and bool(self._to_withdraw()))


class AdvancedSettingsDialog(QDialog):
    """The dialog; ``redraw`` shows every row's stored value and the hardware's gates."""

    def __init__(self, session: ScopeSession, rest: ServedBeside, parent: QWidget | None) -> None:
        super().__init__(parent)
        self.session = session
        self._served = rest
        name_control(self, 'ADVANCED_SETTINGS')
        self.setWindowTitle('Advanced Settings')
        self.setModal(False)
        self.setMinimumWidth(460)
        self._rows = SettingRows(session, self.redraw)
        self._fans = _FanRows(session)
        self._firmware = _FirmwareSection(session)
        self._models: list[str] = []
        self._hearing = False

        layout = QVBoxLayout(self)
        self._body = QWidget()
        body = QVBoxLayout(self._body)
        body.setContentsMargins(0, 0, 0, 0)
        body.addWidget(self._build_general())
        body.addWidget(self._build_camera())
        self._protocol_box = self._build_protocol()
        body.addWidget(self._protocol_box)
        body.addWidget(self._build_firmware())
        layout.addWidget(self._body)
        # Every way the dialog ends (its Close, Escape, the window's close)
        # emits finished once; closeEvent misses Escape and reject.
        self.finished.connect(self._finished)
        layout.addWidget(close_row(self, 'CLOSE_ADVANCED_SETTINGS'))

    # ---- building ----

    def _labeled(self, form: QFormLayout, text: str, tip: str, field: QWidget) -> None:
        label = QLabel(text)
        label.setToolTip(tip)
        field.setToolTip(tip)
        form.addRow(label, field)

    def _build_general(self) -> QGroupBox:
        box = QGroupBox('General')
        form = QFormLayout(box)
        self._model = name_control(QComboBox(), 'SCOPE')
        self._model.activated.connect(self._model_picked)
        self._labeled(
            form,
            'Lumascope model',
            'The model of a microscope that does not report its own;\nit takes effect at its next start',
            self._model,
        )
        accel = QWidget()
        accel_row = QHBoxLayout(accel)
        accel_row.setContentsMargins(0, 0, 0, 0)
        self._accel_slider = name_control(
            ArmedSlider(Qt.Orientation.Horizontal), 'ACCELERATION_SLIDER'
        )
        self._accel_slider.setRange(*slider_ends(self.session, 'motion.acceleration_max_pct'))
        self._accel_slider.set_by_hand.connect(self._accel_released)
        self._accel_text = name_control(TextBox(), 'ACCELERATION')
        self._accel_text.holds_number('100')
        self._accel_text.setValidator(QRegularExpressionValidator(_DIGITS))
        self._accel_text.setAlignment(Qt.AlignmentFlag.AlignRight)
        self._accel_text.editingFinished.connect(self._accel_typed)
        self._accel_slider.valueChanged.connect(lambda v: self._accel_text.setText(str(v)))
        accel_row.addWidget(self._accel_slider, 1)
        accel_row.addWidget(self._accel_text)
        self._labeled(
            form, 'Acceleration max (%)', 'Maximum acceleration percentage for the X-Y stage', accel
        )
        self._accel_row = accel
        for text, tip, field in (
            (
                'On/off fan',
                'The fan that cools the electronics: high, low or off.\n'
                'Kept, and set again at each start.',
                self._fans.on_off,
            ),
            (
                'PWM fan (%)',
                'The speed of the fan that cools the electronics.\nKept, and set again at each start.',
                self._fans.pwm,
            ),
            (
                'Fan tachometer',
                'What the motor controller counts from the fans, read once a second',
                self._fans.tachometer,
            ),
        ):
            self._labeled(form, text, tip, field)
        for row in GENERAL_ROWS:
            self._labeled(form, row.text, row.tip, self._rows.widget(row))
        self._labeled(
            form, STIMULATION_ROW.text, STIMULATION_ROW.tip, self._rows.widget(STIMULATION_ROW)
        )
        # Its words come from outside the window: Windows' own for a port in use is a long line.
        self._rest = WrappedText()
        self._rest.setToolTip('Set by rest_api in the settings file, with LumaViewPro closed')
        form.addRow(self._rest)
        return box

    def _build_camera(self) -> QGroupBox:
        box = QGroupBox('Camera')
        form = QFormLayout(box)
        self._hcg = name_control(QCheckBox(), 'HIGH_CONVERSION_GAIN')
        self._hcg.clicked.connect(self._hcg_clicked)
        self._labeled(
            form,
            'High conversion gain',
            'Sensor low-noise mode: lower read noise for dim or fluorescence\nimaging, at the cost of dynamic range',
            self._hcg,
        )
        self._lnr = name_control(QCheckBox(), 'LINE_NOISE_REDUCTION')
        self._lnr.clicked.connect(self._lnr_clicked)
        self._labeled(
            form,
            'Line noise reduction',
            'Camera filter that smooths horizontal stripes in the sensor readout',
            self._lnr,
        )
        self._recording_fps = _CapSlider(slider_ends(self.session, 'video.max_fps')[1])
        name_control(self._recording_fps.slider, 'RECORDING_MAX_FPS')
        self._recording_fps.slider.set_by_hand.connect(
            lambda: self._cap_released(self._recording_fps, 'video.max_fps', 'RECORDING_MAX_FPS')
        )
        self._labeled(
            form,
            'Recording max FPS',
            'Most frames per second a recording keeps: manual recordings and\n'
            'protocol video steps. Max keeps every frame the camera delivers.',
            self._recording_fps,
        )
        self._video_limit = name_control(TextBox(), 'VIDEO_MAX_DURATION_S')
        self._video_limit.holds_number('3600')
        self._video_limit.setValidator(QRegularExpressionValidator(_DIGITS))
        self._video_limit.setAlignment(Qt.AlignmentFlag.AlignRight)
        self._video_limit.editingFinished.connect(self._video_limit_typed)
        self._labeled(
            form,
            'Video time limit (s)',
            'Longest video, in seconds: a manual recording stops itself at this limit\n'
            '(press Record again to stop sooner)',
            self._video_limit,
        )
        shown = QWidget()
        shown_row = QHBoxLayout(shown)
        shown_row.setContentsMargins(0, 0, 0, 0)
        self._capture_shown = name_control(
            ArmedSlider(Qt.Orientation.Horizontal), 'CAPTURE_SHOWN_S'
        )
        self._capture_shown.setRange(*slider_ends(self.session, 'capture_shown_s'))
        self._capture_shown_value = QLabel()
        self._capture_shown_value.setMinimumWidth(32)
        self._capture_shown.valueChanged.connect(
            lambda v: self._capture_shown_value.setText(str(v))
        )
        self._capture_shown.set_by_hand.connect(self._capture_shown_released)
        shown_row.addWidget(self._capture_shown, 1)
        shown_row.addWidget(self._capture_shown_value)
        self._labeled(
            form,
            'Capture shown (s)',
            'Seconds a captured still or composite stays on screen before live view comes back',
            shown,
        )
        self._labeled(
            form,
            VIDEO_TIMESTAMP_ROW.text,
            VIDEO_TIMESTAMP_ROW.tip,
            self._rows.widget(VIDEO_TIMESTAMP_ROW),
        )
        return box

    def _build_protocol(self) -> QGroupBox:
        box = QGroupBox('Protocol')
        form = QFormLayout(box)
        for row in PROTOCOL_ROWS + STAGE_ROWS + (SEPARATE_FOLDERS_ROW,):
            self._labeled(form, row.text, row.tip, self._rows.widget(row))
        self._protocol_form = form
        return box

    def _build_firmware(self) -> QGroupBox:
        form = QFormLayout(self._firmware.box)
        for board, text in ((Board.LED, 'LED board'), (Board.MOTOR, 'Motor board')):
            self._labeled(
                form,
                text,
                'The firmware the board stated when the scope came up,\n'
                'and the firmware this LumaViewPro installs on it',
                self._firmware.lines[board],
            )
        form.addRow(self._firmware.actions)
        return self._firmware.box

    # ---- open and close ----

    def showEvent(self, event) -> None:
        if not self._hearing:
            self._hearing = True
            self.session.add_settings_listener(self._settings_changed)
            self.session.add_status_listener(self._status_edge)
            self._fans.open()
            self._firmware.open()
        self.redraw()
        super().showEvent(event)

    def _finished(self, _result: int) -> None:
        if self._hearing:
            self._hearing = False
            self.session.remove_settings_listener(self._settings_changed)
            self.session.remove_status_listener(self._status_edge)
            self._fans.close()
        gui_logger.dialog_closed('Advanced Settings')

    def _settings_changed(self, changed: SettingsChanged) -> None:
        ScopeSession.post_state_to_ui((self, 'redraw'), lambda: self.redraw())

    def _status_edge(self) -> None:
        ScopeSession.post_state_to_ui((self, 'redraw'), lambda: self.redraw())

    # ---- what a person does ----

    def _model_picked(self, index: int) -> None:
        model = self._models[index]
        gui_logger.select('SCOPE', model)
        session = self.session
        gui_request.submit_reported(
            lambda: session.select_model(model),
            self.redraw,
            'SCOPE',
            lane=session.executor_bundle.worker_pool,
        )

    def _accel_released(self) -> None:
        value = self._accel_slider.value()
        gui_logger.slider('ACCELERATION', value)
        self._set_acceleration(value)

    def _accel_typed(self) -> None:
        # Left without an edit (focus passing through): nothing was asked.
        if not self._accel_text.isModified():
            return
        typed = self._accel_text.text()
        gui_logger.text_input('ACCELERATION', typed)
        self._accel_text.setModified(False)
        limit_pct = whole_number_in(typed)
        if limit_pct is None:
            self.redraw()
            gui_logger.text_input('ACCELERATION_APPLIED', self._accel_text.text())
            return
        self._set_acceleration(limit_pct)

    def _set_acceleration(self, limit_pct: int) -> None:
        session = self.session
        gui_request.submit_reported(
            lambda: session.set_acceleration_limit_pct(limit_pct),
            self.redraw,
            'ACCELERATION_LIMIT',
            lane=session.motion_executor,
        )

    def _hcg_clicked(self, checked: bool) -> None:
        gui_logger.select('HIGH_CONVERSION_GAIN', checked)
        camera = self.session.scope.camera
        gui_request.submit_reported(
            lambda: camera.set_high_conversion_gain(checked),
            self.redraw,
            'HIGH_CONVERSION_GAIN',
            lane=self.session.camera_executor,
        )

    def _lnr_clicked(self, checked: bool) -> None:
        gui_logger.select('LINE_NOISE_REDUCTION', checked)
        camera = self.session.scope.camera
        gui_request.submit_reported(
            lambda: camera.set_line_noise_reduction(checked),
            self.redraw,
            'LINE_NOISE_REDUCTION',
            lane=self.session.camera_executor,
        )

    def _cap_released(self, cap: _CapSlider, path: str, record: str) -> None:
        value = cap.released_cap()
        gui_logger.slider(record, value)
        self._write(path, value, record)

    def _video_limit_typed(self) -> None:
        # Left without an edit (focus passing through): nothing was asked.
        if not self._video_limit.isModified():
            return
        typed = self._video_limit.text()
        gui_logger.text_input('VIDEO_MAX_DURATION_S', typed)
        self._video_limit.setModified(False)
        limit_s = whole_number_in(typed)
        if limit_s is None:
            self.redraw()
            gui_logger.text_input('VIDEO_MAX_DURATION_S_APPLIED', self._video_limit.text())
            return
        self._write('video.max_duration_s', limit_s, 'VIDEO_MAX_DURATION_S')

    def _capture_shown_released(self) -> None:
        value = self._capture_shown.value()
        gui_logger.slider('CAPTURE_SHOWN_S', value)
        self._write('capture_shown_s', value, 'CAPTURE_SHOWN_S')

    def _write(self, path: str, value: object, record: str) -> None:
        session = self.session
        gui_request.run_reported(lambda: session.set_setting(path, value), self.redraw, record)

    # ---- drawing ----

    def _lock_rows(self, locked: bool) -> None:
        """Gray every row while a run holds the scope, Show step locations aside, as Kivy's rows."""
        for section in self._body.findChildren(QGroupBox):
            if section is not self._protocol_box:
                section.setEnabled(not locked)
        form = self._protocol_form
        for row in range(form.rowCount()):
            label = form.itemAt(row, QFormLayout.ItemRole.LabelRole).widget()
            field = form.itemAt(row, QFormLayout.ItemRole.FieldRole).widget()
            live = field is self._rows.widget(SHOW_STEP_LOCATIONS)
            for widget in (label, field):
                widget.setEnabled(live or not locked)

    def redraw(self) -> None:
        if not self.isVisible():
            return
        session = self.session
        scope = session.scope
        caps = scope.capabilities
        self._lock_rows(session.controls_lock.run_lockout)

        identity = scope.channel_identity
        models = [model.id for model in scope.all_scope_models]
        shown_model = identity.model if identity.model_named_by_board else session.selected_model
        if shown_model not in models:
            models.append(shown_model)
        if models != self._models:
            self._models = models
            self._model.clear()
            self._model.addItems(models)
        self._model.setCurrentIndex(models.index(shown_model))
        self._model.setEnabled(not identity.model_named_by_board)
        if identity.model_named_by_board:
            self._model.setToolTip('This microscope reports its own model')

        show_row(self._accel_row, caps.has_xy_stage)
        self._accel_slider.blockSignals(True)
        self._accel_slider.setValue(session.acceleration_limit_pct)
        self._accel_slider.blockSignals(False)
        if not self._accel_text.isModified():
            self._accel_text.setText(str(session.acceleration_limit_pct))

        self._fans.show_fitted()

        stim = caps.has_firmware_stim
        show_row(self._rows.widget(STIMULATION_ROW), stim)
        self._rest.setText('REST server: ' + self._served.line)

        # Offered unless the camera answered it lacks the mode: an unknown
        # (its probe failed at bring-up) is offered, and the member asks the
        # camera live.
        hcg = caps.camera_supports_high_conversion_gain is not False
        lnr = caps.camera_supports_line_noise_reduction is not False
        camera = scope.camera
        for box, offered, held in (
            (self._hcg, hcg, camera.high_conversion_gain),
            (self._lnr, lnr, camera.line_noise_reduction),
        ):
            show_row(box, offered)
            box.setChecked(bool(offered and held))

        self._recording_fps.show_cap(session.setting('video.max_fps'))
        self._capture_shown.blockSignals(True)
        self._capture_shown.setValue(int(session.setting('capture_shown_s')))
        self._capture_shown.blockSignals(False)
        self._capture_shown_value.setText(str(session.setting('capture_shown_s')))
        if not self._video_limit.isModified():
            self._video_limit.setText(str(session.setting('video.max_duration_s')))

        for row in STAGE_ROWS:
            show_row(self._rows.widget(row), caps.has_xy_stage)
        self._rows.show()
