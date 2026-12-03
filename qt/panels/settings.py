# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Microscope Settings panel: the model, objective and plate shown, the camera's framing and image mode, the save formats, the display toggles.

The everyday rows of the Kivy panel (``ui/microscope_settings.py``); the
rarely touched ones are in the Advanced Settings dialog
(``qt.panels.settings_advanced``), opened from the button at the panel's
foot or the window's Settings menu, which ``qt.panels.settings_window``
mounts with the support report, the logs zip, About and the control
banner.

Every row shows what the API holds, read again at each redraw; a change
goes to the API's writer for it (``update_settings``, or the setting's own
member: the camera's image mode, binning and frame, the session's objective
and scale bar) and is shown once the writer has answered. The panel
checks no range and pre-checks no refusal: a refused value is reported by
the executor, a clamped frame by the camera's own notice, and the redraw
puts the row back to what is stored.
"""

from __future__ import annotations

import typing

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QRegularExpressionValidator
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from _lumascope.modules import binning, common_utils, gui_logger, image_mode
from _lumascope.modules.settings_paths import JPG_QUALITY_RANGE
from _lumascope.modules.ui_queue import schedule_ui_latest

from qt.actions import submit
from qt.panels import Dock, Panel, PanelContext
from qt.panels.settings_controls import (
    IMAGE_MODE_LABELS,
    LIVE_IMAGE_FORMAT,
    SEQUENCED_IMAGE_FORMAT,
    SHOW_TOOLTIPS,
    VIDEO_RECORDING_FORMAT,
    SettingRows,
    show_row,
)
from qt.panels.settings_window import WindowActions

if typing.TYPE_CHECKING:
    from _lumascope.modules.scope_session import ScopeSession

# A frame box takes digits only; an empty box is put back, not sent.
_DIGITS = r'\d{0,6}'

_BINNING_DEPTH_HINT = (
    '8-bit mode saves at 8 bits: the added range from binning is not kept. '
    'Choose a full-depth mode to keep it.'
)
_JPG_DEPTH_HINT = 'JPG saves 8-bit; the full-depth payload is kept only in TIFF.'


class _FrameEdits:
    """The frame a person typed, sent to the camera one apply at a time, the newest kept while one runs.

    A frame apply restarts the camera's grab, which takes seconds on a
    large sensor; a width and then a height committed while the first apply
    runs fold into one more apply with both, rather than queueing one per
    edit. Lives on the UI thread only: the pending size is set by a box's
    commit and read by the apply's answer, both posted there.
    """

    def __init__(self, session: ScopeSession, applied: typing.Callable[[], None]) -> None:
        self._session = session
        self._applied = applied
        self._pending: tuple[int, int] | None = None
        self._in_flight = False

    def ask(self, width: int, height: int) -> None:
        self._pending = (width, height)
        if not self._in_flight:
            self._send()

    def _send(self) -> None:
        width, height = typing.cast(tuple[int, int], self._pending)
        self._pending = None
        self._in_flight = True
        camera = self._session.scope.camera
        submit(
            self._session,
            lambda: camera.set_frame_size(width, height),
            label='FRAME_SIZE',
            redraw=self._answered,
            lane=self._session.camera_executor,
        )

    def _answered(self) -> None:
        self._in_flight = False
        if self._pending is not None:
            self._send()
            return
        self._applied()


class MicroscopeSettingsPanel(Panel):
    title = 'Settings'
    dock = Dock.RIGHT
    order = 80

    def __init__(self, context: PanelContext) -> None:
        super().__init__(context)
        self._rows = SettingRows(self.session, self.redraw)
        self._frame_edits = _FrameEdits(self.session, self._framing_applied)
        # Each widget and the hint it shows while tooltips are on.
        self._tips: list[tuple[QWidget, str]] = []
        # Values each picker's items stand for, in item order.
        self._objective_ids: list[str | None] = []
        self._binning_labels: list[str] = []
        self._mode_values: list[str] = []
        self._advanced = None
        self._window_actions = WindowActions(self.session, self, self.open_advanced_settings)

        outer = QVBoxLayout(self)
        self._settings_box = QWidget()
        settings_layout = QVBoxLayout(self._settings_box)
        settings_layout.setContentsMargins(0, 0, 0, 0)
        settings_layout.addWidget(self._build_microscope())
        settings_layout.addWidget(self._build_camera())
        settings_layout.addWidget(self._build_saving())
        settings_layout.addWidget(self._build_display())
        outer.addWidget(self._settings_box)
        outer.addWidget(self._build_actions())
        outer.addStretch(1)

        self.session.add_settings_listener(self._settings_changed)
        self.session.add_status_listener(self._status_edge)
        # Mounted once the window has docked this panel: before that it has
        # no main window to mount the menus and banner on.
        QTimer.singleShot(0, self._window_actions.mount)

    # ---- building ----

    def _tip(self, widget: QWidget, text: str) -> QWidget:
        self._tips.append((widget, text))
        return widget

    def _build_microscope(self) -> QGroupBox:
        box = QGroupBox('Microscope')
        form = QFormLayout(box)
        self._model = QLabel()
        self._model.setWordWrap(True)
        form.addRow(
            self._tip(
                QLabel('Model'),
                'The model LumaViewPro runs as. A microscope that does\n'
                'not report its own model is set in Advanced Settings.',
            ),
            self._model,
        )
        self._objective = QComboBox()
        self._objective.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self._objective.activated.connect(self._objective_picked)
        form.addRow(
            self._tip(
                QLabel('Objective'),
                'The objective in the light path; it sets the\n'
                'image scale recorded with every capture',
            ),
            self._objective,
        )
        labware_label = QLabel('Labware')
        # Shown, not picked: the plate is chosen in the Protocol tab, whose
        # picker moves the open protocol to the plate with the scope's.
        self._labware = QLabel()
        form.addRow(
            self._tip(labware_label, 'The plate on the stage; chosen in the Protocol tab'),
            self._labware,
        )
        return box

    def _build_camera(self) -> QGroupBox:
        box = QGroupBox('Camera')
        form = QFormLayout(box)
        frame = QWidget()
        frame_row = QHBoxLayout(frame)
        frame_row.setContentsMargins(0, 0, 0, 0)
        self._frame_width = QLineEdit()
        self._frame_height = QLineEdit()
        for edit, record, axis in (
            (self._frame_width, 'FRAME_WIDTH', 'width'),
            (self._frame_height, 'FRAME_HEIGHT', 'height'),
        ):
            edit.setValidator(QRegularExpressionValidator(_DIGITS))
            edit.setAlignment(Qt.AlignmentFlag.AlignRight)
            edit.editingFinished.connect(
                lambda e=edit, r=record, a=axis: self._frame_committed(e, r, a)
            )
        frame_row.addWidget(self._frame_width)
        frame_row.addWidget(QLabel('x'))
        frame_row.addWidget(self._frame_height)
        form.addRow(
            self._tip(
                QLabel('Frame size'),
                "The camera's frame in pixels, after binning;\nthe camera's sensor is the largest",
            ),
            frame,
        )
        self._fov = QLabel()
        form.addRow(
            self._tip(
                QLabel('Field of view'),
                'The area the frame covers on the sample,\nfrom the objective and the frame size',
            ),
            self._fov,
        )
        self._binning = QComboBox()
        self._binning.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self._binning.activated.connect(self._binning_picked)
        form.addRow(
            self._tip(
                QLabel('Binning'),
                'Add adjacent pixels together for sensitivity,\nat the cost of resolution',
            ),
            self._binning,
        )
        self._binning_hint = QLabel(_BINNING_DEPTH_HINT)
        self._binning_hint.setWordWrap(True)
        self._binning_hint.setStyleSheet('color: #e0b040;')
        form.addRow(self._binning_hint)
        self._image_mode = QComboBox()
        self._image_mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self._image_mode.activated.connect(self._image_mode_picked)
        form.addRow(
            self._tip(
                QLabel('Image mode'),
                'How images are saved: 8-bit; or at full depth, keeping the\n'
                'pixel depth the camera delivers: scientific (right-aligned,\n'
                'dark in Windows), scaled (bright everywhere) or RGB (false colour).',
            ),
            self._image_mode,
        )
        self._jpg_hint = QLabel(_JPG_DEPTH_HINT)
        self._jpg_hint.setWordWrap(True)
        self._jpg_hint.setStyleSheet('color: #e0b040;')
        form.addRow(self._jpg_hint)
        return box

    def _build_saving(self) -> QGroupBox:
        box = QGroupBox('Saving')
        form = QFormLayout(box)
        for row in (LIVE_IMAGE_FORMAT, SEQUENCED_IMAGE_FORMAT):
            form.addRow(self._tip(QLabel(row.text), row.tip), self._rows.widget(row))
        quality = QWidget()
        quality_row = QHBoxLayout(quality)
        quality_row.setContentsMargins(0, 0, 0, 0)
        self._jpg_quality = QSlider(Qt.Orientation.Horizontal)
        # The slider's travel is the store's range, for display; the store
        # judges what is written.
        self._jpg_quality.setRange(*JPG_QUALITY_RANGE)
        self._jpg_quality.valueChanged.connect(lambda v: self._jpg_quality_value.setText(str(v)))
        self._jpg_quality.sliderReleased.connect(self._jpg_quality_released)
        self._jpg_quality_value = QLabel()
        self._jpg_quality_value.setMinimumWidth(28)
        quality_row.addWidget(self._jpg_quality, 1)
        quality_row.addWidget(self._jpg_quality_value)
        jpg_quality_label = QLabel('JPG quality')
        self._jpg_quality_row = quality
        form.addRow(
            self._tip(
                jpg_quality_label,
                'JPEG quality, 1 to 100: higher is a better image and a\n'
                'larger file. Applies to live and sequenced JPG captures.',
            ),
            quality,
        )
        form.addRow(QLabel(VIDEO_RECORDING_FORMAT.text), self._rows.widget(VIDEO_RECORDING_FORMAT))
        self._scale_bar = QCheckBox()
        self._scale_bar.clicked.connect(self._scale_bar_clicked)
        form.addRow(
            self._tip(
                QLabel('Scale bar'), 'Burn a scale bar into the lower right corner of a capture'
            ),
            self._scale_bar,
        )
        return box

    def _build_display(self) -> QGroupBox:
        box = QGroupBox('Display')
        form = QFormLayout(box)
        self._crosshairs = QCheckBox()
        self._crosshairs.clicked.connect(self._crosshairs_clicked)
        form.addRow(
            self._tip(QLabel('Crosshairs'), 'Draw crosshairs over the live image'), self._crosshairs
        )
        # The Kivy view's live contrast stretch: the Qt live view has no
        # equalisation yet, so the row is shown, greyed, saying so.
        stretch = QCheckBox()
        stretch.setEnabled(False)
        stretch.setToolTip('The Qt live view does not stretch contrast yet')
        form.addRow(QLabel('Live contrast stretching'), stretch)
        form.addRow(
            self._tip(QLabel(SHOW_TOOLTIPS.text), SHOW_TOOLTIPS.tip),
            self._rows.widget(SHOW_TOOLTIPS),
        )
        return box

    def _build_actions(self) -> QWidget:
        actions = QWidget()
        column = QVBoxLayout(actions)
        column.setContentsMargins(0, 8, 0, 0)
        self._advanced_button = QPushButton('Advanced Settings...')
        self._advanced_button.clicked.connect(self.open_advanced_settings)
        report = QPushButton('Generate Support Report...')
        report.clicked.connect(self._window_actions.generate_support_report)
        zip_logs = QPushButton('Zip Logs Only')
        zip_logs.clicked.connect(self._window_actions.zip_logs_only)
        for button in (self._advanced_button, report, zip_logs):
            column.addWidget(button)
        return actions

    # ---- events from the API ----

    def _settings_changed(self, paths: tuple[str, ...]) -> None:
        schedule_ui_latest((self, 'settings'), lambda dt: self.redraw())

    def _status_edge(self) -> None:
        schedule_ui_latest((self, 'settings'), lambda dt: self.redraw())

    # ---- what a person does ----

    def _objective_picked(self, index: int) -> None:
        objective_id = self._objective_ids[index]
        if objective_id is None:
            # The placeholder that says why the objective is unknown.
            self.redraw()
            return
        gui_logger.select('OBJECTIVE', objective_id)
        session = self.session
        submit(
            session,
            lambda: session.select_objective(objective_id),
            label='OBJECTIVE',
            redraw=self.redraw,
            budget_of=session.select_objective,
        )

    def _frame_committed(self, edit: QLineEdit, record: str, axis: str) -> None:
        # Left without an edit (focus passing through): nothing was asked.
        if not edit.isModified():
            return
        typed = edit.text()
        gui_logger.text_input(record, typed)
        width, height = self._frame_width.text(), self._frame_height.text()
        # Committed: from here the box shows what the camera answers.
        self._frame_width.setModified(False)
        self._frame_height.setModified(False)
        if not (width.isdigit() and height.isdigit()):
            # An empty box is no request: both boxes go back to the frame
            # the camera delivers, and the record says so.
            self._show_frame()
            gui_logger.text_input(f'{record}_APPLIED', edit.text())
            return
        self._frame_edits.ask(int(width), int(height))

    def _framing_applied(self) -> None:
        camera = self.session.scope.camera
        frame, factor = camera.frame_size, camera.binning
        if frame is not None and factor is not None:
            gui_logger.frame_size(frame.width, frame.height, factor)
        self.redraw()

    def _binning_picked(self, index: int) -> None:
        label = self._binning_labels[index]
        gui_logger.select('BINNING', label)
        camera = self.session.scope.camera
        # The label is parsed inside the request, so a pick of the 'Unknown'
        # item is refused there and reported as the person's answer.
        submit(
            self.session,
            lambda: camera.set_binning(binning.binning_size_str_to_int(label)),
            label='BINNING',
            redraw=self._framing_applied,
            lane=self.session.camera_executor,
        )

    def _image_mode_picked(self, index: int) -> None:
        mode = self._mode_values[index]
        gui_logger.select('IMAGE_MODE', IMAGE_MODE_LABELS.get(mode, mode))
        camera = self.session.scope.camera
        submit(
            self.session,
            lambda: camera.set_image_mode(mode),
            label='IMAGE_MODE',
            redraw=self.redraw,
            lane=self.session.camera_executor,
        )

    def _jpg_quality_released(self) -> None:
        quality = self._jpg_quality.value()
        gui_logger.slider('JPG_QUALITY', quality)
        session = self.session
        submit(
            session,
            lambda: session.update_settings('jpg_quality', quality),
            label='JPG_QUALITY',
            redraw=self.redraw,
        )

    def _scale_bar_clicked(self, checked: bool) -> None:
        gui_logger.toggle('SCALE_BAR', checked)
        session = self.session
        submit(
            session,
            lambda: session.set_scale_bar_enabled(checked),
            label='SCALE_BAR',
            redraw=self.redraw,
        )

    def _crosshairs_clicked(self, checked: bool) -> None:
        # A display preference of this window's live view, held by the view.
        gui_logger.toggle('CROSSHAIRS', checked)
        self.context.live_view.set_crosshairs(checked)

    def open_advanced_settings(self) -> None:
        """Open the Advanced Settings dialog, or raise the one already open."""
        gui_logger.button('OPEN_ADVANCED_SETTINGS')
        from qt.panels.settings_advanced import AdvancedSettingsDialog

        if self._advanced is None:
            self._advanced = AdvancedSettingsDialog(self.session, self.window())
        self._advanced.show()
        self._advanced.raise_()
        self._advanced.activateWindow()

    # ---- drawing ----

    def redraw(self) -> None:
        session = self.session
        scope = session.scope
        lock = session.controls_lock
        self._settings_box.setEnabled(not lock.controls_locked)
        self._advanced_button.setEnabled(not lock.controls_locked)

        identity = scope.channel_identity
        next_start = session.model_at_next_start
        self._model.setText(
            identity.model + (f'  ({next_start} at next start)' if next_start else '')
        )
        self._show_objective()
        self._show_labware()

        camera_free = not lock.run_lockout and scope.camera_connected
        for widget in (self._frame_width, self._frame_height, self._binning):
            widget.setEnabled(camera_free)
        self._image_mode.setEnabled(not lock.run_lockout)
        self._crosshairs.setEnabled(not lock.run_lockout)
        self._show_frame()
        self._show_binning()
        self._show_image_mode()
        fov_w, fov_h = common_utils.format_field_of_view(
            scope.runtime_state.optics_status.field_of_view
        )
        self._fov.setText(f'{fov_w} x {fov_h} um')

        self._rows.show()
        live = session.setting('image_output_format.live')
        sequenced = session.setting('image_output_format.sequenced')
        jpg_chosen = 'JPG' in (live, sequenced)
        show_row(self._jpg_quality_row, jpg_chosen)
        self._jpg_quality.blockSignals(True)
        self._jpg_quality.setValue(int(session.setting('jpg_quality')))
        self._jpg_quality.blockSignals(False)
        self._jpg_quality_value.setText(str(session.setting('jpg_quality')))
        self._scale_bar.setChecked(session.scale_bar_enabled)

        mode = scope.camera.image_mode
        binning_hint = image_mode.depth_truncation_warning_active(scope.camera.binning, mode)
        jpg_hint = image_mode.jpg_depth_warning_active(mode, (live, sequenced))
        # Recorded by the logger only when what is shown changes.
        gui_logger.display('BINNING_DEPTH_HINT', binning_hint)
        gui_logger.display('JPG_DEPTH_HINT', jpg_hint)
        show_row(self._binning_hint, binning_hint)
        show_row(self._jpg_hint, jpg_hint)

        show_tips = bool(session.setting('show_tooltips'))
        for widget, text in self._tips:
            widget.setToolTip(text if show_tips else '')
        self._window_actions.redraw()

    def _show_objective(self) -> None:
        scope = self.session.scope
        objective = scope.runtime_state.optics_status.objective
        catalogue = scope.all_objectives
        ids: list[str | None] = [o.id for o in catalogue]
        labels = [o.id for o in catalogue]
        descriptions = [o.description for o in catalogue]
        if isinstance(objective, str):
            current = objective
        else:
            # Unknown: the first item says why, and is no choice.
            ids.insert(0, None)
            labels.insert(0, f'Unknown ({objective.reason})')
            descriptions.insert(0, str(objective))
            current = None
        if ids != self._objective_ids:
            self._objective_ids = ids
            self._objective.clear()
            self._objective.addItems(labels)
            for index, description in enumerate(descriptions):
                self._objective.setItemData(index, description, Qt.ItemDataRole.ToolTipRole)
        self._objective.setCurrentIndex(ids.index(current))

    def _show_labware(self) -> None:
        # A scope with no XY stage has the one plate it sits on, so the row
        # is not offered there, as the Kivy panel hides it.
        show_row(self._labware, self.session.scope.capabilities.has_xy_stage)
        self._labware.setText(self.session.labware_id)

    def _show_frame(self) -> None:
        # A box with an edit not yet committed keeps what is typed; with
        # the camera's frame unknown the boxes are empty.
        frame = self.session.scope.camera.frame_size
        for edit, axis in ((self._frame_width, 'width'), (self._frame_height, 'height')):
            if not edit.isModified():
                edit.setText('' if frame is None else str(getattr(frame, axis)))

    def _show_binning(self) -> None:
        labels = [f'{s}x{s}' for s in self.session.scope.capabilities.camera_binning_sizes]
        factor = self.session.scope.camera.binning
        stored = 'Unknown' if factor is None else f'{factor}x{factor}'
        if stored not in labels:
            labels.append(stored)
        if labels != self._binning_labels:
            self._binning_labels = labels
            self._binning.clear()
            self._binning.addItems(labels)
        self._binning.setCurrentIndex(labels.index(stored))

    def _show_image_mode(self) -> None:
        values = [str(mode) for mode in image_mode.available_modes()]
        stored = str(self.session.scope.camera.image_mode)
        if stored not in values:
            values.append(stored)
        if values != self._mode_values:
            self._mode_values = values
            self._image_mode.clear()
            self._image_mode.addItems([IMAGE_MODE_LABELS.get(value, value) for value in values])
        self._image_mode.setCurrentIndex(values.index(stored))

    def started(self) -> None:
        self.redraw()

    def close_panel(self) -> None:
        self.session.remove_settings_listener(self._settings_changed)
        self.session.remove_status_listener(self._status_edge)
        if self._advanced is not None:
            self._advanced.close_dialog()
        self._window_actions.unmount()
