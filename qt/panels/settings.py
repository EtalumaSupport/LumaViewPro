# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Microscope Settings panel: the model and plate shown, the camera's framing and image mode, the save formats, the display toggles.

The everyday rows of the Kivy panel (``ui/microscope_settings.py``); the
rarely touched ones are in the Advanced Settings dialog
(``qt.panels.settings_advanced``), opened from the button at the panel's
foot, beside the support report and the logs zip
(``qt.panels.settings_support``), as Kivy's. On macOS the panel also puts
Settings... (Cmd+,), the same routine as its Advanced Settings button, and
About into the application menu, where a Mac user looks for them; Windows
and Linux have no menu bar, as Kivy has none.

Every row shows what the API holds, read again at each redraw; a change
goes to the API's writer for it (``set_setting``, or the setting's own
member: the camera's image mode, binning and frame, the session's scale
bar) and is shown once the writer has answered. The objective has no row
here, as in Kivy: it is the window's one question's
(``qt.objective_question``). The panel checks no range and pre-checks no refusal: a refused value is reported by
the executor, a clamped frame by the camera's own notice, and the redraw
puts the row back to what is stored.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import typing

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QAction, QKeySequence, QRegularExpressionValidator
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOptionFrame,
    QVBoxLayout,
    QWidget,
)

from _lumascope.modules import binning, common_utils, gui_logger, gui_request, image_mode
from _lumascope.modules.settings_paths import JPG_QUALITY_RANGE
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.scope_parts import Board
from qt.armed_slider import ArmedSlider
from qt.box_layer import BoxLayer
from qt.panels import Panel, PanelContext, show_kept_dialog
from qt.panels.settings_controls import (
    LIVE_IMAGE_FORMAT,
    SEQUENCED_IMAGE_FORMAT,
    SHOW_TOOLTIPS,
    VIDEO_RECORDING_FORMAT,
    SettingRows,
    image_mode_labels,
    image_mode_tip,
    show_row,
)
from qt.panels.rows import DEPTH_TRUNCATION_HINT, advisory, narrow, section_box
from qt.panels.settings_support import SupportActions

if TYPE_CHECKING:
    from lumascope import OpticsChanged, SettingsChanged


# A frame box takes digits only, at most this many; an empty box is put
# back, not sent. The box is as wide as the most it takes.
_FRAME_DIGITS = 6
_DIGITS = rf'\d{{0,{_FRAME_DIGITS}}}'

# The space QLineEdit keeps between its frame and its words on each side
# (Qt's own, ``QLineEditPrivate::horizontalMargin``), which its size hint
# counts and no public member states.
_LINE_EDIT_TEXT_MARGIN = 2


class _FrameBox(QLineEdit):
    """A frame side's box, as wide as its most digits in its font now, and no wider."""

    def __init__(self) -> None:
        super().__init__()
        self.setValidator(QRegularExpressionValidator(_DIGITS))
        self.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        # QLineEdit's own hint, counted the same way, for the digits in
        # place of its 17 'x's.
        option = QStyleOptionFrame()
        self.initStyleOption(option)
        margins = self.textMargins()
        text = (
            self.fontMetrics().horizontalAdvance('9' * _FRAME_DIGITS)
            + 2 * _LINE_EDIT_TEXT_MARGIN
            + margins.left()
            + margins.right()
        )
        size = QSize(text, super().sizeHint().height())
        return self.style().sizeFromContents(QStyle.ContentsType.CT_LineEdit, option, size, self)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()


_JPG_DEPTH_HINT = 'JPG saves 8-bit; the full-depth payload is kept only in TIFF.'


class _FrameEdits:
    """The sides a person typed, sent to the camera one apply at a time, those typed meanwhile kept while one runs.

    A frame apply restarts the camera's grab, which takes seconds on a
    large sensor; a width and then a height committed while the first apply
    runs fold into one more apply with both, rather than queueing one per
    edit. Each apply carries the sides typed since the last and reads every
    other side from the camera's frame as it is sent, after the previous
    apply was answered: the side that apply set, or clamped, never a box's
    text. Lives on the UI thread only: the typed sides are set by a box's
    commit and read by the apply's answer, both posted there.
    """

    def __init__(self, session: ScopeSession, applied: typing.Callable[[], None]) -> None:
        self._session = session
        self._applied = applied
        self._typed: dict[str, int] = {}
        self._in_flight = False

    @property
    def busy(self) -> bool:
        """True while an apply runs or a typed side waits for one."""
        return self._in_flight or bool(self._typed)

    def ask(self, axis: str, value: int) -> None:
        """Ask for ``axis`` (``'width'`` or ``'height'``) at ``value``, the other side as the camera has it."""
        self._typed[axis] = value
        if not self._in_flight:
            self._send()

    def _send(self) -> None:
        typed, self._typed = self._typed, {}
        camera = self._session.scope.camera
        if len(typed) < 2:
            frame = camera.frame_size
            if frame is None:
                # The camera's frame became unknown (the camera went) with one
                # side typed: there is no size to ask for, as with an empty box.
                self._applied()
                return
            typed = {'width': frame.width, 'height': frame.height, **typed}
        width, height = typed['width'], typed['height']
        self._in_flight = True
        gui_request.submit_reported(
            lambda: camera.set_frame_size(width, height),
            self._answered,
            'FRAME_SIZE',
            lane=self._session.camera_executor,
        )

    def _answered(self) -> None:
        self._in_flight = False
        if self._typed:
            self._send()
            return
        self._applied()


class MicroscopeSettingsPanel(Panel):
    title = 'Microscope Settings'
    log_item = 'MICROSCOPE'
    order = 10

    def __init__(self, context: PanelContext) -> None:
        super().__init__(context)
        self._rows = SettingRows(self.session, self.redraw)
        self._frame_edits = _FrameEdits(self.session, self._framing_applied)
        # Values each picker's items stand for, in item order.
        self._binning_labels: list[str] = []
        self._mode_values: list[str] = []
        # Capabilities are set once, at the scope's construction, so the
        # depth the labels name is read once.
        full_depth_bits = self.session.scope.capabilities.camera_full_depth_bits
        self._mode_labels = image_mode_labels(full_depth_bits)
        self._mode_tip = image_mode_tip(full_depth_bits)
        self._advanced = None
        self._support = SupportActions(self.session, self)
        # The macOS application menu's entries, added once the panel is in its window.
        self._app_menu: QMenu | None = None
        self._settings_action: QAction | None = None
        self._about_action: QAction | None = None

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
        # The field of view follows every change of the optics, whatever made
        # it: a turret turn, an assignment, a frame or binning, a REST client.
        # Added, the listener is told the optics now, so the field of view is
        # drawn at the start too.
        self.session.scope.runtime_state.add_optics_listener(self._optics_changed)

    # ---- building ----

    @staticmethod
    def _tip(widget: QWidget, text: str) -> QWidget:
        # Shown or not by Show tooltips, for every hint in the window (``qt.tooltips``).
        widget.setToolTip(text)
        return widget

    def _build_microscope(self) -> QGroupBox:
        box = section_box('Microscope')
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
        return box

    def _build_camera(self) -> QGroupBox:
        box = section_box('Camera')
        form = QFormLayout(box)
        frame = QWidget()
        frame_row = QHBoxLayout(frame)
        frame_row.setContentsMargins(0, 0, 0, 0)
        self._frame_width = _FrameBox()
        self._frame_height = _FrameBox()
        for edit, record, axis in (
            (self._frame_width, 'FRAME_WIDTH', 'width'),
            (self._frame_height, 'FRAME_HEIGHT', 'height'),
        ):
            edit.editingFinished.connect(
                lambda e=edit, r=record, a=axis: self._frame_committed(e, r, a)
            )
        frame_row.addWidget(self._frame_width)
        frame_row.addWidget(QLabel('x'))
        frame_row.addWidget(self._frame_height)
        # The row's width beyond the boxes goes after them, not into the 'x'.
        frame_row.addStretch(1)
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
        self._binning_hint = advisory(DEPTH_TRUNCATION_HINT)
        form.addRow(self._binning_hint)
        self._image_mode = QComboBox()
        self._image_mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self._image_mode.activated.connect(self._image_mode_picked)
        form.addRow(
            self._tip(
                QLabel('Image mode'),
                self._mode_tip,
            ),
            self._image_mode,
        )
        self._jpg_hint = advisory(_JPG_DEPTH_HINT)
        form.addRow(self._jpg_hint)
        return box

    def _build_saving(self) -> QGroupBox:
        box = section_box('Saving')
        form = QFormLayout(box)
        # A picker too wide beside its label (Sequenced image format) goes
        # under it, so the rows fit the panel; the form's own wrap.
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        for row in (LIVE_IMAGE_FORMAT, SEQUENCED_IMAGE_FORMAT):
            form.addRow(self._tip(QLabel(row.text), row.tip), self._rows.widget(row))
        quality = QWidget()
        quality_row = QHBoxLayout(quality)
        quality_row.setContentsMargins(0, 0, 0, 0)
        self._jpg_quality = ArmedSlider(Qt.Orientation.Horizontal)
        # The slider's travel is the store's range, for display; the store
        # judges what is written.
        self._jpg_quality.setRange(*JPG_QUALITY_RANGE)
        self._jpg_quality.valueChanged.connect(lambda v: self._jpg_quality_value.setText(str(v)))
        self._jpg_quality.set_by_hand.connect(self._jpg_quality_released)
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
        return box

    def _build_display(self) -> QGroupBox:
        box = section_box('Display')
        form = QFormLayout(box)
        # Above the crosshairs, as in Kivy's list. The API draws the bar, into
        # a capture's pixels and into each live frame the live view uploads.
        self._scale_bar = QCheckBox()
        self._scale_bar.clicked.connect(self._scale_bar_clicked)
        form.addRow(
            self._tip(
                QLabel('Scale bar'),
                'Burn a scale bar into the lower right corner of a capture.\n'
                'Shown on the live picture and on a capture as it is held.',
            ),
            self._scale_bar,
        )
        self._crosshairs = QCheckBox()
        self._crosshairs.clicked.connect(self._crosshairs_clicked)
        form.addRow(
            self._tip(
                QLabel('Crosshairs'),
                'Draw crosshairs over the live image\n'
                '(a capture also saves a second copy with the overlay)',
            ),
            self._crosshairs,
        )
        self._stretch = QCheckBox()
        self._stretch.clicked.connect(self._stretch_clicked)
        form.addRow(
            self._tip(
                QLabel('Live contrast stretching'),
                "Stretch the live image's contrast to its own range;\n"
                'off while a run holds the scope. Captures are not affected.',
            ),
            self._stretch,
        )
        form.addRow(
            self._tip(QLabel(SHOW_TOOLTIPS.text), SHOW_TOOLTIPS.tip),
            self._rows.widget(SHOW_TOOLTIPS),
        )
        # Kivy's last row, shown in engineering mode alone.
        self._bullseye = QCheckBox()
        self._bullseye.clicked.connect(self._bullseye_clicked)
        form.addRow(QLabel('Enable Bullseye Mode'), self._bullseye)
        return box

    def _build_actions(self) -> QWidget:
        actions = QWidget()
        column = QVBoxLayout(actions)
        column.setContentsMargins(0, 8, 0, 0)
        self._advanced_button = QPushButton('Advanced Settings...')
        self._advanced_button.clicked.connect(self.open_advanced_settings)
        report = QPushButton('Generate Support Report...')
        report.clicked.connect(self._support.generate_support_report)
        zip_logs = QPushButton('Zip Logs Only')
        zip_logs.clicked.connect(self._support.zip_logs_only)
        # At Kivy's narrow share, centred, as the panel's other text buttons:
        # a full-width button reads as a section header.
        for button in (self._advanced_button, report, zip_logs):
            column.addWidget(narrow(button))
        return actions

    # ---- events from the API ----

    def _settings_changed(self, changed: SettingsChanged) -> None:
        ScopeSession.post_state_to_ui((self, 'settings'), lambda: self.redraw())

    def _status_edge(self) -> None:
        ScopeSession.post_state_to_ui((self, 'settings'), lambda: self.redraw())

    def _optics_changed(self, changed: OpticsChanged) -> None:
        ScopeSession.post_state_to_ui((self, 'settings'), lambda: self.redraw())

    # ---- what a person does ----

    def _frame_committed(self, edit: QLineEdit, record: str, axis: str) -> None:
        # Left without an edit (focus passing through): nothing was asked.
        if not edit.isModified():
            return
        typed = edit.text()
        gui_logger.text_input(record, typed)
        # Committed: from here the box shows what the camera answers. The
        # other box is not read: a side not retyped is the camera's.
        edit.setModified(False)
        if not typed.isdigit():
            # An empty box is no request: the box goes back to the frame
            # the camera delivers, and the record says so. Its own side
            # only, so an apply running keeps the other box as typed.
            self._show_camera_side(edit, axis)
            gui_logger.text_input(f'{record}_APPLIED', edit.text())
            return
        self._frame_edits.ask(axis, int(typed))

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
        gui_request.submit_reported(
            lambda: camera.set_binning(binning.binning_size_str_to_int(label)),
            self._framing_applied,
            'BINNING',
            lane=self.session.camera_executor,
        )

    def _image_mode_picked(self, index: int) -> None:
        mode = self._mode_values[index]
        gui_logger.select('IMAGE_MODE', self._mode_labels.get(mode, mode))
        camera = self.session.scope.camera
        gui_request.submit_reported(
            lambda: camera.set_image_mode(mode),
            self.redraw,
            'IMAGE_MODE',
            lane=self.session.camera_executor,
        )

    def _jpg_quality_released(self) -> None:
        quality = self._jpg_quality.value()
        gui_logger.slider('JPG_QUALITY', quality)
        session = self.session
        gui_request.run_reported(
            lambda: session.set_setting('jpg_quality', quality), self.redraw, 'JPG_QUALITY'
        )

    def _scale_bar_clicked(self, checked: bool) -> None:
        gui_logger.toggle('SCALE_BAR', checked)
        session = self.session
        gui_request.submit_reported(
            lambda: session.set_scale_bar_enabled(checked),
            self.redraw,
            'SCALE_BAR',
            lane=session.executor_bundle.worker_pool,
        )

    def _bullseye_clicked(self, checked: bool) -> None:
        # The live view's own preference, as Kivy's, which no file keeps.
        gui_logger.toggle('BULLSEYE', checked)
        self.context.live_view.set_bullseye(checked)

    def _stretch_clicked(self, checked: bool) -> None:
        # The live view's own preference, as Kivy's, which no file keeps.
        gui_logger.toggle('LIVE_HISTOGRAM_EQUALIZATION', checked)
        self.context.live_view.set_contrast_stretch(checked)

    def _crosshairs_clicked(self, checked: bool) -> None:
        # A display preference of this window's live view, held by the view.
        gui_logger.toggle('CROSSHAIRS', checked)
        self.context.live_view.set_crosshairs(checked)

    def open_advanced_settings(self) -> None:
        """Open the Advanced Settings dialog, or raise the one already open."""
        gui_logger.button('OPEN_ADVANCED_SETTINGS')
        from qt.panels.settings_advanced import AdvancedSettingsDialog

        if self._advanced is None:
            self._advanced = AdvancedSettingsDialog(self.session, self.context.rest, self.window())
        show_kept_dialog(self._advanced)

    # ---- drawing ----

    def redraw(self) -> None:
        session = self.session
        scope = session.scope
        lock = session.controls_lock
        self._settings_box.setEnabled(not lock.controls_locked)
        self._advanced_button.setEnabled(not lock.controls_locked)
        self._show_application_menu()

        identity = scope.channel_identity
        next_start = session.model_at_next_start
        self._model.setText(
            identity.model + (f'  ({next_start} at next start)' if next_start else '')
        )

        camera_free = not lock.run_lockout and Board.CAMERA not in scope.unconnected_parts
        for widget in (self._frame_width, self._frame_height, self._binning):
            widget.setEnabled(camera_free)
        self._image_mode.setEnabled(not lock.run_lockout)
        self._crosshairs.setEnabled(not lock.run_lockout)
        self._stretch.setEnabled(not lock.run_lockout)
        show_row(self._bullseye, session.engineering_mode)
        self._show_frame()
        self._show_binning()
        self._show_image_mode()
        fov_w, fov_h = common_utils.format_field_of_view(
            scope.runtime_state.optics_status.field_of_view
        )
        self._fov.setText(f'{fov_w} x {fov_h} um')

        self._rows.show()
        live = session.setting('image_output_format.live')
        run = session.setting('image_output_format.run')
        jpg_chosen = 'JPG' in (live, run)
        show_row(self._jpg_quality_row, jpg_chosen)
        self._jpg_quality.blockSignals(True)
        self._jpg_quality.setValue(int(session.setting('jpg_quality')))
        self._jpg_quality.blockSignals(False)
        self._jpg_quality_value.setText(str(session.setting('jpg_quality')))
        self._scale_bar.setChecked(session.scale_bar_enabled)

        # The binning and JPG hints depend on no channel; the shown one is passed.
        advisories = session.depth_advisories(session.shown_channel.channel)
        binning_hint = advisories.binning
        jpg_hint = advisories.jpg
        # Recorded by the logger only when what is shown changes.
        gui_logger.display('BINNING_DEPTH_HINT', binning_hint)
        gui_logger.display('JPG_DEPTH_HINT', jpg_hint)
        show_row(self._binning_hint, binning_hint)
        show_row(self._jpg_hint, jpg_hint)

    def _show_frame(self) -> None:
        # A box with an edit not yet committed keeps what is typed; with
        # the camera's frame unknown the boxes are empty. While an apply
        # runs or waits, the boxes keep what was typed: the frame the
        # camera has then is the one being replaced.
        if self._frame_edits.busy:
            return
        for edit, axis in ((self._frame_width, 'width'), (self._frame_height, 'height')):
            if not edit.isModified():
                self._show_camera_side(edit, axis)

    def _show_camera_side(self, edit: QLineEdit, axis: str) -> None:
        # One box shows the camera's side as it is now, empty when unknown.
        frame = self.session.scope.camera.frame_size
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
            self._image_mode.addItems([self._mode_labels.get(value, value) for value in values])
        self._image_mode.setCurrentIndex(values.index(stored))

    def started(self) -> None:
        if sys.platform == 'darwin':
            self._add_application_menu()
        self.redraw()

    def _add_application_menu(self) -> None:
        """Put Settings... and About into the macOS application menu.

        Qt moves an action with the about or an application-specific role
        into the application menu and hides the menu that held it once it is
        empty, so the menu bar shows no title of the panel's own. Settings...
        takes the application-specific role, not the preferences role: Qt
        renames a preferences action "Preferences...", the name macOS dropped
        for "Settings..." in Ventura.
        """
        window = self.window()
        assert isinstance(window, QMainWindow), 'the panel is started in its main window'
        menu = window.menuBar().addMenu('LumaViewPro')
        settings = menu.addAction('Settings...')
        settings.setMenuRole(QAction.MenuRole.ApplicationSpecificRole)
        settings.setShortcut(QKeySequence.StandardKey.Preferences)
        settings.triggered.connect(self.open_advanced_settings)
        about = menu.addAction('About LumaViewPro')
        about.setMenuRole(QAction.MenuRole.AboutRole)
        about.triggered.connect(self._support.about)
        self._app_menu = menu
        self._settings_action = settings
        self._about_action = about
        window.findChild(BoxLayer).holding_changed.connect(self._show_application_menu)

    def _show_application_menu(self) -> None:
        """Grey the application menu's entries while a box holds the window, and Settings... under the controls lock.

        The menu reaches its actions without the window's input, which a held
        box keeps (``qt.modality``): greyed, as a Mac app greys its menu
        under an alert, neither opens a window in front of the box.
        """
        if self._app_menu is None:
            return
        held = self.window().findChild(BoxLayer).holds()
        locked = self.session.controls_lock.controls_locked
        self._settings_action.setEnabled(not held and not locked)
        self._about_action.setEnabled(not held)

    def close_panel(self) -> None:
        self.session.remove_settings_listener(self._settings_changed)
        self.session.remove_status_listener(self._status_edge)
        self.session.scope.runtime_state.remove_optics_listener(self._optics_changed)
        if self._advanced is not None:
            self._advanced.close_dialog()
        self._support.close_boxes()
        if self._app_menu is not None:
            # Off the bar, so a Cmd+, during the close opens nothing over a closing session.
            typing.cast(QMainWindow, self.window()).menuBar().removeAction(
                self._app_menu.menuAction()
            )
            self._app_menu = None
            self._settings_action = None
            self._about_action = None
