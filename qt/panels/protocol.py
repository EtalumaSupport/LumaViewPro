# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Protocol panel: the person's protocol, its steps, its z-stack and tiling, and its runs.

The panel shows the protocol a person is editing, the Session's
``shown_protocol`` (New, Load and Save act on it), and keeps none of its
own, as the Kivy window's protocol panel; the protocol is the API's
object, and every change to it is a Session member (``new_shown_protocol``,
``open_protocol``, ``save_protocol``, ``add_step``, ``update_step``,
``delete_step``, ``rename_step``, ``set_protocol_schedule``,
``set_protocol_file_name_prefix``, ``set_protocol_labware``, ``apply_tiling``,
``apply_zstacking``, ``point_steps_at_turret_slot``), run on the UI thread
through ``gui_request.run_reported`` as Kivy's are; an open and a go-to wait on
the lanes and are sent to the worker pool. Every refusal is the member's,
reported as the person's answer; the panel then draws the protocol as it is.

The step pointer -- which step the panel shows -- is the panel's own view
state. A person's navigation moves it only once ``start_go_to_step`` has
returned without a refusal; a run's ``step_started`` moves it to the step
the run is executing, without moving anything.

While one of the panel's edits is on its way, the protocol is the worker's:
the panel draws nothing of it until that edit's redraw, so it never reads a
protocol part-way through a change.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import QLocale, QSize, Qt
from PySide6.QtGui import QIntValidator
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from _lumascope.modules import common_utils, gui_logger, gui_request
from _lumascope.modules.protocol import schedule_from_parts, schedule_parts
from _lumascope.modules.scope_session import ScopeSession
from qt import questions
from qt.commit_box import CommitBox
from qt.control_names import name_control
from qt.dispatch import leave_field
from qt.icon_button import icon_button
from qt.panels import Panel, PanelContext, Section
from qt.panels.protocol_runs import ProtocolRuns
from qt.panels.protocol_steps import StepTableModel
from qt.panels.rows import centered, heading
from qt.widths import TextBox

if TYPE_CHECKING:
    from lumascope import SettingsChanged
    from _lumascope.modules.operation import Operation
    from _lumascope.modules.protocol import Protocol

logger = logging.getLogger('LVP.qt.protocol')


# Kivy's step arrows: 30 dp square.
_STEP_ARROW = QSize(30, 30)
# The longest step count the step boxes are sized for.
_MOST_STEPS = '9999'


def _row(*widgets: QWidget, packed: bool = False) -> QWidget:
    """One of Kivy's 30 dp rows, ``widgets`` left to right, 5 dp apart; ``packed``, the room left over is at its end."""
    holder = QWidget()
    layout = QHBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    for widget in widgets:
        layout.addWidget(widget)
    if packed:
        layout.addStretch(1)
    return holder


def _label(text: str, tooltip: str, width: int = 75) -> QLabel:
    """A row's label at Kivy's fixed width."""
    label = QLabel(text)
    label.setToolTip(tooltip)
    label.setFixedWidth(width)
    return label


def _button(text: str, tip: str, name: str, pressed: Callable[[], None]) -> QPushButton:
    button = name_control(QPushButton(text), name)
    button.setToolTip(tip)
    button.clicked.connect(lambda _checked=False: pressed())
    return button


def _schedule_name(label: str, part: int) -> str:
    """What box ``part`` of a schedule is recorded and named as: ``PROTOCOL_PERIOD_HOURS``."""
    return f'{label}_{("HOURS", "MINUTES", "SECONDS")[part]}'


class ProtocolPanel(Panel):
    title = 'Protocol'
    log_item = 'PROTOCOL'
    order = 40

    def __init__(self, context: PanelContext) -> None:
        super().__init__(context)
        session = self.session
        capabilities = session.scope.capabilities
        # The step shown, from 0, with the protocol it was set against; read through ``curr_step``.
        self._step_pointer: tuple[Protocol, int] = (self.protocol, -1)
        # The name of a remembered protocol the start-up open refused, kept on
        # screen over the empty protocol so the person knows which to reload.
        self._kept_name = ''
        # The panel's edits still on their way to the worker.
        self._in_flight = 0
        # The steps table is read again only when a change may have touched it.
        self._steps_dirty = True
        # Whether the protocol has unsaved changes, as last read with its steps.
        self._unsaved = False
        self._closed = False

        outer = QVBoxLayout(self)

        # ---- time settings ----
        outer.addWidget(heading('Time Settings', 'Set Interval and Duration for time lapse'))
        # Each its hours, minutes and seconds boxes.
        self.period = self._schedule_boxes('period', 'PROTOCOL_PERIOD')
        self.duration = self._schedule_boxes('duration', 'PROTOCOL_DURATION')
        for words, tip, boxes in (
            ('Interval', 'Interval between acquisitions', self.period),
            ('Duration', 'Total length of Protocol', self.duration),
        ):
            hours, minutes, seconds = boxes
            outer.addWidget(
                _row(
                    _label(words, tip, 95),
                    hours,
                    QLabel('h'),
                    minutes,
                    QLabel('m'),
                    seconds,
                    QLabel('s'),
                    packed=True,
                )
            )
        self.labware = name_control(QComboBox(), 'LABWARE')
        self.labware.setToolTip('Select Labware to be used in the Protocol')
        for plate in session.scope.all_labware:
            self.labware.addItem(plate.id)
        self.labware.activated.connect(self._labware_chosen)
        if capabilities.has_xy_stage:
            outer.addWidget(centered(self.labware))
        else:
            self.labware.hide()

        # ---- the file ----
        self.new_button = _button(
            'New',
            'Create a New Protocol with the existing current Labware, Objective, and Channels '
            'set to acquire',
            'NEW_PROTOCOL',
            self._new_pressed,
        )
        self.load_button = _button(
            'Load', 'Load saved Protocol', 'LOAD_PROTOCOL', self._load_pressed
        )
        self.save_button = _button('Save', 'Save Protocol', 'SAVE_PROTOCOL', self._save_pressed)
        self.save_as_button = _button(
            'Save As',
            'Save Protocol with a new filename',
            'SAVE_PROTOCOL_AS',
            self._save_as_pressed,
        )
        outer.addWidget(
            _row(self.new_button, self.load_button, self.save_button, self.save_as_button)
        )
        # Shown as written: its words come from outside the window and may hold < or &.
        self.advisory = QLabel('')
        self.advisory.setTextFormat(Qt.TextFormat.PlainText)
        self.advisory.setWordWrap(True)
        self.advisory.setStyleSheet('color: #c80;')
        outer.addWidget(self.advisory)

        # Where the window puts its plate map while Protocol is open, under
        # the file's rows, as Kivy's ``protocol_stage_holder_id``.
        self._map_holder = QWidget()
        QVBoxLayout(self._map_holder).setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self._map_holder)

        # The protocol's file name, shown in a box nobody types in, as Kivy's.
        self.file_name = name_control(TextBox(), 'PROTOCOL_FILE')
        self.file_name.holds_name()
        self.file_name.setObjectName('protocol_file_name')
        self.file_name.setPlaceholderText('Protocol Filename')
        self.file_name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.file_name.setEnabled(False)
        outer.addWidget(_row(_label('Protocol', 'Current Protocol loaded'), self.file_name))
        self.capture_root = name_control(CommitBox(), 'CAPTURE_ROOT')
        self.capture_root.holds_name()
        self.capture_root.setPlaceholderText('Filename prefix')
        self.capture_root.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.capture_root.committed.connect(self._capture_root_typed)
        outer.addWidget(_row(_label('Root', 'Prefix of saved files'), self.capture_root))

        # ---- the steps ----
        # The step table, the one departure from Kivy's layout Eric chose (P7).
        self.steps_model = StepTableModel()
        self.steps_view = name_control(QTableView(), 'PROTOCOL_STEP_ROW')
        self.steps_view.setModel(self.steps_model)
        self.steps_view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.steps_view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.steps_view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.steps_view.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.steps_view.verticalHeader().setDefaultSectionSize(20)
        self.steps_view.setMinimumHeight(180)
        self.steps_view.clicked.connect(self._row_clicked)
        outer.addWidget(self.steps_view)

        self.step_name = name_control(CommitBox(), 'STEP_NAME')
        self.step_name.holds_name()
        self.step_name.setPlaceholderText('Step Name')
        self.step_name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.step_name.committed.connect(self._step_name_typed)
        outer.addWidget(
            _row(_label('Step Name', 'Label and Image filename for current Step'), self.step_name)
        )
        self.prev_button = icon_button(
            'L_normal', 'Move to previous Step', 'PREV_STEP', down='L_down', size=_STEP_ARROW
        )
        self.prev_button.clicked.connect(lambda _checked=False: self._prev_pressed())
        self.next_button = icon_button(
            'R_normal', 'Move to next Step', 'NEXT_STEP', down='R_down', size=_STEP_ARROW
        )
        self.next_button.clicked.connect(lambda _checked=False: self._next_pressed())
        self.step_number = name_control(CommitBox(), 'STEP_NUMBER')
        self.step_number.holds_number(_MOST_STEPS)
        self.step_number.setValidator(QIntValidator(self))
        self.step_number.validator().setLocale(QLocale.c())
        self.step_number.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.step_number.setToolTip('Enter desired Step ID number')
        self.step_number.committed.connect(self._step_number_typed)
        self.step_total = name_control(TextBox(), 'STEP_TOTAL')
        self.step_total.setText('0')
        self.step_total.holds_number(_MOST_STEPS)
        self.step_total.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.step_total.setToolTip('Total number of Steps')
        self.step_total.setEnabled(False)
        outer.addWidget(
            _row(
                _label('Step', 'Step ID number in Protocol'),
                self.prev_button,
                self.step_number,
                QLabel('of'),
                self.step_total,
                self.next_button,
                packed=True,
            )
        )
        self.focus_z = QLabel('')
        if capabilities.has_focus:
            outer.addWidget(
                _row(
                    _label(
                        'Focus',
                        'Z position for this step. To set it, select the step, focus, and click '
                        'Change; Save Focus changes no step.',
                    ),
                    self.focus_z,
                )
            )
        self.delete_button = _button(
            'Delete', 'Delete current Step', 'DELETE_STEP', self._delete_pressed
        )
        self.change_button = _button(
            'Change',
            'Update settings for current Step including XYZ location,AF,AG/AE,Channel,turret '
            'position, and Step label',
            'MODIFY_STEP',
            self._change_pressed,
        )
        self.add_button = _button(
            'Add', 'Add Step after current Step', 'INSERT_STEP', self._add_pressed
        )
        outer.addWidget(_row(self.delete_button, self.change_button, self.add_button))

        # ---- tiling and z-stacking ----
        self.tiling = name_control(QComboBox(), 'TILING')
        self.tiling.setToolTip('The tile grid New and Apply use')
        tiling_config = session.tiling_config
        self.tiling.addItems(list(tiling_config.available))
        self.tiling.setCurrentText(tiling_config.default)
        self.tiling.activated.connect(self._tiling_picked)
        self.apply_tiling_button = _button(
            'Apply', 'Tile the steps not yet tiled', 'APPLY_TILING', self._apply_tiling_pressed
        )
        tiling_row = _row(
            _label('Tiling', 'The tile grid New and Apply use'),
            self.tiling,
            QWidget(),
            self.apply_tiling_button,
        )
        outer.addWidget(tiling_row)
        if not capabilities.has_xy_stage:
            # No stage to tile with: the row is hidden, as Kivy's, and New makes untiled steps.
            tiling_row.hide()
            self.tiling.setCurrentText('1x1')
        self.apply_zstack_button = _button(
            'Apply',
            'Create Z-stack around unstacked Steps',
            'APPLY_ZSTACKING',
            self._apply_zstacking_pressed,
        )
        self.use_zstack = name_control(QCheckBox('Enable Z-Stack'), 'ACQUIRE_ZSTACK')
        self.use_zstack.setToolTip(
            'Use the Z-stack settings in Objective Control\nwhen New or Add makes steps'
        )
        self.use_zstack.toggled.connect(
            lambda checked: gui_logger.toggle('ACQUIRE_ZSTACK', checked)
        )
        if capabilities.has_focus:
            stacking = _label('Z-Stacking', 'Use the Z-stack settings in Objective Control')
            outer.addWidget(_row(stacking, QWidget(), self.apply_zstack_button))
            outer.addWidget(self.use_zstack)
        # Engineering mode's switch: a run's frames are taken and shown but no file is written.
        self.disable_saving = name_control(
            QCheckBox('Disable image saving'), 'PROTOCOL_DISABLE_IMAGE_SAVING'
        )
        self.disable_saving.clicked.connect(
            lambda checked: gui_logger.toggle('PROTOCOL_DISABLE_IMAGE_SAVING', checked)
        )
        if session.engineering_mode:
            outer.addWidget(self.disable_saving)

        outer.addStretch(1)

        # ---- the runs: the section's footer, in view whatever the scroll ----
        self.runs = ProtocolRuns(self)
        if not capabilities.has_focus:
            self.runs.hide_autofocus()

        self._editing_widgets: tuple[QWidget, ...] = (
            self.new_button,
            self.load_button,
            self.save_button,
            self.save_as_button,
            self.capture_root,
            self.labware,
            *self.period,
            *self.duration,
            self.prev_button,
            self.next_button,
            self.step_number,
            self.step_name,
            self.delete_button,
            self.change_button,
            self.add_button,
            self.tiling,
            self.apply_tiling_button,
            self.use_zstack,
            self.apply_zstack_button,
            self.disable_saving,
            self.steps_view,
        )

        session.add_status_listener(self._status_edge)
        session.add_settings_listener(self._settings_written)
        self.redraw()

    # ---- the API's events ----

    def _status_edge(self) -> None:
        ScopeSession.post_state_to_ui((self, 'status'), lambda: self.redraw())

    def _settings_written(self, changed: SettingsChanged) -> None:
        if 'protocol.labware' in changed.paths or 'protocol' in changed.paths:
            ScopeSession.post_state_to_ui((self, 'labware'), lambda: self._draw_labware())

    def sections(self) -> list[Section]:
        return [Section(self.title, self.log_item, self, self._map_holder, self.runs)]

    @property
    def protocol(self) -> Protocol:
        """The protocol the person has open, the Session's: read at each use, never kept."""
        return self.session.shown_protocol

    @property
    def curr_step(self) -> int:
        """The current step's index in the shown protocol; -1 for none.

        Kept with the protocol it was set against: a Load, New or the
        start-up open replaces the Session's protocol on the worker before
        the panel draws it, and in that window the index would name a step
        of a protocol the person has not seen. It names no step instead, so
        a press on the current step is refused by the API rather than acting
        on that one.
        """
        protocol, index = self._step_pointer
        return index if protocol is self.protocol else -1

    @curr_step.setter
    def curr_step(self, index: int) -> None:
        self._step_pointer = (self.protocol, index)

    def start_questions_settled(self) -> None:
        """Open the protocol the last session left, once the start's questions are settled.

        Whether the scope can perform it depends on what the turret carries,
        which the objective question may have just assigned, so it opens
        after the answer, as Kivy's. Non-navigating: it fills the panel without driving the stage. A
        refused open keeps the remembered path, whose name the panel shows
        over an empty protocol.
        """
        opened: list[Protocol | None] = []

        def _show() -> None:
            if opened and opened[0] is not None:
                self._adopt(opened[0], navigate=False)
                return
            remembered = self.session.setting('protocol.filepath')
            self._kept_name = os.path.basename(remembered) if remembered else ''
            self.redraw()

        # Nobody asked for this open: a refusal is reported unasked, as Kivy's.
        self._send(
            'LOAD_PROTOCOL',
            lambda: gui_request.run_unasked(
                lambda: opened.append(self.session.open_remembered_protocol()), 'LOAD_PROTOCOL'
            ),
            _show,
        )

    # ---- requests ----

    def _edit(
        self, label: str, call: Callable[[], object], then: Callable[[], None] | None = None
    ) -> None:
        """Change the protocol here, on the UI thread, as Kivy does; then ``then`` and a redraw.

        Run inline, so a refused edit is known in the input that made it and
        a start pressed straight off it starts nothing.
        """

        def _done() -> None:
            self._steps_dirty = True
            if self._closed:
                return
            if then is not None:
                then()
            self.redraw()

        gui_request.run_reported(call, _done, label)

    def _send(
        self, label: str, call: Callable[[], object], then: Callable[[], None] | None = None
    ) -> None:
        """Send a request that waits on the lanes (an open, a go-to) to the worker; ``then`` and a redraw once it has run."""
        self._in_flight += 1

        def _done() -> None:
            self._in_flight -= 1
            self._steps_dirty = True
            if self._closed:
                return
            if then is not None:
                then()
            self.redraw()

        gui_request.submit_reported(
            call, _done, label, lane=self.session.executor_bundle.worker_pool
        )

    def go_to_step(self, step_index: int) -> None:
        """Go to step ``step_index`` when the protocol has a step (New on a plate with no wells builds none); the pointer follows."""
        if self.protocol.num_steps <= 0:
            self.curr_step = -1
            self.redraw()
            return
        self._ask_go_to(step_index)

    def _ask_go_to(self, step_index: int) -> None:
        """A person going to step ``step_index``: the Session goes there, or says why not; the pointer follows once it has."""
        protocol = self.protocol
        revision = protocol.step_list_revision
        went: list[int] = []

        def superseded() -> bool:
            # An edit of the step list, or another protocol, landed meanwhile:
            # the index names another step, or none.
            return self.protocol is not protocol or protocol.step_list_revision != revision

        def _go() -> Operation | None:
            if self.protocol is not protocol:
                # A New or a Load while this press waited: the protocol
                # pressed in is no longer the one shown.
                return None
            # Returned, so the request reports how the move ends. The Session
            # refuses a list edited since this press read it.
            going = self.session.start_go_to_step(protocol, step_index, step_list_revision=revision)
            went.append(step_index)
            return going

        def _arrived() -> None:
            if went and not superseded():
                self.curr_step = step_index
                # The step's channel settings in view, as Kivy opens its panel.
                self.context.open_channel_panel()

        self._send('GO_TO_STEP', _go, _arrived)

    def steps_changed(self) -> None:
        """A run wrote into the panel's protocol (an autofocus scan's focus): read its steps again."""
        self._steps_dirty = True
        self.redraw()

    def show_run_step(self, step_index: int) -> None:
        """A run's ``step_started``: point at the step it is executing; nothing moves."""
        self.curr_step = step_index
        self._draw_pointer()

    # ---- the file ----

    @property
    def saving_disabled(self) -> bool:
        """True when the person ticked Disable image saving, shown only in engineering mode.

        A run started from the window passes it on as its ``enable_image_saving``,
        the argument REST and the SDK pass, as Kivy's.
        """
        return self.disable_saving.isChecked()

    def commit_typed_edits(self) -> None:
        """Leave the protocol's own typed boxes, so each commits inline: the period, the duration, the capture root and the step name.

        Only these, as Kivy's: a step number left in its box would move the
        stage.
        """
        for box in (*self.period, *self.duration, self.capture_root, self.step_name):
            if box is box.window().focusWidget():
                leave_field(box)

    def unsaved_changes_text(self) -> str | None:
        """'<name> has unsaved changes.' when the panel's protocol has; else None."""
        protocol = self.protocol
        if not protocol.has_unsaved_changes:
            return None
        name = 'The new protocol' if protocol.file_path is None else protocol.file_path.name
        return f'{name} has unsaved changes.'

    def save_then(self, then: Callable[[], None]) -> None:
        """Save the protocol as Save does (Save As when it has no file), then ``then``; nothing more if the save is cancelled or refused."""
        protocol = self.protocol
        if protocol.file_path is not None:
            path: str | None = str(protocol.file_path)
        else:
            path = self._choose_save_path(protocol)
        if path is None:
            return
        self._save(protocol, path)
        # A refused save is shown by its request, and what was asked does not run.
        if gui_request.refused_in_this_input():
            return
        then()

    def _ask_before_replacing(self, replace: Callable[[], None]) -> None:
        """Run ``replace``, a New or a Load, once unsaved changes are saved or the person chooses not to save them."""
        unsaved = self.unsaved_changes_text()
        if unsaved is None:
            replace()
            return
        questions.ask_to_save(
            self,
            'Unsaved Changes',
            f'{unsaved} Save them first?',
            on_save=lambda: self.save_then(replace),
            on_discard=replace,
            can_save=not self.session.controls_lock.controls_locked,
        )

    def _new_pressed(self) -> None:
        gui_logger.button('NEW_PROTOCOL')
        self._ask_before_replacing(self._new)

    def _new(self) -> None:
        # The two authoring choices live only in this panel's widgets, so the
        # panel states them; the Session builds everything else.
        # No grid picked (a Mixed protocol shown): New is the Session's own default.
        tiling = {'tiling': self.tiling.currentText()} if self.tiling.currentIndex() >= 0 else {}
        use_zstacking = self.use_zstack.isChecked()
        period_s, duration_s = self.protocol.period_s, self.protocol.duration_s
        built: list[Protocol] = []

        def _build() -> None:
            protocol = self.session.new_shown_protocol(
                **tiling, use_zstacking=use_zstacking, period_s=period_s, duration_s=duration_s
            )
            built.append(protocol)
            gui_logger.protocol_action('NEW', f'steps={protocol.num_steps}')

        def _adopt_built() -> None:
            # The move to the first step comes last, once the protocol is the
            # shown one, and is sent to the worker as every go-to is (Kivy's
            # ``new_protocol_ex``): it waits on the lanes.
            if built:
                self._kept_name = ''
                self.curr_step = -1
                self.go_to_step(0)

        self._edit('NEW_PROTOCOL', _build, _adopt_built)

    def _load_pressed(self) -> None:
        gui_logger.button('FILE_CHOOSE_OPEN', 'context=load_protocol')
        # Asked before the picker, as a desktop app asks before Open.
        self._ask_before_replacing(self._choose_and_load)

    def _choose_and_load(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self,
            'Load Protocol',
            str(self.session.folder_to_load_protocol_from),
            'Protocol (*.tsv)',
        )
        if not path:
            gui_logger.select('FILE_CHOOSE', 'context=load_protocol canceled')
            return
        gui_logger.select('FILE_CHOOSE', f'context=load_protocol path={path}')
        self.load(path, navigate=True)

    def load(self, path: str, *, navigate: bool) -> None:
        """Open the protocol at ``path`` through the Session and show it; ``navigate`` goes to its first step."""
        gui_logger.protocol_action('LOAD', path)
        opened: list[Protocol] = []
        self._send(
            'LOAD_PROTOCOL',
            lambda: opened.append(self.session.open_protocol(path)),
            lambda: self._adopt(opened[0], navigate=navigate) if opened else None,
        )

    def _adopt(self, protocol: Protocol, *, navigate: bool) -> None:
        """Draw ``protocol``, which the Session has just opened as the shown protocol."""
        self._kept_name = ''
        self.curr_step = 0 if protocol.num_steps > 0 else -1
        # Tiling is baked into the steps; the picker shows the grid they carry,
        # or no grid, its words the protocol's (Mixed), when they carry none it offers.
        shown = self.tiling.findText(protocol.tiling or '')
        if shown < 0:
            self.tiling.setPlaceholderText(protocol.tiling or '')
        self.tiling.setCurrentIndex(shown)
        self._steps_dirty = True
        self.redraw()
        self._ask_turret_slots(
            protocol, then=(lambda: self.go_to_step(self.curr_step)) if navigate else None
        )

    def _ask_turret_slots(self, protocol: Protocol, then: Callable[[], None] | None) -> None:
        """Ask each turret slot question the Session has about ``protocol``, in turn; then ``then``."""
        pending = list(self.session.turret_slot_questions(protocol))

        def ask_next() -> None:
            if self._closed:
                return
            if not pending:
                if then is not None:
                    then()
                return
            question = pending.pop(0)

            def answered(index: int, question=question) -> None:
                self._edit(
                    'TURRET_SLOT_ANSWER',
                    lambda: self.session.point_steps_at_turret_slot(
                        protocol, question.objective_id, question.choices[index]
                    ),
                    ask_next,
                )

            questions.ask_choice(
                self,
                'Turret Slot',
                question.message,
                [f'Slot {slot}' for slot in question.choices],
                on_choice=answered,
                on_later=ask_next,
            )

        ask_next()

    def _save_pressed(self) -> None:
        # The press that left a refused edit: saving would write the schedule
        # the person just tried to change.
        if gui_request.start_pressed_off_a_refused_edit('Save', None):
            gui_logger.protocol_action('SAVE', '')
            return
        protocol = self.protocol
        if protocol.file_path is None:
            gui_logger.protocol_action('SAVE', '')
            self._save_as_pressed()
            return
        self._save(protocol, str(protocol.file_path))

    def _save_as_pressed(self) -> None:
        gui_logger.button('FILE_SAVE_OPEN', 'context=saveas_protocol')
        # The protocol shown as the dialog opens is the one saved.
        protocol = self.protocol
        path = self._choose_save_path(protocol)
        if path is not None:
            self._save(protocol, path)

    def _choose_save_path(self, protocol: Protocol) -> str | None:
        """The file the person chose to save ``protocol`` as; None when they cancelled.

        The dialog opens where Load does (``folder_to_load_protocol_from``),
        the name of the protocol's file filled in when it has one, as a
        desktop app's Save As.
        """
        start = self.session.folder_to_load_protocol_from
        if protocol.file_path is not None:
            start /= protocol.file_path.name
        dialog = QFileDialog(self, 'Save Protocol As', str(start), 'Protocol (*.tsv)')
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix('tsv')
        if not dialog.exec() or not dialog.selectedFiles():
            gui_logger.select('FILE_SAVE', 'context=saveas_protocol canceled')
            return None
        path = dialog.selectedFiles()[0]
        gui_logger.select('FILE_SAVE', f'context=saveas_protocol path={path}')
        return path

    def _save(self, protocol: Protocol, path: str) -> None:
        gui_logger.protocol_action('SAVE', path)

        # The Session makes the file the next start's when this is still the
        # shown protocol, and not when a New replaced it while Save As was open.
        self._edit('SAVE_PROTOCOL', lambda: self.session.save_protocol(protocol, path))

    def _capture_root_typed(self, text: str) -> None:
        gui_logger.text_input('CAPTURE_ROOT', text)
        protocol = self.protocol
        self._edit(
            'CAPTURE_ROOT', lambda: self.session.set_protocol_file_name_prefix(protocol, text)
        )

    def _schedule_boxes(self, key: str, label: str) -> tuple[CommitBox, CommitBox, CommitBox]:
        """The hours, minutes and seconds boxes of the period or the duration."""
        boxes = CommitBox(), CommitBox(), CommitBox()
        for part, box in enumerate(boxes):
            name_control(box, _schedule_name(label, part))
            # No validator: it would drop a wrong key unsaid and keep the
            # rest, so 2,5 would be taken as 25.
            box.setAlignment(Qt.AlignmentFlag.AlignRight)
            # A week's hours; the three are one width.
            box.holds_number('168')
            box.committed.connect(
                lambda text, part=part: self._schedule_typed(key, part, text, label)
            )
        return boxes

    def _schedule_typed(self, key: str, part: int, text: str, label: str) -> None:
        gui_logger.text_input(_schedule_name(label, part), text)
        protocol = self.protocol

        def _reschedule() -> None:
            schedule = {'period_s': protocol.period_s, 'duration_s': protocol.duration_s}
            parts = list(schedule_parts(key, schedule[f'{key}_s']))
            # The text the box shows is no edit: written back, it would move a
            # schedule shown as the whole second it is within rounding of.
            if text == parts[part]:
                return
            parts[part] = text
            # Read here, inside the edit, so a start pressed straight off a
            # refused entry starts nothing. The Session judges whether the
            # protocol can run it.
            schedule[f'{key}_s'] = schedule_from_parts(key, tuple(parts)).total_seconds()
            self.session.set_protocol_schedule(protocol, **schedule)

        self._edit(label, _reschedule)

    def _labware_chosen(self, index: int) -> None:
        selected = self.labware.itemText(index)
        gui_logger.select('LABWARE', selected)
        protocol = self.protocol

        def _select() -> None:
            # The protocol takes the plate only once the scope has.
            self.session.select_labware(selected)
            self.session.set_protocol_labware(protocol, selected)

        self._edit('LABWARE', _select)

    # ---- the steps ----

    def _row_clicked(self, index) -> None:
        gui_logger.select('PROTOCOL_STEP_ROW', index.row() + 1)
        self.go_to_step(index.row())

    def _prev_pressed(self) -> None:
        gui_logger.button('PREV_STEP')
        self.go_to_step(max(self.curr_step - 1, 0))

    def _next_pressed(self) -> None:
        gui_logger.button('NEXT_STEP')
        self.go_to_step(min(self.curr_step + 1, self.protocol.num_steps - 1))

    def _step_number_typed(self, typed: str) -> None:
        gui_logger.text_input('STEP_NUMBER', typed)
        # The box shows the current step until the move has landed; a number
        # the protocol has no step for is the Session's refusal. An entry that
        # is no number ('', '-') moves nothing, and the box is put back.
        self.step_number.put_back(str(self.curr_step + 1))
        try:
            number = int(typed)
        except ValueError:
            gui_logger.text_input('STEP_NUMBER_APPLIED', self.step_number.text())
            return
        # Asked whatever the list holds: a number with no step is the Session's to refuse.
        self._ask_go_to(number - 1)

    def _step_name_typed(self, text: str) -> None:
        gui_logger.text_input('STEP_NAME', text)
        new_name = common_utils.resolve_step_rename(text)
        if new_name is None or self.curr_step < 0:
            # Blank keeps the step's name; the field shows what it holds.
            self._draw_pointer()
            return
        protocol, step_index = self.protocol, self.curr_step

        def _rename() -> None:
            label = self.session.rename_step(protocol, step_index, new_name)
            gui_logger.protocol_action('RENAME_STEP', f'step={step_index} name={label!r}')

        self._edit('RENAME_STEP', _rename)

    def _delete_pressed(self) -> None:
        protocol, step_index = self.protocol, self.curr_step
        gui_logger.protocol_action('DELETE_STEP', f'curr_step={step_index}')
        deleted: list[int] = []

        def _delete() -> None:
            self.session.delete_step(protocol, step_index)
            deleted.append(max(step_index - 1, 0) if protocol.num_steps > 0 else -1)

        def _after() -> None:
            if deleted and protocol is self.protocol:
                self.curr_step = deleted[0]
                if deleted[0] >= 0:
                    self.go_to_step(deleted[0])

        self._edit('DELETE_STEP', _delete, _after)

    def _change_pressed(self) -> None:
        protocol, step_index = self.protocol, self.curr_step
        gui_logger.protocol_action('MODIFY_STEP', f'curr_step={step_index}')
        channel = self.session.shown_channel.channel
        # A non-blank name field is a rename; blank keeps the step's label.
        label = common_utils.resolve_step_rename(self.step_name.text())
        self._edit(
            'MODIFY_STEP',
            lambda: self.session.update_step(protocol, step_index, channel=channel, label=label),
        )

    def _add_pressed(self) -> None:
        protocol, current = self.protocol, self.curr_step
        gui_logger.protocol_action('INSERT_STEP', f'after_current=True curr_step={current}')
        use_zstacking = self.use_zstack.isChecked()
        shown = self.session.shown_channel.channel
        target: list[int] = []

        def _add() -> None:
            added = self.session.add_step(
                protocol, after_step_index=current, use_zstacking=use_zstacking
            )
            # Of the added steps, the one for the channel being viewed, so
            # adding changes nothing on screen; of a stack's slices, the one
            # nearest where Z stands.
            records = protocol.step_records
            of_shown = [index for index in added if records[index].channel == shown]
            if len(of_shown) > 1:
                z = self.session.scope.motion.axis_positions['Z'].position_um
                if z is not None:
                    of_shown.sort(key=lambda index: abs(records[index].z_um - z))
            target.append(of_shown[0] if of_shown else added[0])

        def _after() -> None:
            if target and protocol is self.protocol:
                self.go_to_step(target[0])

        self._edit('INSERT_STEP', _add, _after)

    def _tiling_picked(self, index: int) -> None:
        gui_logger.select('TILING', self.tiling.itemText(index))
        self._draw_apply_tiling()

    def _draw_apply_tiling(self) -> None:
        # Apply sends the grid picked; with none picked it has nothing to send.
        locked = self.session.controls_lock.controls_locked
        self.apply_tiling_button.setEnabled(not locked and self.tiling.currentIndex() >= 0)

    def _apply_tiling_pressed(self) -> None:
        gui_logger.button('APPLY_TILING')
        protocol, tiling = self.protocol, self.tiling.currentText()
        self._apply('APPLY_TILING', lambda: self.session.apply_tiling(protocol, tiling))

    def _apply_zstacking_pressed(self) -> None:
        gui_logger.button('APPLY_ZSTACKING')
        protocol = self.protocol
        self._apply('APPLY_ZSTACKING', lambda: self.session.apply_zstacking(protocol))

    def _apply(self, label: str, call: Callable[[], object]) -> None:
        """An Apply: the Session rebuilds the steps; once it has, the stage goes to the current step, as Kivy's."""
        protocol = self.protocol
        applied: list[bool] = []

        def _rebuild() -> None:
            call()
            applied.append(True)

        def _go() -> None:
            if applied and protocol is self.protocol and self.curr_step >= 0:
                self.go_to_step(self.curr_step)

        self._edit(label, _rebuild, _go)

    # ---- drawing ----

    def redraw(self) -> None:
        """Draw the protocol as it is, the lock as the Session says, and the runs as the engine reports."""
        if self._closed:
            return
        # The whole editor, Save and Save As with it, is grayed while the
        # controls are locked (a run holding the scope, or a recording), as
        # Kivy grays its editing surface; the run buttons are not in it, so a
        # run's abort stays live.
        lock = self.session.controls_lock
        for widget in self._editing_widgets:
            widget.setEnabled(not lock.controls_locked)
        self._draw_apply_tiling()
        # The arrows stop at the list's ends: a display of where the pointer is.
        last = self.protocol.num_steps - 1
        self.prev_button.setEnabled(not lock.controls_locked and 0 < self.curr_step <= last)
        self.next_button.setEnabled(not lock.controls_locked and 0 <= self.curr_step < last)
        self.runs.redraw()
        self._draw_labware()
        if self._in_flight:
            return
        protocol = self.protocol
        self.capture_root.show_text(protocol.file_name_prefix)
        for key, boxes, held_s in (
            ('period', self.period, protocol.period_s),
            ('duration', self.duration, protocol.duration_s),
        ):
            for box, shown in zip(boxes, schedule_parts(key, held_s), strict=True):
                box.show_text(shown)
        if self._steps_dirty:
            self._steps_dirty = False
            steps = protocol.step_records
            self.steps_model.show_steps(steps)
            # The plate map marks the steps where they are.
            self.context.stage_map.show_step_places(protocol.labware_id, steps)
            # A run cannot change the panel's protocol, and the estimate
            # would be asked again at every edge of it: it keeps its words.
            if lock.run_named is None:
                advisory = self.session.protocol_size_advisory(protocol)
                self.advisory.setText('' if advisory is None else advisory.message)
                self.advisory.setVisible(advisory is not None)
            # Read only here, where a change may have touched the protocol:
            # each read writes it out.
            self._unsaved = protocol.has_unsaved_changes
        self._draw_name()
        self._draw_pointer()

    def _draw_name(self) -> None:
        protocol = self.protocol
        # A new protocol's box is blank, under its hint, as Kivy's, until it has changes.
        name = protocol.file_path.name if protocol.file_path is not None else self._kept_name
        if self._unsaved:
            name = f'{name} (unsaved changes)'.lstrip()
        if self.file_name.text() != name:
            self.file_name.setText(name)
            gui_logger.display('PROTOCOL_FILE', name)

    def _draw_labware(self) -> None:
        plate = self.session.labware_id
        if self.labware.currentText() != plate:
            self.labware.setCurrentText(plate)

    def _draw_pointer(self) -> None:
        """Show the step the pointer names: its number, name, focus and row, as the table last read them."""
        num_steps = self.steps_model.rowCount()
        self.step_total.setText(str(num_steps))
        self.step_number.show_text(str(self.curr_step + 1))
        if num_steps <= 0 or not 0 <= self.curr_step < num_steps:
            self.step_name.show_text('')
            self.step_name.setPlaceholderText('Step Name')
            self.focus_z.setText('')
            self.steps_view.clearSelection()
            return
        step = self.steps_model.step(self.curr_step)
        if step.auto_named or step.label == '':
            # A step on its auto name shows it as the hint, the field
            # blank, so typing replaces it; blank means keep. The name is
            # the protocol's, rendered and stored as its fields change.
            self.step_name.show_text('')
            self.step_name.setPlaceholderText(step.name)
        else:
            self.step_name.show_text(step.label)
        self.focus_z.setText('' if step.z_um is None else f'{step.z_um:.0f} um')
        # A run moves the pointer as it goes, so each step it reaches is a line, as Kivy's.
        shown_name = self.step_name.text() or self.step_name.placeholderText()
        gui_logger.display('STEP_POINTER', f'{self.curr_step + 1}/{num_steps} {shown_name}')
        selection = self.steps_view.selectionModel()
        if self.curr_step not in {index.row() for index in selection.selectedRows()}:
            # Scrolled to only when the pointer moves, so a person's scroll stays.
            self.steps_view.selectRow(self.curr_step)
            self.steps_view.scrollTo(self.steps_model.index(self.curr_step, 0))

    def close_panel(self) -> None:
        self._closed = True
        self.runs.close_runs()
        self.session.remove_status_listener(self._status_edge)
        self.session.remove_settings_listener(self._settings_written)
