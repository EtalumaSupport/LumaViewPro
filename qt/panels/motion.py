# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Motion panel: the objective and turret, focus (Z), and the XY stage with the plate map's place.

Kivy's two left-panel sections, given as two (``sections``): Objective
Control (``ui/vertical_control.py``: the objective, the turret and focus)
and, on a scope with an XY stage, XY Stage Control (``ui/motion_settings.py``),
which holds the window's one plate map while it is open (``ui/stage.py``):

- Objective: the active objective, or why it is unknown
  (``runtime_state.optics_status``); on a turret scope a button per slot,
  pressed for the slot the API reports in the light path and named for the
  objective assigned to it, which turns the turret there; Reset Turret
  Objective clears the slot in the light path; on a scope without a turret,
  Assign Objective asks which objective is installed.
- XY: the plate position where the stage is, in mm, each box committing a
  typed position as a move to that plate position; fine and coarse jogs on
  a pad; Set and Go To bookmarks per axis; Home Stage (every axis); the
  plate map with click-to-move.
- Z: a slider spanning Z's travel (``MotionAPI.axis_limits('Z')``, display
  only) at Z's target, the box at the Z the API knows; fine and coarse
  jogs; Home, Set Z, Set All Z, Go To Set Z.

Each section is shown only on a scope with that hardware, as
``scope.capabilities`` answers. Every reading is the API's, taken again at
each redraw; every press goes to the API through ``gui_request`` and
is logged first through ``gui_logger``. Moves are started, not waited on: a
move that fails on its way is the motion monitor's to report. A home's
outcome is read when its operation settles, through ``submit``, so the
executor reports it. Whether a move may happen, how far a jog goes and what
the stage can reach are the API's; the panel greys its controls while the
session's controls lock says so, and checks nothing else.
- Autofocus, under focus (``qt.panels.motion_autofocus``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import QLocale, Qt, QTimer, Signal
from PySide6.QtGui import QDoubleValidator, QFocusEvent
from PySide6.QtWidgets import (
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.coord_transformations import PlateLocation
from _lumascope.modules.debounce import debounce
from _lumascope.modules.ui_queue import schedule_ui_latest
from qt.armed_slider import ArmedSlider
from qt.panels import Panel, PanelContext, Section
from qt.panels.motion_autofocus import AutofocusButton

if TYPE_CHECKING:
    from _lumascope.modules.lumascope_api import AxisPosition, TurretStatus
    from _lumascope.modules.operation import Operation

# How long a run of slider and wheel changes is gathered before the one
# move to where it ended is asked, as the Kivy slider's trigger gathers them.
_Z_SLIDER_SETTLE_MS = 100


class _PositionBox(QLineEdit):
    """A number box that commits a typed number, and is put back from the API when left uncommitted.

    The validator admits only a number written plainly, so ``committed``
    carries a parsed number: a box left holding something that is not one
    ('', '-', '.') emits ``abandoned`` with its text, and the panel draws the
    API's reading in it again. Commit is Return, or leaving the box after
    an edit; leaving it unedited commits nothing.
    """

    committed = Signal(float, str)
    abandoned = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        validator = QDoubleValidator(self)
        validator.setNotation(QDoubleValidator.Notation.StandardNotation)
        validator.setLocale(QLocale.c())
        self.setValidator(validator)
        self.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.editingFinished.connect(self._finished)

    def _finished(self) -> None:
        if not self.isModified():
            return
        self.setModified(False)
        self.committed.emit(float(self.text()), self.text())

    def focusOutEvent(self, event: QFocusEvent) -> None:
        super().focusOutEvent(event)
        if self.isModified():
            self.setModified(False)
            self.abandoned.emit(self.text())
        else:
            self.abandoned.emit('')

    def show_reading(self, text: str) -> None:
        """Show the API's reading, unless a person is typing in the box."""
        if not self.hasFocus():
            self.setText(text)


def _button(text: str, tooltip: str, pressed: Callable[[], None]) -> QPushButton:
    button = QPushButton(text)
    button.setToolTip(tooltip)
    button.clicked.connect(lambda _checked=False: pressed())
    return button


class MotionPanel(Panel):
    title = 'Objective Control'
    log_item = 'OBJECTIVE'
    order = 20

    def __init__(self, context: PanelContext) -> None:
        super().__init__(context)
        capabilities = self.session.scope.capabilities
        # Objective Control: the objective and turret, then focus.
        self._objective_section = QWidget()
        layout = QVBoxLayout(self._objective_section)
        layout.addWidget(self._build_objective(has_turret=capabilities.has_turret))
        self._z_group = self._build_z() if capabilities.has_focus else None
        self._autofocus: AutofocusButton | None = None
        if self._z_group is not None:
            layout.addWidget(self._z_group)
            # Under the focus block, outside its lock: a run it started stays stoppable.
            self._autofocus = AutofocusButton(context)
            layout.addWidget(self._autofocus)
        layout.addStretch(1)
        # XY Stage Control, on a scope with an XY stage, as Kivy inserts it.
        self._map_holder: QWidget | None = None
        self._xy_section: QWidget | None = None
        self._xy_group = self._build_xy() if capabilities.has_xy_stage else None
        if self._xy_group is not None:
            self._xy_section = QWidget()
            xy_layout = QVBoxLayout(self._xy_section)
            xy_layout.addWidget(self._xy_group)
            xy_layout.addStretch(1)
        self._stage_map = context.stage_map
        self._stage_map.plate_clicked.connect(self._plate_clicked)

        # The slider's newest committed value, gathered while a person moves
        # it; the move is asked once it has settled.
        self._z_slider_value: int | None = None
        self._z_slider_settle = QTimer(self)
        self._z_slider_settle.setSingleShot(True)
        self._z_slider_settle.setInterval(_Z_SLIDER_SETTLE_MS)
        self._z_slider_settle.timeout.connect(self._move_to_slider_z)

        motion = self.session.scope.motion
        motion.add_position_listener(self._position_changed)
        motion.add_turret_listener(self._turret_changed)
        self.session.add_status_listener(self._status_edge)
        self.session.add_settings_listener(self._settings_written)
        self.redraw()

    def sections(self) -> list[Section]:
        shown = [Section(self.title, self.log_item, self._objective_section)]
        if self._xy_section is not None:
            shown.append(
                Section('XY Stage Control', 'XY_STAGE', self._xy_section, self._map_holder)
            )
        return shown

    # -- building ---------------------------------------------------------

    def _build_objective(self, *, has_turret: bool) -> QGroupBox:
        group = QGroupBox('Objective')
        layout = QVBoxLayout(group)
        self._objective_label = QLabel()
        self._objective_label.setWordWrap(True)
        layout.addWidget(self._objective_label)
        self._steps_label = QLabel()
        self._steps_label.setWordWrap(True)
        layout.addWidget(self._steps_label)
        self._turret_buttons: dict[int, QPushButton] = {}
        if has_turret:
            row = QHBoxLayout()
            for slot in self.session.scope.runtime_state.turret_config():
                button = QPushButton()
                button.setCheckable(True)
                button.setToolTip(f'Turn the turret to position {slot}')
                button.clicked.connect(lambda _checked=False, s=slot: self._turret_pressed(s))
                self._turret_buttons[slot] = button
                row.addWidget(button)
            layout.addLayout(row)
            layout.addWidget(
                _button(
                    'Reset Turret Objective',
                    'Clear the objective assigned to the turret position in the light path',
                    self._reset_turret_objective,
                )
            )
        self._assign_button: QPushButton | None = None
        if not has_turret:
            self._assign_button = _button(
                'Assign Objective', 'Choose the objective installed', self._assign_objective
            )
            layout.addWidget(self._assign_button)
        return group

    def _build_xy(self) -> QGroupBox:
        group = QGroupBox('XY stage')
        layout = QVBoxLayout(group)

        boxes = QGridLayout()
        self._x_box = _PositionBox()
        self._y_box = _PositionBox()
        for row, (axis, box) in enumerate((('X', self._x_box), ('Y', self._y_box))):
            boxes.addWidget(QLabel(f'{axis} (mm)'), row, 0)
            boxes.addWidget(box, row, 1)
            boxes.addWidget(
                _button(
                    f'Set {axis}',
                    f'Save the current {axis} position',
                    lambda a=axis: self._set_bookmark((a,)),
                ),
                row,
                2,
            )
            boxes.addWidget(
                _button(
                    f'Go to {axis}',
                    f'Return to the saved {axis} position',
                    lambda a=axis: self._go_to_bookmark((a,)),
                ),
                row,
                3,
            )
        self._x_box.committed.connect(lambda mm, text: self._plate_typed('X', mm, text))
        self._y_box.committed.connect(lambda mm, text: self._plate_typed('Y', mm, text))
        self._x_box.abandoned.connect(lambda text: self._box_abandoned('X', text))
        self._y_box.abandoned.connect(lambda text: self._box_abandoned('Y', text))
        layout.addLayout(boxes)

        # The pad, as the plate map is drawn: Y grows down the plate, so a
        # step up the screen is a step back in Y.
        pad = QGridLayout()
        pad.setSpacing(2)
        self._xy_jog_buttons: dict[tuple[str, int, bool], QPushButton] = {}
        for text, axis, direction, coarse, row, column in (
            ('\u21c8', 'Y', -1, True, 0, 2),
            ('\u2191', 'Y', -1, False, 1, 2),
            ('\u21c7', 'X', -1, True, 2, 0),
            ('\u2190', 'X', -1, False, 2, 1),
            ('\u2192', 'X', +1, False, 2, 3),
            ('\u21c9', 'X', +1, True, 2, 4),
            ('\u2193', 'Y', +1, False, 3, 2),
            ('\u21ca', 'Y', +1, True, 4, 2),
        ):
            button = _button(text, '', lambda a=axis, d=direction, c=coarse: self._jog(a, d, c))
            button.setFixedSize(36, 30)
            self._xy_jog_buttons[(axis, direction, coarse)] = button
            pad.addWidget(button, row, column)
        home = _button('Home', 'Home every axis, then center the stage', self._home_stage)
        home.setFixedSize(56, 30)
        pad.addWidget(home, 2, 2, Qt.AlignmentFlag.AlignCenter)
        pad_row = QHBoxLayout()
        pad_row.addStretch(1)
        pad_row.addLayout(pad)
        pad_row.addStretch(1)
        layout.addLayout(pad_row)

        # Where the window puts its plate map while this section is open.
        self._map_holder = QWidget()
        QVBoxLayout(self._map_holder).setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._map_holder)
        self._xy_state = QLabel()
        layout.addWidget(self._xy_state)
        return group

    def _build_z(self) -> QGroupBox:
        # Three columns, so focus fits above the XY stage without a scroll:
        # the slider over Z's travel, the jogs above and below the Z box (up
        # is up), and the stored-Z buttons.
        group = QGroupBox('Focus (Z)')
        row = QHBoxLayout(group)

        # Kivy's Z slider: a cyan track and the objective for a handle.
        self._z_slider = ArmedSlider(
            Qt.Orientation.Vertical,
            track=(51 / 255, 181 / 255, 229 / 255),
            cursor='objective',
            cursor_size=(30, 40),
        )
        self._z_slider.setMinimumHeight(140)
        # The travel is display: a move past it is the API's refusal,
        # whatever the slider offers.
        travel = self.session.scope.motion.axis_limits('Z')
        self._z_slider.setRange(int(travel.min_um), int(travel.max_um))
        self._z_slider.setPageStep(max(1, int((travel.max_um - travel.min_um) / 20)))
        self._z_slider.set_by_hand.connect(lambda: self._z_slider_moved(self._z_slider.value()))
        row.addWidget(self._z_slider)

        self._z_jog_buttons: dict[tuple[int, bool], QPushButton] = {}

        def jog_button(text: str, direction: int, coarse: bool) -> QPushButton:
            button = _button(text, '', lambda: self._jog('Z', direction, coarse))
            self._z_jog_buttons[(direction, coarse)] = button
            return button

        jogs = QVBoxLayout()
        jogs.addWidget(jog_button('\u21c8 Coarse up', +1, True))
        jogs.addWidget(jog_button('\u2191 Fine up', +1, False))
        z_row = QHBoxLayout()
        z_row.addWidget(QLabel('Z (um)'))
        self._z_box = _PositionBox()
        self._z_box.committed.connect(self._z_typed)
        self._z_box.abandoned.connect(lambda text: self._box_abandoned('Z', text))
        z_row.addWidget(self._z_box)
        jogs.addLayout(z_row)
        jogs.addWidget(jog_button('\u2193 Fine down', -1, False))
        jogs.addWidget(jog_button('\u21ca Coarse down', -1, True))
        row.addLayout(jogs, 1)

        stored = QVBoxLayout()
        stored.addWidget(_button('Home', 'Lower focus completely', self._home_z))
        stored.addWidget(
            _button(
                'Set Z',
                'Store this Z; one stored Z is shared by every channel',
                lambda: self._set_bookmark(('Z',)),
            )
        )
        stored.addWidget(_button('Set All Z', 'Store Z for all channels', self._set_all_bookmarks))
        stored.addWidget(
            _button('Go to Set Z', 'Go to the stored Z', lambda: self._go_to_bookmark(('Z',)))
        )
        self._z_state = QLabel()
        stored.addWidget(self._z_state)
        row.addLayout(stored, 1)
        return group

    # -- the API's events, posted to the UI thread ---------------------------

    def _position_changed(self, axis: str, at: AxisPosition) -> None:
        schedule_ui_latest((self, 'motion'), lambda dt: self.redraw())

    def _turret_changed(self, at: TurretStatus) -> None:
        schedule_ui_latest((self, 'motion'), lambda dt: self.redraw())

    def _status_edge(self) -> None:
        schedule_ui_latest((self, 'motion'), lambda dt: self.redraw())

    def _settings_written(self, paths: tuple[str, ...]) -> None:
        schedule_ui_latest((self, 'motion'), lambda dt: self.redraw())

    # -- drawing ---------------------------------------------------------------

    def redraw(self) -> None:
        """Draw every section as the API answers it now."""
        scope = self.session.scope
        free = not self.session.controls_lock.controls_locked
        for group in (self._xy_group, self._z_group):
            if group is not None:
                group.setEnabled(free)
        for button in self._turret_buttons.values():
            button.setEnabled(free)
        if self._assign_button is not None:
            self._assign_button.setEnabled(free)
        self._draw_objective()
        positions = scope.motion.axis_positions
        if self._xy_group is not None:
            self._draw_xy(positions)
        if self._z_group is not None:
            self._draw_z(positions)

    def _draw_objective(self) -> None:
        scope = self.session.scope
        objective = scope.runtime_state.optics_status.objective
        known = isinstance(objective, str)
        # Not known: the refusal's own words, which say so and why.
        shown = objective if known else str(objective)
        turret = scope.motion.turret_status
        if turret is not None:
            slot = turret.slot
            for position, assigned in scope.runtime_state.turret_config().items():
                button = self._turret_buttons[position]
                button.setChecked(position == slot)
                button.setText(f'< {position} >' if assigned is None else assigned)
            where = (
                f'position {slot}' if slot is not None else f'turret {turret.state.name.lower()}'
            )
            shown = f'{shown} ({where})'
        self._objective_label.setText(shown)
        gui_logger.display('OBJECTIVE', shown)
        # The jog steps are the active objective's; with none known a jog is
        # refused, and the steps are not shown.
        if not known:
            self._steps_label.setVisible(True)
            self._steps_label.setText('Jog steps: no objective')
            return
        motion = scope.motion
        steps = []
        if scope.capabilities.has_xy_stage:
            steps.append(
                f'XY {motion.jog_step_um("X", False):g} / {motion.jog_step_um("X", True):g} um'
            )
        if scope.capabilities.has_focus:
            steps.append(
                f'Z {motion.jog_step_um("Z", False):g} / {motion.jog_step_um("Z", True):g} um'
            )
        # A scope with neither a stage nor a focus motor has no jog to tell of.
        self._steps_label.setVisible(bool(steps))
        self._steps_label.setText('Jog steps (fine / coarse): ' + ', '.join(steps))

    def _draw_xy(self, positions: dict[str, AxisPosition]) -> None:
        x_um, y_um = positions['X'].position_um, positions['Y'].position_um
        # A plate position is converted from X and Y together, so both boxes
        # say '--' while either is not known.
        if x_um is None or y_um is None:
            x_text = y_text = '--'
            well = None
        else:
            plate = self.session.scope.runtime_state.stage_to_plate(x_um, y_um)
            x_text, y_text = format(plate.x_mm, '.2f'), format(plate.y_mm, '.2f')
            well = self.session.scope.labware(self.session.labware_id).get_well_label(
                plate.x_mm, plate.y_mm
            )
        self._x_box.show_reading(x_text)
        self._y_box.show_reading(y_text)
        gui_logger.display('STAGE_POSITION_SHOWN', x_text != '--')
        where = f', well {well}' if x_text != '--' and well else ''
        self._xy_state.setText(
            f'X {positions["X"].state.name.lower()}, Y {positions["Y"].state.name.lower()}{where}\n'
            f'{self.session.labware_id}'
        )
        self._stage_map.update()

    def _draw_z(self, positions: dict[str, AxisPosition]) -> None:
        z = positions['Z']
        gui_logger.display('Z_POSITION_KNOWN', z.position_um is not None)
        self._z_box.show_reading('--' if z.position_um is None else format(z.position_um, '.2f'))
        self._z_state.setText(f'Z {z.state.name.lower()}')
        # The slider is where Z is going; it is left alone while a person
        # holds it or a move they asked for is gathering.
        target = self.session.scope.motion.target_positions.get('Z')
        if (
            target is not None
            and not self._z_slider.isSliderDown()
            and self._z_slider_value is None
        ):
            blocked = self._z_slider.blockSignals(True)
            self._z_slider.setValue(round(target))
            self._z_slider.blockSignals(blocked)

    # -- requests ----------------------------------------------------------------

    @debounce(0.2)
    def _jog(self, axis: str, direction: int, coarse: bool) -> None:
        if axis == 'Z':
            label = f'Z_{"COARSE" if coarse else "FINE"}_{"UP" if direction > 0 else "DOWN"}'
        else:
            names = {('X', 1): 'RIGHT', ('X', -1): 'LEFT', ('Y', 1): 'FWD', ('Y', -1): 'BACK'}
            label = f'XY_{"COARSE" if coarse else "FINE"}_{names[(axis, direction)]}'
        gui_logger.button(label)
        motion = self.session.scope.motion
        gui_request.submit_reported(
            lambda: motion.start_jog(axis, direction, coarse),
            self.redraw,
            f'JOG_{axis}',
            lane=self.session.motion_executor,
        )

    def _plate_typed(self, axis: str, mm: float, text: str) -> None:
        gui_logger.text_input(f'{axis}_POSITION', text)
        gui_logger.button(f'SET_{axis}_POSITION', f'plate_mm={mm:.3f}')
        # The typed number goes to the API in the frame it was typed in; the
        # API converts it and bounds it, so a refusal names the number typed.
        at = (
            PlateLocation(x_mm=mm, y_mm=None, z_um=None)
            if axis == 'X'
            else PlateLocation(x_mm=None, y_mm=mm, z_um=None)
        )
        motion = self.session.scope.motion
        gui_request.submit_reported(
            lambda: motion.start_move_to_plate(at),
            self.redraw,
            f'MOVE_{axis}',
            lane=self.session.motion_executor,
        )

    def _z_typed(self, um: float, text: str) -> None:
        gui_logger.text_input('Z_POSITION', text)
        self._move_z(um)

    def _box_abandoned(self, axis: str, text: str) -> None:
        if text:
            # An entry that is not a number is still the person at this box;
            # nothing moves, and the box shows the API's reading again.
            gui_logger.button(f'SET_{axis}_POSITION', f'refused: {text!r}')
        self.redraw()

    def _z_slider_moved(self, value: int) -> None:
        if self._z_slider.isSliderDown():
            return
        self._z_slider_value = value
        self._z_slider_settle.start()

    def _move_to_slider_z(self) -> None:
        value = self._z_slider_value
        self._z_slider_value = None
        if value is None:
            return
        gui_logger.slider('Z_POSITION', value)
        self._move_z(float(value))

    def _move_z(self, um: float) -> None:
        motion = self.session.scope.motion
        gui_request.submit_reported(
            lambda: motion.start_move_z(um),
            self.redraw,
            'MOVE_Z',
            lane=self.session.motion_executor,
        )

    def _plate_clicked(self, x_mm: float, y_mm: float) -> None:
        gui_logger.button('STAGE_CLICK', f'left plate=({x_mm:.2f},{y_mm:.2f})')
        # The plate is drawn wider than the stage reaches: the API moves as
        # near the point as the stage goes, and logs the point used.
        at = PlateLocation(x_mm=x_mm, y_mm=y_mm, z_um=None)
        motion = self.session.scope.motion
        gui_request.submit_reported(
            lambda: motion.start_move_to_plate_nearest(at),
            self.redraw,
            'STAGE_CLICK',
            lane=self.session.motion_executor,
        )

    def _set_bookmark(self, axes: tuple[str, ...]) -> None:
        label = f'SET_{"_".join(axes)}_BOOKMARK'
        gui_logger.button(label)
        gui_request.submit_reported(
            lambda: self.session.save_bookmark(axes),
            None,
            label,
            lane=self.session.executor_bundle.worker_pool,
        )

    def _set_all_bookmarks(self) -> None:
        gui_logger.button('SET_ALL_BOOKMARKS')
        gui_request.submit_reported(
            self.session.save_all_bookmarks,
            None,
            'SET_ALL_BOOKMARKS',
            lane=self.session.executor_bundle.worker_pool,
        )

    def _go_to_bookmark(self, axes: tuple[str, ...]) -> None:
        label = f'GOTO_{"_".join(axes)}_BOOKMARK'
        gui_logger.button(label)
        gui_request.submit_reported(
            lambda: self.session.start_go_to_bookmark(axes),
            self.redraw,
            label,
            lane=self.session.motion_executor,
        )

    @debounce(1.0)
    def _home_stage(self) -> None:
        gui_logger.button('HOME_XY')
        self._home('ALL', 'HOME_XY')

    @debounce(1.0)
    def _home_z(self) -> None:
        gui_logger.button('HOME_Z')
        self._home('Z', 'HOME_Z')

    def _home(self, axis: str, label: str) -> None:
        """Start a home; its outcome is read when it settles, through ``submit``, so the executor reports it.

        The start answers at once (a home asked while one is in flight is
        refused then); the home's own end can be minutes later.
        """
        session = self.session

        def drawn() -> None:
            self.redraw()
            # A full home turns the turret too: asked when the slot it
            # reached holds no assignment, whatever the home's outcome.
            if axis == 'ALL' and session.scope.capabilities.has_turret:
                self.context.objective.ask()

        def settled(done: Operation) -> None:
            gui_request.submit_reported(
                done.result, drawn, label, lane=session.executor_bundle.worker_pool
            )

        def start() -> None:
            session.scope.motion.start_home(axis).add_done_callback(settled)

        gui_request.submit_reported(
            start, self.redraw, label, lane=session.executor_bundle.worker_pool
        )

    @debounce(0.5)
    def _turret_pressed(self, slot: int) -> None:
        gui_logger.button(f'TURRET_POS_{slot}')
        motion = self.session.scope.motion
        gui_request.submit_reported(
            lambda: motion.move_turret(slot),
            self._after_turret_move,
            f'TURRET_POS_{slot}',
            lane=self.session.motion_executor,
            budget_of=motion.move_turret,
        )

    def _after_turret_move(self) -> None:
        """Draw where the turret is; then ask the objective question, which shows only when one is owed there."""
        self.redraw()
        self.context.objective.ask()

    def _reset_turret_objective(self) -> None:
        gui_logger.button('RESET_TURRET_OBJECTIVE')
        # No question follows: the press is the person saying this slot is
        # empty.
        gui_request.submit_reported(
            self.session.clear_current_turret_objective,
            self.redraw,
            'RESET_TURRET_OBJECTIVE',
            lane=self.session.executor_bundle.worker_pool,
        )

    def _assign_objective(self) -> None:
        gui_logger.button('ASSIGN_OBJECTIVE')
        self.context.objective.ask_to_assign()

    # -- the panel's life ----------------------------------------------------------

    def started(self) -> None:
        self.redraw()

    def close_panel(self) -> None:
        self._z_slider_settle.stop()
        if self._autofocus is not None:
            self._autofocus.release()
        motion = self.session.scope.motion
        motion.remove_position_listener(self._position_changed)
        motion.remove_turret_listener(self._turret_changed)
        self._stage_map.plate_clicked.disconnect(self._plate_clicked)
        self.session.remove_status_listener(self._status_edge)
        self.session.remove_settings_listener(self._settings_written)
