# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Motion panel: the objective and turret, focus (Z), and the XY stage with the plate map's place.

Kivy's two left-panel sections, given as two (``sections``): Objective
Control (``ui/vertical_control.py``: the objective, the turret and focus)
and, on a scope with an XY stage, XY Stage Control (``ui/motion_settings.py``),
which holds the window's one plate map while it is open (``ui/stage.py``):

- Objective Control, in Kivy's order: Adjust Focus over the focus block
  (Z's jogs, the slider, the Z box and the stored-Z buttons), Autofocus,
  then Turret Selection, a button per slot (pressed for the slot the API
  reports in the light path and named for the objective assigned to it,
  which turns the turret there) and Reset Turret Objective; on a scope
  without a turret, Assign Objective, named for the active objective once
  one is known, asks which objective is installed. The active objective is
  the pressed slot's name or Assign Objective's, as Kivy shows it, and is
  recorded (``OBJECTIVE``).
- XY Stage Control, as Kivy's: Home Stage (every axis), then a column per
  axis: the plate position where the stage is, in mm, the box committing a
  typed position as a move to that plate position, Set and Go to its
  bookmark, and its fine and coarse jogs; then the plate map's place, with
  click-to-move.
- Z: a slider spanning Z's travel (``MotionAPI.axis_limits('Z')``, display
  only) at Z's target, the box at the Z the API knows; fine and coarse
  jogs; Home, Set Z, Set All Z, Go to Set Z.

Each section is shown only on a scope with that hardware, as
``scope.capabilities`` answers. Every reading is the API's, taken again at
each redraw; every press goes to the API through ``gui_request`` and
is logged first through ``gui_logger``. Moves are started, not waited on: a
move that fails on its way is the motion monitor's to report. A home's
outcome is read when its operation settles, through ``submit``, so the
executor reports it. Whether a move may happen, how far a jog goes and what
the stage can reach are the API's; the panel greys its controls while the
session's controls lock says so, and checks nothing else.
- Autofocus and Find Focus, side by side under the focus block
  (``qt.panels.motion_autofocus``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import QLocale, QSize, Qt, QTimer
from PySide6.QtGui import QDoubleValidator
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.config_helpers import find_nearest_step
from _lumascope.modules.coord_transformations import PlateLocation
from _lumascope.modules.debounce import debounce
from _lumascope.modules.ui_queue import schedule_ui_latest
from qt.armed_slider import ArmedSlider
from qt import gestures
from qt.commit_box import CommitBox
from qt.icon_button import icon_button
from qt.panels import Panel, PanelContext, Section
from qt.panels.motion_autofocus import FOCUS_KINDS, FocusButton

if TYPE_CHECKING:
    from _lumascope.modules.lumascope_api import AxisPosition, TurretStatus
    from _lumascope.modules.operation import Operation

# How long a run of slider and wheel changes is gathered before the one
# move to where it ended is asked, as the Kivy slider's trigger gathers them.
_Z_SLIDER_SETTLE_MS = 100
# Kivy's Z slider steps 0.1 um; Qt's slider counts whole steps, so it counts tenths.
_Z_SLIDER_STEPS_PER_UM = 10
# Kivy's section labels (Adjust Focus, Turret Selection): 16 sp, in its cyan.
_LABEL_STYLE = 'color: rgb(51, 181, 229); font-size: 16px;'
# Kivy's narrow rows (Reset Turret Objective, Assign Objective, the Z box):
# this share of the column's width, centred.
_NARROW = 0.6
# Kivy's focus block: 170 dp tall; the jogs and the slider each 40 dp wide.
_FOCUS_BLOCK_HEIGHT = 170
_FOCUS_COLUMN_WIDTH = 40
_Z_JOG_SIZE = QSize(30, 40)


def _position_box() -> CommitBox:
    """A box for a position: right-aligned, typing limited to a plain number, as Kivy's float filter."""
    box = CommitBox()
    validator = QDoubleValidator(box)
    validator.setNotation(QDoubleValidator.Notation.StandardNotation)
    validator.setLocale(QLocale.c())
    box.setValidator(validator)
    box.setAlignment(Qt.AlignmentFlag.AlignRight)
    return box


def _typed_number(text: str) -> float | None:
    """The number a box committed, or None for an entry that is no number ('', '-', '.')."""
    try:
        return float(text)
    except ValueError:
        return None


def _button(text: str, tooltip: str, pressed: Callable[[], None]) -> QPushButton:
    button = QPushButton(text)
    button.setToolTip(tooltip)
    button.clicked.connect(lambda _checked=False: pressed())
    return button


def _label(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(_LABEL_STYLE)
    label.setFixedHeight(30)
    return label


def _narrow(widget: QWidget) -> QWidget:
    """``widget`` centred at Kivy's narrow share of the row."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    side = round((1 - _NARROW) * 50)
    layout.addStretch(side)
    layout.addWidget(widget, round(_NARROW * 100))
    layout.addStretch(side)
    return row


class MotionPanel(Panel):
    title = 'Objective Control'
    log_item = 'OBJECTIVE'
    order = 20

    def __init__(self, context: PanelContext) -> None:
        super().__init__(context)
        capabilities = self.session.scope.capabilities
        # Objective Control, in Kivy's order: focus, then the turret or the objective.
        self._objective_section = QWidget()
        layout = QVBoxLayout(self._objective_section)
        layout.setSpacing(5)
        self._focus_block: QWidget | None = None
        self._focus_buttons: list[FocusButton] = []
        if capabilities.has_focus:
            layout.addWidget(_label('Adjust Focus'))
            self._focus_block = self._build_focus()
            layout.addWidget(self._focus_block)
            # Under the focus block, outside its lock: a run either started stays stoppable.
            focus_row = QHBoxLayout()
            focus_row.setSpacing(5)
            for kind in FOCUS_KINDS:
                button = FocusButton(context, kind)
                button.setFixedHeight(30)
                focus_row.addWidget(button)
                self._focus_buttons.append(button)
            layout.addLayout(focus_row)
        self._build_objective(layout, has_turret=capabilities.has_turret)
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
        self._stage_map.plate_right_clicked.connect(self._plate_right_clicked)

        # The slider's newest committed value, gathered while a person moves
        # it; the move is asked once it has settled.
        self._z_slider_value: float | None = None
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

    def _build_objective(self, layout: QVBoxLayout, *, has_turret: bool) -> None:
        """Turret Selection, a button per slot and Reset Turret Objective; or, with no turret, Assign Objective."""
        self._turret_buttons: dict[int, QPushButton] = {}
        # The rows the controls lock greys, as Kivy's turret_btn_box,
        # turret_objective_btn_box and assign_objective_box.
        self._objective_rows: list[QWidget] = []
        self._assign_button: QPushButton | None = None
        if has_turret:
            layout.addWidget(_label('Turret Selection'))
            slots = QWidget()
            slots.setFixedHeight(44)
            row = QHBoxLayout(slots)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(5)
            for slot in self.session.scope.runtime_state.turret_config():
                button = QPushButton()
                button.setCheckable(True)
                button.setToolTip(f'Select turret position {slot}')
                button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
                button.clicked.connect(lambda _checked=False, s=slot: self._turret_pressed(s))
                self._turret_buttons[slot] = button
                row.addWidget(button)
            layout.addWidget(slots)
            reset = QPushButton('Reset Turret Objective')
            reset.clicked.connect(lambda _checked=False: self._reset_turret_objective())
            self._objective_rows += [slots, _narrow(reset)]
            layout.addWidget(self._objective_rows[-1])
        else:
            self._assign_button = QPushButton('Assign Objective')
            self._assign_button.clicked.connect(lambda _checked=False: self._assign_objective())
            self._objective_rows.append(_narrow(self._assign_button))
            layout.addWidget(self._objective_rows[-1])

    def _build_xy(self) -> QWidget:
        """Kivy's XY Stage Control: Home Stage, then an X and a Y column, then the plate map's place."""
        section = QWidget()
        layout = QVBoxLayout(section)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        layout.addWidget(
            _narrow(
                _button('Home Stage', 'Home every axis,\nthen center the stage', self._home_stage)
            )
        )

        self._xy_jog_buttons: dict[tuple[str, int, bool], QToolButton] = {}
        columns = QWidget()
        columns.setFixedHeight(_FOCUS_BLOCK_HEIGHT)
        row = QHBoxLayout(columns)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(5)
        self._x_box = _position_box()
        self._y_box = _position_box()
        # Each axis's jogs in Kivy's order, its icon and tooltip. Y's arrows
        # are Qt's (a step up the screen is a step back in Y, as the plate
        # map is drawn), which Kivy's tooltips agree with and its icons do
        # not: a triage row (M63) until it is decided.
        for axis, box, label_tip, jogs in (
            (
                'X',
                self._x_box,
                'Current X value',
                (
                    ('LL', 'Coarse Left', -1, True),
                    ('L', 'Fine Left', -1, False),
                    ('R', 'Fine Right', +1, False),
                    ('RR', 'Coarse Right', +1, True),
                ),
            ),
            (
                'Y',
                self._y_box,
                '',
                (
                    ('UU', 'Coarse upward', -1, True),
                    ('U', 'Fine upward', -1, False),
                    ('D', 'Fine downward', +1, False),
                    ('DD', 'Coarse downward', +1, True),
                ),
            ),
        ):
            column = QVBoxLayout()
            column.setSpacing(5)
            label = QLabel(f'{axis}: (mm)')
            label.setToolTip(label_tip)
            column.addWidget(label, 0, Qt.AlignmentFlag.AlignHCenter)
            column.addWidget(box)
            column.addWidget(
                _button(
                    f'Set {axis}',
                    f'Save current {axis} position',
                    lambda a=axis: self._set_bookmark((a,)),
                )
            )
            column.addWidget(
                _button(
                    f'Go to {axis}',
                    f'Return to saved {axis} position',
                    lambda a=axis: self._go_to_bookmark((a,)),
                )
            )
            pad = QHBoxLayout()
            pad.setSpacing(5)
            pad.addStretch(1)
            for icon, tooltip, direction, coarse in jogs:
                button = icon_button(
                    f'{icon}_normal',
                    tooltip,
                    down=f'{icon}_down',
                    size=QSize(30 if coarse else 25, 30),
                )
                button.clicked.connect(
                    lambda _checked=False, a=axis, d=direction, c=coarse: self._jog(a, d, c)
                )
                self._xy_jog_buttons[(axis, direction, coarse)] = button
                pad.addWidget(button)
            pad.addStretch(1)
            column.addLayout(pad)
            row.addLayout(column, 1)
        self._x_box.committed.connect(lambda text: self._plate_typed('X', self._x_box, text))
        self._y_box.committed.connect(lambda text: self._plate_typed('Y', self._y_box, text))
        layout.addWidget(columns)

        # Where the window puts its plate map while this section is open.
        self._map_holder = QWidget()
        QVBoxLayout(self._map_holder).setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._map_holder)
        return section

    def _build_focus(self) -> QWidget:
        """Kivy's focus block: the jogs, the slider, then the Z box over the stored-Z buttons."""
        block = QWidget()
        block.setFixedHeight(_FOCUS_BLOCK_HEIGHT)
        row = QHBoxLayout(block)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(5)

        self._z_jog_buttons: dict[tuple[int, bool], QToolButton] = {}
        jogs = QVBoxLayout()
        jogs.setSpacing(2)
        jogs.addStretch(1)
        for icon, tooltip, direction, coarse in (
            ('UU', 'Coarse Up', +1, True),
            ('U', 'Fine Up', +1, False),
            ('D', 'Fine Down', -1, False),
            ('DD', 'Coarse Down', -1, True),
        ):
            button = icon_button(f'{icon}_normal', tooltip, down=f'{icon}_down', size=_Z_JOG_SIZE)
            button.clicked.connect(
                lambda _checked=False, d=direction, c=coarse: self._jog('Z', d, c)
            )
            self._z_jog_buttons[(direction, coarse)] = button
            jogs.addWidget(button, 0, Qt.AlignmentFlag.AlignHCenter)
        jogs.addStretch(1)
        jog_column = QWidget()
        jog_column.setFixedWidth(_FOCUS_COLUMN_WIDTH)
        jog_column.setLayout(jogs)
        row.addWidget(jog_column)

        # Kivy's Z slider: a cyan track and the objective for a handle.
        self._z_slider = ArmedSlider(
            Qt.Orientation.Vertical,
            track=(51 / 255, 181 / 255, 229 / 255),
            cursor='objective',
            cursor_size=(30, 40),
        )
        # The travel is display: a move past it is the API's refusal,
        # whatever the slider offers.
        travel = self.session.scope.motion.axis_limits('Z')
        self._z_slider.setRange(
            round(travel.min_um * _Z_SLIDER_STEPS_PER_UM),
            round(travel.max_um * _Z_SLIDER_STEPS_PER_UM),
        )
        self._z_slider.setPageStep(
            max(1, round((travel.max_um - travel.min_um) * _Z_SLIDER_STEPS_PER_UM / 20))
        )
        self._z_slider.set_by_hand.connect(
            lambda: self._z_slider_moved(self._z_slider.value() / _Z_SLIDER_STEPS_PER_UM)
        )
        slider_column = QVBoxLayout()
        slider_column.setContentsMargins(0, 15, 0, 15)
        slider_column.addWidget(self._z_slider, 1, Qt.AlignmentFlag.AlignHCenter)
        row.addLayout(slider_column)

        stored = QVBoxLayout()
        stored.setContentsMargins(5, 5, 5, 5)
        stored.setSpacing(5)
        stored.addWidget(QLabel('Z-Position (um)'), 0, Qt.AlignmentFlag.AlignHCenter)
        self._z_box = _position_box()
        self._z_box.committed.connect(self._z_typed)
        stored.addWidget(_narrow(self._z_box))
        buttons = QHBoxLayout()
        buttons.setSpacing(5)
        buttons.addWidget(_button('Home', 'Lower focus completely', self._home_z))
        buttons.addWidget(
            _button(
                'Set Z',
                'Store this Z;\none stored Z is shared\nby every channel',
                lambda: self._set_bookmark(('Z',)),
            )
        )
        buttons.addWidget(
            _button('Set All Z', 'Store Z-value\nfor all channels', self._set_all_bookmarks)
        )
        stored.addLayout(buttons)
        stored.addWidget(
            _button('Go to Set Z', 'Go to stored Z-value', lambda: self._go_to_bookmark(('Z',)))
        )
        stored.addStretch(1)
        row.addLayout(stored, 1)
        return block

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
        for widget in (self._xy_group, self._focus_block, *self._objective_rows):
            if widget is not None:
                widget.setEnabled(free)
        self._draw_objective()
        positions = scope.motion.axis_positions
        if self._xy_group is not None:
            self._draw_xy(positions)
        if self._focus_block is not None:
            self._draw_z(positions)

    def _draw_objective(self) -> None:
        """The slot buttons and Assign Objective as the API answers them, recorded as Kivy records them."""
        scope = self.session.scope
        turret = scope.motion.turret_status
        slot = turret.slot if turret is not None else None
        config = scope.runtime_state.turret_config()
        for position, button in self._turret_buttons.items():
            assigned = config.get(position)
            button.setChecked(position == slot)
            button.setText(f'< {position} >' if assigned is None else assigned)
        # The objective, or the refusal that says why it is unknown.
        objective = scope.runtime_state.optics_status.objective
        objective_id = objective if isinstance(objective, str) else None
        if self._assign_button is not None:
            self._assign_button.setText(objective_id or 'Assign Objective')
        shown = objective_id or f'Unknown ({objective.reason})'
        if self._turret_buttons:
            slots = ' '.join(
                f'{position}={button.text()}' for position, button in self._turret_buttons.items()
            )
            shown += f' slot={slot} turret=[{slots}]'
        gui_logger.display('OBJECTIVE', shown)

    def _draw_xy(self, positions: dict[str, AxisPosition]) -> None:
        x_um, y_um = positions['X'].position_um, positions['Y'].position_um
        # A plate position is converted from X and Y together, so both boxes
        # say '--' while either is not known.
        if x_um is None or y_um is None:
            x_text = y_text = '--'
        else:
            plate = self.session.scope.runtime_state.stage_to_plate(x_um, y_um)
            x_text, y_text = format(plate.x_mm, '.2f'), format(plate.y_mm, '.2f')
        self._x_box.show_text(x_text)
        self._y_box.show_text(y_text)
        gui_logger.display('STAGE_POSITION_SHOWN', x_text != '--')
        self._stage_map.update()

    def _draw_z(self, positions: dict[str, AxisPosition]) -> None:
        z = positions['Z']
        gui_logger.display('Z_POSITION_KNOWN', z.position_um is not None)
        self._z_box.show_text('--' if z.position_um is None else format(z.position_um, '.2f'))
        # The slider is where Z is going; it is left alone while a person
        # holds it or a move they asked for is gathering.
        target = self.session.scope.motion.target_positions.get('Z')
        if (
            target is not None
            and not self._z_slider.isSliderDown()
            and self._z_slider_value is None
        ):
            blocked = self._z_slider.blockSignals(True)
            self._z_slider.setValue(round(target * _Z_SLIDER_STEPS_PER_UM))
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
        gestures.jog(self.session, axis, direction, coarse, self.redraw)

    def _plate_typed(self, axis: str, box: CommitBox, text: str) -> None:
        mm = _typed_number(text)
        if mm is None:
            # An entry the box takes but that is no number is still the person
            # at this control: nothing moves, the box shows the API's reading
            # again, and both are recorded, as Kivy's.
            self.redraw()
            gui_logger.button(f'SET_{axis}_POSITION', f'refused: {text!r}')
            gui_logger.text_input(f'SET_{axis}_POSITION_APPLIED', box.text())
            return
        gui_logger.button(f'SET_{axis}_POSITION', f'plate_mm={mm:.3f}')
        # The typed number goes to the API in the frame it was typed in; the
        # API converts it and bounds it, so a refusal names the number typed.
        at = (
            PlateLocation(x_mm=mm, y_mm=None, z_um=None)
            if axis == 'X'
            else PlateLocation(x_mm=None, y_mm=mm, z_um=None)
        )
        motion = self.session.scope.motion
        gestures.submit_move(
            self.session, f'MOVE_{axis}', lambda: motion.start_move_to_plate(at), self.redraw
        )

    def _z_typed(self, text: str) -> None:
        gui_logger.text_input('Z_POSITION', text)
        um = _typed_number(text)
        if um is None:
            self.redraw()
            gui_logger.text_input('Z_POSITION_APPLIED', self._z_box.text())
            return
        self._move_z(um)

    def _z_slider_moved(self, um: float) -> None:
        if self._z_slider.isSliderDown():
            return
        self._z_slider_value = um
        self._z_slider_settle.start()

    def _move_to_slider_z(self) -> None:
        value = self._z_slider_value
        self._z_slider_value = None
        if value is None:
            return
        self._move_z(value)
        gui_logger.slider('Z_POSITION', value)

    def _move_z(self, um: float) -> None:
        motion = self.session.scope.motion
        gestures.submit_move(self.session, 'MOVE_Z', lambda: motion.start_move_z(um), self.redraw)

    def _plate_clicked(self, x_mm: float, y_mm: float) -> None:
        # Not offered without an XY stage or while the controls are locked, as Kivy's.
        if not gestures.xy_gestures_offered(self.session):
            return
        gui_logger.button('STAGE_CLICK', f'left plate=({x_mm:.2f},{y_mm:.2f})')
        # The plate is drawn wider than the stage reaches: the API moves as
        # near the point as the stage goes, and logs the point used.
        at = PlateLocation(x_mm=x_mm, y_mm=y_mm, z_um=None)
        motion = self.session.scope.motion
        gestures.submit_move(
            self.session,
            'STAGE_CLICK',
            lambda: motion.start_move_to_plate_nearest(at),
            self.redraw,
        )

    def _plate_right_clicked(self, x_mm: float, y_mm: float) -> None:
        """Go to the open protocol's step nearest the point, as Kivy's map; offered as the left click."""
        if not gestures.xy_gestures_offered(self.session):
            return
        editor = self.context.protocol_editor()
        step_index = find_nearest_step(x_mm, y_mm, editor.protocol)
        where = f'right plate=({x_mm:.2f},{y_mm:.2f})'
        if step_index == -1:
            gui_logger.button('STAGE_CLICK', f'{where} step=none')
            return
        gui_logger.button('STAGE_CLICK', f'{where} step={step_index}')
        editor.go_to_step(step_index)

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
        session = self.session
        gestures.submit_move(
            session, label, lambda: session.start_go_to_bookmark(axes), self.redraw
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
        if gestures.motion_locked(session, axis):
            return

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
        for button in self._focus_buttons:
            button.release()
        motion = self.session.scope.motion
        motion.remove_position_listener(self._position_changed)
        motion.remove_turret_listener(self._turret_changed)
        self._stage_map.plate_clicked.disconnect(self._plate_clicked)
        self._stage_map.plate_right_clicked.disconnect(self._plate_right_clicked)
        self.session.remove_status_listener(self._status_edge)
        self.session.remove_settings_listener(self._settings_written)
