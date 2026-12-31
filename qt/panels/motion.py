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
  which turns the turret there) and Reset Turret Objective; then, on every
  model, Assign Objective, which asks which objective is in the light path
  (on a turret scope about the slot there, assigned or not), named for the
  active objective once one is known on a scope without a turret and
  labeled plainly on a turret scope, whose buttons name each slot's. The
  active objective is the pressed slot's name or Assign Objective's, as
  Kivy shows it, and is recorded (``OBJECTIVE``). The objective question
  itself is the window's (``qt.objective_question``), shown when the
  Session tells it.
- XY Stage Control, as Kivy's: Home Stage (every axis), then a column per
  axis: the plate position where the stage is, in mm, the box committing a
  typed position as a move to that plate position, Set and Go to its
  bookmark, and its fine and coarse jogs; then the plate map's place, with
  click-to-move; then, on a scope whose owner calibrates its stage (the
  LS720), Calibrate XY, which opens the window's steps
  (``qt.calibration_steps``), and Clear Calibration, which asks first.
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
the stage can reach are the API's; the panel grays its controls while the
session's controls lock says so, and checks nothing else.
- Autofocus and Find Focus, side by side under the focus block
  (``qt.panels.motion_autofocus``).
"""

from __future__ import annotations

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
from _lumascope.modules.coord_transformations import PlateLocation
from _lumascope.modules.scope_session import ScopeSession
from qt.armed_slider import ArmedSlider
from qt import gestures, questions
from qt.commit_box import CommitBox, typed_number
from qt.control_names import name_control
from qt.icon_button import icon_button
from qt.panels import Panel, PanelContext, Section
from qt.panels.motion_autofocus import FOCUS_KINDS, FocusButton
from qt.panels.motion_zstack import ZStack
from qt.panels.rows import centered, heading, push_button, signals_blocked, stacked
from qt.style import crowded

if TYPE_CHECKING:
    from lumascope import AxisPosition, PositionChanged, SettingsChanged, TurretChanged
    from _lumascope.modules.operation import Operation
    from qt.calibration_steps import CalibrationSteps

# How long a run of slider and wheel changes is gathered before the one
# move to where it ended is asked, as the Kivy slider's trigger gathers them.
_Z_SLIDER_SETTLE_MS = 100
# Kivy's Z slider steps 0.1 um; Qt's slider counts whole steps, so it counts tenths.
_Z_SLIDER_STEPS_PER_UM = 10
# Kivy's focus block: 170 dp tall; the jogs and the slider each 40 dp wide.
_FOCUS_BLOCK_HEIGHT = 170
_FOCUS_COLUMN_WIDTH = 40
_Z_JOG_SIZE = QSize(30, 40)


def _position_box(longest: str, name: str) -> CommitBox:
    """The box ``name`` for a position no longer than ``longest``: right-aligned, typing limited to a plain number, as Kivy's float filter."""
    box = name_control(CommitBox(), name)
    box.holds_number(longest)
    validator = QDoubleValidator(box)
    validator.setNotation(QDoubleValidator.Notation.StandardNotation)
    validator.setLocale(QLocale.c())
    box.setValidator(validator)
    box.setAlignment(Qt.AlignmentFlag.AlignRight)
    return box


def _on_two_lines(name: str) -> str:
    """``name`` broken at the space that leaves its longer line shortest, as Kivy's slot buttons wrap a name; one with no space as it is."""
    breaks = [index for index, letter in enumerate(name) if letter == ' ']
    if not breaks:
        return name
    at = min(breaks, key=lambda index: max(index, len(name) - index - 1))
    return f'{name[:at]}\n{name[at + 1 :]}'


def _jog_name(axis: str, direction: int, coarse: bool) -> str:
    """What a jog button is recorded and named as: ``Z_FINE_UP``, ``XY_COARSE_LEFT``."""
    size = 'COARSE' if coarse else 'FINE'
    if axis == 'Z':
        return f'Z_{size}_{"UP" if direction > 0 else "DOWN"}'
    names = {('X', 1): 'RIGHT', ('X', -1): 'LEFT', ('Y', 1): 'FWD', ('Y', -1): 'BACK'}
    return f'XY_{size}_{names[(axis, direction)]}'


class MotionPanel(Panel):
    title = 'Objective Control'
    log_item = 'OBJECTIVE'
    order = 20

    def __init__(self, context: PanelContext) -> None:
        super().__init__(context)
        capabilities = self.session.scope.capabilities
        # Objective Control, in Kivy's order: focus, then the turret or the objective.
        self._objective_section = QWidget()
        # Kivy's VerticalControl; its 5 dp padding is every left section's (``qt.main_window``).
        layout = QVBoxLayout(self._objective_section)
        self._focus_block: QWidget | None = None
        self._focus_buttons: list[FocusButton] = []
        if capabilities.has_focus:
            layout.addWidget(heading('Adjust Focus'))
            self._focus_block = self._build_focus()
            layout.addWidget(self._focus_block)
            # Under the focus block, outside its lock: a run either started stays stoppable.
            focus_row = QHBoxLayout()
            for kind in FOCUS_KINDS:
                button = FocusButton(context, kind)
                focus_row.addWidget(button)
                self._focus_buttons.append(button)
            layout.addLayout(focus_row)
        self._build_objective(layout, has_turret=capabilities.has_turret)
        # Acquire Z Stack at the section's foot, shown with the focus block, as Kivy's.
        self.zstack: ZStack | None = None
        if capabilities.has_focus:
            self.zstack = ZStack(context)
            layout.addWidget(self.zstack)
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
        # The person's last Z move once it is submitted, until it answers.
        self._z_request: Operation | None = None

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
        """Turret Selection, a button per slot and Reset Turret Objective, with a turret; then Assign Objective, labeled where it names the objective."""
        self._turret_buttons: dict[int, QPushButton] = {}
        # The rows the controls lock grays, as Kivy's turret_btn_box,
        # turret_objective_btn_box and assign_objective_box.
        self._objective_rows: list[QWidget] = []
        if has_turret:
            layout.addWidget(heading('Turret Selection'))
            slots = QWidget()
            # Two lines of a name, 7 px above and below them.
            slots.setFixedHeight(46)
            row = QHBoxLayout(slots)
            row.setContentsMargins(0, 0, 0, 0)
            for slot in self.session.turret_objectives:
                button = name_control(QPushButton(), f'TURRET_POS_{slot}')
                button.setCheckable(True)
                button.setToolTip(f'Select turret position {slot}')
                button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
                button.clicked.connect(lambda _checked=False, s=slot: self._turret_pressed(s))
                self._turret_buttons[slot] = button
                row.addWidget(button)
            crowded(*self._turret_buttons.values())
            layout.addWidget(slots)
            self._objective_rows.append(slots)
        # Every model: a person asks which objective is in the light path,
        # as Kivy's assign_objective_box.
        self._assign_button = name_control(QPushButton('Assign Objective'), 'ASSIGN_OBJECTIVE')
        self._assign_button.clicked.connect(lambda _checked=False: self._assign_objective())
        if has_turret:
            reset = name_control(QPushButton('Reset Turret Objective'), 'RESET_TURRET_OBJECTIVE')
            reset.clicked.connect(lambda _checked=False: self._reset_turret_objective())
            self._objective_rows.append(stacked(reset, self._assign_button))
        else:
            # The button names the objective, which does not say what the name is of.
            labeled = QWidget()
            row = QHBoxLayout(labeled)
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(QLabel('Objective'))
            row.addWidget(self._assign_button)
            self._objective_rows.append(centered(labeled))
        layout.addWidget(self._objective_rows[-1])

    def _build_xy(self) -> QWidget:
        """Kivy's XY Stage Control: Home Stage, then an X and a Y column, then the plate map's place."""
        section = QWidget()
        layout = QVBoxLayout(section)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(
            centered(
                push_button(
                    'Home Stage',
                    'Home every axis,\nthen center the stage',
                    'HOME_XY',
                    self._home_stage,
                )
            )
        )

        self._xy_jog_buttons: dict[tuple[str, int, bool], QToolButton] = {}
        columns = QWidget()
        columns.setFixedHeight(_FOCUS_BLOCK_HEIGHT)
        row = QHBoxLayout(columns)
        row.setContentsMargins(0, 0, 0, 0)
        # The plate's far edge, in mm.
        self._x_box = _position_box('-127.76', 'SET_X_POSITION')
        self._y_box = _position_box('-127.76', 'SET_Y_POSITION')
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
            label = QLabel(f'{axis}: (mm)')
            label.setToolTip(label_tip)
            column.addWidget(label, 0, Qt.AlignmentFlag.AlignHCenter)
            column.addWidget(box, 0, Qt.AlignmentFlag.AlignHCenter)
            column.addWidget(
                stacked(
                    push_button(
                        f'Set {axis}',
                        f'Save current {axis} position',
                        f'SET_{axis}_BOOKMARK',
                        lambda a=axis: self._set_bookmark((a,)),
                    ),
                    push_button(
                        f'Go to {axis}',
                        f'Return to saved {axis} position',
                        f'GOTO_{axis}_BOOKMARK',
                        lambda a=axis: self._go_to_bookmark((a,)),
                    ),
                )
            )
            pad = QHBoxLayout()
            pad.addStretch(1)
            for icon, tooltip, direction, coarse in jogs:
                button = icon_button(
                    f'{icon}_normal',
                    tooltip,
                    _jog_name(axis, direction, coarse),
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
        steps = self.context.calibration_steps
        if steps is not None:
            calibration = QHBoxLayout()
            calibration.addWidget(
                push_button(
                    'Calibrate XY...',
                    'Calibrate where the plate sits,\nfrom two corner wells you center',
                    'CALIBRATE_XY',
                    lambda: self._calibrate_xy(steps),
                )
            )
            calibration.addWidget(
                push_button(
                    'Clear Calibration...',
                    'Go back to the shipped XY calibration',
                    'CLEAR_XY_CALIBRATION',
                    self._ask_to_clear_calibration,
                )
            )
            layout.addLayout(calibration)
        return section

    def _build_focus(self) -> QWidget:
        """Kivy's focus block: the jogs, the slider, then the Z box over the stored-Z buttons."""
        block = QWidget()
        block.setFixedHeight(_FOCUS_BLOCK_HEIGHT)
        row = QHBoxLayout(block)
        row.setContentsMargins(0, 0, 0, 0)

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
            button = icon_button(
                f'{icon}_normal',
                tooltip,
                _jog_name('Z', direction, coarse),
                down=f'{icon}_down',
                size=_Z_JOG_SIZE,
            )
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

        # Kivy's Z slider: a cyan track and the objective for a handle. The
        # arrows alone, a tenth of a um a press: a page would jump the
        # objective toward the sample in one key.
        self._z_slider = ArmedSlider(
            Qt.Orientation.Vertical,
            track=(51 / 255, 181 / 255, 229 / 255),
            cursor='objective',
            cursor_size=(30, 40),
            page_keys=False,
        )
        name_control(self._z_slider, 'Z_POSITION_SLIDER')
        # The travel is display: a move past it is the API's refusal,
        # whatever the slider offers.
        travel = self.session.scope.motion.axis_limits('Z')
        self._z_slider.setRange(
            round(travel.min_um * _Z_SLIDER_STEPS_PER_UM),
            round(travel.max_um * _Z_SLIDER_STEPS_PER_UM),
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
        stored.addWidget(QLabel('Z-Position (um)'), 0, Qt.AlignmentFlag.AlignHCenter)
        self._z_box = _position_box('-14000.00', 'Z_POSITION')
        self._z_box.committed.connect(self._z_typed)
        stored.addWidget(centered(self._z_box))
        buttons = QHBoxLayout()
        z_buttons = (
            push_button('Home', 'Lower focus completely', 'HOME_Z', self._home_z),
            push_button(
                'Set Z',
                'Store this Z;\none stored Z is shared\nby every channel',
                'SET_Z_BOOKMARK',
                lambda: self._set_bookmark(('Z',)),
            ),
            push_button(
                'Set All Z',
                'Store Z-value\nfor all channels',
                'SET_ALL_BOOKMARKS',
                self._set_all_bookmarks,
            ),
        )
        crowded(*z_buttons)
        for button in z_buttons:
            buttons.addWidget(button)
        stored.addLayout(buttons)
        stored.addWidget(
            push_button(
                'Go to Set Z',
                'Go to stored Z-value',
                'GOTO_Z_BOOKMARK',
                lambda: self._go_to_bookmark(('Z',)),
            ),
            0,
            Qt.AlignmentFlag.AlignHCenter,
        )
        stored.addStretch(1)
        row.addLayout(stored, 1)
        return block

    # -- the API's events, posted to the UI thread ---------------------------

    def _position_changed(self, changed: PositionChanged) -> None:
        ScopeSession.post_state_to_ui((self, 'motion'), lambda: self.redraw())

    def _turret_changed(self, changed: TurretChanged) -> None:
        ScopeSession.post_state_to_ui((self, 'motion'), lambda: self.redraw())

    def _status_edge(self) -> None:
        ScopeSession.post_state_to_ui((self, 'motion'), lambda: self.redraw())

    def _settings_written(self, changed: SettingsChanged) -> None:
        ScopeSession.post_state_to_ui((self, 'motion'), lambda: self.redraw())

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
        if self.zstack is not None:
            self.zstack.redraw()

    def _draw_objective(self) -> None:
        """The slot buttons and Assign Objective as the API answers them, recorded as Kivy records them."""
        scope = self.session.scope
        turret = scope.motion.turret_status
        slot = turret.slot if turret is not None else None
        config = self.session.turret_objectives
        for position, button in self._turret_buttons.items():
            assigned = config.get(position)
            button.setChecked(position == slot)
            # Four names side by side on one line each are wider than the panel.
            button.setText(f'< {position} >' if assigned is None else _on_two_lines(assigned))
        # The objective, or the refusal that says why it is unknown.
        objective = scope.runtime_state.optics_status.objective
        objective_id = objective if isinstance(objective, str) else None
        # The turret's buttons name each slot's objective, so on a turret
        # scope the button says only what it does.
        self._assign_button.setText(
            'Assign Objective' if self._turret_buttons else objective_id or 'Assign Objective'
        )
        shown = objective_id or f'Unknown ({objective.reason})'
        if self._turret_buttons:
            slots = ' '.join(
                f'{position}={config.get(position) or f"< {position} >"}'
                for position in self._turret_buttons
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
        # holds it, while a move they asked for gathers in the settle, and
        # until that move's request has answered: until the move is written
        # the API's target is the earlier move's, and drawing it would pull
        # the handle back. ``submit_reported`` settles the request before it
        # runs the request's redraw, so that redraw draws the target the
        # request answered: the person's, or the one that stood when the move
        # was refused.
        target = self.session.scope.motion.target_positions.get('Z')
        request = self._z_request
        if (
            target is not None
            and not self._z_slider.isSliderDown()
            and self._z_slider_value is None
            and (request is None or request.done())
        ):
            with signals_blocked(self._z_slider):
                self._z_slider.setValue(round(target * _Z_SLIDER_STEPS_PER_UM))

    # -- requests ----------------------------------------------------------------

    def _jog(self, axis: str, direction: int, coarse: bool) -> None:
        gui_logger.button(_jog_name(axis, direction, coarse))
        gestures.jog(self.session, axis, direction, coarse, self.redraw)

    def _plate_typed(self, axis: str, box: CommitBox, text: str) -> None:
        mm = typed_number(text)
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
        um = typed_number(text)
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
        self._z_request = gestures.submit_move(
            self.session, 'MOVE_Z', lambda: motion.start_move_z(um), self.redraw
        )
        if self._z_request is None:
            # Locked, nothing submitted, so no request's redraw will come: the
            # slider leaves the value nobody moved to now.
            self.redraw()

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
        step_index = editor.protocol.nearest_step_index(x_mm=x_mm, y_mm=y_mm)
        where = f'right plate=({x_mm:.2f},{y_mm:.2f})'
        if step_index is None:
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

    def _calibrate_xy(self, steps: CalibrationSteps) -> None:
        gui_logger.button('CALIBRATE_XY')
        steps.open()

    def _ask_to_clear_calibration(self) -> None:
        gui_logger.button('CLEAR_XY_CALIBRATION')
        questions.ask(
            self._xy_group.window(),
            'Clear Calibration',
            'The stage goes back to the shipped XY calibration. Every protocol step, tile and '
            'bookmark moves with it. To get this calibration back, you must calibrate again.',
            'Clear Calibration',
            'Cancel',
            self._clear_calibration,
        )

    def _clear_calibration(self) -> None:
        gestures.submit_move(
            self.session,
            'CLEAR_XY_CALIBRATION',
            self.session.scope.motion.clear_xy_calibration,
            self.redraw,
        )

    def _home_stage(self) -> None:
        gui_logger.button('HOME_XY')
        self._home('ALL', 'HOME_XY')

    def _home_z(self) -> None:
        gui_logger.button('HOME_Z')
        self._home('Z', 'HOME_Z')

    def _home(self, axis: str, label: str) -> None:
        """Start a home; the request follows its ``Operation`` and reports how it ends.

        The start answers at once (a home asked while one is in flight is
        refused then); the home's own end can be minutes later, when the
        panel is redrawn on the UI thread.
        """
        session = self.session
        if gestures.motion_locked(session, axis):
            return

        # The home's start and end are status edges, which redraw the panel.
        gui_request.submit_reported(
            lambda: session.scope.motion.start_home(axis),
            self.redraw,
            label,
            lane=session.executor_bundle.worker_pool,
        )

    def _turret_pressed(self, slot: int) -> None:
        gui_logger.button(f'TURRET_POS_{slot}')
        motion = self.session.scope.motion
        gui_request.submit_reported(
            lambda: motion.move_turret(slot),
            self.redraw,
            f'TURRET_POS_{slot}',
            lane=self.session.motion_executor,
            budget_of=motion.move_turret,
        )

    def _reset_turret_objective(self) -> None:
        gui_logger.button('RESET_TURRET_OBJECTIVE')
        # The slot cleared is unassigned, so the Session tells the question
        # for it, and Cancel keeps it empty.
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
        if self.zstack is not None:
            self.zstack.close_section()
        motion = self.session.scope.motion
        motion.remove_position_listener(self._position_changed)
        motion.remove_turret_listener(self._turret_changed)
        self._stage_map.plate_clicked.disconnect(self._plate_clicked)
        self._stage_map.plate_right_clicked.disconnect(self._plate_right_clicked)
        self.session.remove_status_listener(self._status_edge)
        self.session.remove_settings_listener(self._settings_written)
