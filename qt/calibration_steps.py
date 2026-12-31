# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The LS720's Calibrate XY steps: a strip over the top of the image that walks a person through wells A1 and AF48.

One step at a time: seat the plate and go to A1; center A1; center AF48 and
accept. The strip holds nothing, since the person needs the light, the focus,
the objective and the XY arrows to center a well: it lies over the image as a
notice does (``qt.notice_strip``), and the canvas places it between the side
panels (``qt.main_window.Canvas``).

Where the wells are, the drive to each, whether two places calibrate the
stage and the calibration itself are the API's
(``MotionAPI.start_move_to_calibration_well``, ``xy_calibration_wells``,
``calibrate_xy``). A refusal is told as every request's is, and leaves the
strip at the step it was at. One press at a time: no button can be pressed
while one waits for its answer, and Next and Accept only while X and Y are
at rest, since each takes the place the stage is at.
"""

from __future__ import annotations

import dataclasses
import enum
from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from _lumascope.modules import gui_logger
from _lumascope.modules.axes import AxisState
from _lumascope.modules.coord_transformations import StagePosition
from _lumascope.modules.scope_session import ScopeSession
from qt import gestures
from qt.control_names import name_control
from qt.notice_strip import line_sheet

if TYPE_CHECKING:
    from lumascope import PositionChanged
    from _lumascope.modules.operation import Operation
    from qt.live_view import LiveView


class Step(enum.Enum):
    """The three steps, each with what it says."""

    SEAT_THE_PLATE = (
        'Seat the 1536 well plate on the stage. Fit a 4x objective and select it in '
        'Objective Control.'
    )
    CENTER_A1 = (
        'Turn on a light and focus. Center well A1 under the crosshairs: right-click its center '
        'in the image, or use the XY arrows. A1 is a corner: no well lies beyond it on two sides.'
    )
    CENTER_AF48 = (
        'Center well AF48, the opposite corner, the same way. Accept moves every protocol step, '
        'tile and bookmark with the calibration. It lasts until LumaViewPro closes.'
    )


@dataclasses.dataclass(frozen=True)
class _A1Centered:
    """Where the person centered A1, and the index position it was read under: ``calibrate_xy`` takes both back."""

    place: StagePosition
    index_position: StagePosition


class CalibrationSteps(QFrame):
    """The strip, hidden until ``open``; its owner places it (``place``) and releases it as the window closes."""

    def __init__(self, session: ScopeSession, live_view: LiveView, over: QWidget) -> None:
        super().__init__(over)
        self._session = session
        self._live_view = live_view
        self._step = Step.SEAT_THE_PLATE
        self._a1: _A1Centered | None = None
        # A press sent and not yet answered.
        self._waiting = False
        # The strip turned the crosshairs on, and nobody has turned them on or off since.
        self._crosshairs_are_ours = False
        name_control(self, 'CALIBRATE_XY_STEPS')
        self.setObjectName('calibration_steps')
        self.setStyleSheet(line_sheet('calibration_steps'))
        column = QVBoxLayout(self)
        column.setContentsMargins(16, 12, 16, 12)
        self.words = QLabel()
        self.words.setTextFormat(Qt.TextFormat.PlainText)
        self.words.setWordWrap(True)
        column.addWidget(self.words)
        # Under the words, which so have the strip's whole width.
        row = QHBoxLayout()
        row.addStretch(1)
        # Each step's own button, one of them shown at a time, then the two every step may show.
        self.go_to_a1_button = self._button('Go to A1', 'CALIBRATE_XY_GO_TO_A1', self._go_to_a1)
        self.next_button = self._button('Next', 'CALIBRATE_XY_NEXT', self._next)
        self.accept_button = self._button('Accept', 'CALIBRATE_XY_ACCEPT', self._accept)
        self.start_over_button = self._button(
            'Start Over', 'CALIBRATE_XY_START_OVER', self._start_over
        )
        self.cancel_button = self._button('Cancel', 'CALIBRATE_XY_CANCEL', self._close)
        for button in (
            self.go_to_a1_button,
            self.next_button,
            self.accept_button,
            self.start_over_button,
            self.cancel_button,
        ):
            row.addWidget(button)
        row.addStretch(1)
        column.addLayout(row)
        self.hide()
        live_view.crosshairsChanged.connect(self._crosshairs_changed)
        session.scope.motion.add_position_listener(self._position_changed)
        session.add_status_listener(self._status_edge)

    def release(self) -> None:
        """Stop hearing the session and the live view; as the window closes."""
        self._live_view.crosshairsChanged.disconnect(self._crosshairs_changed)
        self._session.scope.motion.remove_position_listener(self._position_changed)
        self._session.remove_status_listener(self._status_edge)

    def _button(self, text: str, name: str, pressed: Callable[[], None]) -> QPushButton:
        """A button of the strip, its press recorded under ``name``."""
        button = name_control(QPushButton(text), name)

        def clicked(_checked: bool = False) -> None:
            gui_logger.button(name)
            pressed()

        button.clicked.connect(clicked)
        return button

    # -- on the screen ---------------------------------------------------------

    def open(self) -> None:
        """Show the strip at its first step; open already, it stays as it is."""
        if not self.isHidden():
            return
        self._show_step(Step.SEAT_THE_PLATE)
        self.show()

    def _close(self) -> None:
        self._a1 = None
        self.hide()
        if self._crosshairs_are_ours:
            self._live_view.set_crosshairs(False)
        gui_logger.display('CALIBRATE_XY_STEP', None)

    def place(self, x: int, y: int, width: int) -> None:
        """Across ``width`` from (``x``, ``y``), as tall as its words and buttons."""
        self.setGeometry(x, y, width, self.heightForWidth(width))

    def _show_step(self, step: Step, a1: _A1Centered | None = None) -> None:
        """Show ``step``; ``a1`` is what the last one needs, and no other keeps."""
        self._step = step
        self._a1 = a1
        self.words.setText(step.value)
        self.go_to_a1_button.setVisible(step is Step.SEAT_THE_PLATE)
        self.next_button.setVisible(step is Step.CENTER_A1)
        self.accept_button.setVisible(step is Step.CENTER_AF48)
        self.start_over_button.setVisible(step is not Step.SEAT_THE_PLATE)
        # Another step's words may wrap to another number of lines.
        self.place(self.x(), self.y(), self.width())
        self.redraw()
        gui_logger.display('CALIBRATE_XY_STEP', step.name)

    def redraw(self) -> None:
        """Which buttons can be pressed, as the API answers now."""
        answered = not self._waiting
        free = answered and not self._session.controls_lock.controls_locked
        positions = self._session.scope.motion.axis_positions
        at_rest = all(positions[axis].state == AxisState.IDLE for axis in ('X', 'Y'))
        self.go_to_a1_button.setEnabled(free)
        self.next_button.setEnabled(free and at_rest)
        self.accept_button.setEnabled(free and at_rest)
        self.start_over_button.setEnabled(answered)
        self.cancel_button.setEnabled(answered)

    # -- the API's events, posted to the UI thread -------------------------------

    def _position_changed(self, changed: PositionChanged) -> None:
        ScopeSession.post_state_to_ui((self, 'steps'), lambda: self.redraw())

    def _status_edge(self) -> None:
        ScopeSession.post_state_to_ui((self, 'steps'), lambda: self.redraw())

    def _crosshairs_changed(self, shown: bool) -> None:
        self._crosshairs_are_ours = False

    # -- the presses ---------------------------------------------------------------

    def _go_to_a1(self) -> None:
        motion = self._session.scope.motion

        def go() -> tuple[None, Operation[None]]:
            return None, motion.start_move_to_calibration_well()

        def gone(_nothing: None) -> None:
            if not self._live_view.crosshairs_shown:
                self._live_view.set_crosshairs(True)
                self._crosshairs_are_ours = True
            self._show_step(Step.CENTER_A1)

        self._send('CALIBRATE_XY_GO_TO_A1', go, gone)

    def _next(self) -> None:
        motion = self._session.scope.motion

        def go() -> tuple[_A1Centered, Operation[None]]:
            place = self._stage_place()
            index_position = motion.xy_calibration_wells(a1_centered=place).index_position
            move = motion.start_move_to_calibration_well(a1_centered=place)
            return _A1Centered(place, index_position), move

        self._send('CALIBRATE_XY_NEXT', go, lambda a1: self._show_step(Step.CENTER_AF48, a1))

    def _accept(self) -> None:
        motion = self._session.scope.motion
        a1 = self._a1

        def calibrate() -> tuple[None, None]:
            motion.calibrate_xy(a1.place, self._stage_place(), index_position=a1.index_position)
            return None, None

        self._send('CALIBRATE_XY_ACCEPT', calibrate, lambda _nothing: self._close())

    def _start_over(self) -> None:
        self._show_step(Step.SEAT_THE_PLATE)

    def _stage_place(self) -> StagePosition:
        """Where the stage is, or is going: read on the motion lane, behind any centering move asked before this press."""
        target = self._session.scope.motion.target_positions
        return StagePosition(x_um=target['X'], y_um=target['Y'])

    def _send[Kept](
        self,
        label: str,
        call: Callable[[], tuple[Kept, Operation[None] | None]],
        then: Callable[[Kept], None],
    ) -> None:
        """Ask the API on the motion lane; ``then`` runs with what the call kept once the API has taken it, and not after a refusal.

        ``call`` answers what to keep and the move it started, which the
        request follows to its end, so a move that fails on its way is told.
        """
        kept: list[Kept] = []

        def asked() -> Operation[None] | None:
            keep, move = call()
            kept.append(keep)
            return move

        def answered() -> None:
            self._waiting = False
            if kept:
                then(kept[0])
            self.redraw()

        self._waiting = gestures.submit_move(self._session, label, asked, answered) is not None
        self.redraw()
