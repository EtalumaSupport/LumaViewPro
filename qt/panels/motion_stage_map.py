# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The plate map of the Motion panel: the selected plate, the stage's reach on it, where the stage is, and click-to-move.

Everything it draws is read from the API at paint time: the plate is
``scope.labware(session.labware_id)``; the stage's reach is the API's
answer for that plate (``MotionAPI.plate_reach``), so the map holds no copy
of the plate's mounting, the stage frame or the travel (with no stage to
answer, the default travel's outline, as Kivy's); the crosshair is where X
and Y are (``axis_positions``) and the ring is the well under where they are
going, the API's answer for the plate drawn (``RuntimeState.target_well``).
The crosshair and the ring are drawn only while X and Y both know their
position.

With ``show_step_locations`` on, each placed step of the open protocol is a
yellow cross, while the protocol is on the map's plate: its positions are in
its own plate's frame. The places are the protocol panel's, handed over
(``show_step_places``) each time it reads its steps again.

A left click is ``plate_clicked`` and a right click ``plate_right_clicked``,
each with the plate point under the cursor; Objective Control moves there,
or to the nearest step. The map is Kivy's: as tall as two thirds of its
width, the plate stretched to fill it, with the plate's A1 corner (its
notch) at the top left, as a person looks down at it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPaintEvent, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from _lumascope.modules.common_utils import DEFAULT_STAGE_TRAVEL_UM
from _lumascope.modules.live_work import SessionLifecycle
from _lumascope.modules.lumascope_api.runtime_state import PlateWell
from _lumascope.modules.scope_parts import Board

if TYPE_CHECKING:
    from _lumascope.modules.labware import Labware
    from _lumascope.modules.protocol import StepRecord
    from _lumascope.modules.scope_session import ScopeSession

_PLATE_EDGE = QColor(50, 164, 206)
_WELL_FILL = QColor(102, 102, 102, 128)
_REACH_FILL = QColor(51, 51, 51, 128)
_TARGET_RING = QColor(0, 255, 0)
_CROSSHAIR = QColor(255, 0, 0)
_BACKGROUND = QColor(20, 20, 20)
_STEP_MARKER = QColor(255, 255, 0)
_STEP_MARKER_HALF_PX = 2.0
# Kivy's holder: two thirds as tall as it is wide.
_HEIGHT_PER_WIDTH = 2 / 3
# Lines are centered on their coordinates: half a pixel in, so the edge is not clipped.
_EDGE_PX = 0.5
# The notch at the plate's A1 corner, in pixels, as the Kivy map draws it.
_NOTCH_PX = 15.0
_CROSSHAIR_HALF_PX = 10.0


@dataclasses.dataclass(frozen=True)
class _Fit:
    """Where the plate sits in the widget: its pixel origin and pixels per millimetre across and down."""

    left: float
    top: float
    scale_x: float
    scale_y: float

    def to_pixel(self, x_mm: float, y_mm: float) -> QPointF:
        return QPointF(self.left + x_mm * self.scale_x, self.top + y_mm * self.scale_y)

    def to_plate(self, point: QPointF) -> tuple[float, float]:
        return ((point.x() - self.left) / self.scale_x, (point.y() - self.top) / self.scale_y)


class StageMap(QWidget):
    """The plate and the stage on it; emits ``plate_clicked`` / ``plate_right_clicked(x_mm, y_mm)`` for a click."""

    plate_clicked = Signal(float, float)
    plate_right_clicked = Signal(float, float)

    def __init__(
        self,
        session: ScopeSession,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._session = session
        # The open protocol's plate and its steps' places, each once, as the
        # protocol panel last read them; none until it has.
        self._step_places: tuple[str, tuple[tuple[float, float], ...]] = ('', ())
        # The drawn plate (outline, reach, wells), redrawn only when what it
        # was drawn from changes: the key is every input it was drawn from.
        self._plate_key: tuple | None = None
        self._plate_pixmap = QPixmap()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setMinimumHeight(160)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def sizeHint(self) -> QSize:
        return QSize(320, round(320 * _HEIGHT_PER_WIDTH))

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return max(self.minimumHeight(), round(width * _HEIGHT_PER_WIDTH))

    def _labware(self) -> Labware:
        session = self._session
        return session.scope.labware(session.labware_id)

    def _fit(self, labware: Labware) -> _Fit:
        """The plate stretched to fill the widget, as Kivy's."""
        width = self.width() - 2 * _EDGE_PX
        height = self.height() - 2 * _EDGE_PX
        return _Fit(_EDGE_PX, _EDGE_PX, width / labware.width_mm, height / labware.height_mm)

    def _reach_mm(self, labware: Labware) -> QRectF | None:
        """The rectangle of ``labware`` the stage reaches, in plate mm (``MotionAPI.plate_reach``).

        With no XY stage, or its controller not up, the API has no reach to
        answer, and the outline is the default travel's from the plate's
        origin, as Kivy's map draws it. None, and nothing drawn, for an axis
        with no travel limits.
        """
        scope = self._session.scope
        if not scope.capabilities.has_xy_stage or Board.MOTOR in scope.unconnected_parts:
            one = scope.runtime_state.stage_to_plate(0.0, 0.0, labware_id=labware.id)
            other = scope.runtime_state.stage_to_plate(
                DEFAULT_STAGE_TRAVEL_UM['x'], DEFAULT_STAGE_TRAVEL_UM['y'], labware_id=labware.id
            )
            return QRectF(QPointF(one.x_mm, one.y_mm), QPointF(other.x_mm, other.y_mm)).normalized()
        x_reach = scope.motion.plate_reach('X', labware_id=labware.id)
        y_reach = scope.motion.plate_reach('Y', labware_id=labware.id)
        if x_reach is None or y_reach is None:
            return None
        return QRectF(
            QPointF(x_reach.min_mm, y_reach.min_mm), QPointF(x_reach.max_mm, y_reach.max_mm)
        )

    def _plate_picture(self, labware: Labware, fit: _Fit) -> QPixmap:
        # A closing session refuses the reach before its boards read as
        # disconnected, so the plate stays as last drawn.
        if self._session.live_work.lifecycle != SessionLifecycle.OPEN:
            return self._plate_pixmap
        reach = self._reach_mm(labware)
        key = (
            labware.id,
            self.width(),
            self.height(),
            self.devicePixelRatioF(),
            None if reach is None else reach.getCoords(),
        )
        if key == self._plate_key:
            return self._plate_pixmap
        ratio = self.devicePixelRatioF()
        pixmap = QPixmap(int(self.width() * ratio), int(self.height() * ratio))
        pixmap.setDevicePixelRatio(ratio)
        pixmap.fill(_BACKGROUND)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if reach is not None:
            corner = fit.to_pixel(reach.left(), reach.top())
            painter.fillRect(
                QRectF(
                    corner.x(),
                    corner.y(),
                    reach.width() * fit.scale_x,
                    reach.height() * fit.scale_y,
                ),
                _REACH_FILL,
            )

        plate = QRectF(
            fit.left, fit.top, labware.width_mm * fit.scale_x, labware.height_mm * fit.scale_y
        )
        outline = QPainterPath()
        outline.moveTo(plate.left(), plate.top() + _NOTCH_PX)
        outline.lineTo(plate.left() + _NOTCH_PX, plate.top())
        outline.lineTo(plate.right(), plate.top())
        outline.lineTo(plate.right(), plate.bottom())
        outline.lineTo(plate.left(), plate.bottom())
        outline.closeSubpath()
        painter.setPen(QPen(_PLATE_EDGE, 1.0))
        painter.drawPath(outline)

        well_w_mm, well_h_mm = labware.well_size_mm
        radius_x = well_w_mm / 2 * fit.scale_x
        radius_y = well_h_mm / 2 * fit.scale_y
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_WELL_FILL)
        for column in range(labware.columns):
            for row in range(labware.rows):
                center = fit.to_pixel(*labware.well_position(column, row))
                painter.drawEllipse(center, radius_x, radius_y)
        painter.end()
        self._plate_key = key
        self._plate_pixmap = pixmap
        return pixmap

    def paintEvent(self, event: QPaintEvent) -> None:
        # Ended on every way out: a raise keeps this frame, and a painter left
        # open in it is destroyed when Python collects the raise, on any
        # thread, which ends the process.
        with QPainter(self) as painter:
            self._draw(painter)

    def _draw(self, painter: QPainter) -> None:
        labware = self._labware()
        fit = self._fit(labware)
        painter.drawPixmap(0, 0, self._plate_picture(labware, fit))
        self._draw_steps(painter, labware, fit)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        scope = self._session.scope
        if not scope.capabilities.has_xy_stage:
            return
        # A position not known (before homing) is None: nothing is drawn.
        positions = scope.motion.axis_positions
        at = (positions['X'].position_um, positions['Y'].position_um)
        if None in at:
            return
        # One frame of reference for both, so the ring and the crosshair
        # agree: the plate drawn and the offset read once.
        stage_offset = scope.runtime_state.stage_offset
        well = scope.runtime_state.target_well(
            labware_id=labware.id, stage_offset=stage_offset
        ).well
        if isinstance(well, PlateWell):
            well_w_mm, well_h_mm = labware.well_size_mm
            painter.setPen(QPen(_TARGET_RING, 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(
                fit.to_pixel(*labware.well_position(well.column, well.row)),
                well_w_mm / 2 * fit.scale_x,
                well_h_mm / 2 * fit.scale_y,
            )
        current = scope.runtime_state.stage_to_plate(
            *at, labware_id=labware.id, stage_offset=stage_offset
        )
        center = fit.to_pixel(current.x_mm, current.y_mm)
        painter.setPen(QPen(_CROSSHAIR, 1.5))
        painter.drawLine(
            center - QPointF(_CROSSHAIR_HALF_PX, 0), center + QPointF(_CROSSHAIR_HALF_PX, 0)
        )
        painter.drawLine(
            center - QPointF(0, _CROSSHAIR_HALF_PX), center + QPointF(0, _CROSSHAIR_HALF_PX)
        )

    def _draw_steps(self, painter: QPainter, labware: Labware, fit: _Fit) -> None:
        """A yellow cross at each placed step, with the setting on and the protocol on this plate."""
        if not self._session.setting('show_step_locations'):
            return
        labware_id, placed = self._step_places
        if labware_id != labware.id:
            return
        painter.setPen(QPen(_STEP_MARKER, 1.0))
        half = _STEP_MARKER_HALF_PX
        for x_mm, y_mm in placed:
            center = fit.to_pixel(x_mm, y_mm)
            painter.drawLine(center - QPointF(half, 0), center + QPointF(half, 0))
            painter.drawLine(center - QPointF(0, half), center + QPointF(0, half))

    def show_step_places(self, labware_id: str, steps: Iterable[StepRecord]) -> None:
        """Mark ``steps``, the open protocol's on plate ``labware_id``, at their next paint.

        Each place once; a step with no X or Y has no place on the map.
        """
        placed = dict.fromkeys(
            (step.x_mm, step.y_mm)
            for step in steps
            if step.x_mm is not None and step.y_mm is not None
        )
        self._step_places = (labware_id, tuple(placed))
        self.update()

    def plate_point_at(self, point: QPointF) -> tuple[float, float]:
        """The plate position under a widget pixel, in mm, whether or not it is on the plate."""
        return self._fit(self._labware()).to_plate(point)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        clicked = {
            Qt.MouseButton.LeftButton: self.plate_clicked,
            Qt.MouseButton.RightButton: self.plate_right_clicked,
        }.get(event.button())
        if clicked is None:
            super().mousePressEvent(event)
            return
        clicked.emit(*self.plate_point_at(event.position()))
