# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The plate map of the Motion panel: the selected plate, the stage's reach on it, where the stage is, and click-to-move.

Everything it draws is read from the API at paint time: the plate is
``scope.labware(session.labware_id)``; the stage's reach is the X and Y
travel (``MotionAPI.axis_limits``) carried into plate millimetres by the
API's own transform (``runtime_state.plate_transform``), so the map holds no
copy of the plate's mounting or of the stage frame; the crosshair is where X
and Y are (``axis_positions``) and the ring is the well under where they are
going (``target_positions``). The crosshair and the ring are drawn only
while X and Y both know their position.

A left click asks the API to move to the plate point under the cursor, or as
near it as the stage reaches (``MotionAPI.start_move_to_plate_nearest``): the
plate is drawn wider than the stage travels, and the reach is the API's to
decide. The map draws the plate in its own proportions, centred in the
widget, with the plate's A1 corner (its notch) at the top left, as a person
looks down at it.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPaintEvent, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

if TYPE_CHECKING:
    from _lumascope.modules.labware import Labware
    from _lumascope.modules.scope_session import ScopeSession

_PLATE_EDGE = QColor(50, 164, 206)
_WELL_FILL = QColor(102, 102, 102, 128)
_REACH_FILL = QColor(51, 51, 51, 128)
_TARGET_RING = QColor(0, 255, 0)
_CROSSHAIR = QColor(255, 0, 0)
_BACKGROUND = QColor(20, 20, 20)
# The notch at the plate's A1 corner, in pixels, as the Kivy map draws it.
_NOTCH_PX = 15.0
_CROSSHAIR_HALF_PX = 10.0


@dataclasses.dataclass(frozen=True)
class _Fit:
    """Where the plate sits in the widget: its pixel origin and pixels per millimetre."""

    left: float
    top: float
    scale: float

    def to_pixel(self, x_mm: float, y_mm: float) -> QPointF:
        return QPointF(self.left + x_mm * self.scale, self.top + y_mm * self.scale)

    def to_plate(self, point: QPointF) -> tuple[float, float]:
        return ((point.x() - self.left) / self.scale, (point.y() - self.top) / self.scale)


class StageMap(QWidget):
    """The plate and the stage on it; emits ``plate_clicked(x_mm, y_mm)`` for a left click on the plate."""

    plate_clicked = Signal(float, float)

    def __init__(self, session: ScopeSession, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._session = session
        # The drawn plate (outline, reach, wells), redrawn only when what it
        # was drawn from changes: the key is every input it was drawn from.
        self._plate_key: tuple | None = None
        self._plate_pixmap: QPixmap | None = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setMinimumHeight(160)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def sizeHint(self) -> QSize:
        return QSize(320, 214)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        labware = self._labware()
        return max(self.minimumHeight(), int(width * labware.height_mm / labware.width_mm))

    def _labware(self) -> Labware:
        session = self._session
        return session.scope.labware(session.labware_id)

    def _fit(self, labware: Labware) -> _Fit:
        margin = 2.0
        width = self.width() - 2 * margin
        height = self.height() - 2 * margin
        scale = min(width / labware.width_mm, height / labware.height_mm)
        left = margin + (width - labware.width_mm * scale) / 2
        top = margin + (height - labware.height_mm * scale) / 2
        return _Fit(left, top, scale)

    def _reach_mm(self) -> QRectF | None:
        """The rectangle of the plate the stage's X and Y travel covers, in plate mm; None with no XY stage."""
        scope = self._session.scope
        if not scope.capabilities.has_xy_stage:
            return None
        x_travel = scope.motion.axis_limits('X')
        y_travel = scope.motion.axis_limits('Y')
        to_plate = scope.runtime_state.plate_transform()
        one = to_plate(x_travel.min_um, y_travel.min_um)
        other = to_plate(x_travel.max_um, y_travel.max_um)
        return QRectF(QPointF(one.x_mm, one.y_mm), QPointF(other.x_mm, other.y_mm)).normalized()

    def _plate_picture(self, labware: Labware, fit: _Fit) -> QPixmap:
        reach = self._reach_mm()
        key = (
            labware.id,
            self.width(),
            self.height(),
            self.devicePixelRatioF(),
            None if reach is None else reach.getCoords(),
        )
        if key == self._plate_key and self._plate_pixmap is not None:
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
                    corner.x(), corner.y(), reach.width() * fit.scale, reach.height() * fit.scale
                ),
                _REACH_FILL,
            )

        plate = QRectF(
            fit.left, fit.top, labware.width_mm * fit.scale, labware.height_mm * fit.scale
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
        radius_x = well_w_mm / 2 * fit.scale
        radius_y = well_h_mm / 2 * fit.scale
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_WELL_FILL)
        for column in range(labware.columns):
            for row in range(labware.rows):
                centre = fit.to_pixel(*labware.well_position(column, row))
                painter.drawEllipse(centre, radius_x, radius_y)
        painter.end()
        self._plate_key = key
        self._plate_pixmap = pixmap
        return pixmap

    def paintEvent(self, event: QPaintEvent) -> None:
        labware = self._labware()
        fit = self._fit(labware)
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._plate_picture(labware, fit))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        scope = self._session.scope
        if not scope.capabilities.has_xy_stage:
            return
        # Each read answers for itself; a position not known is None in
        # both, so the None check is the whole gate.
        positions = scope.motion.axis_positions
        targets = scope.motion.target_positions
        at = (positions['X'].position_um, positions['Y'].position_um)
        going = (targets.get('X'), targets.get('Y'))
        if None in at or None in going:
            return
        # One transform for both, so the ring and the crosshair are drawn in
        # one frame of reference.
        to_plate = scope.runtime_state.plate_transform()
        target = to_plate(*going)
        well = labware.well_index(target.x_mm, target.y_mm)
        if well is not None:
            well_w_mm, well_h_mm = labware.well_size_mm
            painter.setPen(QPen(_TARGET_RING, 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(
                fit.to_pixel(*labware.well_position(*well)),
                well_w_mm / 2 * fit.scale,
                well_h_mm / 2 * fit.scale,
            )
        current = to_plate(*at)
        centre = fit.to_pixel(current.x_mm, current.y_mm)
        painter.setPen(QPen(_CROSSHAIR, 1.5))
        painter.drawLine(
            centre - QPointF(_CROSSHAIR_HALF_PX, 0), centre + QPointF(_CROSSHAIR_HALF_PX, 0)
        )
        painter.drawLine(
            centre - QPointF(0, _CROSSHAIR_HALF_PX), centre + QPointF(0, _CROSSHAIR_HALF_PX)
        )

    def plate_point_at(self, point: QPointF) -> tuple[float, float]:
        """The plate position under a widget pixel, in mm, whether or not it is on the plate."""
        return self._fit(self._labware()).to_plate(point)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        x_mm, y_mm = self.plate_point_at(event.position())
        self.plate_clicked.emit(x_mm, y_mm)
