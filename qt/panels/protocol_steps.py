# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The protocol's steps as a table: one row per step, read from ``Protocol.step_records``.

Display only. The model holds the records of the protocol's last read, taken
again whenever the panel redraws; a click on a row is the panel's go-to-step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt

if TYPE_CHECKING:
    from _lumascope.modules.protocol import StepRecord


def _number(value: float | None, digits: int) -> str:
    return '' if value is None else f'{value:.{digits}f}'


# Each column's heading and how a step's record reads in it.
_COLUMNS = (
    ('Name', lambda step: step.name),
    ('Well', lambda step: step.well_label or ''),
    ('Channel', lambda step: step.channel),
    ('Acquire', lambda step: str(step.acquire)),
    ('X (mm)', lambda step: _number(step.x_mm, 2)),
    ('Y (mm)', lambda step: _number(step.y_mm, 2)),
    ('Z (um)', lambda step: _number(step.z_um, 1)),
    ('Tile', lambda step: step.tile),
    ('Z-slice', lambda step: '' if step.z_slice is None else str(step.z_slice)),
    ('Objective', lambda step: step.objective_id),
    ('AF', lambda step: 'yes' if step.autofocus else ''),
    ('mA', lambda step: _number(step.illumination_ma, 0)),
    ('Gain (dB)', lambda step: _number(step.gain_db, 1)),
    ('Exp (ms)', lambda step: _number(step.exposure_ms, 1)),
)


class StepTableModel(QAbstractTableModel):
    """The steps the protocol held at its last read."""

    def __init__(self) -> None:
        super().__init__()
        self._steps: tuple[StepRecord, ...] = ()

    def show_steps(self, steps: tuple[StepRecord, ...]) -> None:
        self.beginResetModel()
        self._steps = steps
        self.endResetModel()

    def step(self, row: int) -> StepRecord:
        """The record of the step at ``row``, as the table shows it."""
        return self._steps[row]

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._steps)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(_COLUMNS)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> object:
        if role != Qt.ItemDataRole.DisplayRole or not index.isValid():
            return None
        return _COLUMNS[index.column()][1](self._steps[index.row()])

    def headerData(
        self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
    ) -> object:
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            return _COLUMNS[section][0]
        return str(section + 1)
