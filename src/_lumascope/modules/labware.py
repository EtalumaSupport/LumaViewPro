# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

from dataclasses import dataclass

from _lumascope.modules.exceptions import ArgumentRefusedError
from _lumascope.modules.finite_number import refuse_unless_finite_number
from _lumascope.modules.api_surface import api, api_fields


@api_fields(
    'id',
    'rows',
    'columns',
    'spacing_x_mm',
    'spacing_y_mm',
    'offset_x_mm',
    'offset_y_mm',
    'width_mm',
    'height_mm',
    'well_diameter_mm',
    'standard',
)
@dataclass(frozen=True)
class Labware:
    """One multi-well plate of the installation's catalog, read once at bring-up.

    Plate positions are in mm from the plate's top-left corner.

    Attributes:
        id: The plate's catalog key.
        rows: The number of rows of wells; 0 for a plate with no wells
            (the Blank labware).
        columns: The number of columns of wells; 0 for a plate with no
            wells (the Blank labware).
        spacing_x_mm: The pitch between well centers along X, in mm.
        spacing_y_mm: The pitch between well centers along Y, in mm.
        offset_x_mm: The X of the first well's center, in mm.
        offset_y_mm: The Y of the first well's center, in mm.
        width_mm: The plate's outline along X, in mm.
        height_mm: The plate's outline along Y, in mm.
        well_diameter_mm: A well's diameter, in mm; None where the
            catalog states none.
        standard: The plate standard the catalog says the plate follows
            (``ANSI SLAS 2004``); '' where it states none.
    """

    id: str
    rows: int
    columns: int
    spacing_x_mm: float
    spacing_y_mm: float
    offset_x_mm: float
    offset_y_mm: float
    width_mm: float
    height_mm: float
    well_diameter_mm: float | None
    standard: str

    @api(in_process=True)
    @property
    def well_size_mm(self) -> tuple[float, float]:
        """A well's width and height in mm.

        Its diameter both ways, or, where the catalog states none, its
        spacing on each axis, so each well fills its place in the grid.

        Raises:
            Nothing.
        """
        if self.well_diameter_mm is None:
            return self.spacing_x_mm, self.spacing_y_mm
        return self.well_diameter_mm, self.well_diameter_mm

    def get_positions_with_labels(self) -> list[tuple[float, float, str]]:
        """Every well's center and label, row by row from the top, each row
        the reverse of the one before so the stage snakes across the plate."""
        positions = []
        for j in range(self.rows):
            for i in range(self.columns):
                if j % 2 == 1:
                    i = self.columns - i - 1
                x, y = self.well_position(i, j)
                positions.append((x, y, self.get_well_label(x=x, y=y)))
        return positions

    # Get center position of well on plate in mm given its index (column, row)
    @api(in_process=True, reads=True)
    def well_position(self, column: int, row: int) -> tuple[float, float]:
        """The center of the well in ``column`` and ``row``, in mm from the plate's top-left.

        Args:
            column: The well's column, counted from 0 at the left.
            row: The well's row, counted from 0 at the top.

        Raises:
            ArgumentRefusedError: ``'well_unknown'``, ``column`` is not a
                column or ``row`` not a row of this plate (every index on a
                plate with no wells, the Blank labware): a center computed
                past the grid is a place no well is.
        """
        if not (0 <= column < self.columns and 0 <= row < self.rows):
            raise ArgumentRefusedError(
                'well_unknown', argument='(column, row)', value=(column, row), labware_id=self.id
            )
        x = self.offset_x_mm + column * self.spacing_x_mm
        y = self.offset_y_mm + row * self.spacing_y_mm
        return x, y

    @api(in_process=True, reads=True)
    def well_index(self, x_mm: float, y_mm: float) -> tuple[int, int] | None:
        """The (column, row) of the well center nearest a plate position, each counted from 0.

        None when that center is outside the grid: the position is more
        than half a pitch beyond the outer well centers, off the plate's
        wells, or the plate has no wells at all (the Blank labware).
        Within the grid a position names its nearest well whether or not
        it is inside it: the well is judged by the spacing, never the
        diameter.

        Args:
            x_mm: The plate X, in mm from the plate's left edge.
            y_mm: The plate Y, in mm from the plate's top edge.

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, ``x_mm`` or ``y_mm`` is
                not a finite number, which names no well.
        """
        for name, value in (('x_mm', x_mm), ('y_mm', y_mm)):
            refuse_unless_finite_number(value, name)
        # A zero-well plate (the Blank labware) has no well grid.
        if self.rows * self.columns == 0:
            return None

        i = (x_mm - self.offset_x_mm) / self.spacing_x_mm
        j = (y_mm - self.offset_y_mm) / self.spacing_y_mm

        i = round(i)
        j = round(j)
        if not (0 <= i < self.columns and 0 <= j < self.rows):
            return None
        return i, j

    def get_well_label(self, x: float, y: float) -> str:
        index = self.well_index(x_mm=x, y_mm=y)
        if index is None:
            # Off the grid or a plate with none: empty, not a fabricated
            # token, so filename builders and metadata writers omit the well
            # rather than stamping a fake one.
            return ''
        well_x, well_y = index

        # Handling for labware with more than 26 rows
        letter = ''
        if well_y >= 26:
            letter += 'A'
            well_y -= 26

        letter += chr(ord('A') + well_y)
        return f'{letter}{well_x + 1}'
