# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""Coordinate transformations between stage and plate spaces.

Stage coordinates: um from bottom-right origin (motor units).
Plate coordinates: mm from top-left origin (labware/well positions).

Both transforms use the labware dimensions and the stage offset (um) for
the current plate mounting position.
"""

import dataclasses

from _lumascope.modules.api_surface import api_fields
from _lumascope.modules.finite_number import refuse_unless_finite_number
import _lumascope.modules.labware as lw


@api_fields('min_um', 'max_um')
@dataclasses.dataclass(frozen=True)
class AxisLimits:
    """An axis's travel, in um: a move outside it is refused.

    Attributes:
        min_um: The lowest position the axis may be moved to, in um.
        max_um: The highest position the axis may be moved to, in um.
    """

    min_um: float
    max_um: float


@api_fields('min_mm', 'max_mm')
@dataclasses.dataclass(frozen=True)
class PlateReach:
    """The band of plate coordinates on X or Y the stage reaches, in mm: a move outside it is refused.

    Attributes:
        min_mm: The lowest plate coordinate a move takes, in mm.
        max_mm: The highest plate coordinate a move takes, in mm.
    """

    min_mm: float
    max_mm: float


@api_fields('x_um', 'y_um')
@dataclasses.dataclass(frozen=True)
class StagePosition:
    """A stage X/Y position, in um.

    Attributes:
        x_um: The stage X, in um.
        y_um: The stage Y, in um.
    """

    x_um: float
    y_um: float


@api_fields('x_mm', 'y_mm', 'z_um')
@dataclasses.dataclass(frozen=True)
class PlateLocation:
    """A place on a plate, focus included: X and Y in mm on the plate, Z in um.

    The one record of a plate position: what a conversion, a bookmark and
    a move to the plate state, so what one answers another takes.

    Attributes:
        x_mm: The X on the plate, in mm from its left edge; None for no
            position on X, which a move leaves where it is.
        y_mm: The Y on the plate, in mm from its top edge; None for no
            position on Y, which a move leaves where it is.
        z_um: The focus position, in um; None for no position on Z, which
            a move leaves where it is.
    """

    x_mm: float | None
    y_mm: float | None
    z_um: float | None


@api_fields('x_um', 'y_um')
@dataclasses.dataclass(frozen=True)
class StageOffset:
    """Where the plate is mounted on the stage, in um: the offset the two conversions apply.

    The plate's axes run opposite to the stage's, so a conversion adds the
    offset and then turns the axis round: plate X (mm) = the plate's width -
    (stage X + ``x_um``) / 1000, and Y likewise with the plate's height
    (``RuntimeState.stage_to_plate`` does it, and ``plate_to_stage`` the
    reverse).

    Attributes:
        x_um: The mount's offset on X, in um, added to a stage X before the
            axis is turned round into a plate X.
        y_um: The mount's offset on Y, in um, added to a stage Y before the
            axis is turned round into a plate Y.
    """

    x_um: float
    y_um: float


def offset_axes(stage_offset: StageOffset) -> tuple[float, float]:
    """The offset's X and Y, each refused unless a finite number: a NaN would convert to a NaN position."""
    refuse_unless_finite_number(stage_offset.x_um, 'stage_offset.x_um')
    refuse_unless_finite_number(stage_offset.y_um, 'stage_offset.y_um')
    return stage_offset.x_um, stage_offset.y_um


class CoordinateTransformer:
    def stage_to_plate(
        self,
        labware: lw.Labware,
        stage_offset: StageOffset,
        x_um: float,
        y_um: float,
    ) -> PlateLocation:
        """Convert a stage position (um) to a plate position (mm), with no position on Z.

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, ``x_um``, ``y_um`` or
                an offset axis is not a finite number.
        """
        for name, value in (('x_um', x_um), ('y_um', y_um)):
            refuse_unless_finite_number(value, name)
        offset_x, offset_y = offset_axes(stage_offset)
        return PlateLocation(
            x_mm=labware.width_mm - (offset_x + x_um) / 1000,
            y_mm=labware.height_mm - (offset_y + y_um) / 1000,
            z_um=None,
        )

    def plate_to_stage(
        self,
        labware: lw.Labware,
        stage_offset: StageOffset,
        x_mm: float,
        y_mm: float,
    ) -> StagePosition:
        """Convert a plate position (mm) to a stage position (um).

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, ``x_mm``, ``y_mm`` or
                an offset axis is not a finite number.

        This is a pure transform and does NOT bound its input: callers
        that ENUMERATE candidate positions -- protocol validation, tile
        generation -- convert in order to test the result and report
        every out-of-range entry at once, which a raise here would cut
        short at the first one. Callers that COMMAND a move pass the
        plate coordinate to the motion API instead, which owns the bound
        and refuses in this frame. A warning logged here served neither:
        the enumerators do their own checking, and no user reads it.
        """
        for name, value in (('x_mm', x_mm), ('y_mm', y_mm)):
            refuse_unless_finite_number(value, name)
        offset_x, offset_y = offset_axes(stage_offset)

        return StagePosition(
            x_um=(labware.width_mm - offset_x / 1000 - x_mm) * 1000,  # mm -> um
            y_um=(labware.height_mm - offset_y / 1000 - y_mm) * 1000,
        )
