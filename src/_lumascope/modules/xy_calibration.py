# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What two centered corner wells say of where a stage's index sits against the plate.

The arithmetic of ``MotionAPI.calibrate_xy``, with no scope behind it: the
wells it uses, where the second is looked for once the first is centered,
and the index position the two give.

One shift is kept for each axis, the average of the two corners'. The turn
of the plate is left out: on the LS720 measured it would gain 0.07 mm at
the corners, and would make X's place depend on Y's in every move and limit.
"""

import dataclasses

from _lumascope.modules.api_surface import api_fields
from _lumascope.modules.coord_transformations import StagePosition
from _lumascope.modules.exceptions import XyCalibrationRefusedError
from _lumascope.modules.finite_number import refuse_unless_finite_number
from _lumascope.modules.labware import Labware

# The plate a calibration is made with: its wells are narrower than a 4x
# field, so a person sees the whole well to center it.
CALIBRATION_PLATE = '1536 well microplate'

# How near a well's place may be to where the stage was driven for it and
# still be that place: a position reads back within a microstep or two of its
# target. No well a person centered on a plate measured was this close.
_AS_DRIVEN_UM = 1.0


@api_fields('a1', 'af48', 'index_position')
@dataclasses.dataclass(frozen=True)
class XyCalibrationWells:
    """Where the two wells an XY calibration centers are, in the stage's frame now.

    Attributes:
        a1: Well A1's center on the 1536 well microplate, in um.
        af48: Well AF48's center, the corner opposite, in um; moved by A1's
            shift when A1's centered place was given.
        index_position: Where the stage's X and Y index pulses are placed,
            in um: the frame the two places are in. ``calibrate_xy`` takes
            it back with the centered places.
    """

    a1: StagePosition
    af48: StagePosition
    index_position: StagePosition


def corner_wells_mm(plate: Labware) -> tuple[tuple[float, float], tuple[float, float]]:
    """The plate's first and last wells, A1 and AF48, as ``(x, y)`` in mm on it."""
    return plate.well_position(0, 0), plate.well_position(plate.columns - 1, plate.rows - 1)


def shift(centered: StagePosition, nominal: StagePosition, argument: str) -> StagePosition:
    """How far ``centered`` is from ``nominal``.

    Raises:
        ArgumentRefusedError: ``'not_a_number'``, an axis of ``centered``,
            named by ``argument``, is not a finite number.
    """
    refuse_unless_finite_number(centered.x_um, f'{argument}.x_um')
    refuse_unless_finite_number(centered.y_um, f'{argument}.y_um')
    return StagePosition(x_um=centered.x_um - nominal.x_um, y_um=centered.y_um - nominal.y_um)


def _as_driven(off: StagePosition) -> bool:
    """Whether a place ``off`` from where the stage was driven is that place, which nobody centered."""
    return max(abs(off.x_um), abs(off.y_um)) <= _AS_DRIVEN_UM


def a1_shift(centered: StagePosition, nominal: StagePosition) -> StagePosition:
    """How far A1's centered place is from where the scope puts the well.

    Raises:
        ArgumentRefusedError: ``'not_a_number'``, as ``shift``.
        XyCalibrationRefusedError: ``'a1_not_centered'``: taken as a shift
            of nothing, it would keep half of AF48's.
    """
    off = shift(centered, nominal, 'a1_centered')
    if _as_driven(off):
        raise XyCalibrationRefusedError('a1_not_centered')
    return off


def moved(place: StagePosition, by: StagePosition) -> StagePosition:
    """``place`` moved by a shift."""
    return StagePosition(x_um=place.x_um + by.x_um, y_um=place.y_um + by.y_um)


def calibrated_index(
    index: StagePosition, a1: StagePosition, af48: StagePosition, plate: Labware
) -> StagePosition:
    """The index position two corner wells' shifts give, in whole um.

    ``a1`` and ``af48`` are how far each well's centered place is from where
    ``index`` puts it.

    Raises:
        XyCalibrationRefusedError: ``'af48_not_centered'`` or
            ``'corners_do_not_fit'``.
    """
    apart = StagePosition(x_um=af48.x_um - a1.x_um, y_um=af48.y_um - a1.y_um)
    # Asked first: AF48 left where A1's shift sent the stage agrees with
    # whatever well was centered for A1, so the fit below cannot judge it.
    if _as_driven(apart):
        raise XyCalibrationRefusedError('af48_not_centered')
    # Only the corners are a whole plate of wells apart, so a pair that
    # agrees to half a pitch is the corners.
    if (
        abs(apart.x_um) > plate.spacing_x_mm * 1000 / 2
        or abs(apart.y_um) > plate.spacing_y_mm * 1000 / 2
    ):
        raise XyCalibrationRefusedError('corners_do_not_fit')
    return StagePosition(
        x_um=float(round(index.x_um - (a1.x_um + af48.x_um) / 2)),
        y_um=float(round(index.y_um - (a1.y_um + af48.y_um) / 2)),
    )
