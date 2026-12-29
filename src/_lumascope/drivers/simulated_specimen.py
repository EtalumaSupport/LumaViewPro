# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The simulated scene: the slide lying on the stage, which every simulated sensor images.

A simulated scope is brought up with one of three slides (``Slide``) and
its cameras image that slide for their life: the cell specimen, which every
session shows unless it asks otherwise; a Ronchi ruling, the target the
bench measures a camera's move count on, at the bench's 40 lines/mm or the
pitch its session gives (``RonchiRuling``); or a set of pictures, one per
channel (``ImageSlide``), which the manual's walks show in the live view in
place of the synthetic cells.

Both simulated cameras -- the stand-in ``SimulatedCamera`` and the simulated
FX2's MT9P031 -- draw their frames from one sample, so a simulated
LS720 and a simulated LS850 at one stage position and objective look at the
same cells, and a change to the scene is made once. The process holds the
sample once (``the_slide()``): a region drawn for one camera is not drawn
again for the next, and the drawn tiles are capped for the process however
many cameras come and go. A camera with its own sample drew every region
again from cold, between a frame's hand-over and its store.

The sample is laid out in stage micrometers. A stage position shows the
same cells every time it is imaged, two frames whose fields overlap on the
stage overlap in their images, and the sample never repeats, so a stitch
or a likeness judge on the simulator has a known answer. A frame draws the
window its camera sees at the objective's image scale, so a turret move
changes the scale.

A camera built to drift sees the sample drifting one pixel around a
circle, so a running stream looks alive on the GUI simulator's display;
every other simulated camera sees it still, as a bench holds it. The four
frames of an older cycle were different crops with no focus, so what a
focus metric scored at one Z was whichever crop came up, and a sweep found
its peak there.
"""

from __future__ import annotations

import collections
import dataclasses
import enum
import math
import pathlib
import threading
from collections.abc import Mapping
from typing import NamedTuple

import cv2
import numpy as np


class Slide(enum.StrEnum):
    """The slide a simulated scope is brought up with.

    Attributes:
        CELLS: A sample of cells, the default.
        RONCHI: A Ronchi ruling: evenly spaced bars, at
            ``SimulatedScope.ronchi_lines_per_mm``.
        IMAGES: A folder of pictures, one per channel
            (``SimulatedScope.slide_images``).
    """

    CELLS = 'cells'
    RONCHI = 'ronchi'
    IMAGES = 'images'


# The bench's ruling, which ``Slide.RONCHI`` is when no pitch is given.
BENCH_RONCHI_LINES_PER_MM = 40.0


@dataclasses.dataclass(frozen=True)
class RonchiRuling:
    """A Ronchi ruling at its pitch, the slide the simulated cameras are handed.

    Built from a session's record, whose own build refuses a pitch that is
    not a ruling's, so the pitch here is positive and finite.
    """

    lines_per_mm: float

    @property
    def period_um(self) -> float:
        """One bar and one gap, in um."""
        return 1000.0 / self.lines_per_mm


@dataclasses.dataclass(frozen=True)
class ImageSlide:
    """A folder of pictures, one per channel, the slide the simulated cameras are handed.

    Built from a session's record, whose own build judges the folder's
    pictures (``read_pictures``), so every picture here was read.
    """

    folder: str


# The scale a frame is drawn at when no objective's is known: a camera with
# no scope around it, no objective set, or a model whose optics are not
# declared. It is the scene's own, never a value written into an image.
NOMINAL_UM_PER_PX = 2.0

# The objective's own resolution: even in focus an edge is not a step. A
# Gaussian's sigma in sensor pixels at binning 1, so every drawing is made
# at binning 1 and binned after, as the sensor sums it. It is what puts a
# drawing's focus score at its highest at focus: one-pixel lines left sharp
# score higher slightly blurred, and 0.5 left the focus target's peak off
# focus at 20x where 0.6 did not.
_IN_FOCUS_SIGMA_PX = 0.8


def in_focus(drawing: np.ndarray) -> np.ndarray:
    """``drawing``, drawn at binning 1, as the objective images it in focus."""
    return cv2.GaussianBlur(drawing, (0, 0), _IN_FOCUS_SIGMA_PX)


class Lit(NamedTuple):
    """A light on the slide: the channel it lights, and whether that channel's field is bright.

    A channel whose field is bright (brightfield, phase contrast) shines
    through the slide into the camera; one whose field is dark
    (fluorescence, darkfield, luminescence) shows only the light the sample
    gives off or scatters. ``channel`` is None for a light no channel
    names: a camera's with no scope around it, and the light from outside
    the scope (``UNNAMED_LIGHT``).
    """

    channel: str | None
    bright_field: bool

    @property
    def form(self) -> Form:
        """The form of the cells this light shows: what they pass of a bright field, or what they give off on a dark one."""
        return Form.TRANSMITTED if self.bright_field else Form.EMITTED


# The light no channel names, which shows the sample as a dark field does.
UNNAMED_LIGHT = Lit(None, False)


class Form(enum.StrEnum):
    """How the cells look under a light: the light they give off on a dark field, or what they pass of a bright one."""

    EMITTED = 'emitted'
    TRANSMITTED = 'transmitted'


def light_by_form(lights: Mapping[Lit, float]) -> dict[Form, float]:
    """The light ``lights`` put on each of the cells' forms; a form no light reaches is left out."""
    by_form: dict[Form, float] = {}
    for lit, light in lights.items():
        if light > 0.0:
            by_form[lit.form] = by_form.get(lit.form, 0.0) + light
    return by_form


# The refractive index between the lens and the sample: oil for a
# numerical aperture above 1, which no dry lens reaches, else air. The
# catalogue states the aperture, not the medium, and the aperture alone
# decides it for every lens in it.
_OIL_INDEX = 1.515
_AIR_INDEX = 1.0

# A bright field's defocus blur, in sample micrometers and the same through
# every objective: sigma^2 = (a sqrt(lambda dz))^2 + (b dz)^2. The light
# shone through the slide reaches it over a cone of about 2 degrees'
# half-angle, so its blur grows by b per micrometer off focus whatever the
# objective's aperture; the root term, small here, is diffraction at the
# light's wavelength. Fitted to the blur that gives each frame of an
# LS850's brightfield sweeps of a stained cell at 10x, 20x and 40x
# (2026-12-08) its focus score, 23 points above focus to 1 mm: 11 % rms,
# worst 20 %. The bench's defocus is not a Gaussian, so no Gaussian keeps
# both the score and the look near focus; this one keeps the score, what a
# focus search acts on, and is within about 20 % of the look at 1 mm.
_BRIGHT_FIELD_DIFFRACTION = 0.10
_BRIGHT_FIELD_SPREAD_PER_UM = 0.019
_BRIGHT_FIELD_WAVELENGTH_UM = 0.55


def defocus_blur_um(defocus_um: float, numerical_aperture: float, form: Form) -> float:
    """The blur ``defocus_um`` off focus adds to the light that shows ``form``, as a Gaussian's sigma in sample micrometers.

    A dark field shows the light the sample gives off or scatters, each
    point a source of its own: a point ``dz`` off focus images as a disc of
    radius ``dz`` times the tangent of the lens's half-angle, which its
    numerical aperture and the medium give, and the blur is a Gaussian of
    half that radius, the disc's own spread along an axis. A bright field,
    which shows the transmitted form, is the light shone through the slide,
    and its blur is that light's spread, the same through every objective
    (``_BRIGHT_FIELD_SPREAD_PER_UM``). Either is on top of the in-focus
    blur a drawing already carries (``in_focus``), so the two add in
    quadrature. It grows without bound: far enough off, a frame is its
    mean, as a scope's is.
    """
    defocus = abs(defocus_um)
    if form is Form.TRANSMITTED:
        return math.hypot(
            _BRIGHT_FIELD_DIFFRACTION * math.sqrt(_BRIGHT_FIELD_WAVELENGTH_UM * defocus),
            _BRIGHT_FIELD_SPREAD_PER_UM * defocus,
        )
    index = _OIL_INDEX if numerical_aperture > 1.0 else _AIR_INDEX
    return defocus * math.tan(math.asin(numerical_aperture / index)) / 2.0


# The drift: a step a frame around a circle one pixel across, which closes
# the loop so the wrap is the same size step as the others. One pixel was
# set by watching the live display: larger reads as the sample being
# jostled. It changes a focus score by about 0.03 %, against 4 % for a
# quarter of a depth of field off focus, so a sweep still finds the plane.
DRIFT_STEPS = tuple(
    (round(np.sin(2 * np.pi * i / 4)), round(np.cos(2 * np.pi * i / 4))) for i in range(4)
)

_SEED = 20260827

# The stage is cut into square cells of this size, each holding the cells
# its own seeded generator places, so a cell is the same whenever it is
# drawn and the plane needs no store of its own.
_GRID_UM = 128.0
# One cell per 16000 um^2: the field's density when it was drawn in sensor
# pixels at the nominal scale, one cell per 4000 pixels.
_CELLS_PER_GRID = _GRID_UM**2 / 16000.0
# A cell's radii, and the farthest it reaches past its center: the largest
# radius with its membrane, so a cell centered outside a tile still draws
# the part of it inside.
_RADIUS_UM = (20.0, 52.0)
_REACH_UM = 60.0
_MEMBRANE_UM = 4.0
_NUCLEUS_MIN_UM = 6.0
# The medium's gentle unevenness, as a real background has: value noise on
# a lattice this far apart.
_MEDIUM_UM = 320.0
# The detail finer than a cell's parts that a focused objective shows,
# in each cell's cytoplasm and nucleus; the medium, the membrane and the
# puncta are left as they are drawn:
# _GRANULE_WAVES waves of one period, at evenly spread directions and
# seeded phases, summed to a granular pattern. The granules absorb: a
# pixel keeps one less _GRANULE_STRENGTH times its granule, 0 to 1, of
# what it would show, so nothing is brighter than the clear field and a
# brightfield frame clips no sooner than one without them; granules that
# brighten as well as darken clipped a quarter of a 10x brightfield frame
# at the shipped settings. Without them the cells are flat fills, sharp
# only at their outlines, and their focus score barely rises above the
# score's floor. The period is a cell's vesicles' and organelles' scale;
# below a 4x's pixel they average to a faint middle depth.
_GRANULE_PERIOD_UM = 2.0
_GRANULE_STRENGTH = 0.9
_GRANULE_WAVES = 24
# The granules are drawn once at each scale, as a square this wide that
# repeats across the plane, and every tile reads its pixels from it.
# Summed for every tile, the waves' small matrix products each started
# the BLAS library's thread pool: four processes drawing at once on a
# four-CPU Linux machine took 3.2 s a fresh 2048 x 1536 frame, 0.23 s
# with that pool held to one thread. Each wave runs a whole number of
# times across the square, so the repeats meet without a seam; the cells
# over it are laid out at random, so its repeat lines up with nothing a
# frame shows. The square's sum is made this many rows at a time.
_GRANULE_SQUARE_UM = 256.0
_GRANULE_BAND_ROWS = 256
# A granule's depth, 0 to 1, spans the waves' sum from this many of its
# standard deviations below its mean to as many above; the sum's tails
# beyond are the clear and the darkest granule.
_GRANULE_SPAN = 2.0

# The plane is drawn in square tiles of this many pixels at each scale and
# a frame composed from the tiles it touches, so a jog draws only the
# tiles entering the view. Each tile is drawn with a margin wider than the
# resolution blur reaches, so the blur sees its neighbours' pixels and a
# tile's edge is not a seam.
_TILE_PX = 256
_TILE_MARGIN_PX = 4
# A bound on the cache: more than a full native frame at binning 1 needs,
# about 64 kB a tile.
_TILES_KEPT = 512
# The grid squares' cells kept, drawn again by the next tile they reach
# into: a few hundred bytes each.
_SQUARES_KEPT = 65536

# A cell's parts, as the drawing labels its pixels: the medium (0), the
# membrane, the cytoplasm, the nucleus and a punctum. Each part's gray as it
# gives off light under a dark field, and the share of a bright field's
# light it passes, the medium passing all of it so a clear part of the
# slide is the bright field itself. The shares are stated, not measured, and
# set by the focus score's floor: Vollath F4 scores a featureless frame at
# its mean squared times its width, so a frame blurred past all its detail
# never scores below that share of the in-focus peak. Bench brightfield
# sweeps fall to between a half and three quarters of their peak inside an
# autofocus window; at these shares the floor is 0.2 of the peak at 4x,
# 0.35 at 10x and 0.4 at 20x, so the simulated curve keeps falling
# where a bench one does. Fainter cells put the 10x floor at 0.7, and every
# score past a few depths of field sat on it.
_EMITTED_GRAY = np.array([0, 150, 85, 175, 215], dtype=np.uint8)
_PASSED = np.array([1.0, 0.2, 0.7, 0.4, 0.0], dtype=np.float32)
_MEMBRANE, _CYTOPLASM, _NUCLEUS, _PUNCTUM = 1, 2, 3, 4

# cv2 draws at sub-pixel positions in fixed point with this many fraction
# bits, so a cell lands where its micrometers put it at every scale.
_SHIFT_BITS = 4
_ONE = 1 << _SHIFT_BITS


class Specimen:
    """The sample on the stage, drawn as a camera sees it.

    Holds the tiles drawn so far and the cells of the grid squares they
    drew. Shared by every simulated camera in the process, each drawing
    from its own frame-making thread: the lock is held only to look a tile
    or square up and to store it, never across its drawing, so one
    camera's drawing of a region new to the process stalls no other
    camera. Two threads drawing the same missing tile at once both draw
    it, and the second store keeps an identical one: the scene is seeded.
    """

    # The fraction of the light the sample passes, as the light on it is
    # rendered: its grey levels are what it shows at brightness 1.
    transmittance = 1.0
    # A lit channel shows the cells in its field's form.
    per_channel = False
    per_field = True

    def __init__(self, seed: int = _SEED):
        self._seed = seed
        # The fine detail's waves: direction and phase, one entry a wave,
        # each direction jittered inside its share of the half turn.
        rng = np.random.default_rng([seed, 1])
        self._wave_angle = (
            (np.arange(_GRANULE_WAVES) + rng.random(_GRANULE_WAVES)) * math.pi / _GRANULE_WAVES
        )
        self._wave_phase = rng.uniform(0.0, 2 * math.pi, _GRANULE_WAVES)
        # The granules' square at each scale drawn so far: one a scale
        # an objective draws at, 0.02 MB at a 4x to 11.6 MB at a 100x.
        self._granule_squares: dict[float, np.ndarray] = {}
        self._lock = threading.Lock()
        self._tiles: collections.OrderedDict[tuple, np.ndarray] = collections.OrderedDict()
        self._squares: collections.OrderedDict[tuple, tuple] = collections.OrderedDict()

    def view(
        self,
        x_um: float | None,
        y_um: float | None,
        h: int,
        w: int,
        um_per_px: float | None,
        shift: tuple[int, int] = (0, 0),
        form: Form = Form.EMITTED,
    ) -> np.ndarray:
        """The in-focus ``h`` x ``w`` window centered on the stage at (``x_um``, ``y_um``), in ``form``.

        Stage X runs along the columns and Y along the rows, so as the stage
        moves to higher X and Y the sample moves toward lower column and
        row of this window. The window is in each simulated sensor's native
        row order, row 0 at the bottom of the picture; the sensor reads it
        out reversed (``SimulatedCamera.REVERSE_NODES``; the simulated FX2's
        optics), so in a delivered frame, row 0 at the top, the sample moves
        toward the bottom of the picture: the direction the stitcher's
        placement expects.

        Args:
            x_um: The stage's X; None on a scope with no X axis, which holds
                still at 0.
            y_um: The stage's Y, likewise.
            h: Window height in pixels.
            w: Window width in pixels.
            um_per_px: The image scale; None draws at ``NOMINAL_UM_PER_PX``.
            shift: (rows, columns) the window is moved by on the sample:
                the drift.
            form: The cells as a dark field shows them, giving off light,
                or as a bright field shows them, passing it.

        Returns:
            A grayscale uint8 array of shape ``(h, w)``: cells with a
            membrane, a cytoplasm, a nucleus and small puncta, with edges at
            several scales, so a focus metric has a sharp peak at focus and
            falls away on either side. Emitted, the parts are brighter than
            the medium; transmitted, each is the medium beneath it dimmed by
            the share it passes, never above the clear field at its place. Gray
            values stay inside a mid band, so no frame is fully black or
            blown out and a caller's brightness scaling reads as exposure.
        """
        scale = NOMINAL_UM_PER_PX if um_per_px is None else float(um_per_px)
        top = round((y_um or 0.0) / scale) - h // 2 + shift[0]
        left = round((x_um or 0.0) / scale) - w // 2 + shift[1]
        out = np.empty((h, w), dtype=np.uint8)
        for ty in range(top // _TILE_PX, (top + h - 1) // _TILE_PX + 1):
            for tx in range(left // _TILE_PX, (left + w - 1) // _TILE_PX + 1):
                tile = self._tile(ty, tx, scale, form)
                r0, c0 = ty * _TILE_PX, tx * _TILE_PX
                r1, c1 = max(top, r0), max(left, c0)
                r2, c2 = min(top + h, r0 + _TILE_PX), min(left + w, c0 + _TILE_PX)
                out[r1 - top : r2 - top, c1 - left : c2 - left] = tile[
                    r1 - r0 : r2 - r0, c1 - c0 : c2 - c0
                ]
        return out

    def _tile(self, ty: int, tx: int, scale: float, form: Form) -> np.ndarray:
        """Tile (``ty``, ``tx``) of the plane at ``scale`` in ``form``, drawn once and kept while it is in use.

        Both forms are drawn together, from one layout, and kept together.
        """
        key = (scale, ty, tx, form)
        with self._lock:
            tile = self._tiles.get(key)
            if tile is not None:
                self._tiles.move_to_end(key)
                return tile
        drawn = self._draw(ty * _TILE_PX - _TILE_MARGIN_PX, tx * _TILE_PX - _TILE_MARGIN_PX, scale)
        with self._lock:
            for each, canvas in drawn.items():
                self._tiles[(scale, ty, tx, each)] = canvas[
                    _TILE_MARGIN_PX:-_TILE_MARGIN_PX, _TILE_MARGIN_PX:-_TILE_MARGIN_PX
                ]
            while len(self._tiles) > _TILES_KEPT:
                self._tiles.popitem(last=False)
            return self._tiles[key]

    def _draw(self, top: int, left: int, scale: float) -> dict[Form, np.ndarray]:
        """The plane's pixels from (``top``, ``left``), a tile and its margin square, in each form.

        Plane pixel (r, c) covers the stage from (c, r) x ``scale`` to the
        next pixel's start. The cells are laid out once, as each pixel's
        part, and each form is that layout's grays.
        """
        size = _TILE_PX + 2 * _TILE_MARGIN_PX
        rows_um = (top + np.arange(size) + 0.5) * scale
        cols_um = (left + np.arange(size) + 0.5) * scale
        medium = (45.0 + self._medium(rows_um, cols_um) * 12.0).astype(np.uint8)
        parts = np.zeros(medium.shape, dtype=np.uint8)

        y0, y1 = top * scale - _REACH_UM, (top + size) * scale + _REACH_UM
        x0, x1 = left * scale - _REACH_UM, (left + size) * scale + _REACH_UM
        squares = [
            self._cells(gx, gy)
            for gy in range(math.floor(y0 / _GRID_UM), math.floor(y1 / _GRID_UM) + 1)
            for gx in range(math.floor(x0 / _GRID_UM), math.floor(x1 / _GRID_UM) + 1)
        ]
        cells = np.concatenate([cells for cells, _ in squares])
        puncta = np.concatenate([puncta for _, puncta in squares])

        def fixed(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
            # Stage points as this canvas's fixed-point pixels, cv2's pixel
            # centers being at whole numbers.
            return np.stack(
                [
                    np.rint((xs / scale - left - 0.5) * _ONE),
                    np.rint((ys / scale - top - 0.5) * _ONE),
                ],
                axis=-1,
            ).astype(np.int32)

        # Each outline a polygon, its sides at most a few pixels long. cv2's
        # own ellipse clips a shape crossing the canvas edge by where the edge
        # falls, so a large cell drawn into two tiles differed at their seam;
        # a filled polygon is drawn the same wherever the edge cuts it.
        sides = int(min(720, max(16, math.pi * _RADIUS_UM[1] / scale)))
        t = np.linspace(0.0, 2 * np.pi, sides, endpoint=False)
        cx, cy, rx, ry, angle = (cells[:, i : i + 1] for i in range(5))
        cos_a, sin_a = np.cos(np.radians(angle)), np.sin(np.radians(angle))

        def outlines(ax: np.ndarray, ay: np.ndarray) -> np.ndarray:
            ex, ey = ax * np.cos(t), ay * np.sin(t)
            return fixed(cx + ex * cos_a - ey * sin_a, cy + ex * sin_a + ey * cos_a)

        # The membrane at least a pixel wide at every scale.
        membrane = max(_MEMBRANE_UM, scale)
        nucleus_x = np.maximum(_NUCLEUS_MIN_UM, rx / 3)
        nucleus_y = np.maximum(_NUCLEUS_MIN_UM, ry / 3)
        # Every membrane, then every cytoplasm, then every nucleus: where
        # cells overlap a pixel shows the innermost part any of them puts
        # there, whatever order a tile meets them in. One polygon a call:
        # cv2 fills a list of polygons by parity, which would cut a hole
        # where two overlap.
        for each, part in (
            (outlines(rx, ry), _MEMBRANE),
            (outlines(rx - membrane, ry - membrane), _CYTOPLASM),
            (outlines(nucleus_x, nucleus_y), _NUCLEUS),
        ):
            for outline in each:
                cv2.fillPoly(parts, [outline], part, cv2.LINE_8, _SHIFT_BITS)
        # A punctum is a pixel's size at every scale: under a dark field the
        # brightest parts a layer at its shipped settings shows.
        for point in fixed(puncta[:, 0], puncta[:, 1]):
            cv2.circle(
                parts, (int(point[0]), int(point[1])), _ONE, _PUNCTUM, -1, cv2.LINE_8, _SHIFT_BITS
            )
        square = self._granule_square(scale)
        side = square.shape[0]
        granules = square[np.ix_((top + np.arange(size)) % side, (left + np.arange(size)) % side)]
        detail = np.where(
            (parts == _CYTOPLASM) | (parts == _NUCLEUS),
            1.0 - (_GRANULE_STRENGTH / 255.0) * granules.astype(np.float32),
            np.float32(1.0),
        )
        emitted = np.where(parts == 0, medium, _EMITTED_GRAY[parts]) * detail
        # Truncated as the clear field is, so a part is never above the
        # clear field at its place by a rounding the field did not get.
        transmitted = medium * detail * _PASSED[parts]
        return {
            Form.EMITTED: in_focus(np.clip(emitted, 0, 255).astype(np.uint8)),
            Form.TRANSMITTED: in_focus(np.clip(transmitted, 0, 255).astype(np.uint8)),
        }

    def _cells(self, gx: int, gy: int) -> tuple[np.ndarray, np.ndarray]:
        """The cells grid square (``gx``, ``gy``) holds, the same every time it is asked.

        Returns:
            The cells, one row each of center x, center y, radius x and
            radius y in um and angle in degrees; and their puncta, one row
            each of x and y in um.
        """
        key = (gx, gy)
        with self._lock:
            cached = self._squares.get(key)
            if cached is not None:
                self._squares.move_to_end(key)
                return cached
        # The generator's seed takes no negative numbers; the stage's
        # squares run both ways from 0.
        rng = np.random.default_rng([self._seed, gx + 2**31, gy + 2**31])
        n = int(rng.poisson(_CELLS_PER_GRID))
        cells = np.empty((n, 5))
        cells[:, 0] = (gx + rng.random(n)) * _GRID_UM
        cells[:, 1] = (gy + rng.random(n)) * _GRID_UM
        cells[:, 2:4] = rng.uniform(*_RADIUS_UM, size=(n, 2))
        cells[:, 4] = rng.uniform(0, 180, size=n)
        owner = np.repeat(np.arange(n), rng.integers(2, 6, size=n))
        reach = cells[owner, 2:4] / 2
        puncta = cells[owner, 0:2] + rng.uniform(-reach, reach)
        cached = (cells, puncta)
        with self._lock:
            self._squares[key] = cached
            if len(self._squares) > _SQUARES_KEPT:
                self._squares.popitem(last=False)
        return cached

    def _granule_square(self, scale: float) -> np.ndarray:
        """The granules' depth at ``scale``, 0 to 255, over one repeat of their square, drawn once.

        Pixel (r, c) of the plane takes the square's (r mod side, c mod
        side). The square is a whole number of pixels, and each wave's
        frequency is the nearest one that runs a whole number of times
        across it, so the repeats join without a seam. The waves are
        averaged over each pixel's square of stage, as a sensor averages
        them, so a period finer than a pixel fades to the middle depth
        rather than aliasing into a pixel's own speckle: a wave's average
        over a square is the wave scaled by a sinc along each side.
        """
        with self._lock:
            square = self._granule_squares.get(scale)
        if square is not None:
            return square
        side = max(1, round(_GRANULE_SQUARE_UM / scale))
        side_um = side * scale
        fx = np.round(side_um * np.cos(self._wave_angle) / _GRANULE_PERIOD_UM) / side_um
        fy = np.round(side_um * np.sin(self._wave_angle) / _GRANULE_PERIOD_UM) / side_um
        at_um = (np.arange(side) + 0.5) * scale
        weight = np.sinc(fx * scale) * np.sinc(fy * scale)
        down = 2 * math.pi * np.outer(at_um, fy) + self._wave_phase
        across = 2 * math.pi * np.outer(at_um, fx)
        down_cos, down_sin = np.cos(down) * weight, np.sin(down) * weight
        across_cos, across_sin = np.cos(across).T, np.sin(across).T
        square = np.empty((side, side), dtype=np.uint8)
        # A band of rows at a time: a 100x's square is about 3,400 pixels
        # a side, and its sum whole would hold a few hundred MB at once.
        for r in range(0, side, _GRANULE_BAND_ROWS):
            band = slice(r, r + _GRANULE_BAND_ROWS)
            # Each wave is cos(down + across) = cos(down)cos(across) -
            # sin(down)sin(across), so the weighted sum over the waves is
            # two (rows x waves) by (waves x columns) matrix products.
            out = down_cos[band] @ across_cos - down_sin[band] @ across_sin
            # The sum of unit spread, then its span as the depth.
            spread = out * math.sqrt(2.0 / _GRANULE_WAVES)
            depth = (np.clip(spread, -_GRANULE_SPAN, _GRANULE_SPAN) + _GRANULE_SPAN) / (
                2 * _GRANULE_SPAN
            )
            square[band] = np.rint(depth * 255.0)
        with self._lock:
            return self._granule_squares.setdefault(scale, square)

    def _medium(self, rows_um: np.ndarray, cols_um: np.ndarray) -> np.ndarray:
        """The medium's unevenness, 0 to 1, at each (row, column): value noise in stage coordinates.

        Each pixel is its lattice square's four corner values blended
        bilinearly. The blend is separable, so the whole canvas is the few
        lattice points it spans, weighted along the rows and along the
        columns: two matrix products, each lattice point's value made once
        rather than at every pixel it reaches.
        """
        down, ly = _blend_weights(rows_um / _MEDIUM_UM)
        across, lx = _blend_weights(cols_um / _MEDIUM_UM)
        return (down @ self._lattice(ly[:, None], lx[None, :]) @ across.T).astype(np.float32)

    def _lattice(self, iy: np.ndarray, ix: np.ndarray) -> np.ndarray:
        """A value 0 to 1 for each lattice point, fixed by the point and the seed."""
        h = (
            iy.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
            ^ ix.astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
            ^ np.uint64(self._seed)
        )
        # splitmix64's finaliser: neighbouring points get unrelated values.
        h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        h = h ^ (h >> np.uint64(31))
        return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def _blend_weights(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each coordinate's linear blend of the two lattice points about it, as a matrix.

    Args:
        coords: Positions in lattice units, one a pixel.

    Returns:
        The weights, a row per coordinate and a column per lattice point,
        the point below it weighted by how near it lies and the point above
        by the rest; and the lattice points the columns stand for.
    """
    below = np.floor(coords).astype(np.int64)
    toward_above = coords - below
    first = int(below.min())
    weights = np.zeros((coords.size, int(below.max()) - first + 2))
    rows = np.arange(coords.size)
    weights[rows, below - first] = 1.0 - toward_above
    weights[rows, below - first + 1] = toward_above
    return weights, first + np.arange(weights.shape[1])


# The Ronchi ruling: bars and gaps of equal width, gap to bar a Michelson
# contrast of 0.9, the gap full scale.
_RONCHI_GAP = 255
_RONCHI_BAR = round(_RONCHI_GAP * (1 - 0.9) / (1 + 0.9))
# The ruling's mean grey at brightness 1. It puts the transition stage's
# starting frame inside its 20 to 100 DN start band on the 20x (89.5) and
# the 40x (22.4) and above it on the 10x, as the LS850T's Ronchi read on the
# bench (116.5 on the 10x, 72.7 on the 20x, 31.5 on the 40x): any mean from
# 1.437 to 1.796 keeps both in the band, and this is their geometric middle.
_RONCHI_MEAN_GRAY = 1.607


class Ronchi:
    """A Ronchi ruling on the stage, drawn as a camera sees it.

    Laid out in stage micrometers as the cell specimen is, its bars along
    the image's rows, so a Z move changes how sharp the bars are and
    nothing else: the score a focus metric reads from row differences
    follows it. Its gray levels are full-range, and its transmittance
    brings it to the bench's light. It renders as lit under a fluorescence
    layer as under brightfield, which no ruling on the bench does; no stage
    or test reads it under fluorescence. Bars and gaps are equal at every
    pitch, so its mean gray, and the light it passes, are the same at every pitch.
    """

    transmittance = _RONCHI_MEAN_GRAY / ((_RONCHI_GAP + _RONCHI_BAR) / 2)
    per_channel = False
    per_field = False

    def __init__(self, ruling: RonchiRuling) -> None:
        self._period_um = ruling.period_um

    def view(
        self,
        x_um: float | None,
        y_um: float | None,
        h: int,
        w: int,
        um_per_px: float | None,
        shift: tuple[int, int] = (0, 0),
    ) -> np.ndarray:
        """The in-focus ``h`` x ``w`` window centered on the stage at (``x_um``, ``y_um``).

        Args and the window's placement are ``Specimen.view``'s. Each pixel
        row is the share of it the gaps cover, between bar and gap gray,
        blurred by the objective's resolution as the cells are.

        Returns:
            A grayscale uint8 array of shape ``(h, w)``, each row one gray.
        """
        scale = NOMINAL_UM_PER_PX if um_per_px is None else float(um_per_px)
        top = round((y_um or 0.0) / scale) - h // 2 + shift[0]
        rows = np.arange(top - _TILE_MARGIN_PX, top + h + _TILE_MARGIN_PX, dtype=np.float64)
        gap_share = (
            _gap_length(rows + 1, scale, self._period_um)
            - _gap_length(rows, scale, self._period_um)
        ) / scale
        profile = (_RONCHI_BAR + (_RONCHI_GAP - _RONCHI_BAR) * gap_share).astype(np.float32)
        # A column blurred down its length: the ruling's rows are each one grey.
        profile = in_focus(profile.reshape(-1, 1))[:, 0]
        profile = np.rint(profile[_TILE_MARGIN_PX:-_TILE_MARGIN_PX]).astype(np.uint8)
        return np.repeat(profile[:, None], w, axis=1)


def _gap_length(rows: np.ndarray, scale: float, period_um: float) -> np.ndarray:
    """The length of gap, in um, from stage 0 to the start of each plane row.

    Each period opens with its gap, half the period long.
    """
    y = rows * scale
    periods = np.floor(y / period_um)
    into = y - periods * period_um
    return periods * period_um / 2 + np.minimum(into, period_um / 2)


class Pictures:
    """A set of pictures on the stage, one per channel, each the camera's whole field.

    What a lit channel shows is its own picture wherever the stage stands
    and whatever the objective: the slide is for screenshots of the live
    view, one field a channel, so neither is read. A channel with no
    picture shows nothing.
    """

    # Each channel's shipped defaults show its picture at its own levels.
    transmittance = 1.0
    per_channel = True
    per_field = False

    def __init__(self, pictures: dict[str, np.ndarray]) -> None:
        self.channels = tuple(pictures)
        self._pictures = pictures
        self._lock = threading.Lock()
        self._fitted: dict[tuple, np.ndarray] = {}

    def view(
        self,
        x_um: float | None,
        y_um: float | None,
        h: int,
        w: int,
        um_per_px: float | None,
        shift: tuple[int, int] = (0, 0),
        channel: str | None = None,
    ) -> np.ndarray:
        """``channel``'s picture as an ``h`` x ``w`` window, in the sensor's native row order.

        Args are ``Specimen.view``'s; the stage and the scale are not read.
        The picture is scaled to cover the window and centered, the overflow
        cropped, so a picture of any size fills the frame at every binning;
        ``shift`` moves the crop by the drift. Row 0 is the bottom of the
        picture, as ``Specimen.view``'s window is, so the delivered frame
        shows it upright.

        Returns:
            A grayscale uint8 array of shape ``(h, w)``; zeros for a channel
            with no picture.
        """
        picture = self._pictures.get(channel) if channel is not None else None
        if picture is None:
            return np.zeros((h, w), dtype=np.uint8)
        # One pixel of margin each side, which the drift's step uses.
        key = (channel, h, w)
        with self._lock:
            fitted = self._fitted.get(key)
        if fitted is None:
            ph, pw = picture.shape
            scale = max((h + 2) / ph, (w + 2) / pw)
            fh, fw = max(h + 2, math.ceil(ph * scale)), max(w + 2, math.ceil(pw * scale))
            resized = cv2.resize(picture, (fw, fh), interpolation=cv2.INTER_AREA)
            top, left = (fh - h - 2) // 2, (fw - w - 2) // 2
            fitted = np.ascontiguousarray(resized[top : top + h + 2, left : left + w + 2][::-1])
            with self._lock:
                self._fitted[key] = fitted
        dy, dx = shift
        return fitted[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]


def read_pictures(folder: str) -> dict[str, np.ndarray | None] | None:
    """Every picture in ``folder``, by its file name without the extension, read once for the process.

    The one reader of an image slide's folder, whose every file is a
    channel's picture (a JPG); a hidden file (``.DS_Store``) is not one.
    Each picture is held as its brightest color at each pixel, so a gray
    picture is its own gray and a blue or green fluorescence picture keeps
    its intensity, which a gray conversion's weights would cut to a third
    or less. What a caller judges is returned as found: None when
    ``folder`` is not a folder, an empty dict when it holds no picture,
    None for a file that does not decode.
    """
    with _PICTURE_SETS_LOCK:
        if folder in _PICTURE_SETS:
            return _PICTURE_SETS[folder]
    path = pathlib.Path(folder)
    if not path.is_dir():
        found = None
    else:
        found = {}
        for file in sorted(path.iterdir()):
            if file.name.startswith('.') or not file.is_file():
                continue
            color = cv2.imread(str(file), cv2.IMREAD_COLOR)
            found[file.stem] = None if color is None else color.max(axis=2)
    with _PICTURE_SETS_LOCK:
        _PICTURE_SETS[folder] = found
    return found


_PICTURE_SETS: dict[str, dict[str, np.ndarray | None] | None] = {}
_PICTURE_SETS_LOCK = threading.Lock()

_THE_CELLS = Specimen()


def the_slide(slide: Slide | RonchiRuling | ImageSlide) -> Specimen | Ronchi | Pictures:
    """What every simulated camera brought up with ``slide`` images.

    The cells are the process's one sample. ``Slide.RONCHI`` is the bench's
    ruling; a ruling holds nothing a camera draws into, so each camera
    draws its own. An image slide's pictures are its folder's, read once
    for the process.
    """
    if slide == Slide.CELLS:
        return _THE_CELLS
    if isinstance(slide, ImageSlide):
        found = read_pictures(slide.folder) or {}
        return Pictures({name: picture for name, picture in found.items() if picture is not None})
    if slide == Slide.RONCHI:
        return Ronchi(RonchiRuling(BENCH_RONCHI_LINES_PER_MM))
    if isinstance(slide, RonchiRuling):
        return Ronchi(slide)
    # Slide.IMAGES names no folder: the record hands its ImageSlide.
    raise TypeError(f'{slide!r} is not a slide a camera can image; an image slide is an ImageSlide')
