"""The lens-distortion instrument: the bend a lens puts in a tile, measured and judged.

A stitch places each tile as a shifted copy of the field, and the lens bends
it. One radial term describes the bend: a pixel ``p`` really lies at

    u = c + (p - c) (1 + k |p - c|^2 / R^2)

``c`` the lens's center and ``R`` half the frame's width; ``k`` below zero is
pincushion. This module measures ``k`` and ``c`` two ways, from the overlaps
of a tiled set and from stills of a ruling, and judges any value against a
set by the bend it leaves along that set's seams.

Every position is in pixels at binning 1, from the frame's middle, x right
and y down, in the frame as saved. The probe that drives it over run folders
and stills is ``postproc_probe_13_lens_distortion.py``; this module needs no
scope and writes nothing.
"""

from __future__ import annotations

import dataclasses
import itertools
import math

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

# A patch this small leaves two columns of patches across a 10 % overlap of
# a 1900 px frame; 100 px leaves one, and the bend across a seam is unseen.
PATCH_PX = 60
# Patches overlap by half where the overlap is narrow; a wide one holds
# enough of them side by side.
NARROW_OVERLAP = 0.3
# The least match score a patch is believed at.
SCORE_FLOOR = 0.7
# How far a pair's one coarse shift, then each patch, is looked for.
COARSE_SEARCH_PX = 100
PATCH_SEARCH_PX = 14
# A pair is matched when its tiles share more than this share of a frame:
# lattice neighbours at 10 %, and their diagonals from about 25 %.
SHARED_AREA_MIN = 0.05
# Fewer believed patches than this are no match of a pair.
PATCHES_MIN = 5
# The high-pass that takes the shading out of a tile before matching.
HIGHPASS_SIGMA_PX = 20

# What a tile's yaw and magnification are held to (one standard deviation).
# Free together with a tilted slide they cannot be told apart: no pattern of
# stage moves separates the three.
YAW_SD_RAD = 3.5e-4
MAGNIFICATION_SD = 1e-4
MATCH_SD_PX = 0.3
# A residual past this many deviations counts by its size, not its square.
ROBUST_SD = 2.0

# A set measures the lens, and judges a value, with this many matched seams
# and its own fit known this well.
SEAMS_MIN = 3
OWN_ERROR_MAX_PX = 0.5
REFITS = 28
# A value is good enough on a set when it bends the seams no further than
# this from the set's own fit, at the 95th percentile.
MARK_PX = 1.0


@dataclasses.dataclass(frozen=True)
class Correction:
    """One lens's bend: ``k``, and its center from the frame's middle."""

    k: float
    cx: float = 0.0
    cy: float = 0.0

    @property
    def center(self) -> np.ndarray:
        return np.array([self.cx, self.cy])


UNCORRECTED = Correction(0.0)


@dataclasses.dataclass(frozen=True)
class TileSet:
    """One tiled scan of one field in one layer, its tiles where the stage recorded them."""

    name: str
    images: list[np.ndarray]
    # Each tile's place from the first, in px of the recorded scale.
    stage_px: np.ndarray
    # The recorded scale at binning 1; None where the files state none.
    um_per_px: float | None = None
    binning: int = 1
    objective: str = ''
    layer: str = ''

    @property
    def frame(self) -> tuple[int, int]:
        """Width and height, in px at binning 1."""
        h, w = self.images[0].shape[:2]
        return w * self.binning, h * self.binning


@dataclasses.dataclass(frozen=True)
class Seam:
    """Two overlapping tiles and where the same content lies in each."""

    first: int
    second: int
    p: np.ndarray
    q: np.ndarray


@dataclasses.dataclass(frozen=True)
class Fit:
    """The correction a set's seams ask for, with where each tile then lies."""

    correction: Correction
    # One standard deviation of k and the center, as the matches' own noise puts it.
    sd: Correction
    tilt: np.ndarray
    places_px: np.ndarray
    yaw_rad: np.ndarray
    magnification: np.ndarray
    residuals_px: np.ndarray


@dataclasses.dataclass(frozen=True)
class Measurement:
    """What a tiled set says of the lens, and whether it is sure enough to be used.

    ``fit`` is None when there is too little to match. ``trusted`` is the one
    test of whether the set may judge a value and whether a stitch would use
    its own: enough seams, and a fit that holds when the seams it stands on
    are drawn again. ``why`` says what failed.
    """

    seams: list[Seam]
    stage_px: np.ndarray
    # The whole of every seam of the set, matched or not: what a stitch shows.
    whole_seams: list[Seam]
    frame: tuple[int, int]
    fit: Fit | None
    own_error_px: float | None
    trusted: bool
    why: str = ''


# ---------------------------------------------------------------- the model


def true_positions(
    p: np.ndarray, correction: Correction, radius: float, tilt: np.ndarray | None = None
) -> np.ndarray:
    """Where pixels really lie; ``tilt`` is the scale's slope across the frame, per half width."""
    d = p - correction.center
    out = correction.center + d * (1 + correction.k * (d * d).sum(-1, keepdims=True) / radius**2)
    if tilt is not None:
        out = out + p * (p @ tilt)[..., None] / radius
    return out


def _slopes(
    p: np.ndarray, correction: Correction, radius: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How a true position moves with k, with the center (two columns) and with the tilt (two)."""
    d = p - correction.center
    r2 = (d * d).sum(-1) / radius**2
    by_k = d * r2[:, None]
    by_center = -correction.k * (
        r2[:, None, None] * np.eye(2) + 2 * d[:, :, None] * d[:, None, :] / radius**2
    )
    by_tilt = p[:, :, None] * p[:, None, :] / radius
    return by_k, by_center, by_tilt


def image_plane_k(k: float, frame_width_px: float, pitch_um: float) -> float:
    """``k`` per square millimetre on the sensor, which holds at any binning and pitch.

    ``frame_width_px`` is at binning 1 and ``pitch_um`` the camera's own pixel.
    """
    return k / (frame_width_px / 2 * pitch_um / 1000) ** 2


# ---------------------------------------------------------------- matching


def _highpassed(image: np.ndarray) -> np.ndarray:
    gray = image if image.ndim == 2 else image.max(axis=2)
    gray = gray.astype(np.float32)
    return gray - cv2.GaussianBlur(gray, (0, 0), HIGHPASS_SIGMA_PX)


def _peak(scores: np.ndarray) -> tuple[float, float, float] | None:
    """A score map's peak to sub-pixel, None when it lies on the map's edge."""
    _, best, _, (x, y) = cv2.minMaxLoc(scores)
    h, w = scores.shape
    if not (0 < x < w - 1 and 0 < y < h - 1):
        return None

    def vertex(a: float, b: float, c: float) -> float:
        bend = a - 2 * b + c
        return (a - c) / (2 * bend) if bend else 0.0

    return (
        x + vertex(*scores[y, x - 1 : x + 2].astype(float)),
        y + vertex(*scores[y - 1 : y + 2, x].astype(float)),
        best,
    )


def _coarse_shift(a: np.ndarray, b: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """The pair's one shift, from the middle of its overlap at a quarter size."""
    f = 4
    size = np.array(a.shape[::-1])
    low = np.maximum(0, shift)
    high = np.minimum(size, size + shift)
    margin = np.minimum((high - low) * 0.3, COARSE_SEARCH_PX)
    small_a = cv2.resize(a, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
    small_b = cv2.resize(b, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
    low, high, margin = (
        np.asarray(v / f).astype(int) for v in (low + margin, high - margin, margin)
    )
    template = small_a[low[1] : high[1], low[0] : high[0]]
    at = low - np.round(shift / f).astype(int)
    start = np.maximum(0, at - margin)
    window = small_b[
        start[1] : at[1] + template.shape[0] + margin[1],
        start[0] : at[0] + template.shape[1] + margin[0],
    ]
    _, _, _, peak = cv2.minMaxLoc(cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED))
    return (low - (np.array(peak) + start)) * f


def _starts(low: int, high: int, step: int) -> np.ndarray:
    """Patch starts between two edges, centered on what is left over."""
    room = high - low - PATCH_PX
    return (
        np.arange(low, high - PATCH_PX + 1, step) + (room % step) // 2
        if room >= 0
        else np.array([], int)
    )


def _match_pair(a: np.ndarray, b: np.ndarray, stage_shift: np.ndarray) -> tuple | None:
    """Patches of one tile found in its neighbour, both from the frame's middle."""
    size = np.array(a.shape[::-1])
    shift = _coarse_shift(a, b, stage_shift)
    edge = 4
    low = np.maximum(0, shift) + edge
    high = np.minimum(size, size + shift) - edge
    share = (1 - np.abs(stage_shift) / size).min()
    step = PATCH_PX // 2 if share < NARROW_OVERLAP else PATCH_PX
    to_middle = (PATCH_PX - 1) / 2 - (size - 1) / 2
    p, q = [], []
    for x in _starts(low[0], high[0], step):
        for y in _starts(low[1], high[1], step):
            patch = a[y : y + PATCH_PX, x : x + PATCH_PX]
            if patch.std() < 1e-6:
                continue
            at = np.array([x, y]) - shift
            start = np.maximum(0, at - PATCH_SEARCH_PX)
            stop = at + PATCH_PX + PATCH_SEARCH_PX
            window = b[start[1] : stop[1], start[0] : stop[0]]
            if min(window.shape) < PATCH_PX + 2:
                continue
            found = _peak(cv2.matchTemplate(window, patch, cv2.TM_CCOEFF_NORMED))
            if found is None or found[2] < SCORE_FLOOR:
                continue
            p.append(np.array([x, y]) + to_middle)
            q.append(start + np.array(found[:2]) + to_middle)
    return (np.array(p), np.array(q)) if len(p) >= PATCHES_MIN else None


def _overlapping_pairs(stage_px: np.ndarray, frame: tuple[int, int]) -> list[tuple[int, int]]:
    size = np.array(frame, dtype=float)
    return [
        (i, j)
        for i, j in itertools.combinations(range(len(stage_px)), 2)
        if (np.maximum(size - np.abs(stage_px[j] - stage_px[i]), 0) / size).prod() > SHARED_AREA_MIN
    ]


def match(tiles: TileSet) -> list[Seam]:
    """Every overlapping pair of the set that matched, in small patches."""
    images = [_highpassed(image) for image in tiles.images]
    found = []
    for i, j in _overlapping_pairs(tiles.stage_px, tiles.frame):
        pair = _match_pair(
            images[i], images[j], (tiles.stage_px[j] - tiles.stage_px[i]) / tiles.binning
        )
        if pair is not None:
            found.append(Seam(i, j, pair[0] * tiles.binning, pair[1] * tiles.binning))
    return found


def whole_seams(stage_px: np.ndarray, frame: tuple[int, int], across: int = 12) -> list[Seam]:
    """A grid of points over the whole of every seam, as the stage places the tiles."""
    half = np.array(frame) / 2
    out = []
    for i, j in _overlapping_pairs(stage_px, frame):
        d = stage_px[j] - stage_px[i]
        low = np.maximum(-half, d - half) + PATCH_PX / 2
        high = np.minimum(half, d + half) - PATCH_PX / 2
        xs, ys = (np.linspace(low[a], high[a], across) for a in (0, 1))
        p = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
        out.append(Seam(i, j, p, p - d))
    return out


# ---------------------------------------------------------------- the fit from tiles

# The unknowns every tile shares, k, cx, cy and the two tilts, each in a unit
# that makes its own step near 1; then each tile's shift, yaw and magnification.
_SHARED_UNITS = np.array([1e-3, 10.0, 10.0, 1e-3, 1e-3])
_TILE_UNITS = np.array([1.0, 1.0, 1e-3, 1e-3])
# Wide enough to leave a measured value alone, and what holds an unknown no
# match reaches: the center when there is no bend, a tile nothing matched.
_SHARED_SD = np.array([1.0, 500.0, 500.0, 0.05, 0.05])
_SHIFT_SD_PX = 1000.0


def _huber(squares: np.ndarray, priors: int) -> np.ndarray:
    """Huber's loss on the matches, plain squares on the last ``priors`` rows."""
    loss = np.vstack([squares, np.ones_like(squares), np.zeros_like(squares)])
    far = squares > ROBUST_SD**2
    far[len(squares) - priors :] = False
    root = np.sqrt(squares[far])
    loss[0, far] = 2 * ROBUST_SD * root - ROBUST_SD**2
    loss[1, far] = ROBUST_SD / root
    loss[2, far] = -ROBUST_SD / (2 * root**3)
    return loss


def fit_seams(
    seams: list[Seam], stage_px: np.ndarray, frame: tuple[int, int], *, with_tilt: bool = False
) -> Fit:
    """One robust fit of k, the center and every tile's place, small yaw and small magnification.

    ``with_tilt`` adds a slide tilted under a fixed focus: the scale slopes
    across each frame, and by the same slope from tile to tile.
    """
    n = len(stage_px)
    radius = frame[0] / 2
    first = np.concatenate([np.full(len(s.p), s.first) for s in seams])
    second = np.concatenate([np.full(len(s.p), s.second) for s in seams])
    p = np.concatenate([s.p for s in seams])
    q = np.concatenate([s.q for s in seams])
    rows = np.arange(len(p))
    from_middle = (stage_px - stage_px.mean(axis=0)) / radius
    shared_sd = _SHARED_SD.copy()
    if not with_tilt:
        shared_sd[3:] = 1e-12
    prior = np.concatenate(
        [
            _SHARED_UNITS / shared_sd,
            np.tile(_TILE_UNITS / [_SHIFT_SD_PX, _SHIFT_SD_PX, YAW_SD_RAD, MAGNIFICATION_SD], n),
        ]
    )

    def unpack(x):
        shared = x[:5] * _SHARED_UNITS
        own = x[5:].reshape(n, 4) * _TILE_UNITS
        return (
            Correction(*map(float, shared[:3])),
            shared[3:],
            stage_px + own[:, :2],
            own[:, 2],
            own[:, 3],
        )

    def place(points, tile, x):
        lens, tilt, places, yaw, magnification = unpack(x)
        u = true_positions(points, lens, radius, tilt)
        turned = np.stack([-u[:, 1], u[:, 0]], -1)
        scale = magnification + from_middle @ tilt
        return places[tile] + u + yaw[tile, None] * turned + scale[tile, None] * u, u, turned

    def misfit(x):
        return place(p, first, x)[0] - place(q, second, x)[0]

    def residuals(x):
        return np.concatenate([misfit(x).ravel() / MATCH_SD_PX, x * prior])

    def jacobian(x):
        lens = unpack(x)[0]
        jac = np.zeros((len(p), 2, len(x)))
        for points, tile, sign in ((p, first, 1.0), (q, second, -1.0)):
            by_k, by_center, by_tilt = _slopes(points, lens, radius)
            jac[:, :, 0] += sign * by_k
            jac[:, :, 1:3] += sign * by_center
            _, u, turned = place(points, tile, x)
            jac[:, :, 3:5] += sign * (by_tilt + u[:, :, None] * from_middle[tile, None, :])
            column = 5 + 4 * tile
            jac[rows, 0, column] += sign
            jac[rows, 1, column + 1] += sign
            jac[rows, :, column + 2] += sign * turned
            jac[rows, :, column + 3] += sign * u
        jac *= np.concatenate([_SHARED_UNITS, np.tile(_TILE_UNITS, n)])
        return np.vstack([jac.reshape(2 * len(p), -1) / MATCH_SD_PX, np.diag(prior)])

    start = np.zeros(5 + 4 * n)
    # At no bend the center moves nothing, so the search starts off it.
    start[0] = -1.0
    solved = least_squares(
        residuals,
        start,
        jac=jacobian,
        loss=lambda squares: _huber(squares, len(prior)),
        max_nfev=60,
    )
    lens, tilt, places, yaw, magnification = unpack(solved.x)
    left = misfit(solved.x)
    noise = 1.4826 * float(np.median(np.abs(left)))
    # A held tilt is no unknown, and its weight would drown the others'.
    free = np.delete(solved.jac, () if with_tilt else (3, 4), axis=1)
    size = np.linalg.norm(free, axis=0)
    spread = np.sqrt(np.diag(np.linalg.inv((free / size).T @ (free / size)))) / size
    spread = spread[:3] * _SHARED_UNITS[:3]
    return Fit(
        correction=lens,
        sd=Correction(*map(float, spread * noise / MATCH_SD_PX)),
        tilt=tilt,
        places_px=places,
        yaw_rad=yaw,
        magnification=magnification,
        residuals_px=left,
    )


# ---------------------------------------------------------------- the judge


def _off_one_shift(d: np.ndarray) -> np.ndarray:
    """How far each point lies from the seam's one shift."""
    return np.hypot(*(d - np.median(d, axis=0)).T)


def bend_between(a: Correction, b: Correction, seams: list[Seam], frame: tuple[int, int]) -> float:
    """How differently two corrections bend the seams, one shift allowed a seam: 95th percentile, px."""
    radius = frame[0] / 2

    def across(s: Seam, c: Correction) -> np.ndarray:
        return true_positions(s.p, c, radius) - true_positions(s.q, c, radius)

    return float(
        np.percentile(
            np.concatenate([_off_one_shift(across(s, a) - across(s, b)) for s in seams]), 95
        )
    )


def bend_left(
    correction: Correction, seams: list[Seam], frame: tuple[int, int]
) -> tuple[float, float]:
    """What a correction leaves on the matches, their own noise included: rms and 95th percentile, px.

    The rms counts a match past 8 px as 8: a false match is not a bend.
    """
    radius = frame[0] / 2
    left = np.concatenate(
        [
            _off_one_shift(
                true_positions(s.p, correction, radius) - true_positions(s.q, correction, radius)
            )
            for s in seams
        ]
    )
    return float(np.sqrt(np.mean(np.minimum(left, 8.0) ** 2))), float(np.percentile(left, 95))


def measure(
    seams: list[Seam], stage_px: np.ndarray, frame: tuple[int, int], *, seed: int = 0
) -> Measurement:
    """What a set's matched seams say of the lens, or that they are not enough to say."""
    whole = whole_seams(stage_px, frame)

    def result(fit, own_error, trusted, why=''):
        return Measurement(seams, stage_px, whole, frame, fit, own_error, trusted, why)

    if len(seams) < SEAMS_MIN:
        return result(
            None, None, False, f'not enough to measure: {len(seams)} matched seams of {SEAMS_MIN}'
        )
    fit = fit_seams(seams, stage_px, frame)
    rng = np.random.default_rng(seed)
    again = []
    for _ in range(REFITS):
        drawn = [seams[i] for i in rng.integers(0, len(seams), len(seams))]
        refit = fit_seams(drawn, stage_px, frame).correction
        again.append(bend_between(refit, fit.correction, whole, frame))
    own_error = float(np.percentile(again, 95))
    if own_error >= OWN_ERROR_MAX_PX:
        return result(
            fit,
            own_error,
            False,
            f'its own fit is known to {own_error:.2f} px, not {OWN_ERROR_MAX_PX}',
        )
    return result(fit, own_error, True)


def judge(value: Correction, on: Measurement) -> float | None:
    """The bend between a value and a set's own fit, px; None when the set may not judge."""
    if not on.trusted:
        return None
    return bend_between(value, on.fit.correction, on.whole_seams, on.frame)


def choose(on: Measurement, shipped: Correction) -> tuple[Correction, str]:
    """The value a stitch of this set would use: its own when it is sure of it, else the shipped one."""
    return (on.fit.correction, 'measured') if on.trusted else (shipped, 'shipped')


THINNINGS = ('12 patches', '25 patches', '50 patches', 'one seam', 'one end', 'one seam, one end')


def thinned(seams: list[Seam], how: str, *, seed: int = 0) -> list[Seam]:
    """The set's matches as a field with less in it would give them; see ``THINNINGS``."""

    def kept(s: Seam, keep: np.ndarray) -> Seam:
        return Seam(s.first, s.second, s.p[keep], s.q[keep])

    if not seams:
        return []
    if how.endswith('patches'):
        total = sum(len(s.p) for s in seams)
        keep = np.zeros(total, bool)
        keep[np.random.default_rng(seed).permutation(total)[: int(how.split()[0])]] = True
        ends = np.cumsum([len(s.p) for s in seams])[:-1]
        parts = [kept(s, k) for s, k in zip(seams, np.split(keep, ends), strict=True)]
        return [s for s in parts if len(s.p) >= 2]
    out = seams[:1] if how.startswith('one seam') else seams
    if how.endswith('one end'):
        ended = []
        for s in out:
            middle = (s.p + s.q) / 2
            along = middle[:, int(np.argmax(np.ptp(middle, axis=0)))]
            ended.append(kept(s, along < along.min() + 0.35 * np.ptp(along)))
        out = [s for s in ended if len(s.p) >= PATCHES_MIN]
    return out


# ---------------------------------------------------------------- the scale


def stage_scale(tiles: TileSet, measured: Measurement) -> dict | None:
    """The um per pixel at the lens's center, by the stage's recorded moves.

    None when the files state no scale, or the matched seams do not join
    every tile to the others.
    """
    if measured.fit is None or tiles.um_per_px is None:
        return None
    joined = {0}
    for _ in tiles.images:
        for s in measured.seams:
            if joined & {s.first, s.second}:
                joined |= {s.first, s.second}
    recorded = tiles.stage_px - tiles.stage_px.mean(0)
    if len(joined) < len(tiles.images) or np.linalg.matrix_rank(recorded) < 2:
        return None
    fitted = measured.fit.places_px - measured.fit.places_px.mean(0)
    slope, *_ = np.linalg.lstsq(recorded, fitted, rcond=None)
    left_um = (fitted - recorded @ slope) * tiles.um_per_px
    x, y = (tiles.um_per_px / float(np.hypot(*slope[axis])) for axis in (0, 1))
    return {
        'x_um_per_px': x,
        'y_um_per_px': y,
        'um_per_px': math.sqrt(x * y),
        'recorded_um_per_px': tiles.um_per_px,
        'stage_scatter_um': float(np.sqrt((left_um**2).mean())),
    }


# ---------------------------------------------------------------- the ruling

# Rows are read this far apart, each the mean of a band this much either side.
_ROW_STEP_PX = 8
_ROW_BAND_PX = 5
# The local mean an edge is found against, in line periods.
_LOCAL_MEAN_PERIODS = 0.75


@dataclasses.dataclass(frozen=True)
class RulingEdges:
    """One still's line edges, across the lines first: x is across, whichever way they run."""

    across: np.ndarray
    along: np.ndarray
    # Which line, counted from one in the middle row, and which of its two edges.
    line: np.ndarray
    rising: np.ndarray
    period_px: float
    # The lines run along Y, so what they measure is x.
    lines_along_y: bool
    frame: tuple[int, int]


@dataclasses.dataclass(frozen=True)
class RulingFit:
    """The correction that makes every line of every still straight, parallel and evenly spaced."""

    correction: Correction
    # Per still, in the order given.
    period_px: list[float]
    rotation_deg: list[float]
    residual_median_px: float
    straight_residual_median_px: float


def _row_period(profile: np.ndarray) -> float:
    windowed = (profile - profile.mean()) * np.hanning(len(profile))
    spectrum = np.abs(np.fft.rfft(windowed, 8 * len(profile)))
    # Below three periods a frame is shading.
    low = 8 * 3
    return 8 * len(profile) / (low + int(np.argmax(spectrum[low:])))


def _numbered(row: np.ndarray, period: float) -> np.ndarray:
    """Each crossing's line, from the row's own spacings.

    A mark on the plate between two lines splits their one spacing in two,
    which still round to one: the lines after it keep their count.
    """
    return np.concatenate([[0], np.cumsum(np.round(np.diff(row) / period))]).astype(int)


def ruling_edges(image: np.ndarray, binning: int = 1) -> RulingEdges:
    """Every line edge of one still to sub-pixel, numbered from every row's crossings."""
    gray = (image if image.ndim == 2 else image.max(axis=2)).astype(np.float64)
    h, w = gray.shape
    along_y = np.abs(np.diff(gray, axis=1)).mean() >= np.abs(np.diff(gray, axis=0)).mean()
    lines = gray if along_y else gray.T
    height, width = lines.shape
    middle = height // 2
    period = _row_period(lines[middle - _ROW_BAND_PX : middle + _ROW_BAND_PX + 1].mean(axis=0))
    sigma = period * _LOCAL_MEAN_PERIODS
    rows = {}
    for y in range(_ROW_BAND_PX, height - _ROW_BAND_PX, _ROW_STEP_PX):
        profile = lines[y - _ROW_BAND_PX : y + _ROW_BAND_PX + 1].mean(axis=0)
        off = profile - gaussian_filter1d(profile, sigma)
        at = np.nonzero(np.sign(off[:-1]) * np.sign(off[1:]) < 0)[0]
        x = at + off[at] / (off[at] - off[at + 1])
        rising = off[at + 1] > off[at]
        # Nearer the border the local mean is made of the frame's reflection.
        inside = (x > sigma) & (x < width - 1 - sigma)
        rows[y] = (x[inside], rising[inside])

    found = []
    order = sorted(rows, key=lambda y: abs(y - middle))
    for edge in (True, False):
        done: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for y in order:
            x = rows[y][0][rows[y][1] == edge]
            if len(x) < 2:
                continue
            line = _numbered(x, period)
            if done:
                # Every crossing votes on where this row's count starts.
                near_x, near_line = done[min(done, key=lambda v: abs(v - y))]
                nearest = np.abs(near_x[:, None] - x[None]).argmin(axis=0)
                line = line + round(float(np.median(near_line[nearest] - line)))
            done[y] = (x, line)
            found.append(np.c_[x, np.full(len(x), y), line, np.full(len(x), edge)])
    if not found:
        raise ValueError('no lines were found in the still')
    x, y, line, rising = np.concatenate(found).T
    return RulingEdges(
        across=(x - (width - 1) / 2) * binning,
        along=(y - (height - 1) / 2) * binning,
        line=line,
        rising=rising.astype(bool),
        period_px=period * binning,
        lines_along_y=bool(along_y),
        frame=(w * binning, h * binning),
    )


def fit_ruling(stills: list[RulingEdges], *, with_tilt: bool = False) -> RulingFit:
    """One robust fit over every still: the lens, and each still's rotation, spacing and edges.

    ``with_tilt`` lets each still's scale slope across the frame, as a tilted
    plate's does. One direction of line alone cannot tell that slope from a
    moved center; the two directions together can.
    """
    radius = stills[0].frame[0] / 2
    points = [
        np.c_[s.across, s.along] if s.lines_along_y else np.c_[s.along, s.across] for s in stills
    ]
    # Each still's own unknowns: rotation (mrad), spacing, its two edges' places, two tilts.
    per_still = 6
    sd_tilt = 0.05 if with_tilt else 1e-12

    def split(x):
        return Correction(*map(float, x[:3] * _SHARED_UNITS[:3])), x[3:].reshape(-1, per_still)

    def misfit(x, bent=True):
        lens, own = split(x)
        out = []
        for s, p, (turn, period, on, off, gx, gy) in zip(stills, points, own, strict=True):
            tilt = np.array([gx, gy]) * 1e-3
            u = true_positions(p, lens, radius, tilt) if bent else p
            across, along = (u[:, 0], u[:, 1]) if s.lines_along_y else (u[:, 1], u[:, 0])
            angle = turn * 1e-3
            straight = np.cos(angle) * across + np.sin(angle) * along
            out.append(straight - np.where(s.rising, on, off) - s.line * period)
        return np.concatenate(out)

    def residuals(x, bent=True):
        _, own = split(x)
        held = np.concatenate(
            [x[:3] * _SHARED_UNITS[:3] / _SHARED_SD[:3], own[:, 4:].ravel() * 1e-3 / sd_tilt]
        )
        return np.concatenate([misfit(x, bent), held])

    start = [-1.0, 0.0, 0.0]
    for s in stills:
        design = np.c_[s.line, s.rising, ~s.rising, s.along]
        period, on, off, slope = np.linalg.lstsq(design, s.across, rcond=None)[0]
        start += [-slope * 1e3, period, on, off, 0.0, 0.0]
    options = {'loss': 'soft_l1', 'f_scale': 0.5, 'x_scale': 'jac'}
    solved = least_squares(residuals, start, **options)
    straight = least_squares(lambda x: residuals(x, bent=False), start, **options)
    lens, own = split(solved.x)
    return RulingFit(
        correction=lens,
        period_px=[float(v) for v in own[:, 1]],
        rotation_deg=[math.degrees(v * 1e-3) for v in own[:, 0]],
        residual_median_px=float(np.median(np.abs(misfit(solved.x)))),
        straight_residual_median_px=float(np.median(np.abs(misfit(straight.x, bent=False)))),
    )


# ---------------------------------------------------------------- synthetic sets


def synthetic_tiles(
    lens: Correction,
    *,
    overlap: float = 0.1,
    frame: int = 1900,
    binning: int = 1,
    grid: int = 3,
    content: str = 'texture',
    um_per_px: float = 0.75,
    recorded_um_per_px: float = 0.7515,
    yaw_sd_deg: float = 0.01,
    magnification_sd: float = 0.0,
    tilt: tuple[float, float] = (0.0, 0.0),
    grain_px: float = 2.5,
    noise: float = 2.0,
    seed: int = 0,
) -> TileSet:
    """A tiled set cut from one scene through a known lens, noise of its own on every tile.

    ``lens`` and ``frame`` are at binning 1. The stage moves truly and its
    places are recorded at ``recorded_um_per_px``, so the set's true scale is
    ``um_per_px``. ``tilt`` is the scale's slope across the frame per half
    width, a slide tilted under a fixed focus: it runs on from tile to tile.
    ``content`` is ``texture``, its grain ``grain_px`` in the image's own px,
    or ``nothing``.
    """
    rng = np.random.default_rng(seed)
    n = grid * grid
    step = frame * (1 - overlap)
    stage = np.array([[gx * step, gy * step] for gy in range(grid) for gx in range(grid)])
    slope = np.array(tilt)
    true = stage * recorded_um_per_px / um_per_px
    yaw = np.radians(rng.normal(0, yaw_sd_deg, n))
    scale = 1 + (true - true.mean(0)) @ slope / (frame / 2)
    scale = scale + rng.normal(0, magnification_sd, n)
    pad = 60
    size = int((np.ptp(true, axis=0).max() + frame) / binning) + 2 * pad
    scene = (
        _texture(size, grain_px, rng)
        if content == 'texture'
        else np.zeros((size, size), np.float32)
    )
    side = frame // binning
    v = (np.arange(side) - (side - 1) / 2) * binning
    p = np.stack(np.meshgrid(v, v), -1)
    u = true_positions(p.reshape(-1, 2), lens, frame / 2, slope).reshape(p.shape)
    images = []
    for t in range(n):
        c, s = math.cos(yaw[t]), math.sin(yaw[t])
        at = scale[t] * np.stack([c * u[..., 0] - s * u[..., 1], s * u[..., 0] + c * u[..., 1]], -1)
        at = ((at + true[t] + frame / 2) / binning + pad).astype(np.float32)
        cut = cv2.remap(scene, at[..., 0], at[..., 1], cv2.INTER_CUBIC)
        noisy = 120 + 25 * cut + rng.normal(0, noise, cut.shape)
        images.append(np.clip(noisy, 0, 255).astype(np.uint8))
    return TileSet(
        name=f'synthetic_{content}_{overlap:.0%}',
        images=images,
        stage_px=stage,
        um_per_px=recorded_um_per_px,
        binning=binning,
        objective='synthetic',
        layer='BF',
    )


def _texture(size: int, grain_px: float, rng: np.random.Generator) -> np.ndarray:
    fine = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), grain_px)
    return fine / fine.std()


def synthetic_ruling(
    lens: Correction,
    *,
    period: float = 33.3,
    rotation_deg: float = 0.2,
    lines_along_y: bool = True,
    frame: int = 1900,
    tilt: tuple[float, float] = (0.0, 0.0),
    noise: float = 2.0,
    seed: int = 0,
) -> np.ndarray:
    """One still of a ruling through a known lens; ``period`` is in px at the lens's center."""
    v = np.arange(frame) - (frame - 1) / 2
    p = np.stack(np.meshgrid(v, v), -1).reshape(-1, 2)
    u = true_positions(p, lens, frame / 2, np.array(tilt))
    across, along = (u[:, 0], u[:, 1]) if lines_along_y else (u[:, 1], u[:, 0])
    angle = math.radians(rotation_deg)
    phase = (np.cos(angle) * across + np.sin(angle) * along) / period
    # A square wave as soft as a focused one: about a tenth of a period an edge.
    lines = np.tanh(6 * np.sin(2 * np.pi * phase)).reshape(frame, frame)
    noisy = 120 + 80 * lines + np.random.default_rng(seed).normal(0, noise, lines.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)
