# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

import numpy as np

from _lumascope.lvp_logger import logger

_enable_af_score_logging = False


def enable_af_score_logging(enable: bool) -> None:
    global _enable_af_score_logging
    _enable_af_score_logging = enable


def set_autofocus_algorithm(algorithm: str) -> None:
    # Kept though nothing calls it yet: focus_function always runs the module
    # default. This is the selection seam for future per-modality focus -- a
    # different metric for fluorescence vs brightfield, or a newer algorithm --
    # wired to a modality/settings key when that lands. Deleting it now would
    # force re-deriving the dispatch then.
    global _focus_function

    if algorithm in ('vollath4', 'vollath4_numba', 'vollath4_original'):
        # All three legacy aliases collapse to the one numpy implementation.
        # 'vollath4_numba' is kept only so a persisted setting still resolves.
        _focus_function = focus_vollath4_original
    elif algorithm == 'skew':
        _focus_function = focus_skew
    elif algorithm == 'pixel_variation':
        _focus_function = focus_pixel_variation
    else:
        raise NotImplementedError(f'Focus algorithm {algorithm} not implemented.')


def _saturated(image: np.ndarray, margin: int = 1) -> np.ndarray:
    """The pixels the score takes as saturated: within `margin` of the dtype max."""
    # Thresholding on the dtype max is correct here only because both callers
    # hand this an already-8-bit frame: the AF sweep and the live focus score
    # both score frames pulled through force_to_8bit (capture_still /
    # buffered_image), so the container width IS the true full scale
    # and a saturated pixel reads 255. A NATIVE sub-container-width frame --
    # 12-bit data in a uint16 container, real max 4095 not 65535 -- would slip
    # past this threshold and need its significant-bit full scale instead; no
    # caller delivers one, so keep any future native-depth caller out of here
    # or pass the frame's significant bits.
    max_val = np.iinfo(image.dtype).max
    threshold = max_val - margin
    return image >= threshold


def _mask_saturated(image: np.ndarray) -> np.ndarray:
    """Zero out saturated pixels so they don't dominate focus scores."""
    mask = _saturated(image)
    if np.any(mask):
        image = image.copy()
        image[mask] = 0
    return image


def scored_region(image: np.ndarray) -> np.ndarray:
    """The part of a frame autofocus scores: its center quarter.

    A tool that states what the score saw (its mean, its percentiles, how
    it moved) reads this region, so its figures are of the pixels scored.
    """
    height, width = image.shape
    return image[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4]


def _require_8bit(image: np.ndarray) -> None:
    """Refuse a frame that is not 8-bit: ``_saturated`` takes 255 as
    saturation, so a native-depth frame's clipped pixels would pass as
    signal."""
    if image.dtype != np.uint8:
        raise ValueError(f'the focus score reads 8-bit frames, got {image.dtype}')


def autofocus_score(
    image: np.ndarray,
    skip_score_logging: bool = False,
) -> float:
    """The score autofocus judges a frame by: its center quarter's focus score.

    Every tool that measures what autofocus sees scores through here, so its
    numbers are autofocus's own. NaN for a center with nothing in it, and
    ``ValueError`` for a frame that is not 8-bit, as ``focus_function``.
    """
    return focus_function(image=scored_region(image), skip_score_logging=skip_score_logging)


def masked_fraction(image: np.ndarray) -> float:
    """The share of the pixels ``autofocus_score`` scores that its mask zeroes.

    The same region and the same threshold as the score, so a sweep can say
    how much of what it scored was left out as clipped; the frame record's
    ``saturated_fraction`` measures the whole frame at its own threshold.

    Raises:
        ValueError: the frame is not 8-bit, as ``focus_function``.
    """
    _require_8bit(image)
    return float(np.mean(_saturated(scored_region(image))))


def focus_function(
    image: np.ndarray,
    skip_score_logging: bool = False,
) -> float:
    """The focus score of an 8-bit frame, its saturated pixels masked.

    NaN when no pixel is left above 0 -- every one black, or blown and
    masked: the frame shows nothing to focus on. A number there would read
    as a measurement, and a focus curve took it as far from focus.

    Raises:
        ValueError: the frame is not 8-bit. ``_mask_saturated`` takes 255 as
            saturation, so a native-depth frame's clipped pixels would be
            scored as signal.
    """
    _require_8bit(image)
    image = _mask_saturated(image)
    score = _focus_function(image=image) if image.any() else float('nan')

    if _enable_af_score_logging and not skip_score_logging:
        logger.info(f'[SCOPE API ] Focus Score: {score}')

    return score


def focus_vollath4_original(image: np.ndarray) -> float:
    # Vollath F4 autocorrelation focus measure.
    # Journal of Microscopy, Vol. 188, Pt 3, December 1997, pp. 264-272.
    # einsum fuses the multiply-and-sum so neither shifted product is
    # materialized as a temp array -- on a 1000x1000 frame that is two fewer
    # whole-image allocations per focus score, which matters on the AF sweep
    # hot path. float64 accumulation is required: products of uint16 pixels
    # summed over ~1e6 elements overflow float32's mantissa.
    image = image.astype(np.float64, copy=False)
    sum_one = np.einsum('ij,ij->', image[:-1], image[1:])  # g(i, j).g(i+1, j)
    sum_two = np.einsum('ij,ij->', image[:-2], image[2:])  # g(i, j).g(i+2, j)
    return sum_one - sum_two


def focus_skew(image: np.ndarray) -> float:
    _w, _h = image.shape

    hist = np.histogram(image, bins=256, range=(0, 256))
    hist = np.asarray(hist[0], dtype='int')
    max_index = hist.argmax()

    edges = np.histogram_bin_edges(image, bins=1)
    white_edge = edges[1]

    skew = white_edge - max_index
    return skew


def focus_pixel_variation(image: np.ndarray) -> float:
    # The pixels' variance, in float64: squared in the frame's own uint8 and
    # summed in unsigned integers, the sums wrapped (1.8e19 for a true 3.6e8).
    return float(np.var(image, dtype=np.float64))


_focus_function = focus_vollath4_original
