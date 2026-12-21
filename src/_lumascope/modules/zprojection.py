# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""Pure-numpy z-projection backend.

Reduces a stack of equal-shape single-plane arrays along the stack axis using
one of six standard projection methods. This is the canonical z-projection
implementation, replacing the former ImageJ/JVM round-trip.

The function operates on a list of 2-D arrays -- the exact contract the
ZProjector post-processor feeds it (per-color-plane slices for color images,
whole frames for mono). Output dtype matches the input dtype, except that a
Sum of uint8 frames is uint16: its counts pass 255.
"""

import numpy as np

import _lumascope.modules.image_utils as image_utils
from _lumascope.modules.zproject_method import ZProjectMethod

from _lumascope.lvp_logger import logger


def projected_dtype(method: ZProjectMethod, input_dtype: np.typing.DTypeLike) -> np.dtype:
    """The dtype a projection of frames of ``input_dtype`` comes out in.

    The input's, except a Sum of uint8 frames: a sum's counts pass 255, so it
    is stored in a 16-bit container, as a summed capture is.
    """
    input_dtype = np.dtype(input_dtype)
    if method == ZProjectMethod.SUM and input_dtype == np.uint8:
        return np.dtype(np.uint16)
    return input_dtype


def zproject(images_data: list[np.ndarray], method: ZProjectMethod) -> np.ndarray | None:
    """Project a stack of equal-shape arrays into a single array.

    Args:
        images_data: List of equal-shape, equal-dtype arrays (typically 2-D
            single-plane uint8 or uint16 frames). The stack is reduced along
            the list axis.
        method: Which reduction to apply.

    Returns:
        The projected array, or None if images_data is empty. Its dtype is the
        input frames', except a Sum of uint8 frames, which is uint16.

    Notes:
        Average/Median/StdDev finish with round-half-to-even then cast back to
        the input dtype -- byte-identical to the finishing step the ImageJ
        backend used. Min/Max are exact integer reductions. Sum accumulates in
        a wide integer type and is stored in a 16-bit container, a uint8 stack
        included, so it keeps its counts the way a summed capture does; it
        saturates at the container's ceiling rather than wrapping. Its depth
        tag is ``image_utils.summed_significant_bits`` of the slice count and
        the input depth.
    """
    if not images_data:
        logger.error('[ZProject] No images provided')
        return None

    # Every slice must share one canvas before it can be stacked; a per-slice
    # stitch divergence otherwise surfaces as a cryptic np.stack shape error.
    image_utils.require_uniform_geometry(
        [(f'slice {i}', img) for i, img in enumerate(images_data)],
        operation='z-project this stack',
    )

    orig_dtype = images_data[0].dtype
    out_dtype = projected_dtype(method, orig_dtype)

    # Every method but Median reduces over the slices as held, beside one
    # running result: a stacked copy of the slices, or a float64 copy of that
    # stack, would hold the whole stack again several times over. Each sum
    # adds the slices in list order, the order numpy's axis-0 reduction adds
    # them, so every output is byte-for-byte what the stacked form gives.
    if method == ZProjectMethod.MIN:
        result = _running(images_data, np.minimum, orig_dtype)
    elif method == ZProjectMethod.MAX:
        result = _running(images_data, np.maximum, orig_dtype)
    elif method == ZProjectMethod.AVERAGE:
        result = _mean(images_data)
        result.round(out=result)
    elif method == ZProjectMethod.MEDIAN:
        # A median needs every value of a pixel at once: one stacked copy,
        # partitioned in place.
        result = np.median(np.stack(images_data, axis=0), axis=0, overwrite_input=True).round()
    elif method == ZProjectMethod.SUM:
        # Accumulate in a wide integer so the sum itself never overflows, then
        # saturate at the 16-bit container's ceiling. A uint16 stack would need
        # ~2.8e14 frames to overflow uint64.
        acc_dtype = np.uint64 if np.issubdtype(orig_dtype, np.unsignedinteger) else np.int64
        result = _running(images_data, np.add, acc_dtype)
        np.clip(result, 0, np.iinfo(out_dtype).max, out=result)
    elif method == ZProjectMethod.STD_DEV:
        result = _std(images_data)
        result.round(out=result)
    else:
        logger.error(f'[ZProject] Unknown method: {method!r}')
        return None

    return result.astype(out_dtype)


def _running(
    images_data: list[np.ndarray], combine: np.ufunc, dtype: np.typing.DTypeLike
) -> np.ndarray:
    """``combine`` folded over the slices in list order into one ``dtype`` array."""
    result = images_data[0].astype(dtype)
    for image in images_data[1:]:
        combine(result, image, out=result, casting='unsafe')
    return result


def _mean(images_data: list[np.ndarray]) -> np.ndarray:
    """The slices' float64 mean, as ``np.mean(stack, axis=0, dtype=np.float64)``: the sum, then one divide."""
    mean = _running(images_data, np.add, np.float64)
    mean /= len(images_data)
    return mean


def _std(images_data: list[np.ndarray]) -> np.ndarray:
    """The slices' population standard deviation in float64, in numpy's two passes.

    ``np.std(stack, axis=0, dtype=np.float64)`` takes the mean, then sums the
    squared deviations from it in slice order, divides by the count and takes
    the root; this takes the same steps, holding the mean, the sum and one
    deviation where numpy holds the whole stack's deviations.
    """
    mean = _mean(images_data)
    squares = np.zeros_like(mean)
    deviation = np.empty_like(mean)
    for image in images_data:
        np.subtract(image, mean, out=deviation)
        np.multiply(deviation, deviation, out=deviation)
        squares += deviation
    del mean, deviation
    squares /= len(images_data)
    np.sqrt(squares, out=squares)
    return squares
