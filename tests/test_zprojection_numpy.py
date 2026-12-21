# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""Hand-computed parity tests for the pure-numpy z-projection backend.

ImageJ is being removed, so these tests cannot diff numpy output against a
live ImageJ run. Instead they assert against reference values computed by hand
on tiny fixed stacks where the correct answer is obvious by inspection. These
values are the new source of truth for the projection backend.
"""

import numpy as np
import pytest

from _lumascope.modules.zproject_method import ZProjectMethod
from _lumascope.modules.zprojection import zproject
from tests.case_walk import failing_cases


def _stack(frames, dtype):
    return [np.array(f, dtype=dtype) for f in frames]


def test_min_exact():
    frames = _stack([[[10, 20], [30, 40]], [[5, 25], [35, 15]], [[50, 1], [2, 45]]], np.uint8)
    result = zproject(frames, ZProjectMethod.MIN)
    np.testing.assert_array_equal(result, np.array([[5, 1], [2, 15]], dtype=np.uint8))
    assert result.dtype == np.uint8


def test_max_exact():
    frames = _stack([[[10, 20], [30, 40]], [[5, 25], [35, 15]], [[50, 1], [2, 45]]], np.uint8)
    result = zproject(frames, ZProjectMethod.MAX)
    np.testing.assert_array_equal(result, np.array([[50, 25], [35, 45]], dtype=np.uint8))
    assert result.dtype == np.uint8


def test_average_banker_rounding():
    # Two-frame stack with half-way means to pin round-half-to-even behavior:
    # 10.5 -> 10 (even), 11.5 -> 12 (even), 13.5 -> 14 (even), 12.5 -> 12 (even).
    frames = _stack([[[10, 11], [13, 12]], [[11, 12], [14, 13]]], np.uint8)
    result = zproject(frames, ZProjectMethod.AVERAGE)
    np.testing.assert_array_equal(result, np.array([[10, 12], [14, 12]], dtype=np.uint8))
    assert result.dtype == np.uint8


def test_average_integer_mean():
    # 10, 11, 12 -> 11.0 exactly.
    frames = _stack([[[10]], [[11]], [[12]]], np.uint16)
    result = zproject(frames, ZProjectMethod.AVERAGE)
    np.testing.assert_array_equal(result, np.array([[11]], dtype=np.uint16))
    assert result.dtype == np.uint16


def test_median_odd_n():
    frames = _stack([[[1, 9], [4, 4]], [[5, 9], [6, 4]], [[3, 9], [2, 4]]], np.uint8)
    result = zproject(frames, ZProjectMethod.MEDIAN)
    np.testing.assert_array_equal(result, np.array([[3, 9], [4, 4]], dtype=np.uint8))


def test_median_even_n_rounds():
    # Even N: median is the mean of the two middle values, then round-then-cast.
    # [2,4] -> 3.0; [10,11] -> 10.5 -> 10 (even).
    frames = _stack([[[2, 10]], [[4, 11]]], np.uint8)
    result = zproject(frames, ZProjectMethod.MEDIAN)
    np.testing.assert_array_equal(result, np.array([[3, 10]], dtype=np.uint8))


def test_sum_in_range():
    # A Sum of uint8 frames is uint16: its counts pass 255.
    frames = _stack([[[10, 20], [30, 40]], [[10, 20], [30, 40]]], np.uint8)
    result = zproject(frames, ZProjectMethod.SUM)
    np.testing.assert_array_equal(result, np.array([[20, 40], [60, 80]], dtype=np.uint16))
    assert result.dtype == np.uint16


def test_sum_saturates_on_overflow():
    # uint16 max is 65535; 40000 + 40000 = 80000 must saturate, not wrap.
    frames = _stack([[[40000, 30000]], [[40000, 30000]]], np.uint16)
    result = zproject(frames, ZProjectMethod.SUM)
    np.testing.assert_array_equal(result, np.array([[65535, 60000]], dtype=np.uint16))
    assert result.dtype == np.uint16


def test_stddev_known_value():
    # Population std (ddof=0) of {2, 4} is 1.0.
    frames = _stack([[[2]], [[4]]], np.uint8)
    result = zproject(frames, ZProjectMethod.STD_DEV)
    np.testing.assert_array_equal(result, np.array([[1]], dtype=np.uint8))
    assert result.dtype == np.uint8


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_output_dtype_matches_input(dtype):
    def check(method):
        frames = _stack([[[10, 20], [30, 40]], [[15, 25], [35, 45]]], dtype)
        result = zproject(frames, method)
        expected = np.uint16 if method == ZProjectMethod.SUM else dtype
        assert result.dtype == expected

    failed = failing_cases(list(ZProjectMethod), check)
    assert not failed, failed


def test_empty_input_returns_none():
    assert zproject([], ZProjectMethod.MAX) is None


def _stacked_reference(images_data, method):
    """The projection as LVP 4.0.0 computed it, over one stacked copy of the slices.

    Kept as the reference the held-slice reduction must equal byte for byte.
    """
    stack = np.stack(images_data, axis=0)
    out_dtype = (
        np.uint16 if method == ZProjectMethod.SUM and stack.dtype == np.uint8 else stack.dtype
    )
    if method == ZProjectMethod.MIN:
        result = stack.min(axis=0)
    elif method == ZProjectMethod.MAX:
        result = stack.max(axis=0)
    elif method == ZProjectMethod.AVERAGE:
        result = stack.mean(axis=0, dtype=np.float64).round()
    elif method == ZProjectMethod.MEDIAN:
        result = np.median(stack, axis=0).round()
    elif method == ZProjectMethod.SUM:
        result = np.clip(stack.sum(axis=0, dtype=np.uint64), 0, np.iinfo(out_dtype).max)
    else:
        result = stack.std(axis=0, dtype=np.float64).round()
    return result.astype(out_dtype)


def _stacks():
    """Stacks named for what they hold: random 8-, 12- and 16-bit, the extremes, half-count ties, colour planes."""
    rng = np.random.default_rng(20261220)
    stacks = {}
    for name, dtype, top in (
        ('8-bit', np.uint8, 255),
        ('12-bit', np.uint16, 4095),
        ('16-bit', np.uint16, 65535),
    ):
        for count in (1, 2, 5, 33):
            stacks[f'{name} random, {count} slices'] = [
                rng.integers(0, top + 1, (23, 31)).astype(dtype) for _ in range(count)
            ]
        stacks[f'{name} at its ceiling'] = [np.full((9, 7), top, dtype) for _ in range(17)]
        stacks[f'{name} at 0 and its ceiling'] = [
            rng.choice([0, top], (9, 7)).astype(dtype) for _ in range(16)
        ]
        stacks[f'{name} within a count of the middle'] = [
            rng.integers(top // 2 - 1, top // 2 + 2, (9, 7)).astype(dtype) for _ in range(64)
        ]
        colour = [rng.integers(0, top + 1, (11, 13, 3)).astype(dtype) for _ in range(6)]
        stacks[f'{name} one colour plane'] = [image[:, :, 1] for image in colour]
    return stacks


def test_every_method_projects_what_the_stacked_projection_did():
    stacks = _stacks()

    def check(case):
        name, method = case
        expected = _stacked_reference(stacks[name], method)
        result = zproject(stacks[name], method)
        assert result.dtype == expected.dtype
        assert result.tobytes() == expected.tobytes()

    failed = failing_cases([(name, method) for name in stacks for method in ZProjectMethod], check)
    assert not failed, failed


def test_a_projection_holds_no_second_copy_of_its_slices():
    """Beside the slices it is handed, a projection holds a running result, never a stack.

    20 slices of 256x256 uint16: Std Dev holds under 4 float64 slices where a
    float64 copy of the stack is 80 input slices; Sum and Average under 6 input
    slices, their wide accumulator and their output; Min and Max under 3.
    """
    import tracemalloc

    rng = np.random.default_rng(3)
    slices = [rng.integers(0, 4096, (256, 256)).astype(np.uint16) for _ in range(20)]
    one_slice = slices[0].nbytes
    bounds = {
        ZProjectMethod.STD_DEV: 4 * 4 * one_slice,
        ZProjectMethod.SUM: 6 * one_slice,
        ZProjectMethod.AVERAGE: 6 * one_slice,
        ZProjectMethod.MIN: 3 * one_slice,
        ZProjectMethod.MAX: 3 * one_slice,
    }

    def check(method):
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            before, _ = tracemalloc.get_traced_memory()
            zproject(slices, method)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        held = peak - before
        assert held < bounds[method], (
            f'peak {held / one_slice:.1f} slices, bound {bounds[method] / one_slice:.0f}'
        )

    failed = failing_cases(list(bounds), check)
    assert not failed, failed
