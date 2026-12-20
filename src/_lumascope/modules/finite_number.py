# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""The refusals every owner of a numeric argument asks before its range.

What counts as a number is ``_lumascope.lib.real_numbers``'s. A leaf: it
imports nothing of the project but that and the refusal it raises, so
the modules low in the import graph that own a number (``labware``, whose
importers ``common_utils`` reaches while it is still loading) can ask it.
"""

from _lumascope.lib.real_numbers import is_finite_number, is_integer_number, whole_number_in
from _lumascope.modules.exceptions import ArgumentRefusedError, Limits


def refuse_unless_finite_number(value: object, argument: str) -> None:
    """Refuse ``value`` unless ``is_finite_number`` holds for it.

    Raises:
        ArgumentRefusedError: ``'not_a_number'``, naming ``argument``.
    """
    if not is_finite_number(value):
        raise ArgumentRefusedError('not_a_number', argument=argument, value=value)


def typed_number(text: str, argument: str, *, integer: bool) -> int | float | None:
    """The number a person typed in a box: a whole number or a finite decimal; None for an empty box.

    The text is read as a box holds it: surrounding spaces stripped, and a
    leading ``+`` or ``-`` read as the sign. A whole number is read through
    ``whole_number_in``, which knows the digits ``int`` will not take; a
    decimal is what ``float`` takes, judged finite, since ``float`` reads
    ``'nan'`` and ``'inf'``.

    Args:
        text: The box's text.
        argument: The box, by its label, as a refusal names it.
        integer: True for a box that takes a whole number.

    Raises:
        ArgumentRefusedError: ``'not_a_number'``, the text spells no number
            of the box's kind, naming ``argument``.
    """
    stripped = text.strip()
    if not stripped:
        return None
    if integer:
        sign, digits = (-1, stripped[1:]) if stripped[0] == '-' else (1, stripped.removeprefix('+'))
        whole = whole_number_in(digits)
        if whole is None:
            raise ArgumentRefusedError('not_a_number', argument=argument, value=text)
        return sign * whole
    try:
        decimal = float(stripped)
    except ValueError:
        decimal = None
    if not is_finite_number(decimal):
        raise ArgumentRefusedError('not_a_number', argument=argument, value=text)
    return decimal


def refuse_outside(value: object, argument: str, limits: tuple[float, float]) -> None:
    """Refuse ``value`` unless it is a finite number within ``limits``, ends included.

    Raises:
        ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``.
    """
    refuse_unless_finite_number(value, argument)
    low, high = limits
    if not low <= value <= high:
        raise ArgumentRefusedError(
            'out_of_range', argument=argument, value=value, limits=Limits(low, high)
        )


def cap_stored_value(value: float, floor: float | None, cap: float | None) -> tuple[float, float]:
    """Resolve a value against a hardware's published range: (value, applied).

    The one rule for a value past a limit the attached hardware declares,
    whether it was stored (applied at the limit, the stored value kept as
    the person's intent) or written now (stored as applied). A value below
    ``floor`` applies as the floor and one above ``cap`` as the cap; the
    value is returned unchanged beside it, and a bound replaces it as the
    bound is given, so a whole number held under a whole-number ceiling
    stays one. An unknown bound (no camera, or a driver that publishes
    none) narrows nothing: a missing bound is not a bound of zero, and
    inventing one here would apply a limit no hardware asked for.
    ``value`` is a finite number its caller has already judged: every
    comparison with NaN is False, so NaN would be applied as itself.
    """
    if floor is not None and value < floor:
        return value, floor
    if cap is not None and value > cap:
        return value, cap
    return value, value


# The longest wait a caller may ask for, in seconds: 30 days, room for a
# multi-day protocol's run, and short of the smallest wait the host can
# hold. Python's waits raise past threading.TIMEOUT_MAX, which is about
# 292 years on macOS and Linux but 49.7 days on Windows, so a bound read
# from the host would accept a wait on one platform it refuses on another.
WAIT_S = (0.0, 30 * 24 * 3600.0)


def refuse_unless_wait_s(value: object, argument: str) -> None:
    """Refuse ``value`` unless it is a wait every host can hold: 0 to 30 days.

    Every member that takes a wait from its caller asks this where the wait
    enters, before anything starts, so a wait too long for the host is a
    refusal rather than an ``OverflowError`` out of the wait itself.

    Raises:
        ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``.
    """
    refuse_outside(value, argument, WAIT_S)


def refuse_unless_count(value: object, argument: str) -> None:
    """Refuse ``value`` unless it is an integer of at least 1: ``2.0`` and ``True`` are refused.

    Asked where a caller hands the count in, so none is ever counted out
    short. A capture's sum is then held to ``SUM_COUNT_RANGE`` as well.

    Raises:
        ArgumentRefusedError: ``'not_a_number'``, ``value`` is not a finite
            number; ``'out_of_range'``, it is one that is not a whole number
            of at least 1; naming ``argument``.
    """
    refuse_unless_finite_number(value, argument)
    if not (is_integer_number(value) and value >= 1):
        raise ArgumentRefusedError(
            'out_of_range', argument=argument, value=value, takes='a whole number of at least 1'
        )


# The frames one capture may sum, ends included: a channel's or a run step's
# sum written above the top is set at it, and a caller's ``sum_count`` is held
# to it. The capture is asked for every frame it adds, so a sum with no top
# fills the host's memory and pages it before it fails.
SUM_COUNT_RANGE = (1, 100)
