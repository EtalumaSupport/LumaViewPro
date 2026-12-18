# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The cell-count limits are the ranges the method refuses outside, in-process and over REST.

``PostProcessingAPI.cell_count_limits`` answers the range of the
threshold, the sphericity bound and the three intensity bounds, so a
caller drawing a slider for one spans what the method takes: both GUIs
wrote the ranges into their sliders, and an L2 caller learned them only
from a refusal. The refusal's own cases are pinned in
``tests/test_a_cell_count_method_is_refused_by_its_owner.py``; this file
pins that each answered range is exactly where the refusal begins.
"""

from __future__ import annotations

import dataclasses

import pytest
from fastapi.testclient import TestClient

from _lumascope.modules.exceptions import PostProcessingRefusedError
from _lumascope.rest.app import build_app
from lumascope import CellCountFilters, CellCountMethod, FilterBounds

# Past an end by less than any slider's step.
_PAST = 1e-6


def _method_with(field: str, low: float, high: float) -> CellCountMethod:
    """The default method with ``field`` (the threshold, or a bounded filter) at ``low`` to ``high``."""
    if field == 'threshold_pct':
        # The threshold is one value: each end is tried on its own.
        return CellCountMethod(threshold_pct=low if low == high else high)
    return CellCountMethod(filters=CellCountFilters(**{field: FilterBounds(low, high)}))


def test_each_limit_is_taken_at_its_ends_and_refused_past_them(sim_session):
    limits = sim_session.post_processing.cell_count_limits
    refused_inside = []
    taken_outside = []
    for field in (f.name for f in dataclasses.fields(limits)):
        span = getattr(limits, field)
        for low, high in ((span.min, span.min), (span.max, span.max), (span.min, span.max)):
            try:
                _method_with(field, low, high)
            except PostProcessingRefusedError as refusal:
                refused_inside.append((field, low, high, refusal.reason))
        for low, high in (
            (span.min - _PAST, span.min - _PAST),
            (span.max + _PAST, span.max + _PAST),
        ):
            with pytest.raises(PostProcessingRefusedError) as refusal:
                _method_with(field, low, high)
            if refusal.value.reason != 'method_invalid' or field not in str(refusal.value):
                taken_outside.append((field, low, refusal.value.reason, str(refusal.value)))

    assert not refused_inside, f'refused at or between its limits: {refused_inside}'
    assert not taken_outside, f'refused past a limit for another reason: {taken_outside}'


def test_the_default_method_keeps_every_region_a_bounded_filter_can_name(sim_session):
    limits = sim_session.post_processing.cell_count_limits
    filters = sim_session.post_processing.default_cell_count_method.filters
    narrower = {
        field: getattr(filters, field)
        for field in ('sphericity', 'min_intensity_pct', 'mean_intensity_pct', 'max_intensity_pct')
        if getattr(filters, field) != getattr(limits, field)
    }
    assert not narrower, f'a default narrower than its limits: {narrower}'


def test_rest_serves_the_limits(sim_session):
    with TestClient(build_app(sim_session)) as client:
        answer = client.get('/api/v1/post_processing/cell_count_limits')

    assert answer.status_code == 200
    assert answer.json() == {
        'threshold_pct': {'min': 0, 'max': 100},
        'sphericity': {'min': 0.0, 'max': 1.0},
        'min_intensity_pct': {'min': 0, 'max': 100},
        'mean_intensity_pct': {'min': 0, 'max': 100},
        'max_intensity_pct': {'min': 0, 'max': 100},
    }
