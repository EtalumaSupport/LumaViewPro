# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A typed pixels-per-micron reaches the cell-count method, through its owner.

The box's handler ran on every keystroke and stored a value only when a
preview image was loaded, so with none loaded a typed 2.5 never reached the
method: a folder count ran at 1.0 and its areas were 6.25x off while the box
and the interaction log said 2.5. It also checked the value itself. The box
now hands its text to the method's owner when it is committed, preview or
not; a refused value is reported and the box shows the method's value again.
The owner is ``PostProcessingAPI.with_pixels_per_um``, in-process and over
REST, so every window reads a typed scale by one rule.
"""

from __future__ import annotations


from fastapi.testclient import TestClient

from _lumascope.modules.cell_count_method import CellCountMethod
from _lumascope.rest.app import build_app


def test_the_owner_answers_a_new_method_and_leaves_the_one_it_was_given(sim_session):
    method = CellCountMethod(threshold_pct=35)
    changed = sim_session.post_processing.with_pixels_per_um(method, '3.5')
    assert changed == CellCountMethod(threshold_pct=35, pixels_per_um=3.5)
    assert method.pixels_per_um is None
    assert sim_session.post_processing.with_pixels_per_um(changed, None).pixels_per_um is None


def test_rest_reads_a_typed_scale_by_the_owners_rule(sim_session):
    with TestClient(build_app(sim_session)) as client:
        method = client.get('/api/v1/post_processing/default_cell_count_method').json()
        typed = client.post(
            '/api/v1/post_processing/with_pixels_per_um',
            json={'method': method, 'pixels_per_um': '3.5'},
        )
        emptied = client.post(
            '/api/v1/post_processing/with_pixels_per_um',
            json={'method': typed.json(), 'pixels_per_um': ''},
        )
        refused = client.post(
            '/api/v1/post_processing/with_pixels_per_um',
            json={'method': method, 'pixels_per_um': 'abc'},
        )

    assert (typed.status_code, typed.json()['pixels_per_um']) == (200, 3.5)
    assert (emptied.status_code, emptied.json()['pixels_per_um']) == (200, None)
    assert refused.json()['reason'] == 'method_invalid', refused.json()
