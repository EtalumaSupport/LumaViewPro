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

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from _lumascope.modules.exceptions import PostProcessingRefusedError
from _lumascope.modules.cell_count_method import CellCountMethod
from _lumascope.rest.app import build_app


@pytest.fixture
def boundary(gui_ctx, monkeypatch):
    """The GUI boundary, inline: run the call, keep what it raised, then redraw."""
    import ui.post_processing as panel_module

    outcomes = []

    def reported(call, redraw, label):
        try:
            call()
        except Exception as e:
            outcomes.append((label, e))
        if redraw is not None:
            redraw()

    monkeypatch.setattr(panel_module, 'run_reported', reported)
    return outcomes


@pytest.fixture
def records(monkeypatch):
    import ui.post_processing as panel_module

    seen = []
    monkeypatch.setattr(
        panel_module.gui_logger, 'text_input', lambda name, value: seen.append((name, value))
    )
    return seen


def _panel(typed: str, preview=None, method=None) -> SimpleNamespace:
    import ui.post_processing as panel_module

    panel = SimpleNamespace(
        ids={'text_cell_count_pixels_per_um_id': SimpleNamespace(text=typed)},
        _method=method or CellCountMethod(),
        _preview_image=preview,
        size_scale_asked_at=[],
    )
    # a stand-in by design: the subject is when the panel asks for its size
    # scale, which the session's own test answers
    panel._take_size_scale = lambda: panel.size_scale_asked_at.append(panel._method.pixels_per_um)
    panel._show_size_filters = lambda: None
    panel._show_pixels_per_um = lambda: panel_module.CellCountControls._show_pixels_per_um(panel)
    return panel


def _commit(panel) -> None:
    import ui.post_processing as panel_module

    panel_module.CellCountControls.commit_pixels_per_um(panel)


def test_a_typed_scale_reaches_the_method_with_no_preview_loaded(boundary, records):
    panel = _panel('2.5')
    _commit(panel)
    assert boundary == []
    assert panel._method.pixels_per_um == 2.5
    assert panel.ids['text_cell_count_pixels_per_um_id'].text == '2.5'
    assert records == [('CELL_COUNT_PIXELS_PER_UM', '2.5')]
    assert panel.size_scale_asked_at == []


def test_a_whole_number_is_not_recorded_as_a_correction(boundary, records):
    panel = _panel('5')
    _commit(panel)
    assert panel._method.pixels_per_um == 5
    assert records == [('CELL_COUNT_PIXELS_PER_UM', '5')]


# An empty box is no override (each image's own scale), so it is not refused.
@pytest.mark.parametrize('typed', ['0', '-1', 'abc', 'nan'])
def test_a_refused_scale_is_reported_and_the_box_shows_the_methods(boundary, records, typed):
    panel = _panel(typed)
    before = panel._method
    _commit(panel)
    [(label, refused)] = boundary
    assert label == 'CELL_COUNT_PIXELS_PER_UM'
    assert isinstance(refused, PostProcessingRefusedError)
    assert refused.reason == 'method_invalid'
    assert 'pixels_per_um' in str(refused)
    assert panel._method is before
    # The default method has no override, which the box shows empty.
    assert panel.ids['text_cell_count_pixels_per_um_id'].text == ''
    assert records == [
        ('CELL_COUNT_PIXELS_PER_UM', typed),
        ('CELL_COUNT_PIXELS_PER_UM_APPLIED', ''),
    ]


def test_with_a_preview_loaded_the_size_scale_is_asked_at_the_typed_scale(boundary, records):
    panel = _panel('2.0', preview=object())
    _commit(panel)
    assert panel._method.pixels_per_um == 2.0
    assert panel.size_scale_asked_at == [2.0]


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


def test_the_box_is_judged_on_commit_not_on_every_keystroke():
    # kv-pin: the binding is the behaviour -- an on_text binding would judge
    # a partly typed '0.5' at '0' and put the box back mid-entry.
    from tests.ast_seams import REPO_ROOT

    kv = (REPO_ROOT / 'ui' / 'lumaviewpro.kv').read_text()
    start = kv.index('id: text_cell_count_pixels_per_um_id')
    rule = kv[start : kv.index('Label:', start)]
    assert 'on_commit: root.commit_pixels_per_um()' in rule
    assert 'on_text' not in rule


def test_an_emptied_box_clears_the_override(boundary, records):
    panel = _panel('', method=CellCountMethod(pixels_per_um=2.0))
    _commit(panel)
    assert boundary == []
    assert panel._method.pixels_per_um is None
    assert panel.ids['text_cell_count_pixels_per_um_id'].text == ''
