# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""New Protocol resets to per-channel focus; the carry-over consumer is dormant.

New Protocol resets every step to its channel's saved focus baseline. The
per-well Z carry-over (which the producer used to populate on New) was removed
as the default because it overrode a freshly-saved focus with autofocus-refined
Z. Protocol.from_config still honors an explicitly-passed previous_well_z map,
kept dormant for a future opt-in -- and when given such a map it must key by
(well, channel) so each channel keeps its own Z rather than inheriting a
sibling channel's. These functional tests lock that dormant-machinery contract;
that New builds no carry-over is ``test_issue_535_z_carry_over_on_new.py``'s.
"""

from __future__ import annotations

import pytest

from _lumascope.modules.labware_loader import WellPlateLoader
from _lumascope.modules.objectives_loader import ObjectiveLoader
from tests.stock_channels import LED1, LED2
from tests.installation_fixtures import shipped_grids


def _layer(focus: float) -> dict:
    return {
        'acquire': 'image',
        'autofocus': False,
        'false_color': False,
        'illumination_ma': 50.0,
        'gain_db': 1.0,
        'auto_gain': False,
        'exposure_ms': 10.0,
        'frames_summed': 1,
        'focus_z_um': focus,
        'video_duration_s': 30,
    }


def _build_input_config(previous_well_z=None):
    """input_config with three channels at distinct focus (BF / LED 1 / LED 2)."""
    cfg = {
        'labware_id': '96 well microplate',
        'objective_id': '4x Oly',
        'zstack_params': {'range_um': 0, 'step_size_um': 0, 'z_reference': 'center'},
        'use_zstacking': False,
        'tiling': '1x1',
        'channel_configs': {
            'BF': _layer(100.0),
            LED1: _layer(200.0),
            LED2: _layer(300.0),
        },
        'period': None,
        'duration': None,
        'frame_dimensions': {'width': 2048, 'height': 2048},
        'binning': 1,
    }
    if previous_well_z is not None:
        cfg['previous_well_z'] = previous_well_z
    return cfg


def _well_channel_z(df, well, color):
    sel = df[(df['Well'] == well) & (df['channel'] == color)]
    return sel['Z'].iloc[0]


def test_new_protocol_keeps_each_channel_tuned_z(scale_capabilities):
    """Per-(well, channel) carry-over: each channel keeps its own tuned Z."""
    from _lumascope.modules.protocol import Protocol

    prev = {('A1', 'BF'): 7000.0, ('A1', LED1): 8000.0, ('A1', LED2): 9000.0}
    cfg = _build_input_config(previous_well_z=prev)
    df = Protocol.from_config(
        input_config=cfg,
        tiling_grids=shipped_grids(),
        capabilities=scale_capabilities,
        objective_helper=ObjectiveLoader(),
        wellplate_loader=WellPlateLoader(),
    ).steps()

    assert _well_channel_z(df, 'A1', 'BF') == pytest.approx(7000.0, abs=1e-6)
    assert _well_channel_z(df, 'A1', LED1) == pytest.approx(8000.0, abs=1e-6)
    assert _well_channel_z(df, 'A1', LED2) == pytest.approx(9000.0, abs=1e-6)


def test_tuned_channel_does_not_clobber_siblings(scale_capabilities):
    """The core #681 guarantee: tuning one channel must not paste its Z onto
    the other channels -- untuned channels keep their own focus default."""
    from _lumascope.modules.protocol import Protocol

    # Only BF tuned in A1; LED 1 / LED 2 were never focused there.
    cfg = _build_input_config(previous_well_z={('A1', 'BF'): 7000.0})
    df = Protocol.from_config(
        input_config=cfg,
        tiling_grids=shipped_grids(),
        capabilities=scale_capabilities,
        objective_helper=ObjectiveLoader(),
        wellplate_loader=WellPlateLoader(),
    ).steps()

    assert _well_channel_z(df, 'A1', 'BF') == pytest.approx(7000.0, abs=1e-6)
    # Pre-fix these were 7000 (clobbered); now each keeps its focus default.
    assert _well_channel_z(df, 'A1', LED1) == pytest.approx(200.0, abs=1e-6)
    assert _well_channel_z(df, 'A1', LED2) == pytest.approx(300.0, abs=1e-6)


def test_no_carry_over_uses_each_channels_focus(scale_capabilities):
    """No carry-over -> every channel uses its own focus default."""
    from _lumascope.modules.protocol import Protocol

    cfg = _build_input_config()  # no previous_well_z
    df = Protocol.from_config(
        input_config=cfg,
        tiling_grids=shipped_grids(),
        capabilities=scale_capabilities,
        objective_helper=ObjectiveLoader(),
        wellplate_loader=WellPlateLoader(),
    ).steps()

    assert (df[df['channel'] == 'BF']['Z'] == 100.0).all()
    assert (df[df['channel'] == LED1]['Z'] == 200.0).all()
    assert (df[df['channel'] == LED2]['Z'] == 300.0).all()
