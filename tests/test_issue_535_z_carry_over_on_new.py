# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""New Protocol resets per-channel focus; the per-well z carry-over is dormant.

Behavior
--------
New Protocol resets every step to its channel's saved focus baseline
(channel_config['focus_z_um']). A per-(well, channel) Z carry-over from the prior
in-memory protocol was added on an external request, but it harvested
autofocus-refined Z along with user-tuned Z and overrode a freshly-saved
focus, so it was removed as the default. Per-well focus is re-established on
demand via "Autofocus All Steps".

The Protocol.from_config consumer still honors an explicitly-passed
previous_well_z map, kept dormant so the carry-over can return as an opt-in
setting without re-plumbing.

Test approach
-------------
1. Functional tests on Protocol.from_config lock the dormant opt-in
   machinery: an explicit previous_well_z map is applied; an empty/missing
   map falls back to channel_config['focus_z_um'].
2. New itself, on a simulated session: a step whose Z was tuned is back at
   its channel's saved focus in the protocol New builds, each channel at its
   own.
"""

from __future__ import annotations

import pytest

from _lumascope.modules.acquire_mode import AcquireMode
from _lumascope.modules.labware_loader import WellPlateLoader
from _lumascope.modules.objectives_loader import ObjectiveLoader
from tests.installation_fixtures import shipped_grids
from tests.scope_fakes import home_sim_scope
from tests.stock_channels import LED1


def _build_input_config(previous_well_z=None):
    """Minimal valid input_config for Protocol.from_config."""
    cfg = {
        'labware_id': '96 well microplate',
        'objective_id': '4x Oly',
        'zstack_params': {'range_um': 0, 'step_size_um': 0, 'z_reference': 'center'},
        'use_zstacking': False,
        'tiling': '1x1',
        'channel_configs': {
            'BF': {
                'acquire': 'image',
                'autofocus': False,
                'false_color': False,
                'illumination_ma': 50.0,
                'gain_db': 1.0,
                'auto_gain': False,
                'exposure_ms': 10.0,
                'frames_summed': 1,
                'focus_z_um': 100.0,
                'video_duration_s': 30,
            },
        },
        'period': None,
        'duration': None,
        'frame_dimensions': {'width': 2048, 'height': 2048},
        'binning': 1,
    }
    if previous_well_z is not None:
        cfg['previous_well_z'] = previous_well_z
    return cfg


def test_protocol_from_config_applies_previous_well_z(scale_capabilities):
    """(well, channel) entries get their carried-over Z; others fall back.

    The carry-over is keyed by (well, channel) so each channel keeps its own
    tuned Z (a per-well key pasted one channel's Z onto every channel -- #681).
    This config has a single BF layer, so the key is (well, 'BF')."""
    from _lumascope.modules.protocol import Protocol

    cfg = _build_input_config(previous_well_z={('A1', 'BF'): 5.0, ('B2', 'BF'): 7.5})
    protocol = Protocol.from_config(
        input_config=cfg,
        tiling_grids=shipped_grids(),
        capabilities=scale_capabilities,
        objective_helper=ObjectiveLoader(),
        wellplate_loader=WellPlateLoader(),
    )
    df = protocol.steps()

    a1_z = df.loc[df['Well'] == 'A1', 'Z'].iloc[0]
    b2_z = df.loc[df['Well'] == 'B2', 'Z'].iloc[0]
    c3_z = df.loc[df['Well'] == 'C3', 'Z'].iloc[0]

    assert a1_z == pytest.approx(5.0, abs=1e-6), f'A1 BF z={a1_z} expected 5.0 (carry-over)'
    assert b2_z == pytest.approx(7.5, abs=1e-6), f'B2 BF z={b2_z} expected 7.5 (carry-over)'
    assert c3_z == pytest.approx(100.0, abs=1e-6), (
        f'C3 z={c3_z} expected 100.0 (layer focus fallback for un-carried wells)'
    )


def test_protocol_from_config_no_previous_well_z_falls_through(scale_capabilities):
    """No previous_well_z key -> every well uses channel_config focus."""
    from _lumascope.modules.protocol import Protocol

    cfg = _build_input_config()  # no previous_well_z
    protocol = Protocol.from_config(
        input_config=cfg,
        tiling_grids=shipped_grids(),
        capabilities=scale_capabilities,
        objective_helper=ObjectiveLoader(),
        wellplate_loader=WellPlateLoader(),
    )
    df = protocol.steps()

    # Every well's z is the layer focus (100.0).
    assert (df['Z'] == 100.0).all(), (
        'Without previous_well_z, every step Z should be the layer focus '
        '(100.0); got unique values: {}'.format(df['Z'].unique())
    )


def test_protocol_from_config_empty_previous_well_z_falls_through(scale_capabilities):
    """Empty dict treated the same as missing key."""
    from _lumascope.modules.protocol import Protocol

    cfg = _build_input_config(previous_well_z={})
    protocol = Protocol.from_config(
        input_config=cfg,
        tiling_grids=shipped_grids(),
        capabilities=scale_capabilities,
        objective_helper=ObjectiveLoader(),
        wellplate_loader=WellPlateLoader(),
    )
    df = protocol.steps()
    assert (df['Z'] == 100.0).all()


def test_new_gives_every_step_its_channels_saved_focus_after_a_step_was_tuned(sim_session):
    """The carry-over overrode a freshly saved focus with a step's tuned Z."""
    home_sim_scope(sim_session.scope)
    focus_um = {'BF': 100.0, LED1: 200.0}
    for channel, z_um in focus_um.items():
        sim_session.set_channel_settings(channel, acquire=AcquireMode.IMAGE, focus_z_um=z_um)
    tuned = sim_session.new_shown_protocol()
    for index in range(tuned.num_steps):
        tuned.modify_step_z_height(index, 777.0)

    built = sim_session.new_shown_protocol()

    assert set(tuned.steps()['Z']) == {777.0}
    steps = built.steps()
    assert {c: set(steps.loc[steps['channel'] == c, 'Z']) for c in focus_um} == {
        channel: {z_um} for channel, z_um in focus_um.items()
    }
