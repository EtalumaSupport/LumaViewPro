"""#712 regression: changing a step's channel updates its (auto) name.

A step's stored Name kept the old channel token after a channel change, so
both the displayed Step Name and the saved filename were stale -- and the
filename appended the new channel beside the old one (A2_BF_<LED 0 key>_...).

Fix (current shape): a step's Name is a DERIVED display column re-rendered
from the structured columns (Label, Well, Color, Tile, Z-Slice) on every
mutation, so a channel change updates exactly the channel token -- for well
and custom steps alike (#719), and without ever truncating a user label
that happens to embed a token-shaped segment. The UI passes only the
resolved rename (or None for "keep") as modify_step's label kwarg; it no
longer branches on Auto_Named or regenerates names itself.

The regeneration mechanic is proven behaviorally (it must replace the
channel, not append). The UI wiring, each window's Change handler,
needs a full window to exec, so it is pinned structurally -- the same
approach as the #612 / #524 / #710 step-UI guards.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

from _lumascope.modules.coord_transformations import PlateLocation
from tests.stock_channels import LED0

REPO = pathlib.Path(__file__).resolve().parent.parent


def test_regenerated_name_replaces_channel_not_appends():
    import dataclasses

    from _lumascope.modules.common_utils import (
        StepNameComponents,
        build_step_name,
        parse_legacy_step_name,
    )

    old = build_step_name(StepNameComponents(well='A2', channel='BF', objective='2xOly'))
    assert old == 'A2_BF_2xOly'
    # Regenerate for a new channel by components: replace the channel field,
    # rebuild. The bug appended (A2_BF_<LED 0 key>_...); rebuilding from components
    # replaces, carrying ONLY the new channel. (The parse leg lives at the
    # legacy load boundary now; the runtime pipeline carries columns.)
    new = build_step_name(
        dataclasses.replace(parse_legacy_step_name(old, known_channels=['BF', LED0]), channel=LED0)
    )
    assert new == f'A2_{LED0}_2xOly'
    assert 'BF' not in new


def _func(path: str, name: str) -> ast.FunctionDef:
    tree = ast.parse((REPO / path).read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f'{name} not found in {path}')


def _modify_layer_config(acquire='image'):
    return {
        'autofocus': False,
        'false_color': False,
        'illumination_ma': 100.0,
        'gain_db': 10.0,
        'auto_gain': False,
        'exposure_ms': 5.0,
        'frames_summed': 1,
        'acquire': acquire,
        'video_duration_s': 5,
    }


def _modify_channel(proto, *, layer, label=None):
    proto.modify_step(
        turret_slot=-1,
        step_index=0,
        label=label,
        channel=layer,
        channel_config=_modify_layer_config(),
        plate_position=PlateLocation(x_mm=0.0, y_mm=0.0, z_um=5000.0),
        objective_id='4x Oly',
    )
    return proto.step_row(step_index=0)


def test_channel_change_replaces_token_on_well_step():
    # The exact #712 repro at the protocol layer: a channel change on an
    # auto-named well step regenerates the channel token (replace, never
    # append A2_BF_<LED 0 key>).
    from tests.test_protocol_roundtrip import _build_protocol, _make_step

    proto = _build_protocol(
        [_make_step(name='A2_BF', well='A2', z_slice=-1, tile_group_id=-1, zstack_group_id=-1)]
    )
    step = _modify_channel(proto, layer=LED0)
    assert step['Name'] == f'A2_{LED0}', step['Name']
    assert 'BF' not in step['Name']


def test_channel_change_replaces_token_on_custom_step_and_keeps_user_label():
    # #719: a custom-added step is covered too -- regeneration is not gated
    # on a well anchor -- and a user label rides along untouched while its
    # channel token updates.
    from tests.test_protocol_roundtrip import _build_protocol, _make_step

    proto = _build_protocol(
        [
            _make_step(
                name='custom0000_BF',
                label='custom0000',
                well='',
                z_slice=-1,
                tile_group_id=-1,
                zstack_group_id=-1,
            )
        ]
    )
    step = _modify_channel(proto, layer=LED0)
    assert step['Name'] == f'custom0000_{LED0}', step['Name']

    proto2 = _build_protocol(
        [
            _make_step(
                name='MySpot_BF',
                label='MySpot',
                auto_named=False,
                well='',
                z_slice=-1,
                tile_group_id=-1,
                zstack_group_id=-1,
            )
        ]
    )
    step2 = _modify_channel(proto2, layer=LED0)
    assert step2['Name'] == f'MySpot_{LED0}', step2['Name']
    assert step2['Label'] == 'MySpot'
    assert not step2['Auto_Named']


@pytest.mark.parametrize(
    ('path', 'name'),
    [
        ('ui/protocol_settings.py', 'modify_step_ex'),
        ('qt/panels/protocol.py', '_change_pressed'),
    ],
)
def test_the_change_button_passes_resolved_rename_as_label_without_well_gate(path, name):
    # The UI's only naming job is to pass the resolved rename (None = keep)
    # as modify_step's label kwarg; the derived-Name re-render inside
    # Protocol.modify_step covers well and custom steps alike (#719), so the
    # UI must not re-introduce Well or Auto_Named branching around it.
    node = _func(path, name)
    src = ast.unparse(node)
    assert 'resolve_step_rename' in src, (
        f'{name} must resolve the name field through resolve_step_rename'
    )
    label_kwarg_found = False
    for call in ast.walk(node):
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == 'update_step'
        ):
            kwargs = {k.arg for k in call.keywords}
            assert 'label' in kwargs, 'update_step must receive the rename via label='
            assert 'step_name' not in kwargs and 'auto_named' not in kwargs
            label_kwarg_found = True
    assert label_kwarg_found, 'session.update_step(...) call not found'
    assert "curr_step['Well'] != ''" not in src, (
        'name handling must not exclude custom-added steps by gating on a well step (#719)'
    )
