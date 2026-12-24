# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An old protocol, loaded on a scope, runs the LEDs it was made with.

A protocol written before the fluorescence keys were named for their
excitation holds ``Blue`` / ``Green`` / ``Red`` in its ``Color`` cells and its
``Layer Settings`` rows. Loaded on a scope, the
unit is known, so each old name is renamed to the unit's key for its LED
(``ChannelIdentity.unit_key``): on a stock unit ``Ex405`` / ``Ex488`` /
``Ex589``, on a unit whose LEDs 0 / 1 / 2 are 488 / 550 / 640 its own
``Ex488`` / ``Ex550`` / ``Ex640``, and on a unit with no LED there the stock
key, which the scope's refusals then name. A name nothing knows is refused
as unknown, not as missing hardware.

Each test runs on the shipped release, whose keys are named for their
excitation.
"""

from __future__ import annotations

import csv
import io
import pathlib
import types

import pytest

from _lumascope.modules.exceptions import ProtocolRunRefusedError
from _lumascope.modules.path_utils import read_installation_file
from _lumascope.modules.protocol import Protocol
from _lumascope.modules.scope_session import ScopeSession
from tests.installation_fixtures import SHIPPED_DATA, non_stock_block, write_installation
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings
from tests.test_going_to_a_step_is_the_sessions_move import _protocol, _step

# The old names, the stock keys they read as, in LED order.
_OLD = ('Blue', 'Green', 'Red')
_STOCK = ('Ex405', 'Ex488', 'Ex589')
_PLATE = '96 well microplate'
# Each stock key as an earlier release wrote it.
_AS_EARLIER = types.MappingProxyType(dict(zip(_STOCK, _OLD, strict=True)))


def _transmitted_rows() -> list[dict]:
    """The shipped LS850's transmitted rows, which a unit's own block carries too."""
    rows = read_installation_file(SHIPPED_DATA / 'scopes.json')['Models']['LS850']['Layers']
    return [row for row in rows if row['key_name'] in ('BF', 'PC', 'DF')]


def _session(root: pathlib.Path, monkeypatch, *, microscope: str, non_stock: bool = False):
    board_block = non_stock_block(_transmitted_rows()) if non_stock else None
    write_installation(root, board_block=board_block)
    settings = complete_settings(
        microscope=microscope,
        live_folder=str(root / 'live'),
        stage_offset={'x': 0.0, 'y': 0.0},
        objective_id='10x Oly',
    )
    session = ScopeSession.create(settings, installation_path=str(root), simulate=True)
    if session.scope.motor_connected:
        home_sim_scope(session.scope)
    return session


def _old_file(session, path: pathlib.Path, colors, *, rename=_AS_EARLIER):
    """A protocol on ``colors`` as an earlier release saved it.

    Written by ``session`` (whose release is in excitation keys) with a
    step and a Layer Settings row per colour; then put in the earlier
    release's words: version 6 (no Label and no Auto_Named, both recovered
    from the Name), each key in ``rename`` written as its old name in the
    Color, Name and Layer Settings cells.
    """
    objective = session.scope.runtime_state.get_current_objective_id()
    steps = [
        _step(60.0, 40.0, 5000.0, objective) | {'Name': f'A1_{color}', 'channel': color}
        for color in colors
    ]
    for color in colors:
        session.set_channel_settings(color, acquire='image')
    saved = session.save_protocol(_protocol(_PLATE, *steps), path)

    rows = list(csv.reader(io.StringIO(saved.read_text()), delimiter='\t'))
    header = next(row for row in rows if row[:1] == ['Name'])
    steps_from = rows.index(header)
    kept = [column for column in header if column in Protocol.COLUMNS[6]]
    old_rows = []
    for at, row in enumerate(rows):
        if row[:1] == ['Version']:
            row = ['Version', '6']
        elif row[:1] and row[0] in rename:
            row = [rename[row[0]], *row[1:]]
        elif at > steps_from and row:
            cells = dict(zip(header, row, strict=True))
            cells['Color'] = rename.get(cells['Color'], cells['Color'])
            cells['Name'] = f'A1_{cells["Color"]}'
            row = [cells[column] for column in kept]
        elif at == steps_from:
            row = kept
        old_rows.append(row)
    out = io.StringIO()
    csv.writer(out, delimiter='\t', lineterminator='\n').writerows(old_rows)
    saved.write_text(out.getvalue())
    return saved


def _lit_by_going_to_each_step(session, protocol) -> list[int]:
    """The LED address each step lights when gone to with the preview on."""
    session.set_setting('protocol_led_on', True)
    lit = []
    for index in range(protocol.num_steps):
        session.go_to_step(protocol, index, step_list_revision=protocol.step_list_revision)
        lit.extend(
            r.address for r in session.scope.illumination.led_states if r.state.name == 'LIT'
        )
    return lit


# parametrize-justified: each unit is its own installation and bring-up.
@pytest.mark.parametrize(
    ('microscope', 'non_stock', 'keys'),
    [
        pytest.param('LS850', False, ('Ex405', 'Ex488', 'Ex589'), id='stock'),
        pytest.param('LS850', True, ('Ex488', 'Ex550', 'Ex640'), id='non-stock'),
    ],
)
def test_an_old_protocol_loads_in_the_units_keys_and_lights_its_leds(
    tmp_path, monkeypatch, microscope, non_stock, keys
):
    """Steps, Layer Settings and Names are in the unit's keys,
    and going to each step lights LED 0, 1 and 2, as the old file did."""
    maker = _session(tmp_path / 'maker', monkeypatch, microscope='LS850')
    try:
        old = _old_file(maker, tmp_path / 'old.tsv', _STOCK)
    finally:
        maker.shutdown()
    assert 'Blue' in old.read_text() and 'Ex405' not in old.read_text()
    session = _session(tmp_path / 'unit', monkeypatch, microscope=microscope, non_stock=non_stock)
    try:
        protocol = session.load_protocol(str(old))
        steps = protocol.steps()
        colors = list(steps['channel'])
        settings_keys = set(protocol.channel_settings)
        names = list(steps['Name'])
        lit = _lit_by_going_to_each_step(session, protocol)
    finally:
        session.shutdown()

    assert colors == list(keys)
    assert settings_keys == set(keys)
    assert not any(name in n for n in names for name in _OLD), names
    assert all(key in n for key, n in zip(keys, names, strict=True)), names
    assert lit == [0, 1, 2]


@pytest.mark.slow
def test_on_a_unit_without_the_led_an_old_name_is_its_stock_key(tmp_path, monkeypatch):
    """On an LS560, which has LED 1 alone, an old ``Green`` step loads as its
    ``Ex488`` and goes to its step on LED 1; an old
    ``Blue`` step is refused as a layer the scope lacks; a ``Bleu`` step as a
    channel nothing knows."""
    maker = _session(tmp_path / 'maker', monkeypatch, microscope='LS850')
    try:
        green = _old_file(maker, tmp_path / 'green.tsv', ('Ex488',))
        blue = _old_file(maker, tmp_path / 'blue.tsv', ('Ex405',))
        bleu = _old_file(maker, tmp_path / 'bleu.tsv', ('Ex405',), rename={'Ex405': 'Bleu'})
    finally:
        maker.shutdown()
    session = _session(tmp_path / 'unit', monkeypatch, microscope='LS560')
    try:
        protocol = session.load_protocol(str(green))
        with pytest.raises(ProtocolRunRefusedError) as absent:
            session.load_protocol(str(blue))
        with pytest.raises(ProtocolRunRefusedError) as unknown:
            session.load_protocol(str(bleu))
        step = protocol.steps().iloc[0]
        lit = _lit_by_going_to_each_step(session, protocol)
    finally:
        session.shutdown()

    assert step['channel'] == 'Ex488'
    assert lit == [1]
    assert absent.value.reason == 'not_on_this_scope'
    assert (unknown.value.reason, 'Bleu' in str(unknown.value)) == ('channel_unknown', True)
