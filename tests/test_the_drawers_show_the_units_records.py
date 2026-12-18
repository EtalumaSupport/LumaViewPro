# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The image-settings panel shows a drawer for each layer the unit has, drawn from its record.

``ImageSettings.show_drawers`` takes the unit's identity: each layer it holds
is shown in catalogue order, titled by its record's label (a fluorescence
layer's as its excitation, ``'405 nm Excitation'``) beside a swatch of
its display colour, its controls drawn in that colour lightened, with
illumination where the scope's capabilities name the layer one that lights
an LED (``ScopeCapabilities.led_channels``, the API's answer, pinned on a
session in ``test_a_channel_added_by_data_is_set_coloured_and_composited.py``)
and summing for luminescence; each layer it lacks is hidden, and the panel stores nothing: which layers acquire
is the session's, which stops a missing layer acquiring at bring-up. The
identities are the real ones, resolved from the installation's
``scopes.json`` for three models that differ in which layers they carry.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest

import _lumascope.modules.app_context as _app_ctx
import _lumascope.modules.channel_record as channel_record
from _lumascope.modules.path_utils import read_installation_file
from tests.installation_fixtures import FLUORESCENCE_UNITS, write_release_with_added_channels
from tests.scope_fakes import refuse_a_report
from ui.image_settings import ImageSettings
from tests.stock_channels import LED0

_uids = itertools.count()


class _Drawer:
    """A drawer's state show_drawers writes and resort_accordion reads."""

    def __init__(self, layer):
        self.channel = layer
        self.uid = next(_uids)
        self.parent = None
        self.collapse = False
        self.title = ''
        self.color_rgba = None
        self.chrome_rgba = None
        self.ids = {'control': SimpleNamespace()}


class _Accordion:
    """Kivy's children semantics: children[0] is drawn last, at the bottom;
    add_widget with no index prepends."""

    def __init__(self):
        self.children = []

    def add_widget(self, widget, index=0):
        assert widget.parent is None, 'add_widget refuses an attached widget'
        self.children.insert(index, widget)
        widget.parent = self

    def remove_widget(self, widget):
        if widget in self.children:
            self.children.remove(widget)
            widget.parent = None

    def top_to_bottom(self):
        return [w.channel for w in reversed(self.children)]


def _identity(model, data_file=None):
    return channel_record.resolve_channel_identity(
        board_block=None,
        board_config_read_ok=True,
        motor_model=model,
        configured_model=None,
        models=channel_record.load_scope_models(data_file),
        catalog=channel_record.release_channels(),
        report=refuse_a_report,
    )


@pytest.fixture
def panel(monkeypatch):
    return _panel(monkeypatch)


@pytest.fixture
def added_release(tmp_path, monkeypatch):
    """The release with two channels added as data; its scopes.json path."""
    scopes = write_release_with_added_channels(tmp_path)
    monkeypatch.setattr(
        channel_record,
        '_CATALOG_CACHE',
        channel_record.load_channel_catalog(read_installation_file(scopes), scopes),
    )
    return str(scopes)


@pytest.fixture
def panel_on_added_release(added_release, monkeypatch):
    return _panel(monkeypatch)


def _offered(layer):
    """The layer's settings as the session reads them: None for a control it does not offer."""
    from _lumascope.modules.protocol import ChannelSettings
    from tests.settings_fixtures import shipped_template

    block = shipped_template()[layer]
    return ChannelSettings(
        **{field: block.get(field) for field in ChannelSettings.__dataclass_fields__}
    )


def _panel(monkeypatch):
    # a stand-in by design: Kivy is stubbed in the test process; the subject
    # is what show_drawers writes onto each drawer and which it shows
    acquire = []
    monkeypatch.setattr(
        _app_ctx,
        'ctx',
        SimpleNamespace(
            scope=SimpleNamespace(capabilities=SimpleNamespace(led_channels=())),
            session=SimpleNamespace(
                set_channel_settings=lambda layer, **fields: acquire.append((layer, fields)),
                channel_colors=channel_record.release_colors(),
                channel_settings=_offered,
            ),
        ),
    )
    panel = SimpleNamespace(
        ids={'accordion_id': _Accordion()},
        _drawers={layer: _Drawer(layer) for layer in channel_record.release_catalog()},
        _shown_channels=frozenset(),
        acquire=acquire,
    )
    panel._resort_accordion = lambda: ImageSettings._resort_accordion(panel)
    return panel


@pytest.mark.parametrize('model', ['LS850', 'LS560', 'Lumi'])
def test_each_layer_the_unit_has_is_shown_from_its_record(panel, model):
    # parametrize-justified: three units carrying different layer sets
    identity = _identity(model)
    assert identity.source == 'scopes'

    ImageSettings.show_drawers(panel, identity)

    assert panel.ids['accordion_id'].top_to_bottom() == [r.key_name for r in identity.channels]
    for record in identity.channels:
        drawer = panel._drawers[record.key_name]
        control = drawer.ids['control']
        if record.modality != 'fluorescence':
            assert drawer.title == record.label
        color = channel_record.parse_display_color(record.display_color)
        assert drawer.color_rgba == (*color, 1.0)
        # The chrome is the colour moved toward white, so no plane is darker.
        assert all(c >= w for c, w in zip(drawer.chrome_rgba, (*color, 1.0), strict=True))
        # The controls the API offers the layer: no Sum, False Color box or
        # CBT row on transmitted light, no auto-gain on luminescence.
        assert control.exposure_summing_support == (record.modality != 'transmitted')
        assert control.autogain_support == (record.modality != 'luminescence')
        assert control.false_color_support == (record.modality != 'transmitted')
        assert control.show_cbt == (record.modality != 'transmitted')
    present = {r.key_name for r in identity.channels}
    absent = [layer for layer in channel_record.release_catalog() if layer not in present]
    assert panel.acquire == []
    assert all(panel._drawers[layer].collapse for layer in absent)


def test_a_drawer_has_illumination_where_the_scope_names_its_layer_an_led_channel(panel):
    """The drawer shows the API's answer, never the record's addresses.

    Every LS850 layer's row drives an LED; the scope's capabilities naming
    only 405 nm, only its drawer shows the LED toggle and current.
    """
    _app_ctx.ctx.scope.capabilities.led_channels = (LED0,)

    ImageSettings.show_drawers(panel, _identity('LS850'))

    lit = {
        layer
        for layer, drawer in panel._drawers.items()
        if not drawer.collapse and drawer.ids['control'].illumination_support
    }
    assert lit == {LED0}


def test_a_fluorescence_drawer_is_titled_by_its_excitation_and_both_emitted_kinds_sum(panel):
    ImageSettings.show_drawers(panel, _identity('LS850'))
    blue = panel._drawers[LED0]
    assert blue.title == '405 nm Excitation'
    assert blue.color_rgba == (0.0, 0.0, 1.0, 1.0)
    assert blue.chrome_rgba == pytest.approx((0.4, 0.4, 1.0, 1.0))
    assert blue.ids['control'].exposure_summing_support is True

    ImageSettings.show_drawers(panel, _identity('Lumi'))
    lumi = panel._drawers['Lumi'].ids['control']
    assert lumi.exposure_summing_support is True
    assert lumi.autogain_support is False


def test_a_channel_added_by_data_gets_a_drawer_on_each_unit_carrying_it(
    added_release, panel_on_added_release
):
    # Units with none, two and five fluorescence channels, two of them
    # (445 nm on address 6, 640 nm on 7) catalogue records and model rows.
    panel = panel_on_added_release
    for model in FLUORESCENCE_UNITS:
        identity = _identity(model, added_release)

        ImageSettings.show_drawers(panel, identity)

        assert panel.ids['accordion_id'].top_to_bottom() == [r.key_name for r in identity.channels]
        present = {r.key_name for r in identity.channels}
        for key, title, color in (
            ('Ex445', '445 nm Excitation', (0.0, 1.0, 1.0, 1.0)),
            ('Ex640', '640 nm Excitation', (1.0, 0.0, 1.0, 1.0)),
        ):
            drawer = panel._drawers[key]
            if key not in present:
                assert drawer.collapse, (model, key)
                continue
            assert drawer.title == title, model
            assert drawer.color_rgba == color, model
