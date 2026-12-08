# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""Resolver truth table for the layer identity record.

Pins the resolution contract: wholesale block-or-model (never a field
merge), motor-first model precedence with the configured model only
where hardware reports none, a board block's per-row loud skip (scope
survives), a model row the catalogue cannot read refused,
catalogue-positional ids, and the source tags that make degraded states
visible instead of silent.
"""

import json
import logging

import pytest

import _lumascope.modules.common_utils as common_utils
from _lumascope.modules.channel_record import (
    UNRESOLVED,
    ChannelIdentity,
    ChannelRecord,
    GRAY,
    STOCK_OPTICS_MODEL,
    Background,
    IdentitySource,
    LedBoardFamily,
    Modality,
    format_display_color,
    load_channel_catalog,
    load_scope_models,
    output_color,
    read_scope_models,
    parse_display_color,
    release_color,
    resolve_channel_identity,
    shown_color,
)
from _lumascope.modules.exceptions import ArgumentRefusedError, InstallationFileError
from _lumascope.modules.path_utils import read_installation_file, resolve_data_file
from _lumascope.modules.channel_record import release_colors
from tests.case_walk import failing_cases
from tests.stock_channels import LED0, LED1, LED2

# The shipped catalogue's records, as scopes.json states them.
CATALOGUE = read_installation_file(resolve_data_file('scopes.json'))['LayerOrder']


def row(key, display=None, channel=None, nm=None, **extra):
    """A model's layer row; a fluorescence row states no display_name."""
    d = {'key_name': key, 'led_channel': channel, 'excitation_nm': nm}
    if display is not None:
        d['display_name'] = display
    d.update(extra)
    return d


# What every model entry states besides its layers: a motorized EL-0940 model.
MODEL_KEYS = {
    'Focus': True,
    'XYStage': True,
    'Turret': False,
    'LEDBoard': 'EL-0940',
    'MotorBoard': 'EL-0940',
}


def write_scopes(tmp_path, models, catalog=CATALOGUE):
    """A scopes.json holding ``models``, each entry completed with ``MODEL_KEYS``."""
    models = {name: {**MODEL_KEYS, **entry} for name, entry in models.items()}
    data = {'LayerOrder': catalog, 'Models': models}
    path = tmp_path / 'scopes_fixture.json'
    path.write_text(json.dumps(data), encoding='utf-8')
    return str(path)


LS850T_ROWS = [
    row('BF', 'BF', 3),
    row('PC', 'PC', 4),
    row('DF', 'DF', 5),
    row(LED0, None, 0, 405),
    row(LED1, None, 1, 488),
    row(LED2, None, 2, 589),
    row('Lumi', 'Lumi', None),
]

LS620_ROWS = [
    row('BF', 'BF-Phase', 3),
    row(LED0, None, 0, 405),
    row(LED1, None, 1, 488),
    row(LED2, None, 2, 589),
]

LS560_ROWS = [
    row('BF', 'PC-BF', 3),
    row(LED1, None, 1, 488),
]


def _logged(caplog, level):
    return ' | '.join(
        r.getMessage() for r in caplog.records if r.name == 'LVP' and r.levelno == level
    )


def errors_logged(caplog):
    return _logged(caplog, logging.ERROR)


REPORTED = []


def resolve(data_file, **kwargs):
    """The identity resolved from ``data_file``; what it reported is in ``REPORTED``."""
    REPORTED.clear()
    defaults = {
        'board_block': None,
        'board_config_read_ok': True,
        'motor_model': None,
        'configured_model': None,
    }
    defaults.update(kwargs)
    data = read_installation_file(data_file)
    catalog = load_channel_catalog(data, data_file)
    return resolve_channel_identity(
        models=read_scope_models(data, data_file, catalog, old_names=()),
        catalog=catalog,
        report=REPORTED.append,
        **defaults,
    )


def channels(rows):
    """A board's Channels block holding ``rows``, each keyed by its key name."""
    return {r['key_name']: {k: v for k, v in r.items() if k != 'key_name'} for r in rows}


class TestCatalogue:
    def test_ids_are_catalogue_positions(self, tmp_path):
        path = write_scopes(tmp_path, {'LS850T': {'Layers': LS850T_ROWS, 'Filterset': 'Stock'}})
        identity = resolve(path, motor_model='LS850T')
        position = {layer['key']: index for index, layer in enumerate(CATALOGUE)}
        assert [(r.key_name, r.id) for r in identity.channels] == [
            (key, position[key]) for key in ('BF', 'PC', 'DF', LED0, LED1, LED2, 'Lumi')
        ]

    def test_layers_sort_by_id_whatever_the_row_order(self, tmp_path):
        path = write_scopes(tmp_path, {'M': {'Layers': list(reversed(LS850T_ROWS))}})
        identity = resolve(path, motor_model='M')
        assert [r.id for r in identity.channels] == sorted(r.id for r in identity.channels)

    def test_missing_layer_order_refuses_naming_the_file(self, tmp_path):
        path = tmp_path / 'scopes_fixture.json'
        path.write_text(json.dumps({'LS850T': {'Layers': LS850T_ROWS}}), encoding='utf-8')
        with pytest.raises(InstallationFileError, match='LayerOrder') as refused:
            load_channel_catalog(read_installation_file(path), path)
        assert refused.value.file_path == path

    def test_the_shipped_catalogue_answers_each_channel_set(self):
        """Every channel set the program uses, read from the shipped catalogue.

        Each set is what a consumer is handed (the composite's transmitted
        base, the false-colour layers, the LED layers, the layers a scale bar
        is drawn dark on), so the release's nine answer these whatever shape
        the catalogue's entries take: the stock seven, and the two
        fluorescence keys only a non-stock unit carries. DF is transmitted
        with a dark background.
        """
        fluorescence = [LED0, LED1, 'Ex550', LED2, 'Ex640']
        assert common_utils.get_channels() == ['BF', 'PC', 'DF', *fluorescence, 'Lumi']
        assert common_utils.get_transmitted_channels() == ['BF', 'PC', 'DF']
        assert common_utils.get_fluorescence_channels() == fluorescence
        assert common_utils.get_luminescence_channels() == ['Lumi']
        assert common_utils.get_image_channels() == [*fluorescence, 'Lumi']
        assert common_utils.get_channels_with_led() == ['BF', 'PC', 'DF', *fluorescence]


def _refuses(colour):
    try:
        parse_display_color(colour)
    except ValueError:
        return True
    return False


class TestCatalogueRecords:
    """Each catalogue record is whole, or the file is refused naming it."""

    @staticmethod
    def _refused(tmp_path, catalog):
        path = tmp_path / 'scopes_fixture.json'
        path.write_text(json.dumps({'LayerOrder': catalog, 'Models': {}}), encoding='utf-8')
        with pytest.raises(InstallationFileError) as refused:
            load_channel_catalog(read_installation_file(path), path)
        assert refused.value.file_path == path
        return str(refused.value)

    def test_a_record_missing_its_modality_is_refused(self, tmp_path):
        bf = {k: v for k, v in CATALOGUE[0].items() if k != 'modality'}
        assert "missing ['modality']" in self._refused(tmp_path, [bf])

    def test_a_record_of_the_wrong_kind_is_refused_naming_the_field(self, tmp_path):
        cases = {
            'modality': {'modality': 'phase'},
            'background': {'background': 'grey'},
            'manual_max_exposure_ms': {'manual_max_exposure_ms': 0},
            'manual_max_illumination_ma': {'manual_max_illumination_ma': 50.5},
            'display_color': {'display_color': [1, 0, 1]},
            'sim_light_magnification_power': {'sim_light_magnification_power': 'square'},
        }
        wrong = {
            field: self._refused(tmp_path, [{**CATALOGUE[0], **change}])
            for field, change in cases.items()
        }
        assert [field for field, why in wrong.items() if field not in why] == []

    def test_a_magnification_power_on_a_layer_with_no_light_is_refused(self, tmp_path):
        unlit = {**CATALOGUE[0], 'sim_light_per_ma_s': None}
        assert 'sim_light_magnification_power' in self._refused(tmp_path, [unlit])

    def test_a_colour_is_its_red_green_and_blue_weights(self):
        assert parse_display_color('#ff8000') == (1.0, 128 / 255, 0.0)
        refused = [c for c in ('#FF8000', 'ff8000', '#ff800', [1, 0, 1]) if _refuses(c)]
        assert refused == ['#FF8000', 'ff8000', '#ff800', [1, 0, 1]]

    def test_a_colour_not_at_full_brightness_is_refused(self):
        # A baked plane is read back by its brightest plane, which holds the
        # mono whole only when that component is full.
        refused = [c for c in ('#800080', '#7f0001', '#000000', '#fe0000') if _refuses(c)]
        assert refused == ['#800080', '#7f0001', '#000000', '#fe0000']

    def test_a_colour_is_written_as_the_text_it_was_read_from(self):
        texts = ('#ff8000', '#ffffff', '#00ff00', '#0080ff', '#ff00ff')
        assert [format_display_color(parse_display_color(t)) for t in texts] == list(texts)

    def test_a_repeated_key_is_refused(self, tmp_path):
        assert 'key' in self._refused(tmp_path, [CATALOGUE[0], CATALOGUE[0]])

    def test_a_record_carrying_a_retired_step_order_still_reads(self, tmp_path):
        # Every 4.0 beta's scopes.json gave each record a step_order; an
        # installer can leave that file beside a release that reads none.
        path = tmp_path / 'scopes_fixture.json'
        old = [{**record, 'step_order': i} for i, record in enumerate(CATALOGUE)]
        path.write_text(json.dumps({'LayerOrder': old, 'Models': {}}), encoding='utf-8')

        records = load_channel_catalog(read_installation_file(path), path)

        assert [record.key for record in records] == [record['key'] for record in CATALOGUE]

    def test_a_name_is_no_longer_a_record(self, tmp_path):
        assert 'not an object' in self._refused(tmp_path, ['BF', 'PC'])


class TestTheColourRead:
    """A layer's colour, the colour an image named for it is written in, and
    the colour it is shown in, each read from the release catalogue."""

    def test_a_layer_reads_its_release_colour(self):
        assert release_color(LED1) == (0.0, 1.0, 0.0)
        assert release_color('BF') == GRAY

    def test_a_composite_is_written_grey_and_a_layer_in_its_colour(self):
        assert output_color('Composite', colors=release_colors()) == GRAY
        assert output_color(LED2, colors=release_colors()) == (1.0, 0.0, 0.0)

    def test_false_colour_off_shows_grey(self):
        assert shown_color(LED0, True, colors=release_colors()) == (0.0, 0.0, 1.0)
        assert shown_color(LED0, False, colors=release_colors()) == GRAY

    def test_a_name_that_is_no_layer_has_no_colour(self):
        refused = []
        for read in (
            release_color,
            lambda name: output_color(name, colors=release_colors()),
            lambda name: shown_color(name, False, colors=release_colors()),
        ):
            with pytest.raises(ArgumentRefusedError) as raised:
                read('FarRed')
            refused.append(raised.value.reason)
        assert refused == ['channel_unknown'] * 3


class TestPrecedence:
    def test_block_present_wins_wholesale(self, tmp_path):
        path = write_scopes(tmp_path, {'LS850T': {'Layers': LS850T_ROWS, 'Filterset': 'Stock'}})
        block = {'Channels': channels(LS560_ROWS), 'Filterset': 'Custom-X'}
        identity = resolve(path, board_block=block, motor_model='LS850T')
        assert identity.source == IdentitySource.MOTORCONFIG
        assert type(identity.source) is IdentitySource
        assert identity.filterset == 'Custom-X'
        assert [r.key_name for r in identity.channels] == ['BF', LED1]
        assert identity.find(LED2) is None

    def test_a_filterset_named_nowhere_is_none_on_every_rung(self, tmp_path):
        # ScopeModel.filterset says no filterset with None; the unit's
        # identity says it the same way, by a block, a model row or neither.
        path = write_scopes(tmp_path, {'LS850T': {'Layers': LS850T_ROWS}})
        block = {'Channels': channels(LS560_ROWS)}
        assert [
            resolve(path, board_block=block, motor_model='LS850T').filterset,
            resolve(path, motor_model='LS850T').filterset,
            resolve(path).filterset,
        ] == [None, None, None]

    def test_no_block_resolves_the_motor_model(self, tmp_path):
        path = write_scopes(tmp_path, {'LS850T': {'Layers': LS850T_ROWS, 'Filterset': 'Stock'}})
        identity = resolve(path, motor_model='LS850T')
        assert identity.source == 'scopes'
        assert identity.filterset == 'Stock'
        assert len(identity.channels) == 7

    def test_motor_model_outranks_configured(self, tmp_path):
        path = write_scopes(
            tmp_path,
            {'LS850T': {'Layers': LS850T_ROWS}, 'LS560': {'Layers': LS560_ROWS}},
        )
        identity = resolve(path, motor_model='LS850T', configured_model='LS560')
        assert len(identity.channels) == 7

    def test_configured_model_serves_hardware_that_reports_none(self, tmp_path):
        path = write_scopes(tmp_path, {'LS560': {'Layers': LS560_ROWS}})
        identity = resolve(path, configured_model='LS560')
        assert identity.source == 'scopes'
        assert [r.key_name for r in identity.channels] == ['BF', LED1]

    def test_motor_model_without_entry_takes_the_stock_module_not_configured(self, tmp_path):
        # An OEM unit's board names its own model; its optics are the stock
        # module's, never the operator's last selection.
        path = write_scopes(
            tmp_path,
            {'LS560': {'Layers': LS560_ROWS}, STOCK_OPTICS_MODEL: {'Layers': LS850T_ROWS}},
        )
        identity = resolve(path, motor_model='LS9999', configured_model='LS560')
        assert identity.source == 'stock'
        assert len(identity.channels) == 7
        assert identity.model == 'LS9999'

    def test_the_stock_module_is_the_shipped_templates_model(self):
        template = read_installation_file(resolve_data_file('settings.json'))
        assert template['microscope'] == STOCK_OPTICS_MODEL
        assert STOCK_OPTICS_MODEL in load_scope_models()

    def test_nothing_resolvable_is_the_unresolved_snapshot(self, tmp_path):
        path = write_scopes(tmp_path, {})
        identity = resolve(path)
        assert identity == UNRESOLVED
        assert identity.channels == ()
        assert identity.source == 'unresolved'

    def test_failed_board_read_is_loud_then_resolves_the_model(self, caplog, tmp_path):
        path = write_scopes(tmp_path, {'LS850T': {'Layers': LS850T_ROWS}})
        identity = resolve(path, board_config_read_ok=False, motor_model='LS850T')
        assert identity.source == 'scopes'
        assert len(identity.channels) == 7
        assert 'could not be read' in errors_logged(caplog)

    def test_absent_block_with_clean_read_is_quiet(self, caplog, tmp_path):
        path = write_scopes(tmp_path, {'LS850T': {'Layers': LS850T_ROWS}})
        resolve(path, motor_model='LS850T')
        assert 'could not be read' not in errors_logged(caplog)


def _without(key):
    return lambda entry: entry.pop(key)


def _with(key, value):
    return lambda entry: entry.update({key: value})


def _rows(*rows):
    return _with('Layers', list(rows))


class TestRowParsing:
    def test_a_model_entry_it_cannot_read_refuses_the_catalogue_naming_the_model_and_the_key(
        self, tmp_path
    ):
        # The catalogue ships with the release: a row it cannot read is the
        # release's defect, refused whole rather than read in part.
        cases = [
            pytest.param(_without('Turret'), "'Turret'", id='a missing flag'),
            pytest.param(_with('Focus', 'yes'), "'Focus'", id='a flag that is not a bool'),
            pytest.param(_with('Turet', True), "'Turet'", id='an undeclared key'),
            pytest.param(_without('LEDBoard'), "'LEDBoard'", id='no LED board'),
            pytest.param(
                _with('LEDBoard', 'LS-9000'), "'LEDBoard' 'LS-9000'", id='an unknown LED board'
            ),
            pytest.param(
                _with('MotorBoard', 'MB-9000'),
                "'MotorBoard' 'MB-9000'",
                id='an unknown motor board',
            ),
            pytest.param(_with('Filterset', 405), "'Filterset'", id='a filterset not a name'),
            pytest.param(
                _with('Optics', {'PixelSize': '2.2'}), "'PixelSize'", id='optics not a number'
            ),
            pytest.param(_with('Optics', {'Zoom': 2.0}), "'Optics'", id='an undeclared optic'),
            pytest.param(_with('MaxFrame', {'width': 1700}), "'MaxFrame'", id='half a frame'),
            pytest.param(_with('Layers', {}), "'Layers'", id='layers not a list'),
            pytest.param(
                _rows(row('BF', 'BF', 3), dict(row(LED1, nm=488), led_channel=[1, 2])),
                'multiple',
                id='a multi-channel row',
            ),
            pytest.param(
                _rows(row('Skylight', 'Skylight', 6)), "'Skylight'", id='an unknown layer'
            ),
            pytest.param(_rows(row([LED1], None, 1, 488)), f"['{LED1}']", id='a key not a name'),
            pytest.param(
                _rows({'key_name': LED1, 'excitation_nm': 488}),
                "'led_channel'",
                id='a row missing a field',
            ),
            pytest.param(
                _rows(row('BF', 'BF', 3, None, future_field='anything')),
                "'future_field'",
                id='a row with an undeclared key',
            ),
            pytest.param(_rows(row(LED1, None, 1, None)), 'no excitation_nm', id='no excitation'),
            # A channel lit by an LED images nothing without one; Lumi alone
            # carries none.
            pytest.param(_rows(row('BF', 'BF', None)), 'no led_channel', id='a lit layer, no LED'),
            pytest.param(
                _rows(row(LED1, None, None, 488)), 'no led_channel', id='a fluorescence, no LED'
            ),
            pytest.param(
                _rows(row(LED1, None, 1, float('inf'))),
                'malformed excitation_nm',
                id='an infinite excitation',
            ),
            pytest.param(
                _with('Optics', {'PixelSize': float('nan')}), "'PixelSize'", id='optics NaN'
            ),
            pytest.param(
                _rows(row('BF', 'BF', 3), row('PC', 'PC', 3)),
                'BF and PC both name LED address 3',
                id='two rows on one LED address',
            ),
        ]

        def check(mutate, words):
            entry = {**MODEL_KEYS, 'Layers': [row('BF', 'BF', 3)]}
            mutate(entry)
            data = {'LayerOrder': CATALOGUE, 'Models': {'M': entry}}
            catalog = load_channel_catalog(data, 'scopes.json')
            with pytest.raises(InstallationFileError) as refused:
                read_scope_models(data, 'scopes.json', catalog, old_names=())
            assert "model 'M'" in str(refused.value) and words in str(refused.value)

        failed = failing_cases(cases, check)
        assert not failed, failed

    def test_a_model_states_what_it_is_built_with(self):
        entry = {
            'Focus': False,
            'XYStage': False,
            'Turret': False,
            'LEDBoard': 'FX2',
            'Layers': LS560_ROWS,
            'Optics': {'PixelSize': 2.2, 'LensFocalLength': 32.3},
            'MaxFrame': {'width': 1700, 'height': 1700},
        }
        data = {'LayerOrder': CATALOGUE, 'Models': {'M': entry}}
        catalog = load_channel_catalog(data, 'scopes.json')
        model = read_scope_models(data, 'scopes.json', catalog, old_names=())['M']
        assert (model.has_focus, model.has_xy_stage, model.has_turret) == (False, False, False)
        assert (model.led_board, model.motor_board, model.filterset) == ('FX2', None, None)
        assert type(model.led_board) is LedBoardFamily
        assert (model.sensor_pitch_um, model.lens_focal_length_mm) == (2.2, 32.3)
        assert (model.max_frame.width, model.max_frame.height) == (1700, 1700)
        assert [layer.key_name for layer in model.channels] == ['BF', LED1]

    def test_every_row_unusable_is_a_zero_layer_identity_not_a_fallback(self, tmp_path):
        path = write_scopes(tmp_path, {'LS850T': {'Layers': LS850T_ROWS, 'Filterset': 'Stock'}})
        block = {
            'Channels': channels([dict(row('BF', 'BF'), led_channel=[1, 2])]),
            'Filterset': 'Broken',
        }
        identity = resolve(path, board_block=block, motor_model='LS850T')
        assert identity.source == 'motorconfig'
        assert identity.channels == ()
        assert identity.filterset == 'Broken'

    def test_ledless_layer_is_a_valid_record(self, tmp_path):
        path = write_scopes(tmp_path, {'M': {'Layers': [row('Lumi', 'Lumi', None)]}})
        identity = resolve(path, motor_model='M')
        lumi = identity.find('Lumi')
        assert lumi is not None
        assert lumi.led_addresses == ()
        assert lumi.excitation_nm is None

    def test_a_fluorescence_layer_is_labelled_by_its_excitation(self, tmp_path):
        path = write_scopes(tmp_path, {'LS620': {'Layers': LS620_ROWS}})
        identity = resolve(path, motor_model='LS620')
        assert [r.label for r in identity.channels] == ['BF-Phase', '405 nm', '488 nm', '589 nm']

    def test_a_record_carries_its_catalogue_fields(self, tmp_path):
        path = write_scopes(tmp_path, {'LS850T': {'Layers': LS850T_ROWS}})
        identity = resolve(path, motor_model='LS850T')
        assert [
            (r.key_name, r.modality, r.background, r.display_color) for r in identity.channels
        ] == [
            (layer['key'], layer['modality'], layer['background'], layer['display_color'])
            for layer in CATALOGUE
            if layer['key'] in {r['key_name'] for r in LS850T_ROWS}
        ]
        assert {(type(r.modality), type(r.background)) for r in identity.channels} == {
            (Modality, Background)
        }

    def test_a_record_of_a_modality_outside_the_set_is_refused(self):
        with pytest.raises(ArgumentRefusedError) as refused:
            ChannelRecord(
                id=0,
                key_name='BF',
                display_name='BF',
                led_addresses=(3,),
                excitation_nm=None,
                modality='phase',
                background='bright',
                display_color='#ffffff',
                label='BF',
            )
        assert (refused.value.reason, refused.value.argument) == (
            'not_offered',
            'ChannelRecord.modality',
        )

    def test_a_model_row_whose_excitation_key_names_another_excitation_refuses_the_catalogue(
        self,
    ):
        # A key named for its excitation states the excitation twice; a model
        # row whose two disagree is the release's defect, refused whole.
        entry = {**MODEL_KEYS, 'Layers': [row('Ex550', None, 1, 561)]}
        data = {'LayerOrder': CATALOGUE, 'Models': {'M': entry}}
        catalog = load_channel_catalog(data, 'scopes.json')
        with pytest.raises(InstallationFileError) as refused:
            read_scope_models(data, 'scopes.json', catalog, old_names=())
        assert "model 'M'" in str(refused.value)
        assert 'excitation_nm 561' in str(refused.value) and 'Ex550' in str(refused.value)

    def test_a_model_row_states_a_name_only_for_a_channel_its_excitation_does_not_label(self):
        # A fluorescence channel is labelled by its excitation, so its row
        # stores no name to publish beside the label; any other channel is
        # labelled by its name, so its row must state one.
        cases = [
            (row(LED0, 'Blue', 0, 405), "undeclared key 'display_name'"),
            ({'key_name': 'BF', 'led_channel': 3, 'excitation_nm': None}, "no 'display_name'"),
        ]

        def check(layer, words):
            data = {'LayerOrder': CATALOGUE, 'Models': {'M': {**MODEL_KEYS, 'Layers': [layer]}}}
            catalog = load_channel_catalog(data, 'scopes.json')
            with pytest.raises(InstallationFileError) as refused:
                read_scope_models(data, 'scopes.json', catalog, old_names=())
            assert words in str(refused.value)

        failed = failing_cases(cases, check)
        assert not failed, failed

    def test_single_channel_and_excitation_normalise(self, tmp_path):
        path = write_scopes(tmp_path, {'M': {'Layers': [row(LED1, None, 1, 488)]}})
        green = resolve(path, motor_model='M').find(LED1)
        assert green.led_addresses == (1,)
        assert green.excitation_nm == pytest.approx(488.0)
        assert isinstance(green.excitation_nm, float)


class TestTheBoardsChannelBlock:
    """A board's Channels block is the unit's channels, read as the model's rows are."""

    def test_a_fluorescence_channel_is_its_excitation_and_any_other_its_name(self, tmp_path):
        path = write_scopes(tmp_path, {'LS850T': {'Layers': LS850T_ROWS, 'Filterset': 'Stock'}})
        block = {
            'Channels': {
                'BF': {'led_channel': 3, 'display_name': 'Brightfield'},
                'Ex640': {'led_channel': 6, 'excitation_nm': 640},
            },
            'Filterset': 'Custom-640',
        }
        identity = resolve(path, board_block=block, motor_model='LS850T')
        assert (identity.source, identity.filterset) == ('motorconfig', 'Custom-640')
        assert [
            (r.key_name, r.label, r.display_name, r.led_addresses) for r in identity.channels
        ] == [
            ('BF', 'Brightfield', 'Brightfield', (3,)),
            ('Ex640', '640 nm', None, (6,)),
        ]
        assert REPORTED == []

    def test_a_rows_colour_is_the_units_and_without_one_the_releases(self, tmp_path):
        path = write_scopes(tmp_path, {'LS850T': {'Layers': LS850T_ROWS}})
        block = {
            'Channels': {
                LED0: {'led_channel': 0, 'excitation_nm': 405, 'display_color': '#00ffff'},
                LED1: {'led_channel': 1, 'excitation_nm': 488},
            }
        }
        identity = resolve(path, board_block=block, motor_model='LS850T')
        assert identity.find(LED0).display_color == '#00ffff'
        assert identity.find(LED1).display_color == format_display_color(release_color(LED1))

    def test_the_rows_it_cannot_read_are_left_out_and_reported_in_one_notice(self, tmp_path):
        path = write_scopes(tmp_path, {'LS850T': {'Layers': LS850T_ROWS}})
        block = {
            'Channels': {
                'BF': {'led_channel': 3, 'display_name': 'BF'},
                'Skylight': {'led_channel': 7, 'display_name': 'Skylight'},
                LED1: {'led_channel': 1},
                LED2: {'led_channel': 2, 'excitation_nm': 589, 'display_color': '#800000'},
                'PC': {'led_channel': 4},
            }
        }
        identity = resolve(path, board_block=block, motor_model='LS850T')
        assert [r.key_name for r in identity.channels] == ['BF']
        assert [n.reason for n in REPORTED] == ['channel_rows_skipped']
        assert set(REPORTED[0].skipped) == {'Skylight', LED1, LED2, 'PC'}

    def test_a_row_whose_excitation_key_names_another_excitation_is_left_out_and_reported(
        self, tmp_path
    ):
        catalog = CATALOGUE
        path = write_scopes(tmp_path, {'LS850T': {'Layers': LS850T_ROWS}}, catalog)
        block = {
            'Channels': {
                'Ex550': {'led_channel': 1, 'excitation_nm': 561},
                'Ex640': {'led_channel': 2, 'excitation_nm': 640},
            }
        }
        identity = resolve(path, board_block=block, motor_model='LS850T')
        assert [r.key_name for r in identity.channels] == ['Ex640']
        assert [n.reason for n in REPORTED] == ['channel_rows_skipped']
        assert list(REPORTED[0].skipped) == ['Ex550']
        assert 'excitation_nm 561' in REPORTED[0].skipped['Ex550']

    def test_a_fluorescence_key_not_named_for_its_excitation_is_left_out_and_reported(
        self, tmp_path
    ):
        # Every fluorescence key is Ex<nm>: a colour word names no excitation
        # for its row's excitation_nm to agree with.
        catalog = [
            {**layer, 'key': 'Violet'} if layer['key'] == LED0 else layer for layer in CATALOGUE
        ]
        transmitted = [r for r in LS850T_ROWS if r['key_name'] in ('BF', 'PC', 'DF')]
        path = write_scopes(tmp_path, {'LS850T': {'Layers': transmitted}}, catalog)
        block = {
            'Channels': {
                'Violet': {'led_channel': 0, 'excitation_nm': 405},
                LED1: {'led_channel': 1, 'excitation_nm': 488},
            }
        }
        identity = resolve(path, board_block=block, motor_model='LS850T')
        assert [r.key_name for r in identity.channels] == [LED1]
        assert list(REPORTED[0].skipped) == ['Violet']
        assert 'not the excitation its key names' in REPORTED[0].skipped['Violet']

    def test_two_channels_on_one_led_address_leave_the_unit_no_channels(self, tmp_path):
        path = write_scopes(tmp_path, {'LS850T': {'Layers': LS850T_ROWS}})
        block = {
            'Channels': {
                'BF': {'led_channel': 3, 'display_name': 'BF'},
                LED0: {'led_channel': 3, 'excitation_nm': 405},
                LED1: {'led_channel': 1, 'excitation_nm': 488},
            }
        }
        identity = resolve(path, board_block=block, motor_model='LS850T')
        assert (identity.source, identity.channels) == ('motorconfig', ())
        assert [n.reason for n in REPORTED] == ['channel_block_unusable']
        assert f'BF and {LED0}' in str(REPORTED[0])

    def test_a_block_that_is_not_a_mapping_leaves_the_unit_no_channels(self, tmp_path):
        path = write_scopes(tmp_path, {'LS850T': {'Layers': LS850T_ROWS}})
        identity = resolve(path, board_block={'Channels': LS850T_ROWS}, motor_model='LS850T')
        assert identity.channels == ()
        assert [n.reason for n in REPORTED] == ['channel_block_unusable']

    @pytest.mark.parametrize(
        'block',
        [{'Layers': LS560_ROWS, 'Filterset': 'Custom-X'}, {'Filterset': 'Custom-X'}],
        ids=['old Layers block', 'Filterset alone'],
    )
    def test_a_board_without_a_channels_block_takes_its_models_and_says_so(self, tmp_path, block):
        path = write_scopes(tmp_path, {'LS850T': {'Layers': LS850T_ROWS, 'Filterset': 'Stock'}})
        identity = resolve(path, board_block=block, motor_model='LS850T')
        assert (identity.source, identity.filterset, len(identity.channels)) == (
            'scopes',
            'Stock',
            7,
        )
        assert [n.reason for n in REPORTED] == ['channel_block_superseded']

    def test_a_scope_whose_board_has_the_old_block_tells_its_outcome_listener(self, tmp_path):
        from _lumascope.modules.lumascope_api.simulation import SimulatedScope
        from _lumascope.modules.scope_session import ScopeSession
        from tests.settings_fixtures import complete_settings
        from tests.test_a_simulated_scope_comes_up_as_a_units_own_config import FIELD_CONFIG

        # An LS850 whose board still carries the old Layers block.
        unit = {
            **FIELD_CONFIG,
            'Microscope': 'LS850',
            'Layers': LS560_ROWS,
            'Filterset': 'Custom-X',
        }
        heard = []
        session = ScopeSession.create(
            complete_settings(microscope='LS850', simulator_tier='firmware'),
            simulate=True,
            simulated_scope=SimulatedScope(unit_config=unit),
            outcome_listener=heard.append,
            warn_pre_release=False,
        )
        try:
            identity = session.scope.channel_identity
        finally:
            session.shutdown()
        assert (identity.source, identity.model) == ('scopes', 'LS850')
        assert [getattr(n, 'reason', None) for n in heard] == ['channel_block_superseded']


class TestSnapshotSemantics:
    def test_records_are_immutable(self):
        record = ChannelRecord(
            id=0,
            key_name='BF',
            display_name='BF',
            led_addresses=(3,),
            excitation_nm=None,
            modality='transmitted',
            background='bright',
            display_color='#ffffff',
            label='BF',
        )
        with pytest.raises(AttributeError):
            record.display_name = 'PC-BF'
        identity = ChannelIdentity(
            channels=(record,),
            filterset=None,
            source='scopes',
            model=None,
            model_named_by_board=False,
        )
        with pytest.raises(AttributeError):
            identity.filterset = 'X'

    def test_find_maps_key_name_exactly_once(self, tmp_path):
        path = write_scopes(tmp_path, {'LS560': {'Layers': LS560_ROWS}})
        identity = resolve(path, configured_model='LS560')
        assert identity.find('BF').display_name == 'PC-BF'
        assert identity.find('PC-BF') is None
