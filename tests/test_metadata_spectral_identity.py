# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Spectral identity reaches saved metadata; unknown stays absent.

Two units of one model can carry different filtersets, so the files a
unit produces must say which filterset and excitation produced them --
the model and serial fields alone cannot. The identity trio
(channel_display, excitation_nm, filterset) comes from the resolved
layer record. `channel` itself is untouched: it is a serialisation
surface with production readers.

The absent-if-unknown idiom extends to known-null: a broadband layer
has no excitation, and a record-less channel ('Composite', or an
unresolved identity) has no display name -- the keys are absent, never
null and never fabricated. The same idiom now covers illumination_ma,
which used to write a fabricated 0 mA when the LED was off or the
board absent. led_addresses is a per-unit board address that changes
with a rewire or board swap; it must never reach metadata.
"""

from pathlib import Path

import pytest

from _lumascope.modules import image_save, image_utils
from _lumascope.modules.channel_record import UNRESOLVED, release_color
from tests.frame_records import frame_record
from tests.scope_fakes import bind_settings_like_a_session, identity_with_layers
from tests.stock_channels import LED1

PLATE = '24 well microplate'

_IDENTITY = identity_with_layers(['BF', LED1], filterset='FS-STOCK')
_IDENTITY_NO_FILTERSET = identity_with_layers(['BF', LED1])
_GREEN = _IDENTITY.find(LED1)


@pytest.fixture
def metadata_scope(sim_scope):
    bind_settings_like_a_session(
        sim_scope,
        objective_id='20x Oly',
        protocol={'labware': PLATE},
        stage_offset={'x': 0.0, 'y': 0.0},
    )
    sim_scope.channel_identity = _IDENTITY
    return sim_scope


def _metadata(scope, channel, lit=None):
    """The metadata for a frame taken with ``lit`` (LED address -> mA) lighting it."""
    return image_save.generate_image_metadata(
        scope,
        channel,
        0,
        0,
        0,
        objective_id=scope.runtime_state.get_current_objective_id(),
        frame_record=frame_record(illumination_by_address_ma=lit or {}),
        labware=scope.runtime_state.get_labware(),
        well_label=None,
        fallback_focus=None,
    )


class TestSpectralTrio:
    def test_fluorescence_capture_carries_the_trio(self, metadata_scope):
        metadata = _metadata(metadata_scope, LED1)
        assert metadata['channel'] == LED1
        assert metadata['channel_display'] == '488 nm'
        assert metadata['excitation_nm'] == 488.0
        assert metadata['filterset'] == 'FS-STOCK'

    def test_broadband_layer_omits_excitation(self, metadata_scope):
        metadata = _metadata(metadata_scope, 'BF')
        assert metadata['channel_display'] == 'Brightfield'
        assert 'excitation_nm' not in metadata

    def test_the_luminescence_channel_is_named_luminescence_under_its_key(self, metadata_scope):
        # The shipped Lumi row, read by the real resolver: the file states
        # the channel's shown name, and its key stays the one file names,
        # protocols and older files carry.
        metadata_scope.channel_identity = identity_with_layers(['BF', 'Lumi'])
        metadata = _metadata(metadata_scope, 'Lumi')
        assert metadata['channel'] == 'Lumi'
        assert metadata['channel_display'] == 'Luminescence'
        assert 'excitation_nm' not in metadata

    def test_composite_keeps_unit_fact_drops_layer_facts(self, metadata_scope):
        # 'Composite' has no layer record, so the per-layer claims are
        # absent -- but the filterset is a fact about the unit, true of
        # a composite too.
        metadata = _metadata(metadata_scope, 'Composite')
        assert 'channel_display' not in metadata
        assert 'excitation_nm' not in metadata
        assert metadata['filterset'] == 'FS-STOCK'

    def test_unresolved_identity_omits_the_trio(self, metadata_scope):
        metadata_scope.channel_identity = UNRESOLVED
        metadata = _metadata(metadata_scope, 'BF')
        assert 'channel_display' not in metadata
        assert 'excitation_nm' not in metadata
        assert 'filterset' not in metadata

    def test_empty_filterset_is_absent(self, metadata_scope):
        metadata_scope.channel_identity = _IDENTITY_NO_FILTERSET
        metadata = _metadata(metadata_scope, LED1)
        assert 'filterset' not in metadata
        assert metadata['channel_display'] == '488 nm'

    def test_led_channel_never_reaches_metadata(self, metadata_scope):
        metadata = _metadata(metadata_scope, LED1)
        assert 'led_channel' not in str(metadata)


class TestIlluminationAbsentWhenUnknown:
    def test_unlit_channel_omits_illumination(self, metadata_scope):
        # LED off (never set on a fresh sim scope): unknown stays
        # unknown, no fabricated 0 mA.
        metadata = _metadata(metadata_scope, LED1)
        assert 'illumination_ma' not in metadata

    def test_lit_channel_records_real_current(self, metadata_scope):
        metadata = _metadata(metadata_scope, LED1, lit={_GREEN.led_addresses[0]: 123.0})
        assert metadata['illumination_ma'] == pytest.approx(123.0)

    def test_tiff_write_tolerates_absent_illumination(self, metadata_scope):
        import numpy as np

        metadata = _metadata(metadata_scope, LED1)
        assert 'illumination_ma' not in metadata
        metadata['significant_bits'] = 12
        tiff_data = image_utils.generate_tiff_data(
            data=np.zeros((8, 8), dtype=np.uint16),
            metadata=metadata,
            image_type='ome',
            color=release_color(LED1),
            white_bits=None,
        )
        plane = tiff_data['metadata']['Plane']
        assert 'Illumination' not in plane
        assert 'IlluminationUnit' not in plane


class TestWrittenFileRoundTrip:
    """The B-8 check: the read-back normalizers rebuild from fixed key
    lists, so every added key is proven to pass through the written
    file -- or its drop is recorded here knowingly."""

    def _write_tile(self, tmp_path, metadata, *, ome):
        import numpy as np

        # The sim scope carries no measured scale; scale is not under test
        # here (a scale-less file round-trips: see
        # test_a_derived_image_states_only_what_its_input_did.py).
        metadata['pixel_size_um'] = 1.0
        path = tmp_path / ('tile_ome.tiff' if ome else 'tile_ij.tiff')
        image_utils.write_tiff(
            data=np.zeros((16, 16), dtype=np.uint16),
            metadata=metadata,
            file_loc=path,
            ome=ome,
            color=release_color(LED1),
            significant_bits=12,
            save_encoding='right_aligned',
            white_bits=None,
        )
        return path

    def test_16bit_imagej_tile_round_trips_the_trio(self, metadata_scope, tmp_path):
        metadata = _metadata(metadata_scope, LED1)
        path = self._write_tile(tmp_path, metadata, ome=False)
        back = image_utils.read_file_record(path)
        assert back is not None
        assert back['channel'] == LED1
        assert back['channel_display'] == '488 nm'
        assert back['excitation_nm'] == 488.0
        assert back['filterset'] == 'FS-STOCK'

    def test_16bit_ome_tile_keeps_the_trio(self, metadata_scope, tmp_path):
        # ExcitationWavelength is an OME Channel attribute; the display name
        # and the filterset have none, so they ride in LVP's annotation, and
        # the OME tile reads back the trio as the ImageJ one does.
        metadata = _metadata(metadata_scope, LED1)
        path = self._write_tile(tmp_path, metadata, ome=True)
        back = image_utils.read_file_record(path)
        assert back is not None
        assert back['channel'] == LED1
        assert back['excitation_nm'] == 488.0
        assert back['channel_display'] == '488 nm'
        assert back['filterset'] == 'FS-STOCK'

    def test_16bit_tile_without_illumination_still_reads(self, metadata_scope, tmp_path):
        # The read side must not treat a dark capture as an unreadable
        # file: Illumination is optional on read-back, like exposure and
        # gain. (The OME container's fallback reader keeps its documented
        # sentinel-default contract and is not asserted here.)
        metadata = _metadata(metadata_scope, LED1)
        assert 'illumination_ma' not in metadata
        path = self._write_tile(tmp_path, metadata, ome=False)
        back = image_utils.read_file_record(path)
        assert back is not None
        assert back['plate_pos_mm'] is not None
        assert 'illumination_ma' not in back

    def test_lit_capture_round_trips_illumination(self, metadata_scope, tmp_path):
        metadata = _metadata(metadata_scope, LED1, lit={_GREEN.led_addresses[0]: 55.0})
        path = self._write_tile(tmp_path, metadata, ome=False)
        back = image_utils.read_file_record(path)
        assert back is not None
        assert back['illumination_ma'] == pytest.approx(55.0)


class TestDerivedOutputs:
    def test_same_channel_derived_output_keeps_the_trio(self, metadata_scope, tmp_path):
        import numpy as np

        metadata = _metadata(metadata_scope, LED1)
        metadata['pixel_size_um'] = 1.0
        path = tmp_path / 'in.tiff'
        image_utils.write_tiff(
            data=np.zeros((16, 16), dtype=np.uint16),
            metadata=metadata,
            file_loc=path,
            ome=False,
            color=release_color(LED1),
            significant_bits=12,
            save_encoding='right_aligned',
            white_bits=None,
        )
        out = image_utils.build_postproc_output_metadata(
            [image_utils.read_file_record(Path(path))], LED1, significant_bits=12, adds_frames=False
        )
        assert out['channel_display'] == '488 nm'
        assert out['excitation_nm'] == 488.0
        assert out['filterset'] == 'FS-STOCK'

    def test_channel_change_drops_layer_claims_keeps_unit_fact(self, metadata_scope, tmp_path):
        # A composite built from an LED1 input is not an LED1 image: the
        # per-layer claims would pair wrongly with channel='Composite'.
        # The filterset stays -- the same unit produced the inputs.
        import numpy as np

        metadata = _metadata(metadata_scope, LED1)
        metadata['pixel_size_um'] = 1.0
        path = tmp_path / 'in.tiff'
        image_utils.write_tiff(
            data=np.zeros((16, 16), dtype=np.uint16),
            metadata=metadata,
            file_loc=path,
            ome=False,
            color=release_color(LED1),
            significant_bits=12,
            save_encoding='right_aligned',
            white_bits=None,
        )
        out = image_utils.build_postproc_output_metadata(
            [image_utils.read_file_record(Path(path))],
            'Composite',
            significant_bits=12,
            adds_frames=False,
        )
        assert 'channel_display' not in out
        assert 'excitation_nm' not in out
        assert out['filterset'] == 'FS-STOCK'

    def test_a_one_channel_hyperstack_keeps_the_trio(self, metadata_scope, tmp_path):
        # A hyperstack states what a derived file states of its frames: on
        # its frames' one channel, the layer's display name and excitation,
        # and the unit's filterset, read back from its annotation.
        import numpy as np

        metadata = _metadata(metadata_scope, LED1)
        metadata['pixel_size_um'] = 1.0
        path = tmp_path / 'in.tiff'
        image_utils.write_tiff(
            data=np.zeros((16, 16), dtype=np.uint16),
            metadata=metadata,
            file_loc=path,
            ome=False,
            color=release_color(LED1),
            significant_bits=12,
            save_encoding='right_aligned',
            white_bits=None,
        )
        stack = tmp_path / 'stack.ome.tiff'
        out = image_utils.build_hyperstack_output_metadata(
            [image_utils.read_file_record(Path(path))],
            channel_names=[LED1],
            channel_colors=[release_color(name) for name in [LED1]],
            plane_positions={
                'PositionX': [0.0],
                'PositionY': [0.0],
                'PositionZ': [0.0],
                'DeltaT': None,
            },
            significant_bits=12,
            pixel_size_um=1.0,
        )
        image_utils.write_hyperstack_tiff(
            iter([np.zeros((16, 16), dtype=np.uint16)]),
            stack,
            (1, 1, 1, 16, 16),
            np.uint16,
            out,
            {'photometric': 'minisblack'},
            white_bits=None,
        )
        back = image_utils.read_file_record(stack)
        assert back['channel_display'] == '488 nm'
        assert back['excitation_nm'] == 488.0
        assert back['filterset'] == 'FS-STOCK'
