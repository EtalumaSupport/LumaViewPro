# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Save and the layer-settings restore are Session members, as a pair.

A protocol file carries a Layer Settings block: each acquiring layer's
acquire mode, illumination, gain, auto-gain, exposure, false colour and
sum. The GUI composed the block from the store on Save
and put it back into the store on Load, so a script could neither save a
protocol the GUI would restore nor restore one the GUI had saved.
``ScopeSession.save_protocol`` writes the block and ``apply_channel_settings``
puts it back; ``load_protocol`` keeps its contract, the plate only. A REST
client makes the same two calls.

The block is typed where it is read. A cell the loader cannot type is
refused at load, naming the file, like a step cell; a block with no
'Layer' column is refused rather than replaced by an inference from the
steps. A file with no block (v5) has its layer settings inferred from its
steps, typed the same way.
"""

import pytest
from fastapi.testclient import TestClient

from _lumascope.modules.acquire_mode import AcquireMode
from _lumascope.modules.exceptions import ArgumentRefusedError, ProtocolNotSavedError
from _lumascope.modules.channel_record import UNRESOLVED, release_catalog
from _lumascope.modules.protocol import ChannelSettings, ProtocolFormatError, StoredNames
from _lumascope.rest.app import build_app
from tests.protocol_fixtures import protocol_from_file
from tests.scope_fakes import home_sim_scope
from tests.test_labware_name_resolution import _STEP_HEADER, _STEP_ROW, _protocol_file
from tests.test_loading_a_protocol_puts_the_scope_on_its_plate import (  # noqa: F401 -- pytest fixture
    session,
)
from tests.stock_channels import LED1, LED2

PLATE = '6 well microplate'
BLOCK_HEADER = (
    'Layer\tAcquire\tIllumination\tGain\tAuto_Gain\tExposure\tFalse_Color\tSum\tStim_Enabled\n'
)


def _file_with_block(tmp_path, *rows, header=BLOCK_HEADER):
    tsv = tmp_path / 'with_block.tsv'
    tsv.write_text(
        'LumaViewPro Protocol\n'
        'Version\t5\n'
        'Period\t30.0\n'
        'Duration\t24.0\n'
        f'Labware\t{PLATE}\n'
        'Capture Root\t\n'
        '\n'
        'Layer Settings\n' + header + ''.join(rows) + '\n'
        'Steps\n' + _STEP_HEADER + _STEP_ROW
    )
    return tsv


def _set_layer(session, layer, **values):
    # Through the writer a caller uses, the channel resource, each value by
    # its field, which is the key it is stored at.
    session.set_channel_settings(layer, **values)


def _layer_fields(session, layer):
    keys = (
        'acquire',
        'illumination_ma',
        'gain_db',
        'auto_gain',
        'exposure_ms',
        'false_color',
        'frames_summed',
    )
    # A layer carries only the controls it offers: BF no False Color or Sum.
    return {key: session.settings[layer][key] for key in keys if key in session.settings[layer]}


def _only_bf_acquiring(session):
    for layer in release_catalog():
        if layer in session.settings:
            _set_layer(session, layer, acquire=None)
    _set_layer(
        session,
        'BF',
        acquire='image',
        illumination_ma=37.0,
        gain_db=2.5,
        auto_gain=False,
        exposure_ms=12.0,
    )


class TestSaveThenRestore:
    @pytest.fixture(autouse=True)
    def _homed(self, session):
        # New images an unfocused layer at the current Z, which needs a Z
        # the scope knows.
        home_sim_scope(session.scope)

    def test_a_saved_protocol_restores_its_steps_schedule_and_layer_settings(
        self, session, tmp_path
    ):
        _only_bf_acquiring(session)
        saved_bf = _layer_fields(session, 'BF')
        protocol = session.new_protocol()
        written = session.save_protocol(protocol, tmp_path / 'plate.tsv')

        _set_layer(session, 'BF', illumination_ma=99.0, gain_db=1.0)
        _set_layer(session, LED1, acquire='image')
        loaded = session.load_protocol(written)
        session.apply_channel_settings(loaded)

        assert loaded.num_steps == protocol.num_steps
        assert (loaded.period_s, loaded.duration_s) == (
            protocol.period_s,
            protocol.duration_s,
        )
        assert _layer_fields(session, 'BF') == saved_bf
        assert session.settings[LED1]['acquire'] is None, (
            'a layer the protocol does not name is cleared'
        )

    def test_the_load_alone_leaves_the_layer_controls_alone(self, session, tmp_path):
        _only_bf_acquiring(session)
        written = session.save_protocol(session.new_protocol(), tmp_path / 'plate.tsv')
        _set_layer(session, 'BF', illumination_ma=99.0)
        _set_layer(session, LED1, acquire='image')

        session.load_protocol(written)

        assert session.settings['BF']['illumination_ma'] == 99.0
        assert session.settings[LED1]['acquire'] == 'image'

    def test_save_returns_the_path_written(self, session, tmp_path):
        _only_bf_acquiring(session)

        written = session.save_protocol(session.new_protocol(), tmp_path / 'plate.tsv')

        assert written == tmp_path / 'plate.tsv'
        assert written.exists()

    def test_save_does_not_change_what_the_gui_opens_at_start_up(self, session, tmp_path):
        _only_bf_acquiring(session)
        remembered = session.settings['protocol']['filepath']

        session.save_protocol(session.new_protocol(), tmp_path / 'scratch.tsv')

        assert session.settings['protocol']['filepath'] == remembered

    def test_a_failed_write_raises(self, session, tmp_path, monkeypatch):
        import _lumascope.modules.protocol as protocol_module

        _only_bf_acquiring(session)

        # a stand-in by design: a disk that fails the write, which the
        # simulator cannot produce; the writer opens through its module's ``open``.
        def failing_open(*args, **kwargs):
            raise OSError(28, 'No space left on device')

        monkeypatch.setattr(protocol_module, 'open', failing_open, raising=False)
        with pytest.raises(ProtocolNotSavedError):
            session.save_protocol(session.new_protocol(), tmp_path / 'plate.tsv')

    def test_a_layer_this_scope_does_not_have_is_logged_and_dropped(
        self, session, tmp_path, monkeypatch
    ):
        import _lumascope.modules.scope_session as scope_session

        warned = []
        monkeypatch.setattr(
            scope_session.logger, 'warning', lambda msg, *a, **k: warned.append(msg)
        )
        tsv = _file_with_block(
            tmp_path,
            'BF\timage\t5.0\t0.0\tFalse\t2.0\tFalse\t1\t\n',
            'Infrared\timage\t5.0\t0.0\tFalse\t2.0\tFalse\t1\t\n',
        )

        session.apply_channel_settings(session.load_protocol(tsv))

        assert 'Infrared' not in session.settings
        assert session.settings['BF']['acquire'] == 'image'
        assert [m for m in warned if 'Infrared' in m], 'the dropped layer is named in the log'


class TestASaveIsTheProtocolsLayerSettings:
    """``save_protocol``: the block written becomes the protocol's Layer Settings.

    The protocol kept the block it was loaded with, so after a save the
    protocol, a run's copy of its file and ``apply_channel_settings``
    answered settings the saved file did not hold.
    """

    @pytest.fixture(autouse=True)
    def _homed(self, session):
        # New images an unfocused layer at the current Z, which needs a Z
        # the scope knows.
        home_sim_scope(session.scope)

    def test_the_protocol_a_run_and_the_restore_read_the_saved_block(self, session, tmp_path):
        _only_bf_acquiring(session)
        protocol = session.load_protocol(
            session.save_protocol(session.new_protocol(), tmp_path / 'loaded.tsv')
        )
        _set_layer(session, 'BF', gain_db=9.0)

        session.save_protocol(protocol, tmp_path / 'saved.tsv')

        assert protocol.channel_settings['BF'].gain_db == 9.0
        # A run writes its copy of the protocol into its folder this way
        # (``SequencedCaptureRunner._initialize_run_dir``).
        run_copy = tmp_path / 'run' / 'saved.tsv'
        protocol.copy_for_run().to_file(file_path=run_copy)
        assert session.load_protocol(run_copy).channel_settings['BF'].gain_db == 9.0
        _set_layer(session, 'BF', gain_db=4.0)
        session.apply_channel_settings(protocol)
        assert session.settings['BF']['gain_db'] == 9.0

    def test_a_new_protocol_saved_holds_the_block_its_file_holds(self, session, tmp_path):
        _only_bf_acquiring(session)
        protocol = session.new_protocol()

        written = session.save_protocol(protocol, tmp_path / 'plate.tsv')

        assert protocol.has_saved_channel_settings()
        assert protocol.channel_settings == session.load_protocol(written).channel_settings

    def test_a_save_that_writes_no_block_leaves_the_protocol_none(self, session, tmp_path):
        _only_bf_acquiring(session)
        protocol = session.load_protocol(
            session.save_protocol(session.new_protocol(), tmp_path / 'loaded.tsv')
        )
        _set_layer(session, 'BF', acquire=None)

        written = session.save_protocol(protocol, tmp_path / 'saved.tsv')

        assert not session.load_protocol(written).has_saved_channel_settings()
        assert not protocol.has_saved_channel_settings()


class TestAWireClientAppliesAFilesLayerSettings:
    """``POST apply_channel_settings``: the loaded file's rows, all of them or none."""

    @pytest.fixture
    def client(self, session):
        # New images an unfocused layer at the current Z, which needs a Z
        # the scope knows.
        home_sim_scope(session.scope)
        with TestClient(build_app(session)) as client:
            yield client

    @staticmethod
    def _loaded(client, name):
        """The handle of the live folder's ``name``, loaded over REST."""
        answer = client.post('/api/v1/load_protocol', json={'file_path': name})
        assert answer.status_code == 200, answer.text
        return answer.json()['handle']

    @staticmethod
    def _apply(client, handle):
        return client.post('/api/v1/apply_channel_settings', json={'protocol': handle})

    def _saved(self, session, **bf):
        """A file in the live folder whose block holds BF alone, then BF and LED1 changed."""
        _only_bf_acquiring(session)
        _set_layer(session, 'BF', **bf)
        row = _layer_fields(session, 'BF')
        session.save_protocol(session.new_protocol(), session.live_folder_path('kept.tsv'))
        _set_layer(
            session, 'BF', illumination_ma=99.0, gain_db=1.0, exposure_ms=5.0, auto_gain=False
        )
        _set_layer(session, LED1, acquire='image')
        return row

    @pytest.mark.slow
    def test_each_named_channel_takes_its_row_and_the_others_stop_acquiring(self, session, client):
        row = self._saved(session)
        handle = self._loaded(client, 'kept.tsv')
        assert _layer_fields(session, 'BF') != row, 'a load alone changes no channel setting'

        applied = self._apply(client, handle)

        assert (applied.status_code, applied.json()) == (200, None), applied.text
        assert _layer_fields(session, 'BF') == row
        assert session.channel_settings(LED1).acquire is None

    def test_a_refused_row_leaves_every_channel_as_it_was(self, session, client):
        self._saved(session, auto_gain=True)
        handle = self._loaded(client, 'kept.tsv')
        session.set_setting('auto_gain.max_gain_db', 1.0)
        session.set_setting('auto_gain.min_gain_db', 5.0)
        before = session.settings_snapshot

        refused = self._apply(client, handle)

        assert (refused.status_code, refused.json().get('reason')) == (422, 'gain_range_inverted')
        assert session.settings_snapshot == before

    def test_a_scope_whose_channels_are_unresolved_is_refused_with_nothing_stored(
        self, session, client, monkeypatch
    ):
        self._saved(session)
        handle = self._loaded(client, 'kept.tsv')
        # a stand-in by design: no simulated scope comes up with its channels
        # unresolved, so the identity such a scope carries is put on this one.
        monkeypatch.setattr(session.scope, 'channel_identity', UNRESOLVED)
        before = session.settings_snapshot

        refused = self._apply(client, handle)

        assert (refused.status_code, refused.json().get('reason')) == (500, 'channels_unresolved')
        assert session.settings_snapshot == before


class TestTheBlockIsTypedAtLoad:
    def test_a_saved_block_comes_back_typed(self, session, tmp_path):
        tsv = _file_with_block(
            tmp_path, f'{LED2}\timage\t350.0\t20.0\tTrue\t200.0\tTrue\t1\tFalse\n'
        )

        row = session.load_protocol(tsv).channel_settings[LED2]

        assert row == ChannelSettings(
            acquire='image',
            illumination_ma=350.0,
            gain_db=20.0,
            auto_gain=True,
            exposure_ms=200.0,
            false_color=True,
            frames_summed=1,
        )

    def test_a_loaded_acquire_is_an_acquire_mode(self, session, tmp_path):
        tsv = _file_with_block(
            tmp_path, f'{LED2}\tvideo\t350.0\t20.0\tTrue\t200.0\tTrue\t1\tFalse\n'
        )

        protocol = session.load_protocol(tsv)

        assert protocol.channel_settings[LED2].acquire is AcquireMode.VIDEO
        assert type(protocol.step_records[0].acquire) is AcquireMode

    def test_a_row_built_with_a_word_that_is_no_mode_is_refused(self):
        with pytest.raises(ArgumentRefusedError) as refused:
            ChannelSettings('still', None, None, None, None, None, None)

        assert (refused.value.reason, refused.value.argument, refused.value.offered) == (
            'not_offered',
            'ChannelSettings.acquire',
            ('image', 'video'),
        )

    def test_a_blank_cell_is_none(self, session, tmp_path):
        tsv = _file_with_block(tmp_path, 'BF\timage\t5.0\t0.0\tFalse\t2.0\tFalse\t\t\n')

        assert session.load_protocol(tsv).channel_settings['BF'].frames_summed is None

    @pytest.mark.parametrize(
        'row',
        [
            'BF\timage\tbright\t0.0\tFalse\t2.0\tFalse\t1\t\n',
            'BF\timage\t5.0\t0.0\tmaybe\t2.0\tFalse\t1\t\n',
            'BF\timage\t5.0\t0.0\tFalse\t2.0\tFalse\t1.5\t\n',
            'BF\tstill\t5.0\t0.0\tFalse\t2.0\tFalse\t1\t\n',
        ],
        ids=['illumination', 'auto_gain', 'sum', 'acquire'],
    )
    def test_a_cell_the_loader_cannot_type_is_refused_naming_the_file(self, session, tmp_path, row):
        tsv = _file_with_block(tmp_path, row)

        with pytest.raises(ProtocolFormatError) as refused:
            session.load_protocol(tsv)

        assert refused.value.file == tsv

    def test_post_processing_refuses_a_block_cell_its_column_cannot_hold(self, tmp_path):
        """A run's record read back for post-processing types its block as a
        step cell is typed: a cell that is neither blank nor its column's type
        refuses the file, naming it, the layer and the column."""
        tsv = _file_with_block(tmp_path, 'BF\timage\tbright\t0.0\tFalse\t2.0\tFalse\t1\t\n')

        with pytest.raises(ProtocolFormatError) as refused:
            protocol_from_file(tsv, unit=StoredNames.KEPT)

        words = str(refused.value)
        assert refused.value.file == tsv
        assert 'Illumination' in words
        assert 'BF' in words

    def test_a_block_with_no_layer_column_is_refused_not_inferred(self, session, tmp_path):
        tsv = _file_with_block(
            tmp_path,
            'BF\timage\t5.0\t0.0\tFalse\t2.0\tFalse\t1\t\n',
            header=BLOCK_HEADER.replace('Layer\t', 'Name\t'),
        )

        with pytest.raises(ProtocolFormatError):
            session.load_protocol(tsv)

    def test_a_block_with_no_rows_is_refused(self, session, tmp_path):
        with pytest.raises(ProtocolFormatError):
            session.load_protocol(_file_with_block(tmp_path))

    def test_a_row_that_names_no_layer_is_refused(self, session, tmp_path):
        tsv = _file_with_block(tmp_path, '\timage\t5.0\t0.0\tFalse\t2.0\tFalse\t1\t\n')

        with pytest.raises(ProtocolFormatError):
            session.load_protocol(tsv)

    def test_a_file_with_no_block_is_inferred_typed(self, session, tmp_path):
        row = session.load_protocol(_protocol_file(tmp_path, PLATE)).channel_settings['BF']

        assert row == ChannelSettings(
            acquire='image',
            illumination_ma=100.0,
            gain_db=0.0,
            auto_gain=False,
            exposure_ms=40.0,
            false_color=False,
            frames_summed=1,
        )


def _v5_file_whose_step_has(tmp_path, column, value):
    columns = _STEP_HEADER.rstrip('\n').split('\t')
    row = _STEP_ROW.rstrip('\n').split('\t')
    row[columns.index(column)] = value
    tsv = tmp_path / 'v5_bad_step.tsv'
    tsv.write_text(
        'LumaViewPro Protocol\n'
        'Version\t5\n'
        'Period\t30.0\n'
        'Duration\t24.0\n'
        f'Labware\t{PLATE}\n'
        '\n'
        'Steps\n' + _STEP_HEADER + '\t'.join(row) + '\n'
    )
    return tsv


class TestAFileWithNoBlockAndABadStep:
    """A step cell of the wrong type refuses the file, with a block or
    without: no layer row is inferred from a cell nothing could read."""

    @pytest.mark.parametrize(
        'column, value',
        [
            ('Illumination', 'abc'),
            ('Gain', 'abc'),
            ('Exposure', 'abc'),
            ('Sum', '1.5'),
            ('Auto_Gain', 'maybe'),
            ('False_Color', 'maybe'),
            ('Acquire', 'Image'),
        ],
    )
    def test_it_is_refused_naming_the_step_and_the_column(self, session, tmp_path, column, value):
        with pytest.raises(ProtocolFormatError) as refused:
            session.load_protocol(_v5_file_whose_step_has(tmp_path, column, value))

        assert 'step 1' in str(refused.value)
        assert column in str(refused.value)
