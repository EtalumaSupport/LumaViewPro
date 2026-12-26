# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""Board-config provenance: a failed READ is a recorded fact, not an empty dict.

Pins the two halves that make no-block distinguishable from
cannot-read-the-block: `_get_config` raises a typed error instead of
returning the same `{}` a silent board produces, and the loader converts
that into a queryable flag on the motorconfig while the scope stays up
on defaults. Also pins the wholesale handling of the LED/filterset block
(never deep-merged) and guards the defaults file against ever growing
one -- a defaults-side block would let a partial board block silently
field-merge into hardware that does not exist.
"""

import json
import logging
import pathlib

import pytest

from _lumascope.drivers.exceptions import ConfigReadError
from _lumascope.drivers.motorboard import MotorBoard
from _lumascope.drivers.motorconfig import MotorConfig, figure_problem
from _lumascope.drivers.sim_wire.backend import _MOTORCONFIG_BASE
from _lumascope.drivers.unit_file import migrated
from _lumascope.modules.motor_defaults import read_motor_defaults
from tests.motorconfig_fixtures import SHIPPED_MOTOR_DEFAULTS
from tests.stock_channels import LED2
from tests.wire_boards import motor_on_the_wire


def make_config(tmp_path, defaults=None):
    """A MotorConfig on the shipped defaults with ``defaults``'s sections
    over them, read as a bring-up reads its defaults file."""
    path = tmp_path / 'defaults.json'
    path.write_text(json.dumps({**SHIPPED_MOTOR_DEFAULTS, **(defaults or {})}), encoding='utf-8')
    return MotorConfig(read_motor_defaults(path))


def bare_board(monkeypatch, response):
    """A MotorBoard with no serial machinery: only what _get_config touches."""
    board = MotorBoard.__new__(MotorBoard)

    def exchange(cmd, **kw):
        # an exception is raised, as the wire raises a dropped reply
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(board, 'exchange_command', exchange, raising=False)
    return board


class TestGetConfig:
    """The firmware's own CONFIG replies, on the firmware-backed simulator: the
    3.0 firmware answers JSON, the field firmware a Python dict repr, and a
    lost or garbled reply is the wire's own fault. ``{}`` and a bare number
    are answers no emulated firmware gives, so those two cases script the
    exchange."""

    @pytest.mark.slow
    @pytest.mark.firmware_tier
    def test_valid_json_parses(self):
        board, _sim = motor_on_the_wire(dialect='3.0')
        assert board.exchange_command('CONFIG').startswith('{"')
        assert board._get_config()['Serial Number'] == 'SIM-0000'

    @pytest.mark.slow
    @pytest.mark.firmware_tier
    def test_legacy_dict_repr_parses(self):
        """The field firmware, the one the shipped scopes run, answers CONFIG
        with a Python dict repr."""
        board, _sim = motor_on_the_wire(dialect='field')
        assert board.exchange_command('CONFIG').startswith("{'")
        assert board._get_config()['Serial Number'] == 'SIM-0000'

    def test_empty_mapping_is_a_valid_answer(self, monkeypatch):
        board = bare_board(monkeypatch, '{}')
        assert board._get_config() == {}

    @pytest.mark.firmware_tier
    @pytest.mark.slow
    def test_no_answer_raises(self):
        """Slow: the lost reply is waited out for the read's own bound."""
        board, sim = motor_on_the_wire()
        sim.drop_next_reply()
        with pytest.raises(ConfigReadError, match='board did not answer CONFIG'):
            board._get_config()

    @pytest.mark.slow
    @pytest.mark.firmware_tier
    def test_unparseable_payload_raises(self):
        board, sim = motor_on_the_wire()
        sim.garble_next_reply()
        with pytest.raises(ConfigReadError):
            board._get_config()

    def test_non_mapping_payload_raises(self, monkeypatch):
        board = bare_board(monkeypatch, '42')
        with pytest.raises(ConfigReadError):
            board._get_config()


@pytest.mark.firmware_tier
class TestLoaderRecordsProvenance:
    """The loader on a field board brought up on the firmware simulator, its
    CONFIG answer then scripted: the answers no emulated firmware gives."""

    def _board_with_config(self, tmp_path, monkeypatch, response):
        board, _sim = motor_on_the_wire(dialect='field')
        board.motorconfig = make_config(tmp_path)
        monkeypatch.setattr(board, 'exchange_command', lambda cmd, **kw: response, raising=False)
        monkeypatch.setattr(board, '_rebuild_cached_values', lambda: None, raising=False)
        return board

    @pytest.mark.slow
    def test_failed_read_sets_the_flag_and_survives(self, tmp_path, monkeypatch, caplog):
        board = self._board_with_config(tmp_path, monkeypatch, 'garbage %%')
        board._load_board_config()
        assert board.motorconfig.board_config_read_ok is False
        assert any(
            'unreadable' in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        )

    @pytest.mark.slow
    def test_clean_read_leaves_the_flag_true(self, tmp_path, monkeypatch):
        board = self._board_with_config(
            tmp_path, monkeypatch, '{"Optics": {"LensFocalLength": 47.92}}'
        )
        board._load_board_config()
        assert board.motorconfig.board_config_read_ok is True
        assert board.motorconfig.lens_focal_length() == 47.92

    @pytest.mark.slow
    def test_empty_config_is_not_a_failed_read(self, tmp_path, monkeypatch):
        board = self._board_with_config(tmp_path, monkeypatch, '{}')
        board._load_board_config()
        assert board.motorconfig.board_config_read_ok is True

    @pytest.mark.slow
    def test_a_section_that_is_not_a_mapping_is_rejected_and_its_default_kept(
        self, tmp_path, monkeypatch
    ):
        board = self._board_with_config(
            tmp_path,
            monkeypatch,
            '{"Axis antibacklash": 1, "Optics": {"LensFocalLength": 47.92}}',
        )
        board._load_board_config()
        assert (
            board.motorconfig.antibacklash_um('Z')
            == SHIPPED_MOTOR_DEFAULTS['Axis antibacklash']['Z']
        ), 'the default stands'
        assert board.motorconfig.lens_focal_length() == 47.92, 'the rest of the config merges'
        assert board.motorconfig.board_config_read_ok is True, 'the board answered'

    @pytest.mark.slow
    def test_a_defect_in_the_merge_leaves_as_itself(self, tmp_path, monkeypatch):
        board = self._board_with_config(tmp_path, monkeypatch, '{"Serial Number": "SN1"}')

        def boom():
            # a stand-in by design: our own defect in the merge, which no
            # board config can produce
            raise RuntimeError('cache rebuild failed')

        monkeypatch.setattr(board, '_rebuild_cached_values', boom, raising=False)
        with pytest.raises(RuntimeError, match='cache rebuild failed'):
            board._load_board_config()
        assert board.motorconfig.board_config_read_ok is True, 'not recorded as the board unread'


class TestBoardOptics:
    """A board's optics figure the table refuses is removed, the shipped one
    with it: the shipped figures are the nominal lens, each unit's are
    measured, and the scale of every saved file is computed from them. With
    none, the accessor raises and the capability builder takes the next
    source or leaves the scale unknown."""

    @pytest.mark.parametrize(
        'figure', ['nan', 0, -2.0, '2.0'], ids=['text-nan', 'zero', 'negative', 'text']
    )
    def test_a_refused_figure_leaves_the_unit_none(self, tmp_path, figure):
        config = make_config(tmp_path)
        config.update_from_board({'Optics': {'PixelSize': figure, 'LensFocalLength': 47.92}})

        with pytest.raises(ConfigReadError, match=r'Optics\.PixelSize'):
            config.pixel_size()
        assert config.lens_focal_length() == 47.92, 'the figure the table takes merges'

    def test_an_optics_that_is_not_a_mapping_leaves_the_unit_neither(self, tmp_path):
        config = make_config(tmp_path)
        config.update_from_board({'Optics': None, 'Axis antibacklash': {'Z': 7}})

        with pytest.raises(ConfigReadError, match=r'Optics\.PixelSize'):
            config.pixel_size()
        with pytest.raises(ConfigReadError, match=r'Optics\.LensFocalLength'):
            config.lens_focal_length()
        assert config.antibacklash_um('Z') == 7, 'the rest of the config merges'


# What a board's ``ImageCenter`` states against the centre the unit has. The
# 1050 is an error six units' files carry on both axes; 37/-42 and 1050/1050
# are what a file holds where nobody measured.
STATED_CENTERS = [
    ({'X': 46, 'Y': -31}, (46, -31)),
    ({'X': 0, 'Y': 0}, (0, 0)),
    ({'X': 1089, 'Y': 1069}, (39, 19)),
    ({'X': 1050, 'Y': 1050}, None),
    ({'X': 37, 'Y': -42}, None),
    ({'X': 46}, None),
    ({'X': '46', 'Y': -31}, None),
    ({'X': float('nan'), 'Y': -31}, None),
    ([46, -31], None),
    (None, None),
]


def test_an_image_center_is_the_same_from_a_field_config_and_a_unit_file(tmp_path):
    field = json.loads(_MOTORCONFIG_BASE.read_text())
    wrong = []
    for stated, center in STATED_CENTERS:
        board = {**field, 'ImageCenter': stated}
        from_config, from_unit_file = make_config(tmp_path), make_config(tmp_path)
        from_config.update_from_board(board)
        from_unit_file.update_from_unit_file(migrated(board).unit)
        answers = (from_config.image_center(), from_unit_file.image_center())
        if answers != (center, center):
            wrong.append((stated, center, answers))
    assert wrong == []


def test_a_board_that_states_no_image_center_has_none(tmp_path):
    config = make_config(tmp_path)
    assert config.image_center() is None, 'the shipped defaults state none'
    config.update_from_board({'Serial Number': 'SN1'})
    assert config.image_center() is None


def test_a_section_with_no_rule_is_never_judged_as_one():
    # Every numeric read on MotorConfig asks this table for its section's
    # rule, so a section read without a row fails on its first read.
    with pytest.raises(LookupError, match="'Axis Present' has no rule"):
        figure_problem('Axis Present', 1)


class TestFlagExistsEverywhere:
    def test_bare_new_construction_carries_the_flag(self):
        config = MotorConfig.__new__(MotorConfig)
        config._config = {}
        assert config.board_config_read_ok is True

    def test_marking_one_instance_does_not_poison_the_class(self, tmp_path):
        first = make_config(tmp_path)
        second = make_config(tmp_path)
        first.mark_board_read_failed()
        assert first.board_config_read_ok is False
        assert second.board_config_read_ok is True


class TestWholesaleLedBlock:
    def test_board_block_replaces_a_defaults_block_whole(self, tmp_path):
        config = make_config(
            tmp_path,
            defaults={'Channels': {'BF': {'led_channel': 3}, LED2: {}}, 'Filterset': 'Old'},
        )
        config.update_from_board({'Channels': {'BF': {'led_channel': 4}}, 'Filterset': 'New'})
        block = config.led_block()
        assert block == {'Channels': {'BF': {'led_channel': 4}}, 'Filterset': 'New'}

    def test_absent_block_is_none_not_empty(self, tmp_path):
        config = make_config(tmp_path)
        config.update_from_board({'Serial Number': 'SN1'})
        assert config.led_block() is None

    def test_the_block_is_the_keys_the_board_holds(self, tmp_path):
        # The identity resolver decides what each key means: a Channels block
        # with no Filterset, and the old Layers block, are handed over as held.
        config = make_config(tmp_path)
        config.update_from_board({'Channels': {}, 'Layers': []})
        assert config.led_block() == {'Channels': {}, 'Layers': []}


def test_defaults_file_never_carries_an_led_block():
    """The shipped defaults must not gain the LED/filterset keys.

    A defaults-side block would deep-merge under a board's partial block,
    producing a layer list no physical filterset matches. The block's only
    legitimate homes are the board's own config and the model rows.
    """
    with open(pathlib.Path('data/motorconfig_defaults.json'), encoding='utf-8') as f:
        defaults = json.load(f)
    assert 'Channels' not in defaults
    assert 'Layers' not in defaults
    assert 'Filterset' not in defaults
