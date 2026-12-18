# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A protocol's file name prefix is made safe for a file name one way.

The file name prefix begins every image a run saves and every file
post-processing builds from them. The image writer cleaned prefix and step
name together, so a prefix of ``exp/2026:10`` saved ``exp202610_A1_BF``;
post-processing prefixed it as stored and looked for
``exp/2026:10_A1_BF``, which is not on disk. ``Protocol.capture_prefix()``
is the one derivation, and both read it. The prefix itself is kept as the
person typed it.
"""

import ast

import pandas as pd

from _lumascope.modules.protocol import Protocol
from tests.ast_seams import REPO_ROOT
from tests.locale_fixtures import a_latin1_locale
from tests.test_labware_name_resolution import _STEP_HEADER, _STEP_ROW
from tests.protocol_fixtures import protocol_from_file, protocol_of

TYPED = 'exp/2026:10'
PREFIX = 'exp202610'


def _protocol(file_name_prefix=''):
    return protocol_of(
        config={
            'version': Protocol.CURRENT_VERSION,
            'steps': pd.DataFrame(),
            'custom_step_count': 0,
            'period': None,
            'duration': None,
            'file_name_prefix': file_name_prefix,
            'labware_id': 'Center Plate',
        },
    )


def _file(tmp_path, file_name_prefix):
    tsv = tmp_path / 'rooted.tsv'
    tsv.write_text(
        'LumaViewPro Protocol\n'
        'Version\t5\n'
        'Period\t30.0\n'
        'Duration\t24.0\n'
        'Labware\t6 well microplate\n'
        f'Capture Root\t{file_name_prefix}\n'
        '\n'
        'Steps\n' + _STEP_HEADER + _STEP_ROW
    )
    return tsv


class TestTheRootAndItsPrefix:
    def test_the_root_is_kept_as_typed(self):
        protocol = _protocol()

        protocol.modify_file_name_prefix(TYPED)

        assert protocol.file_name_prefix == TYPED

    def test_the_prefix_is_the_root_as_a_filename_can_hold_it(self):
        assert _protocol(TYPED).capture_prefix() == PREFIX

    def test_a_loaded_root_keeps_its_text_and_gives_the_same_prefix(self, tmp_path):
        loaded = protocol_from_file(
            _file(tmp_path, TYPED),
        )

        assert (loaded.file_name_prefix, loaded.capture_prefix()) == (TYPED, PREFIX)

    def test_a_root_outside_ascii_opens_on_a_machine_with_another_locale(self, tmp_path):
        """A protocol saved where the locale encoding is not UTF-8, as on
        Windows, opens with its root intact where it is, as on a Mac."""
        accented = 'C:/Users/Jos\u00e9/\u00b5m'
        protocol = protocol_from_file(_file(tmp_path, TYPED))
        protocol.modify_file_name_prefix(accented)
        saved = tmp_path / 'saved.tsv'

        with a_latin1_locale():
            protocol.to_file(saved)

        assert protocol_from_file(saved).file_name_prefix == accented

    def test_no_root_is_no_prefix(self):
        assert _protocol('').capture_prefix() == ''

    def test_post_processing_names_the_files_the_writer_saved(self):
        """The writer cleans prefix + step as one name; post-processing joins
        the prefix to the step. They agree because the prefix is clean."""
        prefix = _protocol(TYPED).capture_prefix()
        step = 'A1_BF'

        assert f'{prefix}_{step}' == Protocol.sanitize_step_name(f'{prefix}_{step}')


def _calls(path, attribute):
    tree = ast.parse((REPO_ROOT / path).read_text())
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == attribute
    ]


def test_both_filename_builders_read_the_prefix_and_not_the_root():
    for path in (
        'src/_lumascope/modules/protocol_image_writer.py',
        'src/_lumascope/modules/protocol_post_processor.py',
    ):
        assert _calls(path, 'capture_prefix'), f'{path} must name files with capture_prefix()'
        assert not _calls(path, 'file_name_prefix'), (
            f'{path} reads file_name_prefix: the typed root is not a filename prefix'
        )
