# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A protocol's step cells are each their column's type, or the protocol is refused.

The steps were read with ``pd.read_csv`` and no column was typed. One
``maybe`` in the Auto_Focus column made the column text, a saved ``False``
became the string ``'False'``, and the run autofocused that step anyway
(``bool('False')`` is True) -- no notice, no refusal. A Video or Stim config
that did not parse ran as the defaults; a Z-Slice that was not a number
raised a bare ``ValueError``; an empty X made the stage's right-click raise.

Now every cell is read by its column's reader where the frame is taken, and
a cell of the wrong type refuses the load in one message naming the file,
the step and the column. A blank X, Y or Z is not of the wrong type: it is
a step with no position on that axis (``test_a_step_may_have_no_position``),
and a focus writer still refuses a Z that is no number. The in-place writers read their values the same
way, since a pandas frame does not hold its own schema. Post-processing,
which reads a finished run's record and never runs it, keeps a blank cell
blank and refuses any other cell its column cannot hold.
"""

import ast
import pathlib

import pandas as pd
import pytest

from _lumascope.modules.protocol import (
    Protocol,
    ProtocolFormatError,
    StepEditRefusedError,
    StoredNames,
)
from tests.ast_seams import parse_module, walk_defs
from tests.test_protocol_roundtrip import _build_protocol, _make_step
from tests.case_walk import failing_cases
from tests.protocol_fixtures import protocol_from_file
from _lumascope.modules.coord_transformations import PlateLocation


def _saved(tmp_path, steps) -> pathlib.Path:
    path = tmp_path / 'protocol.tsv'
    _build_protocol(steps).to_file(path)
    return path


def _with_cell(path: pathlib.Path, step: int, column: str, text: str) -> pathlib.Path:
    """The saved file with one step cell replaced by ``text``, as a hand edit would."""
    lines = path.read_text(encoding='utf-8').splitlines()
    header_at = next(i for i, line in enumerate(lines) if line.split('\t')[0] == 'Steps') + 1
    header = lines[header_at].split('\t')
    row = lines[header_at + 1 + step].split('\t')
    row[header.index(column)] = text
    lines[header_at + 1 + step] = '\t'.join(row)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


def _load(path, unit=None):
    """``path`` read to run on a stock unit, or as ``unit`` says."""
    return protocol_from_file(path, unit=unit)


TWO_STEPS = [
    _make_step(name='A1_BF', well='A1', auto_focus=True),
    _make_step(name='A2_BF', well='A2', auto_focus=False),
]


@pytest.mark.parametrize(
    ('column', 'text'),
    [
        ('X', 'left'),
        ('Z', 'high'),
        ('Exposure', '10 ms'),
        ('Sum', '2.5'),
        ('Sum', '9223372036854775808'),
        ('Z-Slice', 'top'),
        ('Z-Slice', ''),
        ('Tile Group ID', 'first'),
        ('Auto_Focus', 'maybe'),
        ('Auto_Gain', ''),
        ('Acquire', 'photo'),
        ('Video Config', '{fps: 5'),
    ],
)
def test_a_file_with_one_mistyped_cell_is_refused_naming_file_step_and_column(
    tmp_path, column, text
):
    path = _with_cell(_saved(tmp_path, TWO_STEPS), 1, column, text)

    with pytest.raises(ProtocolFormatError) as refused:
        _load(path)

    words = str(refused.value)
    assert str(path) in words
    assert 'step 2' in words
    assert column in words
    assert refused.value.file == path


def test_a_saved_false_autofocus_is_false_once_the_file_is_typed(tmp_path):
    # The A2 file: one 'maybe' made step 2's saved False the string 'False'.
    path = _with_cell(_saved(tmp_path, TWO_STEPS), 0, 'Auto_Focus', 'maybe')
    with pytest.raises(ProtocolFormatError):
        _load(path)

    fixed = _with_cell(path, 0, 'Auto_Focus', 'True')
    protocol = _load(fixed)

    assert protocol.step_row(step_index=0)['Auto_Focus'] is True
    assert protocol.step_row(step_index=1)['Auto_Focus'] is False


def test_a_whole_number_cell_reads_back_as_written_past_a_floats_precision(tmp_path):
    """2**53 + 1 is the first whole number a float cannot hold; read through one it is 2**53.

    A runnable load reads every whole-number column by one reader, and the
    post-processing load reads Z-Slice by it too before keeping a blank as -1.
    """
    past_a_float = 2**53 + 1
    path = _with_cell(_saved(tmp_path, TWO_STEPS), 0, 'Tile Group ID', str(past_a_float))
    path = _with_cell(path, 1, 'Z-Slice', str(past_a_float))

    assert _load(path).steps()['Tile Group ID'].tolist()[0] == past_a_float
    assert _load(path, StoredNames.KEPT).steps()['Z-Slice'].tolist()[1] == past_a_float


def test_a_typed_file_loads_with_the_schemas_dtypes(tmp_path):
    schema = Protocol._create_empty_steps_df().dtypes
    loaded = _load(_saved(tmp_path, TWO_STEPS)).steps().dtypes
    assert {column: loaded[column] for column in schema.index} == schema.to_dict()


@pytest.mark.parametrize(
    ('column', 'value'),
    [('X', 'left'), ('Exposure', 'ten'), ('Auto_Focus', 'True?'), ('Objective', None)],
)
def test_a_protocol_built_from_a_mistyped_frame_is_refused(column, value):
    with pytest.raises(ProtocolFormatError) as refused:
        _build_protocol([_make_step(), {**_make_step(name='A2_BF', well='A2'), column: value}])

    assert 'step 2' in str(refused.value)
    assert column in str(refused.value)


def test_a_frame_refusal_shows_the_cell_as_the_frame_holds_it():
    """The refusal's words show the cell as the frame holds it, here a numpy float.

    A number column of a caller's frame holds numpy scalars, and the words
    are the cell's repr: a reader handed the column as Python values would
    word the same refusal ``has Illumination inf``.
    """
    with pytest.raises(ProtocolFormatError) as refused:
        _build_protocol(
            [_make_step(), {**_make_step(name='A2_BF', well='A2'), 'Illumination': float('inf')}]
        )

    assert str(refused.value) == (
        'step 2 (A2_BF) has Illumination np.float64(inf), which is not a number.'
    )


def test_a_refused_cell_names_its_step_by_position_not_by_the_frames_index():
    """A caller's frame may carry any index; the step is counted from 1 by position."""
    frame = pd.DataFrame(
        [_make_step(), {**_make_step(name='A2_BF', well='A2'), 'Exposure': 'ten'}],
        index=[7, 3],
    )

    with pytest.raises(ProtocolFormatError) as refused:
        _build_protocol(frame)

    assert str(refused.value).startswith("step 2 (A2_BF) has Exposure 'ten'"), refused.value


WRITES = {
    'modify_autofocus': (
        'Auto_Focus',
        lambda p, v: p.modify_autofocus(step_index=0, enabled=v),
    ),
    'modify_autofocus_all_steps': (
        'Auto_Focus',
        lambda p, v: p.modify_autofocus_all_steps(enabled=v),
    ),
    'modify_step_z_height': ('Z', lambda p, v: p.modify_step_z_height(step_index=0, z=v)),
    'apply_zstack_group_focus': (
        'Z',
        lambda p, v: p.apply_zstack_group_focus(reference_step_idx=0, z=v),
    ),
    'apply_focus_all_channel_steps': (
        'Z',
        lambda p, v: p.apply_focus_all_channel_steps(channel='BF', z=v),
    ),
    'modify_step': (
        'Exposure',
        lambda p, v: p.modify_step(
            turret_slot=-1,
            step_index=0,
            channel='BF',
            channel_config={
                'autofocus': False,
                'false_color': False,
                'illumination_ma': 50.0,
                'gain_db': 1.0,
                'auto_gain': False,
                'exposure_ms': v,
                'frames_summed': 1,
                'acquire': 'image',
                'video_duration_s': 5,
            },
            plate_position=PlateLocation(x_mm=1.0, y_mm=2.0, z_um=3.0),
            objective_id='10x Oly',
        ),
    ),
}


@pytest.mark.parametrize('value', [None, 'tall'])
# modify_autofocus is an API member: its argument door refuses a value that
# is no bool before the writer runs.
def test_every_in_place_writer_refuses_a_value_not_of_its_columns_type(value):
    def check(writer):
        column, write = WRITES[writer]
        protocol = _build_protocol(TWO_STEPS)
        before = protocol.steps()

        with pytest.raises(StepEditRefusedError) as refused:
            write(protocol, value)

        assert column in str(refused.value)
        assert protocol.steps().equals(before)

    failed = failing_cases([writer for writer in WRITES if writer != 'modify_autofocus'], check)
    assert not failed, failed


def test_no_step_frame_write_sits_outside_the_typed_writers():
    # The frame does not hold its schema, so every .at / .loc write in the
    # protocol module is in a writer that reads its values first.
    # insert_step writes a one-row frame that _set_steps then types;
    # modify_name and _regenerate_step_name write text they build;
    # drop_controls_not_offered writes False into a switch's column.
    typed_writers = {
        'Protocol.modify_autofocus',
        'Protocol.modify_autofocus_all_steps',
        'Protocol.modify_step_z_height',
        'Protocol.apply_zstack_group_focus',
        'Protocol.apply_focus_all_channel_steps',
        'Protocol.modify_step',
        'Protocol.modify_name',
        'Protocol._regenerate_step_name',
        'Protocol.insert_step',
        'Protocol.set_turret_slot',
        'Protocol.hold_steps_to',
        'Protocol.drop_controls_not_offered',
    }
    writing = set()
    for qualname, node in walk_defs(parse_module('src/_lumascope/modules/protocol.py').body):
        for statement in ast.walk(node):
            targets = getattr(statement, 'targets', None) or [getattr(statement, 'target', None)]
            for target in targets:
                if (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Attribute)
                    and target.value.attr in ('at', 'loc', 'iat', 'iloc')
                ):
                    writing.add(qualname)

    assert writing == typed_writers


def test_post_processing_refuses_a_runs_record_with_a_cell_its_column_cannot_hold(tmp_path):
    path = _with_cell(_saved(tmp_path, TWO_STEPS), 0, 'Auto_Focus', 'maybe')

    with pytest.raises(ProtocolFormatError) as refused:
        _load(path, StoredNames.KEPT)

    words = str(refused.value)
    assert str(path) in words
    assert 'step 1' in words
    assert 'Auto_Focus' in words


def test_post_processing_keeps_a_runs_blank_cell_blank_and_types_the_rest(tmp_path):
    path = _with_cell(_saved(tmp_path, TWO_STEPS), 0, 'Z-Slice', '')

    protocol = _load(path, StoredNames.KEPT)

    assert protocol.steps()['Z-Slice'].tolist() == [-1, 0]
    assert protocol.steps()['Auto_Focus'].tolist() == [True, False]
    assert protocol.step_row(step_index=0)['X'] == 10.0


def test_the_post_processing_reader_keeps_the_stored_names_and_is_not_runnable():
    node = next(
        node
        for _, node in walk_defs(
            parse_module('src/_lumascope/modules/protocol_post_processing_helper.py').body
        )
        for node in ast.walk(node)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == 'from_file'
        and getattr(node.func.value, 'id', None) == 'Protocol'
    )
    assert {(k.arg, ast.unparse(k.value)) for k in node.keywords} >= {('unit', 'StoredNames.KEPT')}


def test_a_runs_copy_reads_its_cells_as_its_source_does():
    # The copy is built without the constructor, so it carries the flag
    # itself; a frame replacement on it types the new frame as the source's
    # would.
    copy = _build_protocol(TWO_STEPS).copy_for_execution()

    with pytest.raises(ProtocolFormatError, match='Auto_Focus'):
        copy.insert_step(
            channel_group_id=copy.new_channel_group_id(),
            turret_slot=-1,
            step_name='added',
            channel='BF',
            channel_config={
                'autofocus': 'maybe',
                'false_color': False,
                'illumination_ma': 50.0,
                'gain_db': 1.0,
                'auto_gain': False,
                'exposure_ms': 10.0,
                'frames_summed': 1,
                'acquire': 'image',
                'video_duration_s': 5,
                'focus_z_um': None,
            },
            plate_position=PlateLocation(x_mm=1.0, y_mm=2.0, z_um=3.0),
            objective_id='10x Oly',
            after_step_index=1,
        )


def test_a_step_built_from_a_channel_holds_its_recording_length_as_the_files_duration():
    """A channel's ``video_duration_s`` is the step's Video Config ``duration``.

    The setting is named for its field; the protocol file's cell keeps the
    word every saved protocol holds, so a file written before the rename and
    one written after read the same.
    """
    protocol = _build_protocol(TWO_STEPS)

    protocol.modify_step(
        turret_slot=-1,
        step_index=0,
        channel='BF',
        channel_config={
            'autofocus': False,
            'false_color': False,
            'illumination_ma': 50.0,
            'gain_db': 1.0,
            'auto_gain': False,
            'exposure_ms': 2.0,
            'frames_summed': 1,
            'acquire': 'video',
            'video_duration_s': 8,
        },
        plate_position=PlateLocation(x_mm=1.0, y_mm=2.0, z_um=3.0),
        objective_id='10x Oly',
    )

    assert protocol.step_row(0)['Video Config'] == {'duration': 8}
