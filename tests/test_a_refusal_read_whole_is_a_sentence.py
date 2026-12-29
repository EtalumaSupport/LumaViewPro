# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A refusal a person reads whole is a sentence: a capital first, one full stop last.

A refusal's words reach a person as given: the GUI's box shows them, a REST
problem's ``detail`` carries them, a Python caller reads ``str(e)``. A
period typed as -60 was refused as "the period -60 s cannot be run: ..." in
a "Protocol Refused" box. Each composer below writes the sentence; a clause
written to follow another sentence's colon (after a file's name, after a
setting's path) stays a clause there.

Each refusal is raised alone through the path that raises it: a protocol in
memory, a step edit, the step list, a wait, the scope's channels, a
hyperstack; the file and setting forms through a file read and the
Session's setting write. A message that begins with a name (a binning
label's setting) keeps the name as it is written.
"""

from __future__ import annotations

import datetime
import pathlib

import numpy as np
import pandas as pd
import pytest
import tifffile as tf

from _lumascope.modules import binning
from _lumascope.modules.channel_record import UNRESOLVED, release_colors
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    CaptureError,
    ConfigurationDefectError,
    OperationWaitExpiredError,
    SettingRefusedError,
)
from _lumascope.modules.protocol import (
    ProtocolFormatError,
    ProtocolScheduleRefusedError,
    StepEditRefusedError,
    StepListChangedError,
)
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.stack_builder import StackBuilder
from tests.settings_fixtures import complete_settings
from tests.stock_channels import LED1
from tests.test_a_protocols_schedule_is_refused_never_changed import _protocol
from tests.test_a_step_cell_is_its_columns_type import TWO_STEPS, _load, _saved, _with_cell
from tests.test_protocol_roundtrip import _build_protocol, _make_step
from tests.test_stack_builder_metadata_propagation import _write_structured_input


def _is_a_sentence(words: str) -> bool:
    return words[:1].isupper() and words.endswith('.') and not words.endswith('..')


def _schedule_refused():
    with pytest.raises(ProtocolScheduleRefusedError) as refused:
        _protocol().modify_time_params(datetime.timedelta(seconds=-60), datetime.timedelta(0))
    return refused.value


def _step_cell_refused():
    with pytest.raises(ProtocolFormatError) as refused:
        _build_protocol([_make_step(), {**_make_step(name='A2_BF', well='A2'), 'Exposure': 'ten'}])
    return refused.value


def _step_edit_refused():
    protocol = _build_protocol(TWO_STEPS)
    with pytest.raises(StepEditRefusedError) as refused:
        protocol.modify_step_z_height(0, 'tall')
    return refused.value


def _step_list_changed():
    protocol = _build_protocol(TWO_STEPS)
    with pytest.raises(StepListChangedError) as refused:
        protocol.step_row_at(0, revision=protocol.step_list_revision + 2)
    return refused.value


def _wait_expired():
    return OperationWaitExpiredError(operation=None, timeout_s=5.0)


def _channels_unresolved():
    with pytest.raises(ConfigurationDefectError) as refused:
        UNRESOLVED.refuse_unless_resolved('no step can be run')
    return refused.value


def _hyperstack_mixed(tmp_path: pathlib.Path):
    plate_pos = {'x': 1.0, 'y': 2.0}
    _write_structured_input(
        tmp_path / 'frame_s0.tiff', channel=LED1, plate_pos_mm=plate_pos, z_um=10.0
    )
    tf.imwrite(tmp_path / 'frame_s1.tiff', np.full((4, 4), 40, dtype=np.int16))
    rows = [
        {
            'Filepath': f'frame_s{scan}.tiff',
            'channel': LED1,
            'Scan Count': scan,
            'Z-Slice': 0,
            'X': plate_pos['x'],
            'Y': plate_pos['y'],
            'Z': 10.0,
        }
        for scan in (0, 1)
    ]
    with pytest.raises(CaptureError) as refused:
        StackBuilder._create_stack(
            path=tmp_path,
            df=pd.DataFrame(rows),
            output_file_loc=pathlib.Path('out.ome.tiff'),
            save_encoding='right_aligned',
            channel_colors=release_colors(),
        )
    assert refused.value.reason == 'mixed_pixel_types'
    return refused.value


def _binning_label_refused():
    # The Qt settings panel parses the picked label as the person's request.
    with pytest.raises(ArgumentRefusedError) as refused:
        binning.binning_size_str_to_int('Unknown')
    return refused.value


def test_every_refusal_raised_alone_is_a_sentence(tmp_path):
    raised = {
        'a schedule': _schedule_refused(),
        'a step cell in memory': _step_cell_refused(),
        'a step edit': _step_edit_refused(),
        'a changed step list': _step_list_changed(),
        'a wait that ran out': _wait_expired(),
        "the scope's channels": _channels_unresolved(),
        'a hyperstack of mixed pixel types': _hyperstack_mixed(tmp_path),
    }

    assert {name: str(e) for name, e in raised.items() if not _is_a_sentence(str(e))} == {}
    assert str(raised['a schedule']).startswith(
        'The interval -60 s cannot be run: an interval is 0 '
    )


def test_a_refused_binning_label_names_the_setting_it_is_read_from():
    # A message that begins with a name keeps the name as it is written.
    words = str(_binning_label_refused())

    assert words.startswith('binning.size must be NxN'), words
    assert words.endswith("'Unknown' is not."), words


def test_a_refused_file_keeps_the_clause_after_its_name(tmp_path):
    mistyped = _with_cell(_saved(tmp_path / 'cell', TWO_STEPS), 1, 'Exposure', 'ten')
    with pytest.raises(ProtocolFormatError) as cell:
        _load(mistyped)

    no_period = _saved(tmp_path / 'period', TWO_STEPS)
    lines = no_period.read_text(encoding='utf-8').splitlines()
    no_period.write_text(
        '\n'.join(line for line in lines if line.split('\t')[0] != 'Period') + '\n',
        encoding='utf-8',
    )
    with pytest.raises(ProtocolFormatError) as header:
        _load(no_period)

    assert str(cell.value) == (
        f"{mistyped} was not loaded: step 2 (A2_BF) has Exposure 'ten', which is not a number."
    )
    assert (
        str(header.value) == f"{no_period} was not loaded: missing 'Period' row in protocol file."
    )


@pytest.fixture
def session():
    built = ScopeSession.create(complete_settings(), simulate=True)
    yield built
    built.shutdown()


def test_a_refused_stored_period_keeps_the_protocols_clause_after_the_setting(session):
    with pytest.raises(SettingRefusedError) as refused:
        session.set_setting('protocol.period_minutes', -1)

    assert str(refused.value).startswith(
        'protocol.period_minutes was not changed: the interval -60 s cannot be run: '
    ), refused.value
