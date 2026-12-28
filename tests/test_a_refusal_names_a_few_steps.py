# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A refusal that names steps names a few of them, in the protocol's order.

The z-stack refusal listed every step it found, sorted as text. On a 96-well
protocol that was 96 names, taller than the popup, so the count the message
opened with ("192 of the 1248 z-slices ...") scrolled out of sight, and A10
read before A1. The camera-range refusal had the same shape, one line per
step. Each now names the first five in the order the protocol holds them,
then how many more.

A build that succeeds says what it made, so a log tells how many steps an
Apply produced, whoever asked for it.
"""

from __future__ import annotations

import logging
from unittest.mock import patch

import pytest

import _lumascope.modules.protocol as protocol_module
from _lumascope.modules.coord_transformations import AxisLimits, StageOffset
from _lumascope.modules.exceptions import ProtocolRunRefusedError, ValueClampedNotice
from _lumascope.modules.labware_loader import WellPlateLoader
from _lumascope.modules.objectives_loader import ObjectiveLoader
from tests.scope_fakes import stock_unit
from tests.test_protocol_execution import _make_multi_step_protocol, scope  # noqa: F401
from tests.test_step_label_ssot import _build_protocol, _labeled_step
from tests.test_zstack_group_identity import _WIDE_XY
from tests.log_capture import messages, records_of

# Text order and protocol order differ: sorted, 'W10' comes before 'W2'.
_LABELS = ['W2', 'W10', 'W1', 'W11', 'W3', 'W12', 'W4', 'W13']
_STACK = {'range_um': 100.0, 'step_size_um': 20.0, 'z_reference': 'center'}  # 4950..5050


def test_a_short_list_is_named_whole():
    from _lumascope.modules.common_utils import first_few

    assert first_few(['a', 'b', 'c'], separator=', ') == 'a, b, c'
    assert first_few(['a', 'b', 'c', 'd', 'e'], separator=', ') == 'a, b, c, d, e'


def test_a_long_list_names_five_in_the_given_order_then_the_rest():
    from _lumascope.modules.common_utils import first_few

    items = [f'item{n}' for n in (9, 3, 7, 1, 5, 8, 2)]
    assert first_few(items, separator=', ') == 'item9, item3, item7, item1, item5, and 2 more'
    assert first_few(items, separator='\n').endswith('item5\nand 2 more')


def test_one_cause_of_many_items_is_said_once_with_its_count():
    from _lumascope.modules.common_utils import causes_in_words

    full = 'No space left on device'
    told = causes_in_words([('a', full), ('b', 'Permission denied.'), ('c', full), ('d', full)])
    assert told == 'No space left on device (3: a, c, d); Permission denied (b)'


def test_many_causes_name_five_in_the_order_met_then_the_rest():
    from _lumascope.modules.common_utils import causes_in_words

    told = causes_in_words([(f'item{n}', f'cause {n}') for n in range(7)])
    assert told == (
        'cause 0 (item0); cause 1 (item1); cause 2 (item2); cause 3 (item3); '
        'cause 4 (item4); and 2 more'
    )


def _stack_refusal(proto):
    with (
        patch('_lumascope.modules.protocol.notifications.report_outcome'),
        pytest.raises(ProtocolRunRefusedError) as refusal,
    ):
        proto.apply_zstacking(
            zstack_params=_STACK, axis_limits={'Z': AxisLimits(min_um=4960.0, max_um=10_000.0)}
        )
    return str(refusal.value)


def test_a_stack_refusal_names_five_steps_in_protocol_order():
    proto = _build_protocol([_labeled_step(label=label, z=5000.0) for label in _LABELS])
    names = list(proto.steps()['Name'])

    message = _stack_refusal(proto)

    assert message.startswith('8 of the 48 z-slices fall outside')
    assert f'(steps: {", ".join(names[:5])}, and 3 more)' in message
    assert names[5] not in message


def test_a_run_clamp_names_five_steps_then_the_rest(scope):
    maximum = scope.camera.setting_limits.max_gain_db
    proto = _make_multi_step_protocol(
        [{'name': f'Step {n}', 'gain_db': maximum + 10.0, 'well': f'A{n}'} for n in range(1, 9)]
    ).copy_for_run()

    clamped = scope.protocols.hold_run_copy_to_hardware(proto)

    told = str(ValueClampedNotice(clamped, stock_unit()))
    assert len(clamped) == 8
    assert [f'Step {n}' in told for n in range(1, 9)] == [True] * 5 + [False] * 3
    assert told.endswith('; and 3 more.')


@pytest.fixture
def protocol_log(caplog):
    caplog.set_level(logging.INFO, logger='LVP')
    return caplog


def test_a_stack_that_is_built_says_how_many_steps_it_made(protocol_log):
    proto = _build_protocol([_labeled_step(z=5000.0)])
    proto.apply_zstacking(
        zstack_params=_STACK, axis_limits={'Z': AxisLimits(min_um=0.0, max_um=10_000.0)}
    )

    assert messages(records_of(protocol_log, protocol_module)) == [
        '[Protocol] Z-stack applied (range 100.0 um, step 20.0 um): 1 -> 6 steps'
    ]


def test_a_grid_that_is_built_says_how_many_steps_it_made(protocol_log, scale_capabilities):
    proto = _build_protocol([_labeled_step(x=60.0, y=40.0)])
    proto.apply_tiling(
        tiling='2x2',
        frame_dimensions={'width': 1900, 'height': 1900},
        binning_size=1,
        axis_limits=_WIDE_XY,
        labware=WellPlateLoader().get_plate('6 well microplate'),
        stage_offset=StageOffset(x_um=0.0, y_um=0.0),
        overlap_percent=0.0,
        capabilities=scale_capabilities,
        objective_helper=ObjectiveLoader(),
    )

    assert messages(records_of(protocol_log, protocol_module)) == [
        '[Protocol] Tile grid 2x2 applied: 1 -> 4 steps'
    ]
