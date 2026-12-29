# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A published number's name states its unit, or that it has none.

A caller reading ``protocol.period`` could not tell minutes from seconds,
and a run written as 600 for ten minutes ran ten hours, in range. Every
drift since was found by reading, after it shipped. This guard reads every
number the reference publishes -- a field, an argument, and a read's answer,
each typed ``int`` or ``float`` -- and fails on one whose name states
neither: a unit as its last word, or a word that says the number has none
(a count, an index or id, a position in a grid, a dimensionless value, a
pixel dimension or a statistic of a pixel value). An action's answer is not read: its name is
what it does, not what it answers. A setting path is not a name it reads:
the paths froze with their shipped spellings. A number whose unit no word
can state is listed with its reason.
"""

from __future__ import annotations

import inspect

import pytest

from _lumascope.modules import wire_encoding
from _lumascope.modules.api_surface import reads_of
from tests.api_reference import declared, member_function
from tests.ast_seams import Words
from tests.marked_set import Marked, declared_classes, marked_set

# A last word that is a unit.
UNITS = Words(
    {
        'ns', 'us', 'ms', 's', 'min', 'h',
        'nm', 'um', 'mm', 'um2', 'px', 'px2',
        'db', 'ma', 'v', 'mw', 'w', 'c', 'deg', 'pct', 'hz', 'fps', 'rpm', 'mbps',
        'bits', 'bytes', 'kb', 'mb', 'gb', 'ticks',
    }
)  # fmt: skip

# A last word that says the number has no unit: counts, indices and ids,
# positions in a grid, dimensionless values, pixel dimensions and pixel
# statistics, codes, revisions, and the counts a record names by what was done.
UNITLESS = Words(
    {
        'count', 'index', 'id', 'seq', 'pid', 'port', 'address', 'code', 'status', 'revision',
        'slot', 'row', 'column', 'rows', 'columns',
        'fraction', 'ratio', 'magnification', 'aperture',
        'width', 'height', 'mean', 'median', 'minimum', 'maximum', 'deviation',
        'asked', 'captured', 'counted', 'stored', 'written', 'left', 'skip',
    }
)  # fmt: skip

# A word that, anywhere in a name, says the number has no unit: a count of
# what it names (``frames_summed``, ``scans_remaining``, ``images_given_up``),
# a binning factor (``binning_size``) or a percentile of pixel values.
ANYWHERE = Words({'frames', 'scans', 'images', 'steps', 'binning', 'percentile'})

# Named alone, a limit, or a slider's step or nudge, on a record whose name,
# or the key it is answered under, names the quantity (``FilterBounds.min``).
BARE = Words({'min', 'max', 'step', 'nudge'})

# A number no word can give its unit, each with why. Ruled 2026-12-06.
EXEMPT = {
    'NumberField.default': "the plugin's own number, whose unit its label says",
    'CameraAPI.black_level': "the camera's own units for its current pixel format",
    'CameraAPI.read_black_level': "the camera's own units for its current pixel format",
    'CameraAPI.set_black_level(level)': "the camera's own units for its current pixel format",
    'FrameRecord.black_level': "the camera's own units for its pixel format",
    'CameraLink.link_speed': 'in the unit its sibling link_speed_unit names, which varies by camera',
    'PositionOutOfRangeError.requested': 'in the unit its sibling unit names: um, mm or slot',
    'SizeSliderStops.reach': 'um, or pixels when the image has no scale',
    'CellCounts.total_object_intensity': 'pixels times percent of full scale',
    'FrameMeasures.focus_score': 'a focus score, in no unit',
    'AutoGainSettings.target_brightness': 'a fraction of full scale, judged by the auto_gain.target_fraction rule',
    'StepRecord.z_slice': "an index into the step's z-stack",
    'Operation.result(timeout)': "concurrent.futures.Future's signature, in seconds",
    'Operation.exception(timeout)': "concurrent.futures.Future's signature, in seconds",
    'ScopeSession.plugin_api_level': 'a version number',
    'MotorAxisDriver.chip_version': 'a version number',
}

# Names whose absence would mean the walk lost its way: a field, an
# argument and a read's answer, each a number.
NOT_VACUOUS = {'AxisLimits.max_um', 'MotionAPI.move_z(z_um)', 'CameraAPI.read_binning'}


def unitless(name: str) -> bool:
    """Whether *name* states neither a unit nor that it has none."""
    words = name.strip('_').lower().split('_')
    last = words[-1]
    if len(words) == 1 and last in BARE:
        return False
    if last in UNITS or last in UNITLESS or words[0] == 'num' or ANYWHERE & set(words):
        return False
    # A plural noun last counts what it names (``write_failures``); a word
    # ending ss, us or is is not one (``brightness``, ``focus``, ``axis``).
    plural = len(words) > 1 and last.endswith('s') and not last.endswith(('ss', 'us', 'is'))
    return not plural


def is_number(annotation: object) -> bool:
    """Whether *annotation* is ``int`` or ``float``, alone or with None."""
    text = wire_encoding.annotation_text(annotation)
    if not text:
        return False
    alternatives = {part.strip() for part in text.replace('typing.', '').split('|')}
    alternatives -= {'None'}
    return bool(alternatives) and alternatives <= {'int', 'float'}


@pytest.fixture(scope='module')
def published_items() -> list[Marked]:
    universe = declared_classes()
    sections = declared(marked_set(universe), universe, wire_encoding.project_aliases())
    owners = sections.classes + sections.modules + list(sections.outcome_owners.values())
    return [item for owner in owners for item in owner.items]


def _numbers(item: Marked) -> list[tuple[str, str]]:
    """``(where, name)`` for each number the item publishes: its field, its arguments, a read's answer."""
    where = f'{item.owner_name}.{item.member}'
    if item.field:
        annotation = wire_encoding.field_annotation(item.owner, item.member)
        return [(where, item.member)] if is_number(annotation) else []
    function = member_function(item.value)
    if function is None:
        return []
    signature = inspect.signature(function)
    numbers = [
        (f'{where}({p.name})', p.name)
        for p in signature.parameters.values()
        if p.name not in ('self', 'cls') and is_number(p.annotation)
    ]
    if reads_of(item.value) and is_number(signature.return_annotation):
        numbers.append((where, item.member))
    return numbers


def test_the_rule_reads_the_names_words():
    assert unitless('inter_packet_delay')
    assert unitless('period')
    assert unitless('target_brightness')
    assert not unitless('period_minutes')
    assert not unitless('exposure_ms')
    assert not unitless('frames_summed')
    assert not unitless('write_failures')
    assert not unitless('max')
    assert unitless('exposure_max')
    assert not unitless('percentile_99')
    assert not unitless('binning_size')
    assert unitless('best_focus')
    assert unitless('tilt_axis')


def test_every_published_number_names_its_unit(published_items):
    numbers = dict(pair for item in published_items for pair in _numbers(item))
    assert not NOT_VACUOUS - numbers.keys(), NOT_VACUOUS - numbers.keys()
    offenders = sorted(
        where for where, name in numbers.items() if unitless(name) and where not in EXEMPT
    )
    assert not offenders, (
        'A published number ends in its unit (exposure_ms), or in a word that '
        f'names none (frame_count); {len(offenders)} do not:\n  ' + '\n  '.join(offenders)
    )


def test_every_exemption_is_a_published_number_the_rule_fails(published_items):
    numbers = dict(pair for item in published_items for pair in _numbers(item))
    stale = sorted(where for where in EXEMPT if not unitless(numbers.get(where, 'exposure_ms')))
    assert not stale, f'Exempted, but no longer a published number without its unit: {stale}'
