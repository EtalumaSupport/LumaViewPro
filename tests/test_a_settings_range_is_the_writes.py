# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``ScopeSession.setting_range(path)`` answers what the write takes, so a control drawn from it agrees with the write.

Its ``limits`` are the ends the write takes and the ``limits`` its refusal
names; each of its ``choices`` is taken by the write, and for a closed set
nothing off them is. A path that names no setting, or a block, is refused.
"""

import pytest

from _lumascope.modules import settings_paths
from _lumascope.modules.exceptions import ArgumentRefusedError, SettingRefusedError
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings, shipped_template


@pytest.fixture(scope='module')
def session(tmp_path_factory):
    s = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path_factory.mktemp('live'))), simulate=True
    )
    yield s
    s.shutdown()


def _refusal(template: dict, path: str, value: object) -> SettingRefusedError | None:
    try:
        settings_paths.check_value(template, path, value)
    except SettingRefusedError as refused:
        return refused
    return None


def test_every_settings_range_is_what_its_write_takes(session):
    template = shipped_template()
    wrong, ranged, offered = [], 0, 0
    for path, _shipped in settings_paths._leaf_paths(template):
        answer = session.setting_range(path)
        if answer.limits is not None:
            ranged += 1
            low, high = answer.limits.min, answer.limits.max
            for end in (low, high):
                if _refusal(template, path, end) is not None:
                    wrong.append(f'{path}: its end {end} is refused')
            for past in (low - 1, high + 1):
                refused = _refusal(template, path, past)
                if refused is None or refused.limits != answer.limits:
                    wrong.append(
                        f'{path}: {past} is {refused!r}, not refused naming {answer.limits}'
                    )
        if answer.choices is not None:
            offered += 1
            for choice in answer.choices:
                if _refusal(template, path, choice) is not None:
                    wrong.append(f'{path}: its choice {choice!r} is refused')
    # The walk reached the ranged and offered settings the window draws.
    assert ranged >= 5 and offered >= 4, (ranged, offered)
    assert not wrong, '\n'.join(wrong)


def test_a_closed_sets_choices_are_all_it_takes(session):
    template = shipped_template()
    choices = session.setting_range('image_output_format.live').choices
    assert choices == ('TIFF', 'OME-TIFF', 'JPG')
    refused = _refusal(template, 'image_output_format.live', 'OME-TIFF Hyperstack')
    assert refused is not None and refused.reason == 'not_offered'


def test_a_number_offers_choices_inside_its_range_and_takes_others(session):
    template = shipped_template()
    answer = session.setting_range('tiling_overlap_pct')
    assert answer.choices == (0.0, 10.0, 15.0, 20.0)
    assert (answer.limits.min, answer.limits.max) == (0.0, 50.0)
    assert _refusal(template, 'tiling_overlap_pct', 25.0) is None


def test_a_channel_setting_answers_its_range(session):
    answer = session.setting_range('Lumi.composite_brightness_threshold_pct')
    assert (answer.limits.min, answer.limits.max) == (0, 100)


@pytest.mark.parametrize('path', ['no_such_setting', 'video'])
def test_a_path_that_names_no_setting_or_a_block_is_refused(session, path):
    with pytest.raises(ArgumentRefusedError) as refused:
        session.setting_range(path)
    assert refused.value.reason == 'not_a_setting'
