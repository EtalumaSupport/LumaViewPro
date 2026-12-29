# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A value set at the hardware's limit is told by the names the window shows.

The notice is read by a person at the window, who sees a drawer titled
``'405 nm Excitation'`` and never the stored key ``Ex405`` or a setting's key
``gain_db``. The notice's ``clamped`` list is a program's, and keeps both keys
and the numbers as they were asked and set.
"""

from __future__ import annotations

from _lumascope.modules.exceptions import ValueClampedNotice
from tests.stock_channels import LED0
from tests.test_adding_a_step_is_an_api_capability import session  # noqa: F401 -- pytest fixture

FLUORESCENCE = 'Ex405'


def _told(center_posts):
    return [post.detail for post in center_posts if post.reason == ValueClampedNotice.reason]


def test_a_channels_gain_is_told_by_its_drawers_title_with_its_unit(session, center_posts):
    session.set_channel_settings(FLUORESCENCE, gain_db=2532.0)

    (told,) = _told(center_posts)
    assert '405 nm Excitation: gain 2532 dB was set to ' in told
    assert told.endswith(' dB.')


def test_the_notices_list_keeps_the_keys_and_the_numbers(session):
    clamped = [(FLUORESCENCE, 'gain_db', 2532.0, 48.0)]

    notice = ValueClampedNotice(clamped, session.scope.channel_identity)

    assert notice.clamped == [(FLUORESCENCE, 'gain_db', 2532.0, 48.0)]


def test_no_setting_a_write_clamps_is_told_by_its_key(session, center_posts):
    camera = session.scope.camera
    limits = camera.setting_limits
    board_max = session.scope.capabilities.max_led_ma

    session.set_channel_settings(
        LED0,
        gain_db=limits.max_gain_db + 1,
        exposure_ms=limits.max_exposure_ms * 2,
        illumination_ma=board_max + 1,
        frames_summed=150,
    )
    session.set_channel_stimulation(FLUORESCENCE, stim_illumination_ma=board_max + 1)
    camera.set_black_level(100000.0)
    camera.set_frame_size(99998, 99998)

    told = _told(center_posts)
    assert len(told) == 4
    assert [words for words in told if '_' in words] == []
