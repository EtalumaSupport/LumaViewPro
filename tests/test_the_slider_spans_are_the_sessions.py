# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Where a channel's manual sliders start and stop, their steps and how far a press moves them, are the session's answer, and only a hint.

``ScopeSession.channel_sliders`` answers each channel's exposure, gain,
illumination and video duration slider span, with the connected part's
range, the channel's manual ceiling and its usable exposure floor already
combined, so the GUI shows the answer and computes nothing, and an SDK
caller reads the same numbers. None is a bound: a typed value above a
maximum is still accepted, up to what the camera or the LED board can be
asked for. With no part to bound a slider the end is None, never a
stand-in.
"""

from __future__ import annotations

import dataclasses

import pytest

from _lumascope.modules.exceptions import ArgumentRefusedError
from _lumascope.drivers.fx2driver import column_size_for, exposure_s
from _lumascope.modules import config_helpers
from _lumascope.modules.channel_record import SliderSpan
from _lumascope.modules.lumascope_api.camera import CameraSettingLimits
from tests.stock_channels import LED0
from tests.test_a_camera_command_with_no_camera_is_refused import _camera_less
from tests.test_a_command_for_absent_motion_hardware_is_refused import (
    make_session,  # noqa: F401 -- the fixture this file's tests take
)


def test_each_maximum_is_the_parts_cap_narrowed_to_the_layers_ceiling(make_session):
    session = make_session('LS850')
    caps = session.scope.capabilities
    camera_ms, board_ma = session.scope.camera.setting_limits.max_exposure_ms, caps.max_led_ma
    # The ceilings (scopes.json) sit under the simulated parts' caps for BF
    # and above them for fluorescence; luminescence has none and no LED.
    assert (camera_ms, board_ma) == (1000.0, 1000)

    gain_db = session.scope.camera.setting_limits.max_gain_db
    assert gain_db == 48.0

    tops = [
        (sliders.exposure_ms.max, sliders.illumination_ma.max, sliders.gain_db.max)
        for sliders in map(session.channel_sliders, ('BF', LED0, 'Lumi'))
    ]
    assert tops == [
        (50.0, 50, gain_db),
        (camera_ms, board_ma, gain_db),
        (camera_ms, None, gain_db),
    ]


def test_with_no_camera_the_camera_ends_are_none(make_session, monkeypatch):
    session = _camera_less(make_session, 'LS850')

    sliders = session.channel_sliders('BF')
    assert sliders.exposure_ms == SliderSpan(None, None, 0.01, 1.0)
    assert sliders.gain_db == SliderSpan(None, None, 0.1, 0.1)
    assert sliders.illumination_ma.max == 50


def test_with_no_led_board_every_illumination_maximum_is_none(make_session, monkeypatch):
    session = make_session('LS850')
    # The capabilities of a scope that came up without its board, as
    # test_an_led_command_for_absent_hardware_is_refused builds them: the
    # simulator cannot bring a session up with its LED board absent.
    monkeypatch.setattr(
        session.scope,
        'capabilities',
        dataclasses.replace(session.scope.capabilities, max_led_ma=None, led_addresses=None),
    )

    assert session.channel_sliders('BF').illumination_ma.max is None
    assert session.channel_sliders(LED0).illumination_ma.max is None
    assert session.channel_sliders('BF').exposure_ms.max == 50.0


@pytest.mark.slow
def test_a_channel_with_no_led_on_this_scope_has_no_illumination_maximum(make_session):
    # The LS560's unit carries no Ex405 LED; its board is present.
    session = make_session('LS560')
    assert session.scope.channel_identity.find(LED0) is None

    assert session.channel_sliders(LED0).illumination_ma.max is None


def test_an_unknown_channel_is_refused(make_session):
    with pytest.raises(ArgumentRefusedError) as refused:
        make_session('LS850').channel_sliders('Ex999')
    assert refused.value.reason == 'channel_unknown'


def test_a_typed_exposure_above_the_slider_maximum_is_accepted(make_session):
    session = make_session('LS850')
    slider_max = session.channel_sliders('BF').exposure_ms.max

    session.scope.camera.set_exposure_ms(slider_max * 4)

    assert session.scope.camera.read_exposure_ms() == pytest.approx(slider_max * 4)


def test_the_exposure_floor_is_the_channels_usable_floor_on_its_step(make_session):
    session = make_session('LS850')
    assert session.scope.camera.setting_limits.min_exposure_ms < 0.1

    assert session.channel_sliders('BF').exposure_ms.min == 0.1
    assert session.channel_sliders('BF').exposure_ms.step == 0.01
    assert session.channel_sliders(LED0).exposure_ms.min == 1.0
    assert session.channel_sliders(LED0).exposure_ms.step == 1.0
    assert session.channel_sliders('Lumi').exposure_ms.min == 1.0


def test_a_press_moves_the_exposure_a_millisecond_on_either_grid(make_session):
    # Transmitted light's grid is 0.01 ms, fine enough to set an exposure
    # under 1 ms, and a press on it must still move a whole millisecond.
    session = make_session('LS850')

    presses = [
        (sliders.exposure_ms.step, sliders.exposure_ms.nudge)
        for sliders in map(session.channel_sliders, ('BF', LED0))
    ]
    assert presses == [(0.01, 1.0), (1.0, 1.0)]


def test_a_camera_floor_off_the_grid_is_rounded_up_onto_it():
    # The FX2's shortest exposure at 1900 wide is one shutter row, 0.1028 ms:
    # above transmitted light's 0.1 ms floor and off the 0.01 ms grid.
    camera_ms = exposure_s(1, column_size_for(1900)) * 1000.0
    assert 0.1 < camera_ms < 0.11
    limits = CameraSettingLimits(
        min_gain_db=0.0,
        max_gain_db=24.0,
        max_analog_gain_db=24.0,
        min_exposure_ms=camera_ms,
        max_exposure_ms=1000.0,
    )

    sliders = config_helpers.channel_sliders('BF', camera_limits=limits, illumination_cap_ma=500)

    assert sliders.exposure_ms.min == 0.11


def test_the_gain_span_is_the_cameras_range(make_session):
    session = make_session('LS850')
    limits = session.scope.camera.setting_limits

    assert session.channel_sliders('BF').gain_db == SliderSpan(
        limits.min_gain_db, limits.max_gain_db, 0.1, 0.1
    )


def test_the_video_duration_is_on_tenths_of_a_second_and_a_press_moves_a_second(make_session):
    session = _camera_less(make_session, 'LS850')

    assert session.channel_sliders('BF').video_duration_s == SliderSpan(0.1, 60.0, 0.1, 1.0)
