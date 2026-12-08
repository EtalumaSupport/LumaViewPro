# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An auto-gain arm runs under its channel class's profile and bounds (#876).

Emitted light bleaches, so a fluorescence or luminescence arm moves gain
first (``MinimizeExposureTime``) with the class floor as the loop's lower
exposure bound; transmitted light keeps exposure first (``MinimizeGain``)
down to the sensor's shortest. The profile is the arm's, written on every
arm, and nothing else chooses one.
"""

from __future__ import annotations

import pytest
from _lumascope.drivers.camera import AutoGainProfile
from _lumascope.modules.exceptions import SettingRefusedError
from _lumascope.modules.lumascope_api.camera import AutoGainSettings
from tests.camera_fakes import auto_roi_pylon_camera
from tests.stock_channels import LED0

_RAW = AutoGainSettings(target_brightness=0.3, min_gain_db=0.0, max_gain_db=20.0)
_CEILINGS = {'transmitted': 50.0, 'fluorescence': 200.0, 'luminescence': 1000.0}


def test_a_channel_arm_takes_its_class_profile_and_a_raw_arm_keeps_minimize_gain():
    assert _RAW.profile is AutoGainProfile.MINIMIZE_GAIN
    profiles = {
        channel: _RAW.for_channel(channel, _CEILINGS).profile for channel in ('BF', LED0, 'Lumi')
    }
    assert profiles == {
        'BF': AutoGainProfile.MINIMIZE_GAIN,
        LED0: AutoGainProfile.MINIMIZE_EXPOSURE,
        'Lumi': AutoGainProfile.MINIMIZE_EXPOSURE,
    }


def _written(cam, node):
    return [value for name, value in cam.active.calls if name == node]


def test_a_fluorescence_arm_writes_gain_first_and_its_floor_as_the_lower_bound():
    """The fake holds an earlier arm's 0.5 ms ceiling, under the 1 ms floor:
    written lower first, the floor would be refused as above the upper."""
    cam = auto_roi_pylon_camera()
    cam.auto_gain(
        True,
        target_brightness=0.3,
        min_gain_db=0.0,
        max_gain_db=20.0,
        ae_max_exposure_ms=200.0,
        ae_min_exposure_ms=1.0,
        profile=AutoGainProfile.MINIMIZE_EXPOSURE,
    )
    assert _written(cam, 'AutoFunctionProfile') == ['MinimizeExposureTime']
    exposure_limits = [
        (name, value) for name, value in cam.active.calls if name.startswith('AutoExposureTime')
    ]
    assert exposure_limits == [
        ('AutoExposureTimeUpperLimit', 200_000.0),
        ('AutoExposureTimeLowerLimit', 1000.0),
    ]
    assert _written(cam, 'GainAuto') == ['Continuous']


def test_a_brightfield_arm_writes_exposure_first_down_to_the_sensor_minimum():
    cam = auto_roi_pylon_camera()
    cam.auto_gain(
        True,
        target_brightness=0.3,
        min_gain_db=0.0,
        max_gain_db=20.0,
        ae_max_exposure_ms=50.0,
        profile=AutoGainProfile.MINIMIZE_GAIN,
    )
    assert _written(cam, 'AutoFunctionProfile') == ['MinimizeGain']
    assert _written(cam, 'AutoExposureTimeLowerLimit') == [20.0]
    assert _written(cam, 'AutoExposureTimeUpperLimit') == [50_000.0]


def test_an_exposure_under_the_floor_is_raised_to_it_before_a_fluorescence_arm(sim_session):
    """Left at 0.5 ms the camera would find the gain for 0.5 ms while
    leaving auto-gain stores 1 ms with it: twice over target."""
    sim_session.set_channel_settings(LED0, exposure_ms=0.5)
    sim_session.show_channel(LED0)
    sim_session.set_channel_settings(LED0, auto_gain=True)

    assert sim_session.scope.camera.exposure_ms == pytest.approx(1.0)


def test_a_ceiling_under_its_class_floor_is_refused(sim_session):
    with pytest.raises(SettingRefusedError) as refused:
        sim_session.set_setting('auto_gain.max_exposure_ms.fluorescence', 0.5)
    assert refused.value.reason == 'out_of_range'
    assert refused.value.takes == 'at least 1.0'
