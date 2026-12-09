# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An auto-gain arm runs under its channel class's target, profile and bounds (#876).

A sparse fluorescence field reaches a bright mean only with its bright
objects clipped, so each kind of light has its own target, stored under
``auto_gain.target_fraction``.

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
from tests.settings_fixtures import complete_settings
from tests.stock_channels import LED0

_RAW = AutoGainSettings(target_brightness=0.3, min_gain_db=0.0, max_gain_db=20.0)


def test_a_channel_arm_takes_its_class_target_bounds_and_profile_and_a_raw_arm_keeps_minimize_gain():
    """From the shipped block: transmitted aims at 0.3, fluorescence at 0.1,
    luminescence at 0.3, each with its own ceiling, floor and profile."""
    assert _RAW.profile is AutoGainProfile.MINIMIZE_GAIN
    stored = complete_settings()['auto_gain']
    arms = {
        channel: AutoGainSettings.for_channel(channel, stored) for channel in ('BF', LED0, 'Lumi')
    }
    composed = {
        channel: (arm.target_brightness, arm.max_exposure_ms, arm.min_exposure_ms, arm.profile)
        for channel, arm in arms.items()
    }
    assert composed == {
        'BF': (0.3, 50.0, 0.1, AutoGainProfile.MINIMIZE_GAIN),
        LED0: (0.1, 200.0, 1.0, AutoGainProfile.MINIMIZE_EXPOSURE),
        'Lumi': (0.3, 1000.0, 1.0, AutoGainProfile.MINIMIZE_EXPOSURE),
    }
    assert {(arm.min_gain_db, arm.max_gain_db) for arm in arms.values()} == {(0.0, 20.0)}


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


def _arms_recorded(camera, monkeypatch):
    """The target of every arm the simulated driver is asked for, in order.

    A stand-in by design: the simulated camera's loop settles the same at
    every target and states none (a Goal 5 gap), so the arm is recorded at
    the driver's door and passed through.
    """
    targets = []
    real_auto_gain = camera.auto_gain

    def record_auto_gain(state, **kwargs):
        if state:
            targets.append(kwargs['target_brightness'])
        return real_auto_gain(state, **kwargs)

    monkeypatch.setattr(camera, 'auto_gain', record_auto_gain)
    return targets


def test_a_run_arms_each_step_at_its_own_kinds_target(tmp_path, monkeypatch):
    """One run, a brightfield then a fluorescence auto-gain step: the camera
    is armed at 0.3, then at 0.1, from the block the run was prepared with."""
    import threading

    from _lumascope.modules.run_events import RunEvents
    from _lumascope.modules.scope_session import ScopeSession
    from tests.protocol_drives import wait_until_not_running
    from tests.scope_fakes import home_sim_scope
    from tests.test_a_run_needs_every_axis_position import COMPLETION_TIMEOUT
    from tests.test_run_refusal_contract import _build_real_protocol, _make_single_step_protocol

    steps = []
    for name, channel in (('A1_bf', 'BF'), ('A1_blue', LED0)):
        step = dict(_make_single_step_protocol(color=channel).step_row(0))
        step.update(Name=name, Auto_Gain=True)
        steps.append(step)
    session = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path), objective_id='10x Oly'), simulate=True
    )
    try:
        home_sim_scope(session.scope)
        targets = _arms_recorded(session.scope.imaging._driver, monkeypatch)
        done = threading.Event()
        started = session.protocol_runner.start_single_scan(
            protocol=_build_real_protocol(steps),
            parent_dir=str(tmp_path),
            events=RunEvents(run_ended=lambda *_ended: done.set()),
        )
        assert done.wait(timeout=COMPLETION_TIMEOUT), 'the run did not end'
        settled = started.result(timeout=COMPLETION_TIMEOUT)
        assert (settled.status, settled.reason) == ('completed', 'completed')
        assert wait_until_not_running(session)
        assert targets == [0.3, 0.1], f'the camera was armed at {targets}'
    finally:
        session.shutdown()


def test_a_target_written_while_its_channel_is_shown_on_auto_gain_rearms_the_camera_at_it(
    sim_session, monkeypatch
):
    sim_session.show_channel(LED0)
    sim_session.set_channel_settings(LED0, auto_gain=True)
    targets = _arms_recorded(sim_session.scope.imaging._driver, monkeypatch)

    sim_session.set_setting('auto_gain.target_fraction.fluorescence', 0.2)

    assert targets[-1:] == [0.2], f'the camera was armed at {targets}'


@pytest.mark.parametrize('sim_session', [{'objective_id': '10x Oly'}], indirect=True)
def test_a_target_written_after_a_run_is_prepared_does_not_reach_the_run(sim_session, tmp_path):
    """The run arms from the copy of the block it read at prepare, so a
    settings write before or during the run cannot change its steps."""
    from _lumascope.modules.image_mode import ImageCaptureConfig
    from _lumascope.modules.protocol_state_machine import SequencedCaptureRunMode
    from tests.scope_fakes import home_sim_scope
    from tests.test_run_refusal_contract import _make_single_step_protocol

    home_sim_scope(sim_session.scope)
    plan = sim_session._sequenced_capture_runner.prepare(
        protocol=_make_single_step_protocol(color=LED0),
        run_mode=SequencedCaptureRunMode.SINGLE_SCAN,
        image_capture_config=ImageCaptureConfig.from_image_mode('8bit'),
        parent_dir=tmp_path,
        max_scans=1,
    )

    sim_session.set_setting('auto_gain.target_fraction.fluorescence', 0.2)

    assert plan.auto_gain['target_fraction']['fluorescence'] == 0.1
