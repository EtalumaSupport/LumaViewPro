# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""#655 regression: AG/AE exposure is capped per channel class.

Bug
---
The earlier #655 fix opened the AutoExposureTime upper bound to the
sensor's native max. Combined with the MinimizeGain profile (#551,
exposure-first), continuous AG/AE drove exposure toward the sensor
maximum on any dim scene -- washing out brightfield and making the
live auto-exposure loop hunt (the "both go to 1000 ms" + flicker
reports, which postdated and refuted that fix).

Fix
---
AG/AE gets its own per-channel-class exposure ceiling, separate from
the manual exposure-slider limits:
  transmitted (BF/PC/DF) = 50 ms, fluorescence = 200 ms,
  luminescence = 1000 ms.
The ceilings ship in settings['auto_gain']['max_exposure_ms'][<class>], set per
install there; AutoGainSettings.for_channel takes a layer's from that
map, and the ceiling is plumbed down to the driver, which
sets AutoExposureTimeUpperLimit to that cap (in microseconds, clamped
to the node's physical range) instead of the sensor max.

Test approach
-------------
Functional tests for the composition's ceiling. Behavioral tests for the pylon
driver (real _set_auto_exposure_time_bounds / auto_gain /
auto_gain_once on a bare PylonCamera via tests/camera_fakes.py), plus a
caller-cluster check that every AG-enable site forwards the cap.
Bench verification gates the actual stability claim (diag/issue-655).
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import threading
from unittest.mock import MagicMock


from tests.disk_fakes import PLENTY_MB, free_space_is
from tests.settings_fixtures import complete_settings
from tests.camera_fakes import bare_pylon_camera
from tests.stock_channels import LED0, LED1, LED2
from _lumascope.modules.lumascope_api.camera import AutoGainSettings, CameraAutoMode


REPO = pathlib.Path(__file__).resolve().parent.parent
PYLON_SRC = REPO / 'src/_lumascope/drivers' / 'pyloncamera.py'


# --------------------------------------------------------------------------
# Functional: the per-class ceiling the composition takes
# --------------------------------------------------------------------------


def test_the_shipped_ceilings_per_channel_class():
    """Transmitted 50 ms, fluorescence 200 ms, luminescence 1000 ms, from
    the shipped settings, the one store of the ceilings."""
    shipped = json.loads((REPO / 'data' / 'settings.json').read_text())['auto_gain']
    expected = {
        'BF': 50.0,
        'PC': 50.0,
        'DF': 50.0,
        LED0: 200.0,
        LED1: 200.0,
        LED2: 200.0,
        'Lumi': 1000.0,
    }
    for layer, cap in expected.items():
        assert AutoGainSettings.for_channel(layer, shipped).max_exposure_ms == cap, (
            f'{layer} AG/AE cap should ship at {cap} ms'
        )


def _stored_with_ceilings(ceilings):
    stored = complete_settings()['auto_gain']
    stored['max_exposure_ms'] = ceilings
    return stored


def test_each_layer_takes_its_class_from_the_map():
    """The composition answers each layer with its class's entry of the
    stored ceilings."""
    stored = _stored_with_ceilings(
        {'transmitted': 11.0, 'fluorescence': 123.0, 'luminescence': 456.0}
    )
    assert AutoGainSettings.for_channel('BF', stored).max_exposure_ms == 11.0
    assert AutoGainSettings.for_channel(LED2, stored).max_exposure_ms == 123.0
    assert AutoGainSettings.for_channel('Lumi', stored).max_exposure_ms == 456.0


def test_unknown_layer_takes_the_fluorescence_cap():
    stored = _stored_with_ceilings(
        {'transmitted': 11.0, 'fluorescence': 123.0, 'luminescence': 456.0}
    )
    assert AutoGainSettings.for_channel('Nonexistent', stored).max_exposure_ms == 123.0


# --------------------------------------------------------------------------
# Behavioral: pylon driver applies the cap (not the sensor max)
# --------------------------------------------------------------------------


def _bounded_camera(node_min=30.0, node_max=1_000_000.0, sensor_min=20.0):
    cam = bare_pylon_camera()
    cam.active.AutoExposureTimeLowerLimit.Min = sensor_min
    cam.active.AutoExposureTimeUpperLimit.Min = node_min
    cam.active.AutoExposureTimeUpperLimit.Max = node_max
    return cam


def test_old_sensor_max_bound_helper_is_gone():
    """The uncapped helper that opened bounds to the sensor max must be
    replaced -- its presence would mean the regression path still exists."""
    src = PYLON_SRC.read_text()
    assert '_open_auto_exposure_time_bounds_to_camera_max' not in src, (
        'The sensor-max AutoExposureTime bound helper must be removed; '
        'AG/AE exposure is now capped per channel class. (#655)'
    )


def test_bound_helper_converts_ms_cap_to_microseconds():
    """A 50 ms class cap must land on the camera as 50_000 us (Pylon
    AutoExposureTime nodes are in us), with the lower bound opened to
    the sensor minimum so AG can still drop exposure."""
    cam = _bounded_camera()
    cam._set_auto_exposure_time_bounds(max_exposure_ms=50.0)
    cam.active.AutoExposureTimeUpperLimit.SetValue.assert_called_once_with(50_000.0)
    cam.active.AutoExposureTimeLowerLimit.SetValue.assert_called_once_with(20.0)


def test_bound_helper_writes_the_ceiling_it_is_given():
    """The ceiling arrives resolved against the camera's range by the API
    (``CameraAPI._applied_ae_bounds_ms``); the driver writes it as given
    and does not clamp it to the node's range a second time."""
    cam = _bounded_camera(node_max=1_000_000.0)
    cam._set_auto_exposure_time_bounds(max_exposure_ms=2000.0)
    cam.active.AutoExposureTimeUpperLimit.SetValue.assert_called_once_with(2_000_000.0)


def test_bound_helper_opens_to_node_max_when_uncapped():
    """max_exposure_ms=None keeps the legacy open-to-node-max behavior
    for callers that do not supply a class ceiling."""
    cam = _bounded_camera(node_max=1_000_000.0)
    cam._set_auto_exposure_time_bounds(max_exposure_ms=None)
    cam.active.AutoExposureTimeUpperLimit.SetValue.assert_called_once_with(1_000_000.0)


def test_auto_gain_forwards_cap_to_bound_helper():
    """Both AG-arm entry points must pass the per-class cap down to the
    bound helper before enabling the auto loop."""
    for method_name, expected_mode in (('auto_gain', 'Continuous'), ('auto_gain_once', 'Once')):
        cam = bare_pylon_camera()
        cam.update_auto_gain_target_brightness = MagicMock()
        cam.update_auto_gain_min_max = MagicMock()
        cam._set_auto_exposure_time_bounds = MagicMock()
        getattr(cam, method_name)(state=True, ae_max_exposure_ms=123.0)
        cam._set_auto_exposure_time_bounds.assert_called_once_with(
            max_exposure_ms=123.0, min_exposure_ms=None
        )
        cam.active.GainAuto.SetValue.assert_called_once_with(expected_mode)
        cam.active.ExposureAuto.SetValue.assert_called_once_with(expected_mode)


# --------------------------------------------------------------------------
# Caller cluster: every AG-enable site forwards the per-class cap (Rule 16)
# --------------------------------------------------------------------------


def test_api_set_auto_gain_forwards_cap_from_settings_dict(sim_camera, monkeypatch):
    camera, cam = sim_camera
    recorded = {}
    orig_auto_gain = cam.auto_gain

    # a stand-in by design: the simulated camera takes the AE ceiling for
    # interface parity and keeps nothing of it (a Goal 5 gap), so the arm is
    # recorded at the driver's door and passed through.
    def recording_auto_gain(state, **kwargs):
        recorded.update(kwargs)
        return orig_auto_gain(state, **kwargs)

    monkeypatch.setattr(cam, 'auto_gain', recording_auto_gain)
    camera.set_auto_gain(
        CameraAutoMode.CONTINUOUS,
        AutoGainSettings(
            target_brightness=0.5, min_gain_db=0.0, max_gain_db=24.0, max_exposure_ms=800.0
        ),
    )
    assert recorded.get('ae_max_exposure_ms') == 800.0, (
        "camera.set_auto_gain must forward the settings' max_exposure_ms "
        f'to the driver as the AE cap (#655); driver saw {recorded}'
    )


def test_protocol_caller_injects_per_class_cap():
    """The AG arm tick must write the step's class's cap, from the stored
    block the run carries, into the settings the apply carries. (#655)"""
    from tests.protocol_drives import protocol_step, scan_ready_runner

    runner = scan_ready_runner(protocol_step(Auto_Gain=True))
    runner._auto_gain['max_exposure_ms']['transmitted'] = 456.0
    runner._step_executor.scan_iterate()
    applies = runner._scope.camera.apply.call_args_list
    assert applies, 'the AG step must make the apply'
    assert applies[0].kwargs['auto_gain_settings'].max_exposure_ms == 456.0, (
        "the step's channel-class cap must reach the AG apply. (#655)"
    )


def test_a_run_arms_the_camera_at_the_ceiling_the_settings_hold(tmp_path, monkeypatch):
    """A run reads the ceilings from its session's settings at prepare,
    and a fluorescence step with auto-gain arms the camera at that class's
    ceiling: the whole chain, settings to driver, on the simulated scope.
    No caller hands the map in, so none can leave it out."""
    from _lumascope.modules.run_events import RunEvents
    from _lumascope.modules.scope_session import ScopeSession
    from tests.protocol_drives import wait_until_not_running
    from tests.scope_fakes import home_sim_scope
    from tests.settings_fixtures import complete_settings
    from tests.test_a_run_needs_every_axis_position import COMPLETION_TIMEOUT
    from tests.test_run_refusal_contract import _build_real_protocol, _make_single_step_protocol

    step = dict(_make_single_step_protocol(color=LED0).step_row(0))
    step['Auto_Gain'] = True
    session = ScopeSession.create(
        complete_settings(
            live_folder=str(tmp_path),
            objective_id='10x Oly',
            ag_ae_max_exposure_ms={
                'transmitted': 50.0,
                'fluorescence': 123.0,
                'luminescence': 1000.0,
            },
        ),
        simulate=True,
    )
    try:
        home_sim_scope(session.scope)
        camera = session.scope.imaging._driver
        armed = []
        real_auto_gain = camera.auto_gain

        # a stand-in by design: the simulated camera takes the AE ceiling
        # for interface parity and keeps nothing of it (a Goal 5 gap), so
        # the arm is recorded at the driver's door and passed through.
        def record_auto_gain(state, **kwargs):
            if state:
                armed.append(kwargs.get('ae_max_exposure_ms'))
            return real_auto_gain(state, **kwargs)

        monkeypatch.setattr(camera, 'auto_gain', record_auto_gain)
        done = threading.Event()
        started = session.protocol_runner.start_single_scan(
            protocol=_build_real_protocol([dict(step)]),
            parent_dir=str(tmp_path),
            events=RunEvents(run_ended=lambda *_ended: done.set()),
        )
        assert done.wait(timeout=COMPLETION_TIMEOUT), 'the run did not end'
        settled = started.result(timeout=COMPLETION_TIMEOUT)
        assert (settled.status, settled.reason) == ('completed', 'completed')
        assert wait_until_not_running(session)
        assert armed and set(armed) == {123.0}, f'the camera was armed at {armed}'
    finally:
        session.shutdown()


def test_protocol_arm_resolves_the_cap_from_the_run():
    """The AG arm tick must resolve the ceiling from the map the run
    carries -- no monkeypatched resolver here, so this is the whole chain:
    a fluorescence step on a run whose override map says 123 ms arms at
    123 ms, not at the 200 ms fluorescence default. (#655)"""
    from tests.protocol_drives import protocol_step, scan_ready_runner

    runner = scan_ready_runner(protocol_step(Auto_Gain=True, channel=LED0))
    runner._auto_gain['max_exposure_ms']['fluorescence'] = 123.0
    runner._step_executor.scan_iterate()
    applies = runner._scope.camera.apply.call_args_list
    assert applies, 'the AG step must make the apply'
    assert applies[0].kwargs['auto_gain_settings'].max_exposure_ms == 123.0, (
        "the run's per-install fluorescence ceiling must reach the AG apply. (#655)"
    )


def _video_step_autogain_call(scope, tmp_path, monkeypatch, autogain_settings):
    """Drive a protocol video step with auto-gain on and return the
    auto_gain_once kwargs the camera received at the first-frame re-arm."""
    import _lumascope.modules.protocol_recording as protocol_recording
    from tests.video_step_drives import ElapsedClock, video_step_on

    free_space_is(monkeypatch, PLENTY_MB)
    # The first frame written ends the 1 s recording.
    elapsed = ElapsedClock()
    monkeypatch.setattr(protocol_recording, 'write_frame', elapsed.pass_duration)

    camera = scope._camera_driver
    rearms = []
    real_auto_gain_once = camera.auto_gain_once

    # a stand-in by design: the simulated camera takes the AE ceiling for
    # interface parity and keeps nothing of it (a Goal 5 gap), so the
    # re-arm is recorded at the driver's door and passed through.
    def record_auto_gain_once(*args, **kwargs):
        rearms.append(kwargs)
        return real_auto_gain_once(*args, **kwargs)

    monkeypatch.setattr(camera, 'auto_gain_once', record_auto_gain_once)
    recorder = video_step_on(
        scope,
        tmp_path,
        step={'Auto_Gain': True, 'channel': 'BF'},
        autogain_settings=autogain_settings,
        elapsed_clock=elapsed,
    )
    assert recorder.run_blocking() == protocol_recording.COMPLETED
    assert recorder.wait_until_finished(timeout=10.0), 'the finish never ended'
    assert rearms, 'the first-frame AG re-arm must fire'
    return rearms[0]


def test_video_capture_rearm_forwards_cap(sim_scope, tmp_path, monkeypatch):
    kwargs = _video_step_autogain_call(
        sim_scope,
        tmp_path,
        monkeypatch,
        AutoGainSettings(
            target_brightness=0.5, min_gain_db=0.0, max_gain_db=24.0, max_exposure_ms=777.0
        ),
    )
    assert kwargs.get('ae_max_exposure_ms') == 777.0, (
        f'video first-frame AG re-arm must forward the cap (#655); got {kwargs}'
    )


def test_video_capture_rearm_tolerates_missing_cap(sim_scope, tmp_path, monkeypatch):
    kwargs = _video_step_autogain_call(
        sim_scope,
        tmp_path,
        monkeypatch,
        AutoGainSettings(target_brightness=0.5, min_gain_db=0.0, max_gain_db=24.0),
    )
    assert kwargs.get('ae_max_exposure_ms') is None, (
        'an install without a per-class cap must re-arm uncapped, not raise'
    )


# --------------------------------------------------------------------------
# The ceiling the camera runs under is resolved against its range at the API
# --------------------------------------------------------------------------

_AG_UNDER_A_CEILING = AutoGainSettings(
    target_brightness=0.5,
    min_gain_db=0.0,
    max_gain_db=24.0,
    max_exposure_ms=800.0,
)


def _recording(monkeypatch, cam, member):
    # a stand-in by design: the simulated camera takes the AE ceiling for
    # interface parity and keeps nothing of it (a Goal 5 gap), so the bound
    # is recorded at the driver's door and passed through.
    recorded = {}
    original = getattr(cam, member)

    def record(*args, **kwargs):
        recorded.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(cam, member, record)
    return recorded


def test_a_stored_ceiling_above_the_camera_runs_at_its_maximum(sim_scope, monkeypatch):
    """A stored ceiling the camera cannot reach is kept, and the arm, the
    frame-time bound, the lock and the one-shot all run at the camera's
    maximum: one resolved ceiling, never the raw store."""
    from tests.camera_fakes import grab_a_frame_made_after_now
    from tests.scope_fakes import set_camera_limits

    set_camera_limits(monkeypatch, sim_scope, max_exposure_ms=300.0)
    camera, cam = sim_scope.camera, sim_scope._camera_driver
    armed = _recording(monkeypatch, cam, 'auto_gain')
    once = _recording(monkeypatch, cam, 'auto_gain_once')

    camera.set_auto_gain(CameraAutoMode.CONTINUOUS, _AG_UNDER_A_CEILING)
    assert armed.get('ae_max_exposure_ms') == 300.0, armed
    assert camera.longest_exposure_ms == 300.0
    grab_a_frame_made_after_now(cam)
    assert camera.lock_auto_gain().max_exposure_ms == 300.0

    camera.auto_gain_once(
        AutoGainSettings(
            target_brightness=0.5, min_gain_db=0.0, max_gain_db=24.0, max_exposure_ms=800.0
        )
    )
    assert once.get('ae_max_exposure_ms') == 300.0, once


def test_a_stored_ceiling_below_the_camera_floor_arms_at_the_floor(sim_scope):
    """The exposure brought inside the loop's range before an arm is the
    camera's floor when the stored ceiling sits under it, never a value
    the camera cannot take."""
    camera = sim_scope.camera
    floor_ms = sim_scope.camera.setting_limits.min_exposure_ms
    assert floor_ms is not None and floor_ms > 0.005, 'the test needs a camera with a floor'
    camera.set_exposure_ms(10.0)
    camera.set_auto_gain(
        CameraAutoMode.CONTINUOUS, dataclasses.replace(_AG_UNDER_A_CEILING, max_exposure_ms=0.005)
    )
    assert camera.exposure_ms == floor_ms
