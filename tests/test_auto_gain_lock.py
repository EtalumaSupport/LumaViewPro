# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A capture under a continuous auto-gain arm locks the achieved values and
proves them through the evidence gate.

Bug shape: arming continuous auto-gain records nothing for the gate, so the
manual exposure target set just before the arm stays recorded while the
camera's auto-exposure moves the real exposure. Every gated capture then
compares the frame's chunk exposure against the stale target and rejects
it; in a protocol three rejections abort the run. The fix locks the arm
inside the capture: disarm, take the achieved exposure and gain from the
last frame's chunks, write them back through the ordinary setters (which
re-target the gate), capture through the UNCHANGED gate, classify the
outcome against the layer class's usable range, and re-arm afterwards when
the arm was a live-view arm.

Only the camera driver is a double (a SimulatedCamera with per-frame chunks
and a modelled auto-exposure). CameraAPI, ImagingAPI, FrameValidity, the
drain loop and the chunk gate are the production objects.
"""

from __future__ import annotations

import ast
import logging
import threading
from unittest.mock import patch

import pytest
import _lumascope.modules.config_helpers as config_helpers
from _lumascope.lib.log_helpers import VERBOSE
from _lumascope.drivers.exceptions import CameraReadFailedError
from _lumascope.modules.exceptions import (
    CaptureFailedError,
    ExposureAtMaximumNotice,
    ExposureAtMinimumNotice,
)
from _lumascope.drivers.camera import AutoGainProfile, ImageHandlerBase
from _lumascope.drivers.simulated_camera import SimulatedCamera
from _lumascope.modules.lumascope_api import Lumascope
from _lumascope.modules.frame_validity import FrameValidity
from _lumascope.modules.lumascope_api.camera import (
    AutoGainConvergence,
    AutoGainSettings,
    CameraAPI,
)
from _lumascope.modules.lumascope_api.frame_record import SettingSource
from _lumascope.modules.lumascope_api.imaging import ImagingAPI
from _lumascope.modules.notification_center import OutcomeKind
from tests import ast_seams
from tests.camera_fakes import grab_a_frame_made_after_now
from tests.scope_fakes import (
    bind_settings_like_a_session,
    give_camera_and_imaging,
    give_camera_capabilities,
    give_stub_lanes,
)
from tests.stock_channels import LED0, LED2

AG_SETTINGS_FLUORESCENCE = AutoGainSettings(
    target_brightness=0.5,
    min_gain_db=0.0,
    max_gain_db=20.0,
    max_exposure_ms=200.0,
    min_exposure_ms=1.0,
)
AG_SETTINGS_TRANSMITTED = AutoGainSettings(
    target_brightness=0.5,
    min_gain_db=0.0,
    max_gain_db=20.0,
    max_exposure_ms=50.0,
    min_exposure_ms=0.1,
)


class _ChunkHandler(ImageHandlerBase):
    """The simulator's own frame handler, stamping each stored frame with the
    exposure (us) and gain (dB) the camera holds when it is stored, as a
    Basler's chunks do, beside the simulator's own frame counter and
    exposure start; a camera with ``chunks_absent`` stamps no exposure or
    gain. Everything else (the frame count frame validity reads, the record)
    is the real handler's."""

    def __init__(self, cam):
        super().__init__()
        self._cam = cam

    def _store_frame(self, image, chunks=None, **kwargs):
        chunks = {k: v for k, v in (chunks or {}).items() if k not in ('ExposureTime', 'Gain')}
        if not self._cam.chunks_absent:
            chunks.update(ExposureTime=self._cam._exposure_us, Gain=self._cam._gain)
        return super()._store_frame(image, chunks, **kwargs)


class _ChunkAeSim(SimulatedCamera):
    """SimulatedCamera + per-frame chunks + a modelled continuous auto-exposure.

    On auto_gain(True, ..., ae_max_exposure_ms=c) the auto loop lands the
    exposure on clamp(ae_lands_on_ms, camera_floor_ms, c): the value the
    camera picks is deliberately NOT the value the caller last requested.
    The gain lands where the simulator's loop puts it for that exposure,
    or on ``gain_lands_on_db`` when given: the gain a field's brightness
    drives the loop to, which the simulator has no brightness to reach.
    """

    def __init__(
        self,
        ae_lands_on_ms: float,
        camera_floor_ms: float = 0.03,
        gain_lands_on_db: float | None = None,
    ):
        super().__init__()
        self.ae_lands_on_ms = ae_lands_on_ms
        self.gain_lands_on_db = gain_lands_on_db
        self.camera_floor_ms = camera_floor_ms
        self.chunks_absent = False
        self.fail_readback = False
        self.cam_image_handler = _ChunkHandler(self)
        self.profile.has_auto_gain = True

    def auto_gain(self, state=True, **arm):
        with self._lock:
            super().auto_gain(state, **arm)
            if state:
                ceiling = arm.get('ae_max_exposure_ms')
                ceiling = 1e9 if ceiling is None else ceiling
                landed = min(max(self.ae_lands_on_ms, self.camera_floor_ms), ceiling)
                self._exposure_us = landed * 1000.0
                self._gain = (
                    self.gain_lands_on_db
                    if self.gain_lands_on_db is not None
                    else self._gain_spent_at_the_exposure_held()
                )

    def _step_auto_loop(self, exposure, finished_ns):
        """The loop has landed where the test put it, and holds there."""

    def _gain_spent_at_the_exposure_held(self) -> float:
        """The gain the running loop holds beside the exposure held: its
        upper bound where its profile has spent the exposure, else its lower."""
        loop = self._auto_loop
        shortest, longest = loop.exposure_us
        if loop.profile == AutoGainProfile.MINIMIZE_EXPOSURE:
            spent = self._exposure_us > shortest
        else:
            spent = self._exposure_us >= longest
        return loop.gain_db[1] if spent else loop.gain_db[0]

    def get_exposure_t(self) -> float:
        if self.fail_readback:
            return -1.0
        return super().get_exposure_t()

    def get_gain(self) -> float:
        if self.fail_readback:
            return -1.0
        return super().get_gain()


class _StubRuntimeState:
    def get_current_objective(self):
        return None


class _StubIllumination:
    @property
    def led_states(self):
        return ()


def _build(
    ae_lands_on_ms: float, gain_lands_on_db: float | None = None
) -> tuple[ImagingAPI, CameraAPI, _ChunkAeSim]:
    cam = _ChunkAeSim(ae_lands_on_ms, gain_lands_on_db=gain_lands_on_db)
    cam.active = True
    scope = Lumascope.__new__(Lumascope)
    bind_settings_like_a_session(scope)
    scope._camera_driver = cam
    give_camera_capabilities(scope, cam)
    give_stub_lanes(scope)
    scope._state_lock = threading.RLock()
    camera = give_camera_and_imaging(scope)
    imaging = scope.imaging
    scope.illumination = _StubIllumination()
    scope.runtime_state = _StubRuntimeState()
    imaging.enable_streaming()
    return imaging, camera, cam


@pytest.fixture(autouse=True)
def _info_captured(caplog):
    caplog.set_level(logging.INFO, logger='LVP')


def _logged(caplog, level: int) -> list[str]:
    """Messages the production code put on the main log at ``level``."""
    return [r.getMessage() for r in caplog.records if r.name == 'LVP' and r.levelno == level]


def _arm(camera, settings, *, resume_after_capture):
    camera._apply_settings_impl(
        channel='BF',
        gain_db=1.0,
        exposure_ms=100.0,
        auto_gain=True,
        auto_gain_settings=settings,
        resume_after_capture=resume_after_capture,
    )


def test_auto_gain_capture_locks_and_passes_the_gate():
    """A per-capture arm at a 100 ms step exposure whose auto-exposure lands
    at 62.003 ms: the capture returns a frame proven at 62.003 ms through
    the gate, reports CONVERGED, and leaves the camera locked (auto off)."""
    imaging, camera, cam = _build(ae_lands_on_ms=62.003)
    _arm(camera, AG_SETTINGS_FLUORESCENCE, resume_after_capture=False)
    record = imaging._capture_still_impl(member='capture_still', timeout_s=1.0).record
    assert record.auto_gain_convergence is AutoGainConvergence.CONVERGED
    assert (record.exposure_ms, record.exposure_source) == (62.003, SettingSource.FRAME)
    assert imaging._frame_validity.target('exposure') == 62003.0
    assert cam.get_auto_gain_mode() == 'Off'


def test_a_still_after_auto_gain_is_turned_off_is_taken_at_the_loops_exposure():
    """Auto-gain turned off through the API, with no lock: the camera stays at
    the exposure its loop reached, not the 100 ms asked before the arm, and a
    still taken then is kept and records that exposure."""
    imaging, camera, _cam = _build(ae_lands_on_ms=62.003)
    _arm(camera, AG_SETTINGS_FLUORESCENCE, resume_after_capture=True)
    camera.set_auto_gain('off')
    record = imaging._capture_still_impl(member='capture_still', timeout_s=1.0).record
    assert (record.exposure_ms, record.exposure_source) == (62.003, SettingSource.FRAME)


@pytest.mark.slow
def test_auto_gain_capture_reports_maxed_and_saves(caplog):
    """Auto-exposure pegged at the 200 ms class ceiling is AT_MAXIMUM: the frame
    is still returned and the lock line is logged at INFO."""
    imaging, camera, _cam = _build(ae_lands_on_ms=500.0)
    caplog.clear()
    _arm(camera, AG_SETTINGS_FLUORESCENCE, resume_after_capture=False)
    record = imaging._capture_still_impl(member='capture_still', timeout_s=1.0).record
    assert record.auto_gain_convergence is AutoGainConvergence.AT_MAXIMUM
    assert record.exposure_ms == 200.0
    lock_lines = [
        m for m in _logged(caplog, logging.INFO) if '[AG CONVERGE] locked: state=at_maximum' in m
    ]
    assert len(lock_lines) == 1


def test_auto_gain_capture_reports_at_minimum_below_class_floor():
    """A fluorescence auto-exposure landing at 0.4 ms -- above the camera's
    own floor but below the class's 1.0 ms usable floor -- is AT_MINIMUM,
    and the frame is still captured at 0.4 ms."""
    imaging, camera, _cam = _build(ae_lands_on_ms=0.4)
    _arm(camera, AG_SETTINGS_FLUORESCENCE, resume_after_capture=False)
    record = imaging._capture_still_impl(member='capture_still', timeout_s=1.0).record
    assert record.auto_gain_convergence is AutoGainConvergence.AT_MINIMUM
    assert record.exposure_ms == 0.4
    assert imaging._frame_validity.target('exposure') == 400.0


def test_lock_result_carries_the_value_to_store():
    """The API decides what a caller stores as the manual setting after a
    lock: the achieved exposure floored to the class's usable floor, so a
    GUI and a REST caller store the same value."""
    _imaging, camera, _cam = _build(ae_lands_on_ms=0.4)
    _arm(camera, AG_SETTINGS_FLUORESCENCE, resume_after_capture=False)
    grab_a_frame_made_after_now(_cam)  # the lock reads the newest frame's chunks
    lock = camera._lock_auto_gain_impl()
    assert lock.exposure_ms == 0.4
    assert lock.stored_exposure_ms == 1.0

    _imaging, camera, _cam = _build(ae_lands_on_ms=62.003)
    _arm(camera, AG_SETTINGS_FLUORESCENCE, resume_after_capture=False)
    grab_a_frame_made_after_now(_cam)  # the lock reads the newest frame's chunks
    assert camera._lock_auto_gain_impl().stored_exposure_ms == 62.003


# (settings, the exposure the loop lands on in ms, the gain in dB, the state)
_LOCK_STATES = [
    # #876's four false notices: the ceiling reached, 10 dB of gain unused.
    (AG_SETTINGS_FLUORESCENCE, 200.0, 10.5, AutoGainConvergence.CONVERGED),
    # #876's fifth, true: both axes at their limits.
    (AG_SETTINGS_FLUORESCENCE, 200.0, 20.0, AutoGainConvergence.AT_MAXIMUM),
    (AG_SETTINGS_FLUORESCENCE, 1.0, 6.0, AutoGainConvergence.CONVERGED),
    (AG_SETTINGS_FLUORESCENCE, 1.0, 0.0, AutoGainConvergence.AT_MINIMUM),
    (AG_SETTINGS_TRANSMITTED, 0.05, 0.0, AutoGainConvergence.AT_MINIMUM),
]


def test_a_lock_is_at_a_limit_only_when_exposure_and_gain_both_are():
    """The camera's loop moves exposure and gain, so an exposure at its
    ceiling with gain short of its limit is a converged lock, and the
    limit states are the pair at one end of both (#876: four of five
    "Exposure at the Maximum" notices fired at 200 ms and 10.5 dB of 20)."""
    wrong = []
    for settings, exposure_ms, gain_db, state in _LOCK_STATES:
        _imaging, camera, cam = _build(ae_lands_on_ms=exposure_ms, gain_lands_on_db=gain_db)
        _arm(camera, settings, resume_after_capture=False)
        grab_a_frame_made_after_now(cam)  # the lock reads the newest frame's chunks
        lock = camera.lock_auto_gain()
        if lock.state is not state:
            wrong.append((exposure_ms, gain_db, state.value, lock.state.value))
    assert wrong == [], '(exposure, gain, expected, got)'


def test_a_live_view_lock_at_both_limits_names_both(center_posts):
    _imaging, camera, cam = _build(ae_lands_on_ms=500.0)
    _arm(camera, AG_SETTINGS_FLUORESCENCE, resume_after_capture=True)
    grab_a_frame_made_after_now(cam)  # the lock reads the newest frame's chunks
    assert camera.lock_auto_gain().state is AutoGainConvergence.AT_MAXIMUM
    assert [(n.kind, n.reason) for n in center_posts] == [
        (OutcomeKind.NOTICE, ExposureAtMaximumNotice.reason)
    ]
    assert '200 ms exposure ceiling' in center_posts[0].detail
    assert '20 dB gain limit' in center_posts[0].detail


@pytest.mark.slow
def test_auto_gain_capture_failed_readback_fails_the_capture(caplog):
    """No chunks and a failed hardware readback leave nothing to lock: the
    state is FAILED, no exposure/gain target is recorded, the lock line is
    logged, and the capture fails, since its frame's exposure cannot be read."""
    imaging, camera, cam = _build(ae_lands_on_ms=62.0)
    caplog.clear()
    _arm(camera, AG_SETTINGS_FLUORESCENCE, resume_after_capture=False)
    cam.chunks_absent = True
    cam.fail_readback = True
    with pytest.raises(CaptureFailedError) as failed:
        imaging._capture_still_impl(timeout_s=1.0, member='capture_still')
    assert failed.value.reason == 'record_read_failed'
    assert 'exposure' in str(failed.value.__cause__)
    assert imaging._frame_validity.target('exposure') is None
    assert imaging._frame_validity.target('gain') is None
    assert any('[AG CONVERGE] locked: state=FAILED' in m for m in _logged(caplog, logging.WARNING))


def test_live_view_arm_resumes_after_capture():
    """A live-view arm (the default) is re-armed after the capture so the
    view keeps adjusting; a protocol step's arm stays locked off."""
    imaging, camera, cam = _build(ae_lands_on_ms=62.0)
    _arm(camera, AG_SETTINGS_TRANSMITTED, resume_after_capture=True)
    assert imaging._capture_still_impl(timeout_s=1.0, member='capture_still').image is not None
    assert cam.get_auto_gain_mode() == 'Continuous'
    assert imaging._frame_validity.owed().frames == FrameValidity.SKIP_FRAMES['auto_gain']

    imaging, camera, cam = _build(ae_lands_on_ms=62.0)
    _arm(camera, AG_SETTINGS_TRANSMITTED, resume_after_capture=False)
    assert imaging._capture_still_impl(timeout_s=1.0, member='capture_still').image is not None
    assert cam.get_auto_gain_mode() == 'Off'


def test_a_failed_black_level_read_fails_the_capture_and_the_arm_resumes():
    """The record's black level read raising fails the capture, and a
    live-view arm the capture locked is re-armed all the same."""
    imaging, camera, cam = _build(ae_lands_on_ms=62.0)
    _arm(camera, AG_SETTINGS_TRANSMITTED, resume_after_capture=True)
    with (
        patch.object(
            cam, 'get_black_level', side_effect=CameraReadFailedError('BlackLevel read failed')
        ),
        pytest.raises(CaptureFailedError) as failed,
    ):
        imaging._capture_still_impl(timeout_s=1.0, member='capture_still')
    assert failed.value.reason == 'record_read_failed'
    assert 'BlackLevel read failed' in str(failed.value.__cause__)
    assert cam.get_auto_gain_mode() == 'Continuous'


def test_live_view_lock_tells_the_user_and_a_protocol_lock_does_not(center_posts):
    """A limit state reaches an attended user through the notification
    center from the API itself, so the GUI renders nothing of its own and
    a headless caller gets the same notice; a protocol step's arm is
    unattended and gets the log line only."""
    _imaging, camera, _cam = _build(ae_lands_on_ms=0.4)
    _arm(camera, AG_SETTINGS_FLUORESCENCE, resume_after_capture=True)
    grab_a_frame_made_after_now(_cam)  # the lock reads the newest frame's chunks
    lock = camera._lock_auto_gain_impl()
    assert lock.state.value == 'at_minimum'
    assert [(n.kind, n.reason) for n in center_posts] == [
        (OutcomeKind.NOTICE, ExposureAtMinimumNotice.reason)
    ]
    assert 'at its 1 ms minimum' in center_posts[0].detail

    center_posts.clear()
    _imaging, camera, _cam = _build(ae_lands_on_ms=0.4)
    _arm(camera, AG_SETTINGS_FLUORESCENCE, resume_after_capture=False)
    grab_a_frame_made_after_now(_cam)  # the lock reads the newest frame's chunks
    assert camera._lock_auto_gain_impl().state.value == 'at_minimum'
    assert center_posts == []


@pytest.mark.slow
def test_failed_lock_under_a_live_view_arm_is_an_error_to_the_user(center_posts):
    imaging, camera, cam = _build(ae_lands_on_ms=62.0)
    _arm(camera, AG_SETTINGS_TRANSMITTED, resume_after_capture=True)
    cam.chunks_absent = True
    cam.fail_readback = True
    with pytest.raises(CaptureFailedError) as failed:
        imaging._capture_still_impl(timeout_s=1.0, member='capture_still')
    assert failed.value.reason == 'record_read_failed'
    assert [(n.kind, n.reason) for n in center_posts] == [
        (OutcomeKind.FAULT, 'auto_gain_not_settled')
    ]


def test_public_lock_runs_the_impl_without_an_executor():
    """A bare scope with no executor runs the body on the calling thread;
    the toggle-off path uses this member, never the impl."""
    _imaging, camera, cam = _build(ae_lands_on_ms=8.0)
    _arm(camera, AG_SETTINGS_TRANSMITTED, resume_after_capture=True)
    grab_a_frame_made_after_now(cam)  # the lock reads the newest frame's chunks
    lock = camera.lock_auto_gain()
    assert lock.state.value == 'converged'
    assert lock.stored_exposure_ms == 8.0
    assert cam.get_auto_gain_mode() == 'Off'
    assert camera.lock_auto_gain().state is None


def test_class_floor_lives_in_config_helpers():
    """The usable exposure floor per layer class has one home beside the
    AG/AE ceiling; the layer control reads it and no longer defines it."""
    assert config_helpers.get_ag_ae_min_exposure_ms('BF') == 0.1
    assert config_helpers.get_ag_ae_min_exposure_ms('PC') == 0.1
    assert config_helpers.get_ag_ae_min_exposure_ms(LED0) == 1.0
    assert config_helpers.get_ag_ae_min_exposure_ms('Lumi') == 1.0
    tree = ast_seams.parse_module('ui/channel_control.py')
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert 'TRANSMITTED_MIN_EXPOSURE_MS' not in names
    assert 'FLUORESCENCE_MIN_EXPOSURE_MS' not in names


def test_converged_lock_leaves_an_info_line(caplog):
    """Every lock state leaves one line in a customer bundle, the normal
    one included: a converged lock logged only at debug left no trace of
    what the camera settled at when debug was off."""
    imaging, camera, _cam = _build(ae_lands_on_ms=62.003)
    caplog.clear()
    _arm(camera, AG_SETTINGS_FLUORESCENCE, resume_after_capture=False)
    assert imaging._capture_still_impl(timeout_s=1.0, member='capture_still').image is not None
    lock_lines = [
        m for m in _logged(caplog, logging.INFO) if '[AG CONVERGE] locked: state=converged' in m
    ]
    assert len(lock_lines) == 1, _logged(caplog, logging.INFO)


class _InertAeSim(_ChunkAeSim):
    """A camera whose auto loop never moves the exposure -- the Pylon
    behaviour the bench recorded when the exposure was armed already above
    the class cap (100 ms under a 50 ms upper limit stayed at 100 ms for
    twenty seconds while only gain moved). With the loop inert, the ONLY
    code that can move the exposure at arm time is the API's clamp; the
    gain moves as the simulator's loop moves it for the exposure held."""

    def auto_gain(self, state=True, **arm):
        with self._lock:
            SimulatedCamera.auto_gain(self, state, **arm)
            if state:
                self._gain = self._gain_spent_at_the_exposure_held()


def _build_inert() -> tuple[ImagingAPI, CameraAPI, _InertAeSim]:
    cam = _InertAeSim(ae_lands_on_ms=0.0)
    cam.active = True
    scope = Lumascope.__new__(Lumascope)
    bind_settings_like_a_session(scope)
    scope._camera_driver = cam
    give_camera_capabilities(scope, cam)
    give_stub_lanes(scope)
    scope._state_lock = threading.RLock()
    camera = give_camera_and_imaging(scope)
    imaging = scope.imaging
    scope.illumination = _StubIllumination()
    scope.runtime_state = _StubRuntimeState()
    imaging.enable_streaming()
    return imaging, camera, cam


def test_arm_clamps_exposure_above_the_class_cap(caplog):
    """Arming with the exposure already above the class cap leaves the
    camera's loop outside its own range: the loop cannot bring the exposure
    down, the lock then reads the pinned value, and the write-back clips it
    to the slider. The arm clamps the exposure to the cap first, re-targets
    the gate to it, and says so once; an exposure inside the cap is left
    alone."""
    imaging, camera, cam = _build_inert()
    caplog.clear()
    camera._apply_settings_impl(
        channel='BF',
        gain_db=1.0,
        exposure_ms=100.0,
        auto_gain=True,
        auto_gain_settings=AG_SETTINGS_TRANSMITTED,
        resume_after_capture=True,
    )
    assert cam._exposure_us == 50000.0
    assert camera.exposure_ms == 50.0
    assert imaging._frame_validity.target('exposure') == 50000.0
    clamp_lines = [m for m in _logged(caplog, logging.INFO) if '[AG ARM]' in m]
    assert len(clamp_lines) == 1, _logged(caplog, logging.INFO)
    assert '100' in clamp_lines[0] and '50' in clamp_lines[0]
    grab_a_frame_made_after_now(cam)  # the lock reads the newest frame's chunks
    lock = camera._lock_auto_gain_impl()
    assert lock.exposure_ms == 50.0
    assert lock.state.value == 'at_maximum'

    imaging, camera, cam = _build_inert()
    caplog.clear()
    camera._apply_settings_impl(
        channel='BF',
        gain_db=1.0,
        exposure_ms=20.0,
        auto_gain=True,
        auto_gain_settings=AG_SETTINGS_TRANSMITTED,
        resume_after_capture=True,
    )
    assert cam._exposure_us == 20000.0
    assert not [m for m in _logged(caplog, logging.INFO) if '[AG ARM]' in m]


def test_run_restore_re_arms_the_live_view_arm():
    """A run's camera-state snapshot records a standing live-view arm and
    the restore puts the loop back the way the snapshot found it: re-armed
    when one stood, disarmed when none did and one stands now (an aborted
    step), untouched by a hand-built snapshot without the field. Every run
    used to end with the step-end disarm and a restore of gain and exposure
    only, leaving the loop off while the layer toggle showed on."""
    _imaging, camera, cam = _build(ae_lands_on_ms=8.0)
    _arm(camera, AG_SETTINGS_TRANSMITTED, resume_after_capture=True)
    snapshot = camera.save_camera_state('protocol')
    assert snapshot['auto_gain_arm'] is not None
    assert camera._lock_auto_gain_impl().state is not None
    assert cam.get_auto_gain_mode() == 'Off'
    camera.restore_camera_state(snapshot)
    assert cam.get_auto_gain_mode() == 'Continuous'
    assert camera._auto_gain_arm is not None
    assert camera._auto_gain_arm.resume_after_capture is True

    _imaging, camera, cam = _build(ae_lands_on_ms=8.0)
    snapshot = camera.save_camera_state('protocol')
    assert snapshot['auto_gain_arm'] is None
    _arm(camera, AG_SETTINGS_TRANSMITTED, resume_after_capture=False)
    assert cam.get_auto_gain_mode() == 'Continuous'
    camera.restore_camera_state(snapshot)
    assert cam.get_auto_gain_mode() == 'Off'
    assert camera._auto_gain_arm is None

    # A hand-built snapshot without the field: a guard for the future,
    # green before the field existed as well.
    _imaging, camera, cam = _build(ae_lands_on_ms=8.0)
    _arm(camera, AG_SETTINGS_TRANSMITTED, resume_after_capture=False)
    camera.restore_camera_state({'tag': 't', 'exposure_ms': 12.0})
    assert cam.get_auto_gain_mode() == 'Continuous'
    assert camera.exposure_ms == 12.0


def test_a_restore_that_disarms_puts_back_the_snapshots_gain():
    """A restore taken with no arm standing, over an arm that stands now,
    turns the loop off and then writes the snapshot's gain, so the camera
    and the capture gate both hold it (#840). The loop owns the gain while it
    runs and takes back a write made under it."""
    imaging, camera, cam = _build(ae_lands_on_ms=8.0)
    camera._set_gain_db_impl(3.0)
    snapshot = camera.save_camera_state('protocol')
    _arm(camera, AG_SETTINGS_TRANSMITTED, resume_after_capture=False)

    camera.restore_camera_state(snapshot)

    assert cam.get_auto_gain_mode() == 'Off'
    assert cam.get_gain() == 3.0
    assert imaging._frame_validity.target('gain') == 3.0


def test_restore_re_arm_clamps_a_trimmed_snapshot():
    """The autofocus trim restores no exposure, so the re-arm sees whatever
    the sweep left in the cache; above the class ceiling it is clamped like
    any arm."""
    _imaging, camera, cam = _build_inert()
    camera._apply_settings_impl(
        channel='BF',
        gain_db=1.0,
        exposure_ms=20.0,
        auto_gain=True,
        auto_gain_settings=AG_SETTINGS_TRANSMITTED,
        resume_after_capture=True,
    )
    snapshot = camera.save_camera_state('autofocus')
    camera._lock_auto_gain_impl()
    camera._set_exposure_ms_impl(100.0)
    trimmed = {'tag': 'autofocus', 'auto_gain_arm': snapshot['auto_gain_arm']}
    camera.restore_camera_state(trimmed)
    assert cam.get_auto_gain_mode() == 'Continuous'
    assert cam._exposure_us == 50000.0


def test_run_start_owns_a_standing_live_arm():
    """A run holds a live-view arm that stood when it began: disarmed at
    start, re-armed by the cleanup restore. Left standing, an auto-gain-off
    protocol's first capture locked it and re-armed it, and every capture
    after that did the same -- a run the user set to manual ran auto. An
    autofocus scan is a protocol's steps too and is taken the same way, so
    each step focuses at its own values. The manual autofocus one-shot keeps
    the arm: it focuses the field the user is watching, live arm included,
    and its own lock scans at what that arm achieved."""
    from _lumascope.modules.sequenced_capture_runner import SequencedCaptureRunMode
    from tests.protocol_drives import bare_capture_runner

    for run_mode in (
        SequencedCaptureRunMode.FULL_PROTOCOL,
        SequencedCaptureRunMode.SINGLE_AUTOFOCUS_SCAN,
    ):
        _imaging, camera, cam = _build(ae_lands_on_ms=8.0)
        _arm(camera, AG_SETTINGS_TRANSMITTED, resume_after_capture=True)
        runner = bare_capture_runner()
        runner._scope.camera = camera
        runner._saved_camera_state = camera.save_camera_state('protocol')
        runner._run_mode = run_mode
        runner._take_auto_gain_arm_for_run()
        assert cam.get_auto_gain_mode() == 'Off', run_mode
        assert camera._auto_gain_arm is None, run_mode
        assert runner._saved_camera_state['auto_gain_arm'] is not None, run_mode

    _imaging, camera, cam = _build(ae_lands_on_ms=8.0)
    _arm(camera, AG_SETTINGS_TRANSMITTED, resume_after_capture=True)
    runner = bare_capture_runner()
    runner._scope.camera = camera
    runner._saved_camera_state = camera.save_camera_state('protocol')
    runner._run_mode = SequencedCaptureRunMode.SINGLE_AUTOFOCUS
    runner._take_auto_gain_arm_for_run()
    assert cam.get_auto_gain_mode() == 'Continuous'
    assert camera._auto_gain_arm is not None

    # The seam: the run's camera takeover snapshots the camera, then takes
    # the arm out of that snapshot -- in that order, after the wait for the
    # lane, so the snapshot records the arm the lane's last command left and
    # the take reads a real snapshot. It writes no target brightness: every
    # arm and one-shot a step makes carries its own.
    takeover = ast_seams.find_def(
        'src/_lumascope/modules/sequenced_capture_runner.py',
        '_take_camera',
        class_name='SequencedCaptureRunner',
    )
    assert takeover is not None
    # In source order: ast.walk is breadth-first, so a call inside a try
    # would be listed after a later one outside it.
    attrs = [
        n.func.attr
        for n in sorted(
            (n for n in ast.walk(takeover) if isinstance(n, ast.Call)),
            key=lambda n: (n.lineno, n.col_offset),
        )
        if isinstance(n.func, ast.Attribute)
    ]
    order = (
        'save_camera_state',
        '_take_auto_gain_arm_for_run',
    )
    assert all(name in attrs for name in order), attrs
    assert [attrs.index(name) for name in order] == sorted(attrs.index(name) for name in order)
    assert 'update_auto_gain_target_brightness' not in attrs, attrs


class _ApiLogCollector(logging.Handler):
    """Records what the API surface logged, for assertions about api.log.

    _api_log is a plain stdlib logger ('LVP.api'), not the LVP logger the
    conftest mocks, so a handler on it sees the real records.
    """

    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def test_apply_layer_camera_settings_names_the_layer_it_applied_to():
    """Two layers at identical gain and exposure must not log identically.

    Without the layer, a live view whose LED2 and Lumi both sit at 20 dB /
    100 ms writes two byte-identical api.log lines in the same
    millisecond, which reads as one call logged twice -- a double-apply
    bug that has to be disproved by hand every time someone reads the log.
    """
    _imaging, camera, _ = _build(ae_lands_on_ms=50.0)
    collector = _ApiLogCollector()
    api_log = logging.getLogger('LVP.api')
    # The logger carries no level of its own, so it inherits root's WARNING
    # and drops these INFO records before any handler runs. The app's own
    # logging setup lowers it; the suite's does not.
    previous_level = api_log.level
    api_log.setLevel(VERBOSE)
    api_log.addHandler(collector)
    try:
        for layer in (LED2, 'Lumi'):
            camera._apply_settings_impl(
                channel=layer,
                gain_db=20.0,
                exposure_ms=100.0,
                auto_gain=False,
            )
    finally:
        api_log.removeHandler(collector)
        api_log.setLevel(previous_level)

    applied = [m for m in collector.messages if m.startswith('camera.apply ')]
    assert len(applied) == 2, f'expected one line per layer, got {applied}'
    assert applied[0] != applied[1], (
        f'both layers logged the same line, so the log cannot tell one apply '
        f'from two: {applied[0]!r}'
    )
    assert LED2 in applied[0] and 'Lumi' in applied[1], (
        f'each line must name its own layer: {applied}'
    )


def test_a_lock_right_after_the_arm_reads_a_frame_taken_under_it():
    """A lock asked at once after the arm waits for a frame the camera took
    under it: a frame from before the arm says what the camera held then, and
    was stored as what the loop reached."""
    from _lumascope.modules.scope_session import ScopeSession
    from tests.scope_fakes import home_sim_scope
    from tests.settings_fixtures import complete_settings

    session = ScopeSession.create(
        complete_settings(BF={'exposure_ms': 2.0, 'gain_db': 1.0, 'auto_gain': False}),
        simulate=True,
    )
    try:
        home_sim_scope(session.scope)
        cam = session.scope._camera_driver
        session.set_channel_settings('BF', auto_gain=True)
        armed_at = cam.camera_clock_ticks()

        lock = session.scope.camera.lock_auto_gain()

        assert lock.state is not None
        # The frame that was exposing at the arm is delivered under it, as a
        # camera's is, so it may have started one frame period before.
        period_ticks = cam.timestamp_tick_frequency_hz / cam._MAX_DELIVERY_FPS
        assert cam.grab().chunks['Timestamp'] > armed_at - period_ticks
    finally:
        session.shutdown()
