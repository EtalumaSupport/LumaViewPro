# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A camera stop that fails is raised to its caller, its one report.

The contract is ``Camera.stop_grabbing`` with the Basler driver's stop, the
configuration guard (``Camera.update_camera_config``), the camera door
(``CameraAPI._camera_write``) and ``ImagingAPI.disable_streaming``: a
``StopGrabbing`` that fails raises ``CameraStreamStopFailedError``; the stop
was asked for, so the grab is not wanted, as after any stop, and the stream
check never tells the same failure again as a stall; a write that needs the
stream stopped writes nothing and is not restarted, and reaches its caller
as the stop's failure, not as the setting's refusal; a stop that finds its
camera removed is told as the removal. The simulated scope's stops are
refused through ``scope.simulation.refuse_stream_stop``.
"""

import time

import pytest
from pypylon import genicam

import _lumascope.modules.video_cadence as video_cadence
from _lumascope.drivers.camera import ImageHandlerBase
from _lumascope.drivers.exceptions import CameraStreamStopFailedError
from _lumascope.modules.exceptions import CameraStreamStalledError, HardwareCommandRefusedError
from _lumascope.modules.lumascope_api.imaging import ImagingAPI
from _lumascope.modules.notification_center import Severity, notifications
from _lumascope.modules.scope_session import ScopeSession
from tests.camera_fakes import bare_pylon_camera
from tests.settings_fixtures import complete_settings


def _pylon_camera_whose_stop_fails():
    # a stand-in by design: pylon's InstantCamera, which the simulator has no
    # pylon to give; the subject is what the driver does with its failed stop
    cam = bare_pylon_camera()
    cam.cam_image_handler = ImageHandlerBase()
    cam.active.StopGrabbing.side_effect = genicam.RuntimeException('stop stalled')
    return cam


def test_a_basler_stop_that_fails_raises_and_the_grab_is_not_wanted():
    cam = _pylon_camera_whose_stop_fails()
    cam._want_grab(True)

    with pytest.raises(CameraStreamStopFailedError, match='stop stalled'):
        cam.stop_grabbing()

    assert not cam.grab_wanted


def test_a_configuration_write_whose_stop_fails_writes_nothing_and_does_not_restart():
    cam = _pylon_camera_whose_stop_fails()
    cam.is_grabbing = lambda: True
    cam._want_grab(True)
    wrote = []

    with pytest.raises(CameraStreamStopFailedError), cam.update_camera_config():
        wrote.append('the write')

    assert wrote == []
    cam.active.StartGrabbing.assert_not_called()
    assert not cam.grab_wanted


def test_a_binning_whose_stop_fails_reaches_its_caller_as_the_stop(sim_scope):
    sim_scope.simulation.refuse_stream_stop()

    with pytest.raises(CameraStreamStopFailedError, match='StopGrabbing refused'):
        sim_scope.camera.set_binning(2)


def test_a_binning_whose_stop_meets_a_removed_camera_is_refused_as_no_camera(sim_scope):
    """A camera found removed answers as removed whatever met it: the stop
    that failed on an unplug is told as no camera, not as a stop to retry."""
    sim_scope.simulation.refuse_stream_stop(answer='removed')

    with pytest.raises(HardwareCommandRefusedError) as raised:
        sim_scope.camera.set_binning(2)

    assert raised.value.reason == 'not_connected'
    assert raised.value.missing.part.name == 'CAMERA'
    assert isinstance(raised.value.__cause__, CameraStreamStopFailedError)


def test_a_stream_stop_that_meets_a_removed_camera_is_satisfied(sim_scope):
    """An off holds without a camera, so a stop that finds the camera gone
    satisfies it; the camera is told removed, not the stop failed."""
    sim_scope.simulation.refuse_stream_stop(answer='removed')

    assert sim_scope.imaging.disable_streaming() is None
    assert sim_scope.camera.camera_removed is True


@pytest.mark.parametrize('microscope', ['LS850T', 'LS620'])
def test_the_stop_after_a_refused_one_stops(microscope):
    # parametrize-justified: the simulated camera and the simulated FX2 are
    # two drivers, each with its own session.
    session = ScopeSession.create(complete_settings(microscope=microscope), simulate=True)
    try:
        imaging = session.scope.imaging
        session.scope.simulation.refuse_stream_stop(1)
        with pytest.raises(CameraStreamStopFailedError):
            imaging.disable_streaming()

        imaging.enable_streaming()

        assert imaging.disable_streaming() is None
    finally:
        session.shutdown()


@pytest.fixture
def stalls():
    seen = []

    def listener(notification):
        if notification.title == CameraStreamStalledError.title:
            seen.append(notification)

    notifications.add_listener(listener, min_severity=Severity.DEBUG)
    yield seen
    notifications.remove_listener(listener)


@pytest.mark.slow
@pytest.mark.parametrize('microscope', ['LS850T', 'LS620'])
def test_a_failed_stop_is_raised_once_and_never_told_again_as_a_stall(
    microscope, monkeypatch, stalls
):
    # parametrize-justified: the simulated camera and the simulated FX2 are
    # two drivers, each with its own session.
    # The stall bound and the check's cadence shortened, as the stall's own
    # tests do, so a stall would be reported well inside the wait below.
    monkeypatch.setattr(video_cadence, 'STALL_FLOOR_S', 0.5)
    monkeypatch.setattr(ImagingAPI, '_STREAM_CHECK_INTERVAL_S', 0.1)
    session = ScopeSession.create(complete_settings(microscope=microscope), simulate=True)
    try:
        imaging = session.scope.imaging
        session.scope.simulation.refuse_stream_stop()

        with pytest.raises(CameraStreamStopFailedError):
            imaging.disable_streaming()

        # Three stall bounds: a grab still watched after the failed stop is
        # reported inside one (the stall's own tests).
        time.sleep(1.5)
        assert stalls == []
    finally:
        session.shutdown()
