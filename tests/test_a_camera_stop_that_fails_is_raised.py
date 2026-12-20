# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A camera stop that fails is raised to its caller, its one report.

The contract is ``Camera.stop_grabbing`` with the Basler driver's stop, the
configuration guard (``Camera.update_camera_config``), the camera door
(``CameraAPI._camera_write``) and ``ImagingAPI.disable_streaming``: a
``StopGrabbing`` that fails raises ``CameraStreamStopFailedError``; the stop
was asked for, so the grab is not wanted, as after any stop, and the stream
check never tells the same failure again as a stall; a write that needs the
stream stopped writes nothing and is not restarted, and reaches its caller
as the stop's failure, not as the setting's refusal.
"""

import time

import pytest
from pypylon import genicam

import _lumascope.modules.video_cadence as video_cadence
from _lumascope.drivers.camera import ImageHandlerBase
from _lumascope.drivers.exceptions import CameraStreamStopFailedError
from _lumascope.modules.exceptions import CameraStreamStalledError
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


def test_a_binning_whose_stop_fails_reaches_its_caller_as_the_stop(sim_scope, monkeypatch):
    driver = sim_scope.camera._driver
    assert driver.is_grabbing()

    def stop_fails():
        raise CameraStreamStopFailedError('The camera stream did not stop: stalled')

    # a stand-in by design: the simulator cannot fail a stop, a gap the plan
    # records; the subject is the door's answer to the driver's failed stop
    monkeypatch.setattr(driver, '_stop_grabbing', stop_fails)

    with pytest.raises(CameraStreamStopFailedError, match='stalled'):
        sim_scope.camera.set_binning(2)


def test_a_binning_whose_stop_meets_a_removed_camera_is_refused_as_no_camera(
    sim_scope, monkeypatch
):
    """A camera found removed answers as removed whatever met it: the stop
    that failed on an unplug is told as no camera, not as a stop to retry."""
    from _lumascope.modules.exceptions import HardwareCommandRefusedError

    driver = sim_scope.camera._driver

    def unplugged_in_the_stop():
        driver._mark_disconnected()
        raise CameraStreamStopFailedError('The camera stream did not stop: device gone')

    # a stand-in by design: the simulator cannot fail a stop, a gap the plan
    # records; the subject is the door's answer to a removal met in the stop
    monkeypatch.setattr(driver, '_stop_grabbing', unplugged_in_the_stop)

    with pytest.raises(HardwareCommandRefusedError) as raised:
        sim_scope.camera.set_binning(2)

    assert raised.value.missing.part.name == 'CAMERA'
    assert isinstance(raised.value.__cause__, CameraStreamStopFailedError)


@pytest.fixture
def stalls():
    seen = []

    def listener(notification):
        if notification.title == CameraStreamStalledError.title:
            seen.append(notification)

    notifications.add_listener(listener, min_severity=Severity.DEBUG)
    yield seen
    notifications.remove_listener(listener)


def test_a_failed_stop_is_raised_once_and_never_told_again_as_a_stall(monkeypatch, stalls):
    # The stall bound and the check's cadence shortened, as the stall's own
    # tests do, so a stall would be reported well inside the wait below.
    monkeypatch.setattr(video_cadence, 'STALL_FLOOR_S', 0.5)
    monkeypatch.setattr(ImagingAPI, '_STREAM_CHECK_INTERVAL_S', 0.1)
    session = ScopeSession.create(complete_settings(microscope='LS850T'), simulate=True)
    try:
        imaging = session.scope.imaging
        driver = session.scope._camera_driver
        real_stop = driver._stop_grabbing

        def stop_refused_with_the_feed_frozen():
            real_stop()
            raise CameraStreamStopFailedError('The camera stream did not stop: stalled')

        # a stand-in by design: the simulator cannot fail a stop, a gap the
        # plan records; the feed is stopped so a watched stream would stall
        monkeypatch.setattr(driver, '_stop_grabbing', stop_refused_with_the_feed_frozen)

        with pytest.raises(CameraStreamStopFailedError, match='stalled'):
            imaging.disable_streaming()

        # Three stall bounds: a grab still watched after the failed stop is
        # reported inside one (the stall's own tests).
        time.sleep(1.5)
        assert stalls == []
    finally:
        session.shutdown()
