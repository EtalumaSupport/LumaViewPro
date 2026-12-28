# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""One change to the camera stops and restarts its grab at most once.

A binning change writes the binning and then the frame, and a restore may
write several settings; each write stopped and restarted the grab on its
own. A change that changes nothing leaves the grab running.

Run on the simulated LS850's streaming camera. The counts are taken at the
driver's ``stop_grabbing``/``start_grabbing``, where every camera's grab
stops and starts.
"""

from __future__ import annotations

import pytest

from _lumascope.drivers.exceptions import CameraStreamStartFailedError, CameraWriteFailedError
from _lumascope.modules.exceptions import CameraSettingFailedError
from tests.settings_fixtures import complete_settings


@pytest.fixture
def session(tmp_path):
    from _lumascope.modules.scope_session import ScopeSession

    s = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    try:
        assert s.scope._camera_driver.is_grabbing(), 'the camera under test is not streaming'
        yield s
    finally:
        s.shutdown()


@pytest.fixture
def grab(session, monkeypatch):
    """The grab's stops and starts from here on, in order."""
    driver = session.scope._camera_driver
    seen = []
    stop, start = driver.stop_grabbing, driver.start_grabbing
    monkeypatch.setattr(driver, 'stop_grabbing', lambda: (seen.append('stop'), stop()))
    monkeypatch.setattr(driver, 'start_grabbing', lambda: (seen.append('start'), start()))
    return seen


def test_a_binning_change_restarts_the_grab_once(session, grab):
    camera = session.scope.camera
    full = camera.frame_size

    camera.set_binning(2)

    assert grab == ['stop', 'start']
    assert (camera.binning, camera.frame_size.width) == (2, full.width // 2)
    assert session.scope._camera_driver.is_grabbing()


def test_a_binning_already_held_leaves_the_grab_running(session, grab):
    session.scope.camera.set_binning(session.scope.camera.binning)

    assert grab == []


def test_a_restore_restarts_the_grab_once_and_not_at_all_with_nothing_to_restore(session, grab):
    camera = session.scope.camera
    found = camera.save_camera_state('found')
    camera.restore_camera_state(found)
    assert grab == []

    camera.set_binning(2)
    grab.clear()
    camera.restore_camera_state(found)

    assert grab == ['stop', 'start']
    assert camera.binning == found['binning']


def test_a_frame_refused_after_the_binning_leaves_the_binning_saved_and_the_grab_running(
    session, grab, monkeypatch
):
    driver = session.scope._camera_driver

    # a stand-in by design: the refusal must meet the frame write alone, after
    # the binning's landed in the same command.
    def refuse(*args, **kwargs):
        raise CameraWriteFailedError('Width not writable')

    monkeypatch.setattr(driver, 'set_frame_size', refuse)

    with pytest.raises(CameraSettingFailedError) as refused:
        session.scope.camera.set_binning(2)

    assert refused.value.reason == 'camera_rejected'
    assert session.settings['binning']['size'] == '2x2'
    assert grab == ['stop', 'start']
    assert driver.is_grabbing()


def test_a_restart_that_does_not_take_is_held_and_the_change_stands(session, monkeypatch):
    driver = session.scope._camera_driver
    fault = CameraStreamStartFailedError('the stream did not start')

    # a stand-in by design: the simulator has no start that fails on request.
    def fail():
        raise fault

    monkeypatch.setattr(driver, '_start_grabbing', fail)

    assert session.scope.camera.set_binning(2) == 2

    assert driver.failed_restart is fault
    assert driver.grab_wanted
