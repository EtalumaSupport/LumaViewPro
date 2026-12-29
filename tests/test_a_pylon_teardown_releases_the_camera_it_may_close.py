# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A Pylon teardown releases the camera it may close, and never closes one it may not.

A camera it may close is closed and destroyed: ``DestroyDevice`` is the
release that frees the device for another program or a new connect, where a
handle left to CPython's refcount stays held (pypylon #547, #792: "controlled
by another application", Err 0xE1020018). It is the one release: after a
``DetachDevice`` the camera holds no device, and a ``DestroyDevice`` then
destroys nothing.

A camera it may not close is only detached, and the device is left to the
process: a removed camera, since Close on a removed handle is the call
pypylon #225 names as a native-abort hazard (and destroying closes it); a
removal latched while the teardown runs, during its StopGrabbing, as well
as one found at entry;
and a camera whose frame worker did not stop, which may still hold a grab
result.

Each step is guarded alone, so one failing never skips the next, and the
teardown ends with ``active`` None whatever the SDK said.
"""

import logging

from pypylon import genicam

from tests.camera_fakes import disconnectable_pylon_camera


def test_a_camera_it_may_close_is_closed_then_destroyed_and_never_detached():
    cam = disconnectable_pylon_camera()
    sdk = cam.active
    order = []
    sdk.Close.side_effect = lambda: order.append('close')
    # The handle is still held when it is destroyed: cleared first, it would
    # be lost before its release.
    sdk.DestroyDevice.side_effect = lambda: order.append(('destroy', cam.active is sdk))

    assert cam.disconnect() is True

    assert order == ['close', ('destroy', True)]
    sdk.DetachDevice.assert_not_called()
    assert cam.active is None


def test_the_stream_and_then_the_frame_worker_stop_before_the_close():
    cam = disconnectable_pylon_camera()
    order = []
    cam.is_grabbing = lambda: True
    cam.stop_grabbing.side_effect = lambda: order.append('stop_grabbing')

    def worker_stops():
        order.append('worker')
        return True

    cam._stop_image_grab_worker.side_effect = worker_stops
    cam.active.Close.side_effect = lambda: order.append('close')

    assert cam.disconnect() is True

    assert order == ['stop_grabbing', 'worker', 'close']


def test_a_close_that_raises_does_not_skip_the_destroy():
    cam = disconnectable_pylon_camera()
    sdk = cam.active
    sdk.Close.side_effect = genicam.RuntimeException('device gone')

    assert cam.disconnect() is True

    sdk.DestroyDevice.assert_called_once_with()
    assert cam.active is None


def test_a_destroy_that_raises_still_leaves_no_camera_held():
    cam = disconnectable_pylon_camera()
    cam.active.DestroyDevice.side_effect = genicam.RuntimeException('boom')

    assert cam.disconnect() is True

    assert cam.active is None


def test_a_camera_removed_before_the_teardown_is_only_detached():
    cam = disconnectable_pylon_camera()
    cam._device_removed = True
    sdk = cam.active

    assert cam.disconnect() is True

    cam.stop_grabbing.assert_not_called()
    sdk.Close.assert_not_called()
    sdk.DestroyDevice.assert_not_called()
    sdk.DetachDevice.assert_called_once_with()
    assert cam.active is None


def test_a_detach_that_raises_still_leaves_no_camera_held():
    cam = disconnectable_pylon_camera()
    cam._device_removed = True
    cam.active.DetachDevice.side_effect = genicam.RuntimeException('already detached')

    assert cam.disconnect() is True

    assert cam.active is None


def test_a_removal_latched_during_the_teardown_skips_close():
    cam = disconnectable_pylon_camera()
    sdk = cam.active
    cam.is_grabbing = lambda: True

    def removed_while_stopping():
        cam._device_removed = True

    cam.stop_grabbing.side_effect = removed_while_stopping

    assert cam.disconnect() is True

    cam.stop_grabbing.assert_called_once()
    sdk.Close.assert_not_called()
    sdk.DestroyDevice.assert_not_called()
    sdk.DetachDevice.assert_called_once_with()
    assert cam.active is None


def test_a_frame_worker_that_does_not_stop_leaves_the_camera_unclosed(caplog):
    cam = disconnectable_pylon_camera()
    sdk = cam.active
    cam._stop_image_grab_worker.return_value = False

    assert cam.disconnect() is True

    sdk.Close.assert_not_called()
    sdk.DestroyDevice.assert_not_called()
    sdk.DetachDevice.assert_called_once_with()
    assert cam.active is None
    assert any(
        r.levelno == logging.ERROR and 'the frame worker did not stop' in r.getMessage()
        for r in caplog.records
    )
