# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A camera on the bus that cannot be opened is reported as that, not as no camera.

A camera driver's ``connect`` returns False only when no camera of its kind
is reachable, so the registry tries the next driver and, with none, the
bring-up says the camera was not found. A camera that is found and cannot be
opened raises ``CameraUsbOpenFailedError``, and one that opened and whose
set-up failed raises ``CameraSetupFailedError``; the registry outranks either
over every "not found", and the bring-up tells the first as a camera that
could not be opened and the second as one whose set-up failed, never as the
cable's. On 2026-10-20 an IDS U3-34L whose reopen failed on
``DataStreams()[0]`` after a successful open was told "a camera driver did
not load ... Reinstall".

No camera of a driver's kind is not a fault: the registry tries the next
driver and owns the verdict, so the driver logs it below WARNING. A Classic
launch, which has an FX2 camera and no Basler, logged a WARNING from Pylon
on every launch into the errors log support reads first.

The SDKs are stand-ins by design: the simulator has neither IDS peak nor
pylon, and the faults are the SDKs' own.
"""

import logging
from unittest.mock import MagicMock

import pytest

from _lumascope.drivers.exceptions import (
    CameraReadFailedError,
    CameraSetupFailedError,
    CameraUsbOpenFailedError,
)
from _lumascope.modules.exceptions import INTERNAL_FAULT_SENTENCE, CameraNotAvailableError
from _lumascope.modules.lumascope_api._lumascope import _camera_failure_cause
from tests.camera_fakes import bare_ids_camera, bare_pylon_camera


def _ids_camera(monkeypatch, devices):
    from _lumascope.drivers import idscamera

    dm = MagicMock()
    dm.Devices.return_value = devices
    monkeypatch.setattr(idscamera.ids_peak.DeviceManager, 'Instance', lambda: dm, raising=False)
    cam = bare_ids_camera()
    cam._device_lost_callback = None
    cam._device_lost_callback_handle = None
    cam._async_teardown_started = False
    cam.active = None
    return cam, dm


def _one_ids_device():
    devices = MagicMock()
    devices.empty.return_value = False
    descriptor = MagicMock()
    descriptor.SerialNumber.return_value = 'SN-OURS'
    devices.__getitem__.return_value = descriptor
    devices.__iter__.return_value = iter([descriptor])
    return devices, descriptor


def test_an_ids_camera_whose_data_stream_fails_after_the_open_raises(monkeypatch):
    devices, descriptor = _one_ids_device()
    device = descriptor.OpenDevice.return_value
    device.DataStreams.return_value = []  # the bench's IndexError on [0]
    cam, _dm = _ids_camera(monkeypatch, devices)

    with pytest.raises(CameraUsbOpenFailedError) as raised:
        cam.connect()

    # The empty list is named as the camera's answer, under the open's raise.
    cause = raised.value.__cause__
    assert isinstance(cause, CameraReadFailedError)
    assert 'no data stream' in str(cause)
    assert cam.active is None
    assert cam.data_stream is None


def test_an_ids_camera_that_another_program_holds_raises(monkeypatch):
    from _lumascope.drivers import idscamera

    devices, descriptor = _one_ids_device()
    descriptor.OpenDevice.side_effect = idscamera.ids_peak.BadAccessException('open already')
    # The open's retries ride out a held camera; with no backoff they run at once.
    monkeypatch.setattr('_lumascope.drivers.idscamera._OPEN_CONTROL_BACKOFF_S', 0.0)
    cam, _dm = _ids_camera(monkeypatch, devices)

    with pytest.raises(CameraUsbOpenFailedError):
        cam.connect()

    assert cam.active is None


def _warnings(caplog):
    return [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_an_ids_host_whose_device_update_fails_has_no_camera_and_warns_of_none(monkeypatch, caplog):
    devices, _descriptor = _one_ids_device()
    from _lumascope.drivers import idscamera

    cam, dm = _ids_camera(monkeypatch, devices)
    dm.Update.side_effect = idscamera.ids_peak.Exception('no GenTL producer')

    with caplog.at_level(logging.DEBUG):
        assert cam.connect() is False
    assert cam.found is False
    assert _warnings(caplog) == []


def _pylon_tl(monkeypatch, devices):
    from _lumascope.drivers import pyloncamera

    tl = MagicMock()
    tl.GetInstance.return_value.EnumerateDevices.return_value = devices
    monkeypatch.setattr(pyloncamera.pylon, 'TlFactory', tl)
    return tl.GetInstance.return_value


def test_a_basler_that_is_listed_and_will_not_open_raises(monkeypatch):
    from _lumascope.drivers import pyloncamera

    _pylon_tl(monkeypatch, [MagicMock()])
    # a stand-in by design: pylon refusing an open is a fault the simulator cannot yet produce (it has no pylon)
    sdk_camera = MagicMock()
    sdk_camera.Open.side_effect = pyloncamera.genicam.RuntimeException(
        'The device is controlled by another application'
    )
    monkeypatch.setattr(pyloncamera.pylon, 'InstantCamera', lambda _device: sdk_camera)
    cam = bare_pylon_camera()
    cam.active = None

    with pytest.raises(CameraUsbOpenFailedError):
        cam.connect()

    assert cam.active is None


def test_a_host_with_no_basler_has_no_camera_and_warns_of_none(monkeypatch, caplog):
    from _lumascope.drivers import pyloncamera

    factory = _pylon_tl(monkeypatch, [])
    factory.CreateFirstDevice.side_effect = pyloncamera.genicam.RuntimeException(
        'No device is available'
    )
    cam = bare_pylon_camera()
    cam.active = None

    with caplog.at_level(logging.DEBUG):
        assert cam.connect() is False
    assert cam.found is False
    assert _warnings(caplog) == []


class _DeviceFilter:
    """pylon's ``DeviceInfo`` as a filter: the device class it was given."""

    def __init__(self):
        self.device_class = None

    def SetDeviceClass(self, device_class):
        self.device_class = device_class


@pytest.mark.parametrize(('emulation', 'opened'), [(True, 'BaslerCamEmu'), (False, None)])
def test_a_basler_connect_opens_the_emulator_under_pylon_camemu_and_the_first_basler_otherwise(
    monkeypatch, emulation, opened
):
    """``PYLON_CAMEMU`` adds Basler's emulator beside any real Basler, which
    enumerates first; under it connect opens the emulator's device class, so
    a real camera is never opened and configured as the emulator. Without it
    connect opens the first Basler, any class."""
    from _lumascope.drivers import pyloncamera

    # a stand-in by design: the simulator has no pylon, and the subject is which device connect asks the SDK for
    factory = _pylon_tl(monkeypatch, [MagicMock(), MagicMock()])
    monkeypatch.setattr(pyloncamera.pylon, 'DeviceInfo', _DeviceFilter, raising=False)
    factory.CreateFirstDevice.side_effect = pyloncamera.genicam.RuntimeException(
        'No device is available'
    )
    cam = bare_pylon_camera()
    cam.active = None
    cam._use_camera_emulation = emulation

    with pytest.raises(CameraUsbOpenFailedError):
        cam.connect()

    (asked,) = factory.CreateFirstDevice.call_args.args or (None,)
    assert (asked and asked.device_class) == opened


def test_the_bring_up_tells_an_open_failure_as_a_camera_that_would_not_open():
    fault = CameraUsbOpenFailedError('IDS camera found, its data stream failed: IndexError')

    assert _camera_failure_cause(fault, False) == 'camera_not_initialized'
    assert 'found but could not be opened' in str(CameraNotAvailableError('camera_not_initialized'))


def test_the_bring_up_tells_a_set_up_failure_as_the_set_up_never_the_cable():
    """A camera that opened and failed its set-up answered on USB: its words
    name the set-up, never the cable or its power (WINDOWS-PGTAQS8, 2026-11-18:
    a Basler whose ReverseY failed after the open was told to check its cable)."""
    fault = CameraSetupFailedError(
        'Basler camera found, its post-open configuration failed: RuntimeError: ReverseY'
    )

    assert _camera_failure_cause(fault, False) == 'camera_setup_failed'
    words = str(CameraNotAvailableError('camera_setup_failed'))
    assert 'setting it up failed' in words
    assert 'cable' not in words and 'power' not in words
    # The support report carries the log to us; the person is never sent to it.
    assert 'log' not in words and 'support report' in words, words


def test_a_basler_that_opens_and_fails_its_configuration_raises_its_set_up(monkeypatch):
    """The open returned, so the failure is the set-up's, not the open's."""
    from _lumascope.drivers import pyloncamera

    _pylon_tl(monkeypatch, [MagicMock()])
    # a stand-in by design: pylon failing a node after the open is a fault the simulator cannot yet produce (it has no pylon)
    sdk_camera = MagicMock()
    sdk_camera.GetDeviceInfo.return_value.GetModelName.return_value = 'daA3840-45um'
    # No node is offered, so the connect goes on to the grab-state read its configuration opens with.
    sdk_camera.GetNodeMap.return_value.Contains.return_value = False
    sdk_camera.IsGrabbing.side_effect = pyloncamera.genicam.RuntimeException('Node not existing')
    monkeypatch.setattr(pyloncamera.pylon, 'InstantCamera', lambda _device: sdk_camera)
    cam = bare_pylon_camera()
    cam.active = None

    with pytest.raises(CameraSetupFailedError, match='its post-open configuration failed'):
        cam.connect()

    assert cam.active is None


def test_the_bring_up_tells_its_own_failure_as_lumaviewpros_not_the_cables():
    """A camera bring-up that raised outside the hardware's family is our own
    defect: its cause and words name LumaViewPro, never the USB cable."""
    fault = TypeError('scripted defect')

    assert _camera_failure_cause(fault, False) == 'camera_bring_up_failed'
    words = str(CameraNotAvailableError('camera_bring_up_failed'))
    assert INTERNAL_FAULT_SENTENCE in words
    assert 'USB' not in words
