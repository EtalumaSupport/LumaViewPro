# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A Lumascope Classic not on LumaViewPro's driver is refused, saying which.

Windows binds the FX2's bootloader (8613) and its running firmware (EA17)
each on its own, and pyusb sees a device only through a driver libusb can
drive, so a scope on no driver, or on one the stream cannot use, came up as
"Camera not found. Check USB cable and power." The connect reads both
bindings, logs them, and refuses a present device on anything but
LumaViewPro's package, on both identities, whatever else could drive it:
LumaView's libusbK and a Zadig WinUSB binding alike, so a package installed
after ours is caught and Repair takes the identity back. Ours bound and not
started by Windows (a problem code, 31 when its driver could not be loaded)
is refused the same, naming the code.

The simulated FX2 is the bus, its binding a fault door; the Windows
transport's own read is stood in where SetupAPI is absent.
"""

from types import SimpleNamespace

import pytest

from _lumascope.drivers import fx2driver
from _lumascope.drivers.exceptions import CameraUsbDriverUnusableError
from _lumascope.drivers.registry import DriverRegistry
from _lumascope.drivers.simulated_fx2 import SimulatedFX2Device, SimulatedFX2Transport
from _lumascope.drivers.usb_driver_binding import (
    FX2_BOOTLOADER,
    FX2_FIRMWARE,
    DeviceBinding,
    refuse_unusable,
    unusable,
)
from _lumascope.modules.exceptions import CameraNotAvailableError
from _lumascope.modules.lumascope_api._lumascope import _camera_failure_cause
from tests import usb_stub
from tests.camera_fakes import bundled_libusb_in_use


class _AbsentCamera:
    """Another camera driver, its camera not attached."""

    found = False


def _simulated(identity, service, problem_code=None) -> SimulatedFX2Transport:
    transport = SimulatedFX2Transport(SimulatedFX2Device())
    transport.bind(identity, service, problem_code)
    return transport


def test_a_bootloader_on_no_driver_is_refused_naming_it():
    with pytest.raises(
        CameraUsbDriverUnusableError, match=r'Lumascope Classic \(Bootloader\) .*no driver'
    ):
        fx2driver._FX2Connection(_simulated(FX2_BOOTLOADER, None, 28))


def test_a_running_firmware_on_libusbk_is_refused_once_it_re_enumerates():
    transport = _simulated(FX2_FIRMWARE, 'libusbK')

    with pytest.raises(CameraUsbDriverUnusableError, match=r"libusbK.*not LumaViewPro's"):
        fx2driver._FX2Connection(transport)
    assert transport.device.uploads == 1


def test_a_bootloader_on_libusbk_is_refused_before_the_upload():
    # libusb could upload through it, and it is still LumaView's package.
    transport = _simulated(FX2_BOOTLOADER, 'libusbK')

    with pytest.raises(
        CameraUsbDriverUnusableError, match=r"Bootloader\) .*libusbK.*not LumaViewPro's"
    ):
        fx2driver._FX2Connection(transport)
    assert transport.device.uploads == 0


def test_bring_up_names_the_driver_not_an_absent_camera(monkeypatch):
    fx2driver._FX2Connection.release()
    monkeypatch.setattr(
        fx2driver, '_platform_transport', lambda: _simulated(FX2_BOOTLOADER, 'usbccgp')
    )
    registry = DriverRegistry('camera')
    registry.register('pylon', priority=100)(_AbsentCamera)
    registry.register('fx2', priority=80)(fx2driver.FX2Camera)
    try:
        with pytest.raises(CameraUsbDriverUnusableError) as caught:
            registry.create('auto')
    finally:
        fx2driver._FX2Connection.release()

    cause = _camera_failure_cause(caught.value, False)
    notice = CameraNotAvailableError(cause, detail=caught.value.refused_words)
    assert cause == 'camera_driver_unusable'
    assert notice.title == 'Camera Driver Not Usable'
    said = str(notice)
    assert 'Windows has the Lumascope Classic (Bootloader) on' in said, said
    assert (
        "not LumaViewPro's" in said and 'please install LumaViewPro with its installer' in said
    ), said
    assert 'log' not in said, said


def test_our_driver_windows_did_not_start_is_refused_naming_its_problem_code():
    # Seen on the build PC 2026-11-11: our package bound, code 31, and the
    # scope told "No Hardware Detected".
    transport = _simulated(FX2_BOOTLOADER, 'WinUSB', 31)

    with pytest.raises(
        CameraUsbDriverUnusableError,
        match=r"Bootloader\) .*LumaViewPro's, not started by Windows, problem code 31 "
        r'\(This device is not working properly because Windows cannot load the drivers',
    ):
        fx2driver._FX2Connection(transport)
    assert transport.device.uploads == 0


def test_bring_up_tells_our_driver_not_started_as_the_driver(monkeypatch):
    fx2driver._FX2Connection.release()
    monkeypatch.setattr(
        fx2driver, '_platform_transport', lambda: _simulated(FX2_BOOTLOADER, 'WinUSB', 31)
    )
    registry = DriverRegistry('camera')
    registry.register('fx2', priority=80)(fx2driver.FX2Camera)
    try:
        with pytest.raises(CameraUsbDriverUnusableError) as caught:
            registry.create('auto')
    finally:
        fx2driver._FX2Connection.release()

    cause = _camera_failure_cause(caught.value, False)
    notice = CameraNotAvailableError(cause, detail=caught.value.refused_words)
    assert cause == 'camera_driver_unusable'
    # Windows' own sentence for the problem code, in place of the log's.
    said = str(notice)
    assert (
        "Windows has the Lumascope Classic (Bootloader) on LumaViewPro's driver, which "
        'Windows did not start (This device is not working properly because Windows cannot '
        'load the drivers'
    ) in said, said
    assert 'log' not in said, said


def test_a_problem_code_of_zero_or_none_is_a_started_driver():
    started = [
        _binding(FX2_FIRMWARE, present=True, service='WinUSB', ours=True, problem_code=code)
        for code in (None, 0)
    ]
    not_started = _binding(FX2_FIRMWARE, present=True, service='WinUSB', ours=True, problem_code=31)

    assert unusable([*started, not_started]) == [not_started]


def _binding(identity, *, present, service, ours=False, problem_code=None):
    return DeviceBinding(
        instance_id=f'{identity}\\5&1&0&1',
        present=present,
        service=service,
        provider=None,
        inf=None,
        version=None,
        date=None,
        problem_code=problem_code,
        problem_status=None,
        location=None,
        parent=None,
        interface_guids=None,
        ours=ours,
        unreadable=(),
    )


def test_a_winusb_binding_from_another_package_is_refused():
    # A Zadig binding is WinUSB, which the stream could read, and not ours.
    zadig = _binding(FX2_FIRMWARE, present=True, service='WinUSB')

    with pytest.raises(CameraUsbDriverUnusableError, match=r"WinUSB.*not LumaViewPro's"):
        refuse_unusable({FX2_FIRMWARE: [zadig]})


def test_the_windows_transport_refuses_a_present_device_and_not_a_past_one(monkeypatch):
    seen = {
        FX2_BOOTLOADER: [_binding(FX2_BOOTLOADER, present=False, service=None)],
        FX2_FIRMWARE: [_binding(FX2_FIRMWARE, present=True, service=None)],
    }
    # a stand-in by design: SetupAPI, absent off Windows; it lists no other
    # identity (no Classic left running LumaView's firmware).
    monkeypatch.setattr(
        '_lumascope.drivers.windows_usb.device_bindings', lambda identity: seen.get(identity, [])
    )
    # a stand-in by design: the USB bus, on which nothing is found.
    monkeypatch.setattr(
        fx2driver,
        'usb',
        SimpleNamespace(
            core=SimpleNamespace(
                find=lambda find_all=False, **kw: iter(()) if find_all else None,
                NoBackendError=ValueError,
            ),
            util=SimpleNamespace(dispose_resources=lambda dev: None),
        ),
        raising=False,
    )

    with pytest.raises(CameraUsbDriverUnusableError) as refused:
        fx2driver._FX2Connection(fx2driver._WinUsbTransport())
    seen[FX2_FIRMWARE] = []
    with pytest.raises(fx2driver._FX2AbsentError):
        fx2driver._FX2Connection(fx2driver._WinUsbTransport())

    assert 'Lumascope Classic USB\\VID_04B4&PID_EA17' in str(refused.value)
    assert 'Bootloader' not in str(refused.value)


class _RunningFirmware(usb_stub.Device):
    """A pyusb device: the FX2 running its firmware, on WinUSB."""

    def is_kernel_driver_active(self, interface):
        return False

    def set_configuration(self):
        pass


def test_a_running_scope_is_not_refused_for_an_unbound_bootloader_identity(monkeypatch):
    # 8613 is every EEPROM-less Cypress FX2's bootloader: an unbound one may
    # be another vendor's board, and says nothing about a Lumascope already
    # running its firmware, as it is after an earlier launch.
    seen = {
        FX2_BOOTLOADER: [_binding(FX2_BOOTLOADER, present=True, service=None)],
        FX2_FIRMWARE: [_binding(FX2_FIRMWARE, present=True, service='WinUSB', ours=True)],
    }
    # a stand-in by design: SetupAPI, absent off Windows.
    monkeypatch.setattr(
        '_lumascope.drivers.windows_usb.device_bindings', lambda identity: seen[identity]
    )
    bundled_libusb_in_use(monkeypatch)
    # a stand-in by design: the USB bus, holding the running firmware.
    monkeypatch.setattr(
        fx2driver,
        'usb',
        SimpleNamespace(
            core=SimpleNamespace(
                find=lambda idVendor, idProduct, backend: (
                    _RunningFirmware() if idProduct == fx2driver.PID_APP else None
                ),
                USBError=OSError,
            ),
            util=SimpleNamespace(
                claim_interface=lambda dev, i: None, dispose_resources=lambda dev: None
            ),
        ),
        raising=False,
    )

    fx2driver._FX2Connection(fx2driver._WinUsbTransport())
