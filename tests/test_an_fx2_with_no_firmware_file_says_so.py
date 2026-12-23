# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An FX2 whose firmware file is missing from the installation says so.

The FX2 runs the firmware the driver uploads at every connect. With the hex
file missing, the lookup raised a FileNotFoundError, which bring-up
classified as an absent camera: "Camera not found. Check USB cable and
power.", on a scope whose cable was fine and whose installation was not.
The lookup now raises the camera's firmware-missing fault, and bring-up
names it.

The simulated FX2 is the bus: it answers in its bootloader, so the driver
reaches the upload and looks for the file.
"""

import pathlib
import shutil

import pytest

from _lumascope.drivers import fx2driver
from _lumascope.drivers.exceptions import CameraFirmwareMissingError
from _lumascope.drivers.registry import DriverRegistry
from _lumascope.drivers.simulated_fx2 import SimulatedFX2Device, SimulatedFX2Transport
from _lumascope.modules.lumascope_api._lumascope import _camera_failure_cause

SHIPPED_HEX = pathlib.Path(__file__).resolve().parent.parent / 'firmware' / 'LumascopeClassic.hex'


@pytest.fixture
def no_firmware_file(monkeypatch, tmp_path):
    """A build whose files hold no firmware folder."""
    monkeypatch.setattr(fx2driver, 'build_root', lambda: tmp_path)
    return tmp_path


@pytest.fixture
def simulated_bus(monkeypatch):
    fx2driver._FX2Connection.release()
    monkeypatch.setattr(
        fx2driver, '_platform_transport', lambda: SimulatedFX2Transport(SimulatedFX2Device())
    )
    yield
    fx2driver._FX2Connection.release()


class _AbsentCamera:
    """Another camera driver, its camera not attached."""

    found = False


def test_the_connect_raises_the_firmware_fault_naming_the_file(no_firmware_file):
    with pytest.raises(CameraFirmwareMissingError, match=r'LumascopeClassic\.hex'):
        fx2driver._FX2Connection(SimulatedFX2Transport(SimulatedFX2Device()))


def test_an_older_versions_firmware_file_is_never_uploaded_in_its_place(no_firmware_file):
    # An upgrade can leave the older file behind. It holds a good image here,
    # so only its name keeps it off the camera.
    folder = no_firmware_file / 'firmware'
    folder.mkdir()
    shutil.copy(SHIPPED_HEX, folder / 'Lumascope600.hex')

    with pytest.raises(CameraFirmwareMissingError, match=r'LumascopeClassic\.hex'):
        fx2driver._FX2Connection(SimulatedFX2Transport(SimulatedFX2Device()))


def test_the_fault_names_the_build_roots_one_firmware_file_and_nowhere_else(no_firmware_file):
    with pytest.raises(CameraFirmwareMissingError) as caught:
        fx2driver._FX2Connection.find_firmware_path()

    assert caught.value.searched == (str(no_firmware_file / 'firmware' / 'LumascopeClassic.hex'),)


def test_bring_up_s_camera_cause_is_the_missing_firmware(no_firmware_file, simulated_bus):
    registry = DriverRegistry('camera')
    registry.register('pylon', priority=100)(_AbsentCamera)
    registry.register('fx2', priority=80)(fx2driver.FX2Camera)

    with pytest.raises(CameraFirmwareMissingError) as caught:
        registry.create('auto')

    assert _camera_failure_cause(caught.value, False) == 'camera_firmware_missing'
