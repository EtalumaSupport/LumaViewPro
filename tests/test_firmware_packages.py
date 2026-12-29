# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A build is read as its manifest states it, or refused
(`firmware_packages.read_package`)."""

import hashlib
import json
import shutil

import pytest

from _lumascope.drivers import bootloader, firmware_packages


def test_a_build_whose_file_is_not_the_one_its_manifest_states_is_refused(tmp_path, monkeypatch):
    """The manifest's size and hash are what an install writes by, so a
    file damaged in the installation is never handed on as the build."""
    build = firmware_packages.FIELD_LED_BUILD
    shutil.copytree(firmware_packages.BUILDS / build, tmp_path / build)
    monkeypatch.setattr(firmware_packages, 'BUILDS', tmp_path)
    assert firmware_packages.read_package(build).build
    commands = tmp_path / build / 'commands.mpy'
    data = commands.read_bytes()
    commands.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))

    with pytest.raises(
        ValueError, match=r'commands\.mpy is not the file the build manifest states'
    ):
        firmware_packages.read_package(build)


def test_the_motor_manifest_names_the_one_image_carried_and_it_is_the_builds_micropython():
    """A field motor board is moved to its build's MicroPython by the image
    the installation carries: the bytes the manifest states, for the
    board's chip, stating the MicroPython the build needs. A second image
    left beside it would ship for nothing."""
    motor = firmware_packages.BUILDS / firmware_packages.MOTOR_BUILD
    stated = json.loads((motor / 'MANIFEST.json').read_text())['image']
    carried = list(firmware_packages.BUILDS.parent.glob('*.uf2'))
    assert [path.name for path in carried] == [stated['name']]
    data = carried[0].read_bytes()
    assert (len(data), hashlib.sha256(data).hexdigest()) == (stated['size'], stated['sha256'])
    package = firmware_packages.read_package(firmware_packages.MOTOR_BUILD)
    judged = bootloader.judge_image(carried[0], runtime=package.micropython)
    assert judged.micropython == package.micropython
    assert stated['name'] not in package.files


def test_a_build_whose_image_is_not_the_one_its_manifest_states_is_refused(tmp_path, monkeypatch):
    """The image goes onto a board through its bootloader, which checks
    nothing of it: one damaged in the installation is never handed on."""
    build = firmware_packages.MOTOR_BUILD
    image = firmware_packages.read_package(build).image
    shutil.copytree(firmware_packages.BUILDS / build, tmp_path / 'el0940' / build)
    monkeypatch.setattr(firmware_packages, 'BUILDS', tmp_path / 'el0940')
    data = image.read_bytes()
    (tmp_path / image.name).write_bytes(data)
    assert firmware_packages.read_package(build).image == tmp_path / image.name
    (tmp_path / image.name).write_bytes(data[:-1] + bytes([data[-1] ^ 1]))

    with pytest.raises(ValueError, match=r'\.uf2 is not the file the build manifest states'):
        firmware_packages.read_package(build)
