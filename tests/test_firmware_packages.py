# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A build is read as its manifest states it, or refused
(`firmware_packages.read_package`)."""

import shutil

import pytest

from _lumascope.drivers import firmware_packages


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
