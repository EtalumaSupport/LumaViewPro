# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every driver package the installer adds is the one its catalog was signed over.

The installer adds each package with Windows' pnputil from an action that
can tell nobody when Windows refuses it, so every build checks each package
folder first (``driver_package.check_driver_package``): the Lumascope
Classic's, committed, and Basler's USB camera driver, laid out from Basler's
MSI at the build. The committed package is the case here, since it is the
one signed package the repository holds.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SHIPPED_PACKAGE = REPO_ROOT / 'scripts' / 'appBuild' / 'build_exe' / 'fx2_driver'
SHIPPED_INF = SHIPPED_PACKAGE / 'Lumascope_Classic.inf'
SHIPPED_CAT = SHIPPED_PACKAGE / 'Lumascope_Classic.cat'

# build.ps1 runs the module by path; the test loads it the same way.
_spec = importlib.util.spec_from_file_location(
    'driver_package', REPO_ROOT / 'scripts' / 'appBuild' / 'config' / 'driver_package.py'
)
driver_package = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(driver_package)


def _package_copy(tmp_path, inf: bytes | None = None, catalog_name: str = SHIPPED_CAT.name):
    """The committed pair copied to its own folder, its INF's bytes optionally replaced."""
    package = tmp_path / 'package'
    package.mkdir()
    (package / SHIPPED_INF.name).write_bytes(SHIPPED_INF.read_bytes() if inf is None else inf)
    (package / catalog_name).write_bytes(SHIPPED_CAT.read_bytes())
    return package


def test_an_inf_whose_line_endings_changed_after_signing_is_refused(tmp_path):
    # A checkout that converts line endings changes every byte the catalog's
    # hash covers, and Windows then refuses the package at install.
    package = _package_copy(tmp_path, inf=SHIPPED_INF.read_bytes().replace(b'\r\n', b'\n'))

    with pytest.raises(SystemExit, match=r'is not the INF Lumascope_Classic\.cat was signed over'):
        driver_package.check_driver_package(str(package))


def test_a_catalog_named_in_another_case_than_the_infs_catalogfile_is_refused(tmp_path):
    # Inf2Cat writes the catalog's name in lower case; Windows reads the file
    # the INF names, and macOS's file system would match either.
    package = _package_copy(tmp_path, catalog_name='lumascope_classic.cat')

    with pytest.raises(SystemExit, match=r'holds no file named Lumascope_Classic\.cat'):
        driver_package.check_driver_package(str(package))


def test_a_driver_ver_that_names_no_real_date_is_refused(tmp_path):
    driver_ver = driver_package.check_driver_package(str(SHIPPED_PACKAGE))
    version = driver_ver.partition(',')[2]
    inf = SHIPPED_INF.read_bytes().replace(
        driver_ver.encode('ascii'), f'13/40/2026,{version}'.encode('ascii')
    )

    with pytest.raises(SystemExit, match='names no real date'):
        driver_package.check_driver_package(str(_package_copy(tmp_path, inf=inf)))


def test_a_folder_without_exactly_one_inf_is_refused_naming_what_it_holds(tmp_path):
    # The folder is the package: the check finds its INF, so a second INF
    # (a laid-out package with a stray copy) or none leaves no one INF to check.
    package = _package_copy(tmp_path)
    (package / 'other.INF').write_bytes(SHIPPED_INF.read_bytes())

    with pytest.raises(
        SystemExit, match=r"holds 2 INF files, not one: \['Lumascope_Classic\.inf', 'other\.INF'\]"
    ):
        driver_package.check_driver_package(str(package))

    empty = tmp_path / 'empty'
    empty.mkdir()
    with pytest.raises(SystemExit, match=r'holds 0 INF files, not one'):
        driver_package.check_driver_package(str(empty))
