# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every exe the Windows release build makes states who made it and which release it is.

``build.ps1`` hands the spec the company, the release and its four parts in
``exe_version.json``; ``exe_version_info`` turns that into each exe's version
resource, which Explorer's Details tab and Windows' prompts read. An ``EXE``
left without it ships a blank resource and every build still succeeds, so the
spec is held to it here. The MSI and the bundle take the same company from the
build, never a spelling of their own. PyInstaller and WiX do not run here, and
PyInstaller's resource classes need pefile, which only the Windows build
installs; ``build.ps1`` reads each built exe's resource back on Windows.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import pathlib
import re

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG = REPO_ROOT / 'scripts' / 'appBuild' / 'config'
SPEC = CONFIG / 'lumaviewpro_win_release.spec'
WIX = REPO_ROOT / 'scripts' / 'appBuild' / 'build_exe' / 'wix'


def _load_exe_version_info():
    # The spec imports it from its folder by path; the test does the same.
    spec = importlib.util.spec_from_file_location(
        'exe_version_info', CONFIG / 'exe_version_info.py'
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


exe_version_info = _load_exe_version_info()


def _write_handoff(root: pathlib.Path, **handoff) -> None:
    (root / exe_version_info.VERSION_FILE).write_text(json.dumps(handoff), encoding='utf-8')


def test_every_exe_the_spec_builds_is_given_the_version_resource():
    tree = ast.parse(SPEC.read_text(encoding='utf-8'))
    exes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'EXE'
    ]
    assert exes, 'the release spec builds no EXE'
    unversioned = []
    for exe in exes:
        version = next(
            (keyword.value for keyword in exe.keywords if keyword.arg == 'version'), None
        )
        if not (
            isinstance(version, ast.Call)
            and isinstance(version.func, ast.Name)
            and version.func.id == 'exe_version_info'
        ):
            unversioned.append(f'line {exe.lineno}')
    assert not unversioned, f'EXE(...) without version=exe_version_info(...): {unversioned}'


def test_the_resource_states_the_company_product_and_release_handed_over(tmp_path):
    _write_handoff(
        tmp_path, company='Etaluma, Inc.', version='4.0.0-beta51', file_version='4.0.0.51'
    )

    strings = exe_version_info.exe_version_strings(str(tmp_path), 'lumaviewpro', 'LumaViewPro')

    assert strings == {
        'CompanyName': 'Etaluma, Inc.',
        'FileDescription': 'LumaViewPro',
        'FileVersion': '4.0.0.51',
        'InternalName': 'lumaviewpro',
        'LegalCopyright': '\N{COPYRIGHT SIGN} Etaluma, Inc.',
        'OriginalFilename': 'lumaviewpro.exe',
        'ProductName': 'LumaViewPro',
        'ProductVersion': '4.0.0-beta51',
    }
    assert exe_version_info.file_version_parts(strings['FileVersion']) == (4, 0, 0, 51)


def test_a_spec_run_by_hand_builds_its_exes_with_no_resource(tmp_path):
    assert exe_version_info.exe_version_info(str(tmp_path), 'lumaviewpro', 'LumaViewPro') is None


def test_a_file_version_that_is_not_four_integers_is_refused(tmp_path):
    _write_handoff(tmp_path, company='Etaluma, Inc.', version='4.0.0-beta51', file_version='4.0.0')

    with pytest.raises(SystemExit, match=r"four integers.*'4\.0\.0'"):
        exe_version_info.exe_version_strings(str(tmp_path), 'lumaviewpro', 'LumaViewPro')


def test_a_handoff_missing_the_company_is_refused(tmp_path):
    _write_handoff(tmp_path, version='4.0.0-beta51', file_version='4.0.0.51')

    with pytest.raises(SystemExit, match="names no 'company'"):
        exe_version_info.exe_version_strings(str(tmp_path), 'lumaviewpro', 'LumaViewPro')


def test_the_msi_and_the_bundle_take_their_manufacturer_from_the_build():
    build = (REPO_ROOT / 'scripts' / 'appBuild' / 'build.ps1').read_text(encoding='utf-8-sig')
    for wxs in ('Package.wxs', 'Bundle.wxs'):
        source = (WIX / wxs).read_text(encoding='utf-8-sig')
        assert '$(var.Manufacturer)' in source, f'{wxs} no longer names its Manufacturer'
        assert not re.search(r'<\?define\s+Manufacturer\b', source), (
            f'{wxs} defines a Manufacturer of its own'
        )
    # Both wix builds, the MSI's and the bundle's, pass the one company.
    assert build.count('\'-d\', "Manufacturer=$publisher_name"') == 2
