# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The build lays Basler's USB camera driver package out of Basler's driver MSI.

The installer adds Basler's driver with pnputil, as it adds the Classic's,
where it chained Basler's MSI, whose fixed identity left every PC that had
the driver without a newer one, whose Repair failed when the PC's copy had
another file name, and whose ``dpinst /f`` forced its driver over a newer
one. Basler ships the package only inside that MSI, so each build
decompiles it with WiX (``wix msi decompile -x``) and
``basler_usb_driver.lay_out`` copies the package's files out under their
installed names, from the ``.wxs`` the decompile wrote. WiX's decompile runs
only on Windows, so the ``.wxs`` here is written in its shape, with the
extract list as Basler's 4.4.0 MSI holds it (its 11.4.0.1020 MSI lists the
same five files).

The installer then adds the package by its own pnputil command, before the
Classic's: the Classic's Etaluma trust prompt shows on PCs with no Classic,
and one command for both would let a declined prompt hold Basler's back.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re
from xml.etree import ElementTree

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG = REPO_ROOT / 'scripts' / 'appBuild' / 'config'

# build.ps1 runs the module by path; the test loads it the same way.
_spec = importlib.util.spec_from_file_location('basler_usb_driver', CONFIG / 'basler_usb_driver.py')
basler_usb_driver = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(basler_usb_driver)

# Basler's MSI's P_ExtractFilesList_x64, as its Property table holds it.
BASLER_EXTRACT_LIST = (
    'dpinst.exe_x64=dpinst.exe;plnu3v.sys_x64=plnu3v.sys;plnu3v.inf_x64=plnu3v.inf;'
    'plnu3v.cat_x64=plnu3v.cat;PyUsbRes.dll_x64=PylonUsbRes.dll;'
    'WdfCoInst_.dll_x64=WdfCoInstaller01009.dll'
)
PACKAGE_FILES = [
    'plnu3v.sys',
    'plnu3v.inf',
    'plnu3v.cat',
    'PylonUsbRes.dll',
    'WdfCoInstaller01009.dll',
]


def _decompiled(tmp_path, extract_list=BASLER_EXTRACT_LIST, *, unexported=()):
    """A decompiled MSI's folder: one file per listed stream, and the .wxs naming each."""
    folder = tmp_path / 'msi'
    (folder / 'Binary').mkdir(parents=True)
    binaries = []
    for entry in extract_list.split(';'):
        stream = entry.partition('=')[0]
        source = folder / 'Binary' / stream
        if stream not in unexported:
            source.write_bytes(f'bytes of {stream}'.encode('ascii'))
        binaries.append(f'<Binary Id="{stream}" SourceFile="{source}" />')
    wxs = folder / 'decompiled.wxs'
    wxs.write_text(
        '<Wix xmlns="http://wixtoolset.org/schemas/v4/wxs"><Package>'
        f'<Property Id="P_ExtractFilesList_x64" Value="{extract_list}" />'
        f'{"".join(binaries)}</Package></Wix>',
        encoding='utf-8',
    )
    return wxs


def test_the_package_is_every_listed_file_but_basler_s_installer_under_its_installed_name(
    tmp_path,
):
    package = tmp_path / 'package'

    written = basler_usb_driver.lay_out(str(_decompiled(tmp_path)), str(package))

    assert written == PACKAGE_FILES
    assert sorted(p.name for p in package.iterdir()) == sorted(PACKAGE_FILES)
    assert (package / 'PylonUsbRes.dll').read_bytes() == b'bytes of PyUsbRes.dll_x64'


def test_an_msi_that_lists_no_package_is_refused(tmp_path):
    wxs = _decompiled(tmp_path)
    wxs.write_text(wxs.read_text().replace('P_ExtractFilesList_x64', 'P_Other'))

    with pytest.raises(SystemExit, match='holds no P_ExtractFilesList_x64'):
        basler_usb_driver.lay_out(str(wxs), str(tmp_path / 'package'))


def test_a_listed_stream_the_decompile_did_not_export_is_refused_naming_it(tmp_path):
    wxs = _decompiled(tmp_path, unexported=('plnu3v.cat_x64',))

    with pytest.raises(
        SystemExit, match=r'stream plnu3v\.cat_x64 \(plnu3v\.cat\) was not exported'
    ):
        basler_usb_driver.lay_out(str(wxs), str(tmp_path / 'package'))


def test_an_msi_whose_package_is_not_the_one_the_installer_carries_is_refused(tmp_path):
    # Package.wxs installs PACKAGE_FILES; a file the MSI adds, or one it drops,
    # would leave a package Windows refuses on a customer's PC.
    added = BASLER_EXTRACT_LIST + ';plnu3v_win7.inf_x64=plnu3v_win7.inf'

    with pytest.raises(SystemExit, match=r"lists the package .*'plnu3v_win7\.inf'\], not"):
        basler_usb_driver.lay_out(str(_decompiled(tmp_path, added)), str(tmp_path / 'package'))


def test_a_package_folder_already_holding_files_is_refused(tmp_path):
    # The folder is the package the check reads and the MSI carries, so a
    # file left from elsewhere would ship beside Basler's.
    package = tmp_path / 'package'
    package.mkdir()
    (package / 'stray.dll').write_bytes(b'x')

    with pytest.raises(SystemExit, match='the package folder is not empty'):
        basler_usb_driver.lay_out(str(_decompiled(tmp_path)), str(package))


def _build_ps1_code() -> str:
    text = (REPO_ROOT / 'scripts' / 'appBuild' / 'build.ps1').read_text(encoding='utf-8')
    return '\n'.join(line for line in text.splitlines() if not line.lstrip().startswith('#'))


def test_a_build_without_exactly_one_basler_driver_msi_is_refused_before_it_starts():
    # pin-justified: build.ps1 runs on the Windows build box, not here. A
    # build with none would ship an installer whose Basler cameras find no
    # driver; with two, whichever a folder listing names first.
    code = _build_ps1_code()

    find = code.index('$pylon_files = @(Get-ChildItem -Path $deps -File -Filter "*pylon*USB*.msi"')
    refusal = code.index('if (-not $signing_mode -and $pylon_files.Count -ne 1) {', find)
    assert 'Exit 1' in code[refusal : code.index('\n}\n', refusal)]
    assert refusal < code.index('Write-Phase "PyInstaller"')


def test_every_build_lays_out_and_checks_the_basler_package_before_the_msi():
    # pin-justified: build.ps1 and WiX run on the Windows build box, not here.
    code = _build_ps1_code()

    steps = [
        '& $wix_exe msi decompile $pylon_msi -x $basler_msi_dir -o $basler_wxs',
        'basler_usb_driver.py") lay-out $basler_wxs $basler_package',
        '$basler_driver_ver = & $venv_python $driver_package_py check $basler_package',
        "$msi_args += @('-out', $msi, 'Package.wxs', 'Folders.wxs')",
    ]
    at = [code.index(step) for step in steps]
    assert at == sorted(at)
    for step in steps[:3]:
        line = code[code.index(step) :].split('\n', 2)[1]
        assert re.match(r'if \(\$LASTEXITCODE -ne 0\) \{ Write-Host "ERROR: .*Exit 1 \}$', line), (
            step
        )


WIX = '{http://wixtoolset.org/schemas/v4/wxs}'
BUILD_EXE = REPO_ROOT / 'scripts' / 'appBuild' / 'build_exe'


def test_the_msi_adds_basler_s_package_by_its_own_pnputil_before_the_classics_and_never_removes_it():
    # pin-justified: the WiX sources run in Windows Installer on the build
    # box, not here.
    package = ElementTree.parse(BUILD_EXE / 'wix' / 'Package.wxs').getroot()
    folders = {d.get('Id'): d for d in package.iter(f'{WIX}Directory')}

    basler = folders['BaslerUsbDriverSubDir']
    assert basler.get('Name') == 'basler_usb'
    assert basler in list(folders['DriversDir'])
    # The layout refuses any other package, so the two lists are one.
    assert sorted(PACKAGE_FILES) == sorted(basler_usb_driver.PACKAGE_FILES)
    assert sorted(f.get('Source') for f in basler.iter(f'{WIX}File')) == sorted(
        f'$(var.BaslerUsbDriverDir)\\{name}' for name in PACKAGE_FILES
    )
    (inf,) = [f for f in basler.iter(f'{WIX}File') if f.get('Source').endswith('plnu3v.inf')]
    actions = {a.get('Id'): a for a in package.iter(f'{WIX}CustomAction')}
    add = actions['InstallBaslerUsbDriver']
    assert add.get('ExeCommand') == (
        f'"[System64Folder]pnputil.exe" /add-driver "[#{inf.get("Id")}]" /install'
    )
    assert (add.get('Execute'), add.get('Impersonate'), add.get('Return')) == (
        'deferred',
        'no',
        'ignore',
    )
    scheduled = {c.get('Action'): c for c in package.iter(f'{WIX}Custom')}
    assert scheduled['InstallBaslerUsbDriver'].get('After') == 'InstallFiles'
    assert scheduled['InstallBaslerUsbDriver'].get('Condition') == 'NOT REMOVE="ALL"'
    assert scheduled['InstallFx2Driver'].get('After') == 'InstallBaslerUsbDriver'
    # Other Basler software uses the driver, so no action removes it.
    assert not [
        a
        for a in actions.values()
        if 'Basler' in a.get('Id') and a.get('Id') != 'InstallBaslerUsbDriver'
    ]


def test_the_bundle_chains_no_driver_msi_and_the_build_hands_the_msi_the_package():
    # pin-justified: Bundle.wxs and build.ps1 run on the Windows build box,
    # not here. The chained Basler MSI is what failed Repair and forced its
    # driver; the bundle's one MSI is LumaViewPro's, which carries the package.
    bundle = ElementTree.parse(BUILD_EXE / 'wix' / 'Bundle.wxs').getroot()
    code = _build_ps1_code()

    assert [m.get('Id') for m in bundle.iter(f'{WIX}MsiPackage')] == ['LVP']
    assert '"BaslerUsbDriverDir=$basler_package"' in code
    assert 'PylonDriverDir' not in code
    assert 'if ($vc_redist_exe) {\n    Write-Host "`n--- WiX Bundle ---"' in code
