# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The installer sets lumaviewpro.exe to the high-performance GPU for every Windows account.

Windows keeps its GPU preference per user, and the per-machine MSI wrote it
into the installing account's HKCU alone, so on a lab PC every other account
drew the live view on the integrated GPU. The package now writes it twice
from one spelling: at install for the installing account (permanent, so an
uninstall leaves it as it leaves everyone else's, and recording that
account's Active Setup version so it is not written again), and through
Active Setup at every other account's next sign-in, as Windows' own
``reg.exe`` run as that account.
"""

from __future__ import annotations

import pathlib
import re
import shlex
from xml.etree import ElementTree

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGE_WXS = REPO_ROOT / 'scripts' / 'appBuild' / 'build_exe' / 'wix' / 'Package.wxs'
WIX = '{http://wixtoolset.org/schemas/v4/wxs}'
DEFINE = re.compile(r'<\?define\s+(\w+)\s*=\s*"([^"]*)"\s*\?>')


def _preprocessed_package() -> ElementTree.Element:
    """Package.wxs as WiX's preprocessor hands it on: each ``$(var.X)`` its ``<?define?>``."""
    text = PACKAGE_WXS.read_text(encoding='utf-8-sig')
    for name, value in DEFINE.findall(text):
        text = text.replace(f'$(var.{name})', value)
    return ElementTree.fromstring(text)


def _values(component: ElementTree.Element) -> dict[tuple[str, str, str], str]:
    """Each registry value the component writes: (root, key, name) to its data."""
    written = {}
    for key in component.iter(f'{WIX}RegistryKey'):
        for value in key.iter(f'{WIX}RegistryValue'):
            written[key.get('Root'), key.get('Key'), value.get('Name', '')] = value.get('Value')
    for value in component.findall(f'{WIX}RegistryValue'):
        written[value.get('Root'), value.get('Key'), value.get('Name', '')] = value.get('Value')
    return written


def test_every_account_gets_the_preference_the_installing_account_gets():
    # pin-justified: the WiX sources run in Windows Installer on the build
    # box, and Active Setup at a Windows sign-in, not here.
    package = _preprocessed_package()
    components = {c.get('Id'): c for c in package.iter(f'{WIX}Component')}

    installing = components['GpuPref']
    assert installing.get('Permanent') == 'yes'
    (preference,) = [
        (key, name, data)
        for (root, key, name), data in _values(installing).items()
        if root == 'HKCU' and key == r'Software\Microsoft\DirectX\UserGpuPreferences'
    ]
    key, name, data = preference
    assert (name, data) == ('[INSTALLFOLDER]lumaviewpro.exe', 'GpuPreference=2;')

    every = components['GpuPrefEveryAccount']
    stored = _values(every)
    (active_setup_key,) = {k for (root, k, _) in stored if root == 'HKLM'}
    assert active_setup_key.startswith('Software\\Microsoft\\Active Setup\\Installed Components\\{')
    version = stored['HKLM', active_setup_key, 'Version']
    assert stored['HKLM', active_setup_key, 'IsInstalled'] == '1'
    # The installing account is recorded as written, at the same version,
    # so its sign-in does not overwrite a choice it makes after the install.
    assert _values(installing)['HKCU', active_setup_key, 'Version'] == version

    assert shlex.split(stored['HKLM', active_setup_key, 'StubPath']) == [
        '[System64Folder]reg.exe',
        'add',
        f'HKCU\\{key}',
        '/v',
        name,
        '/t',
        'REG_SZ',
        '/d',
        data,
        '/f',
    ]
