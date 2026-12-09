# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Windows version resource of each exe the release build makes.

Explorer's Details tab, Task Manager and Windows' own prompts read an exe's
company, product and version from its version resource; an exe without one
shows them blank. ``build.ps1`` writes ``VERSION_FILE`` into the clone before
PyInstaller runs, holding the company (the name on Etaluma's certificate, the
one value the MSI and the bundle are also given), the installed product's name
(the MSI's and the bundle's ProductName), ``version.txt``'s first line
and the installer's four-part version (``Get-InstallerVersion``, the one rule
for it). The release spec passes ``exe_version_info`` to each ``EXE(...)``, and
``build.ps1`` reads each exe's resource back and refuses the build when it is
not what it handed over.

A spec run by hand has no version file and builds its exes with no resource,
the rule ``build_id.txt`` already follows: a hand run is not a build event.
"""

from __future__ import annotations

import json
import os

VERSION_FILE = 'exe_version.json'


def exe_version_strings(build_root: str, exe_name: str, description: str) -> dict[str, str] | None:
    """Return the resource's string table for ``exe_name``, or None with no version file.

    ``description`` is the exe's FileDescription with ``{product}`` where the
    product's name goes, so the name is the build's one spelling.

    Raises:
        SystemExit: the version file is there but is not the build's handoff,
            or its four-part version is not four integers.
    """
    path = os.path.join(build_root, VERSION_FILE)
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as file:
        handoff = json.load(file)
    try:
        company = handoff['company']
        product = handoff['product']
        version = handoff['version']
        file_version = handoff['file_version']
    except KeyError as missing:
        raise SystemExit(
            f'{path} names no {missing}: '
            'build.ps1 writes company, product, version and file_version.'
        ) from None
    file_version_parts(file_version)
    return {
        'CompanyName': company,
        'FileDescription': description.format(product=product),
        'FileVersion': file_version,
        'InternalName': exe_name,
        'LegalCopyright': f'\N{COPYRIGHT SIGN} {company}',
        'OriginalFilename': f'{exe_name}.exe',
        'ProductName': product,
        'ProductVersion': version,
    }


def file_version_parts(file_version: str) -> tuple[int, int, int, int]:
    """Return the four integers of a four-part version, as the fixed file info holds them.

    Raises:
        SystemExit: the version is not four integers joined by dots.
    """
    parts = file_version.split('.')
    if len(parts) != 4 or not all(part.isdigit() for part in parts):
        raise SystemExit(
            f"The exe's file version must be four integers, Major.Minor.Patch.Revision: {file_version!r}."
        )
    major, minor, patch, revision = (int(part) for part in parts)
    return major, minor, patch, revision


def exe_version_info(build_root: str, exe_name: str, description: str):
    """Return the ``VSVersionInfo`` PyInstaller's ``EXE(version=...)`` takes, or None with no version file."""
    strings = exe_version_strings(build_root, exe_name, description)
    if strings is None:
        return None
    # Imported here: PyInstaller's version-resource module needs pefile,
    # which only the Windows build environment installs.
    from PyInstaller.utils.win32.versioninfo import (
        FixedFileInfo,
        StringFileInfo,
        StringStruct,
        StringTable,
        VarFileInfo,
        VarStruct,
        VSVersionInfo,
    )

    parts = file_version_parts(strings['FileVersion'])
    # 0x0409 US English with code page 1200, Unicode: the language and
    # code page every string is stored in, named the same in both tables.
    return VSVersionInfo(
        ffi=FixedFileInfo(filevers=parts, prodvers=parts),
        kids=[
            StringFileInfo(
                [
                    StringTable(
                        '040904B0', [StringStruct(name, value) for name, value in strings.items()]
                    )
                ]
            ),
            VarFileInfo([VarStruct('Translation', [0x0409, 1200])]),
        ],
    )
