"""A Windows driver package the installer carries, checked before the MSI.

The installer adds two packages with Windows' pnputil, each from its own
folder: the Lumascope Classic's (``build_exe/fx2_driver/``, signed by
Etaluma and committed) and Basler's USB camera driver (laid out from
Basler's driver MSI at each build, ``basler_usb_driver.py``). Every build
runs ``check_driver_package`` over each folder, and so does the suite over
the committed one: three facts, each readable on any platform, without
which Windows refuses the package at install, where an installer action can
tell nobody.

Run by ``build.ps1``::

    python driver_package.py check <the package's folder>

It prints the package's ``DriverVer``.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import re
import sys

# Each value runs to the end of its line, the line's ending left as it is.
DRIVER_VER_LINE = re.compile(r'^(DriverVer[ \t]*=[ \t]*)([^\r\n]*)', re.MULTILINE)
_CATALOG_FILE_LINE = re.compile(r'^CatalogFile[ \t]*=[ \t]*([^\r\n]*)', re.MULTILINE)
_DRIVER_VER = re.compile(r'^(\d{2}/\d{2}/\d{4}),(\d+\.\d+\.\d+\.\d+)$')


def refuse(subject: str, message: str) -> SystemExit:
    """The build's refusal, naming the package or file it is about."""
    return SystemExit(f'FATAL: driver package {subject}: {message}')


def driver_ver(inf_path: str, text: str) -> tuple[str, str]:
    """The INF's one ``DriverVer``, as its date and its version.

    Raises:
        SystemExit: The INF holds no ``DriverVer`` line or several, or its
            value is not a real date and a four-part numeric version.
    """
    lines = DRIVER_VER_LINE.findall(text)
    if len(lines) != 1:
        raise refuse(inf_path, f'holds {len(lines)} DriverVer lines, not one')
    value = lines[0][1].strip()
    match = _DRIVER_VER.match(value)
    if match is None:
        raise refuse(inf_path, f'DriverVer {value!r} is not mm/dd/yyyy,a.b.c.d')
    try:
        datetime.datetime.strptime(match.group(1), '%m/%d/%Y')
    except ValueError:
        raise refuse(inf_path, f'DriverVer {value!r} names no real date') from None
    return match.group(1), match.group(2)


def check_driver_package(package_dir: str) -> str:
    """Refuse a package whose INF is not the one its catalog was signed over.

    The folder holds one INF. Three facts about it: its ``DriverVer`` is a
    real date and a four-part version; the catalog is the file its
    ``CatalogFile`` names, by its exact name (Windows reads it by that name,
    and macOS's file system would match it in another case); and the INF's
    SHA-256 is in the catalog's bytes, where the signing put it, so the INF
    is byte for byte the one signed.

    Args:
        package_dir: The folder holding the INF, its catalog and its files.

    Returns:
        The INF's ``DriverVer``.

    Raises:
        SystemExit: Naming the fact that fails.
    """
    infs = sorted(name for name in os.listdir(package_dir) if name.lower().endswith('.inf'))
    if len(infs) != 1:
        raise refuse(package_dir, f'holds {len(infs)} INF files, not one: {infs}')
    inf_path = os.path.join(package_dir, infs[0])
    with open(inf_path, 'rb') as f:
        inf = f.read()
    text = inf.decode('ascii')
    date, version = driver_ver(inf_path, text)
    catalogs = _CATALOG_FILE_LINE.findall(text)
    if len(catalogs) != 1:
        raise refuse(inf_path, f'holds {len(catalogs)} CatalogFile lines, not one')
    catalog_name = catalogs[0].strip().strip('"')
    if catalog_name not in os.listdir(package_dir):
        raise refuse(package_dir, f'holds no file named {catalog_name}, its CatalogFile')
    with open(os.path.join(package_dir, catalog_name), 'rb') as f:
        catalog = f.read()
    if hashlib.sha256(inf).digest() not in catalog:
        raise refuse(
            inf_path,
            f'is not the INF {catalog_name} was signed over: an INF changed after '
            'its signing is refused by Windows',
        )
    return f'{date},{version}'


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'check':
        print(check_driver_package(sys.argv[2]))
    else:
        raise SystemExit("usage: driver_package.py check <the package's folder>")
