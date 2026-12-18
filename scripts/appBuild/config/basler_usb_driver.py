"""Basler's USB camera driver package, laid out from Basler's driver MSI.

LumaViewPro's MSI adds Basler's driver with Windows' pnputil, as it adds the
Lumascope Classic's, so Windows' own ranking decides between it and any
driver already on the PC. Basler ships the package only inside its driver
MSI (``pylon_USB_Camera_Driver.msi``), which installs it by running
``dpinst /f``, forcing it over a newer driver; its files are stored whole
as Binary streams, and its ``P_ExtractFilesList_x64`` property names each
stream and the file name it is written under, ``<stream>=<file>``,
``;``-separated, ``dpinst.exe`` among them.

The build decompiles the MSI with its own WiX (``wix msi decompile -x``),
which writes the Binary streams to files and a ``.wxs`` naming each one's
file; this module reads that ``.wxs`` and copies every listed file but
``dpinst.exe`` into the package folder under its installed name. The
folder is then checked like the Classic's (``driver_package.py``).

Run by ``build.ps1``::

    python basler_usb_driver.py lay-out <the decompiled .wxs> <the package's folder>

It prints the names it wrote.
"""

from __future__ import annotations

import os
import shutil
import sys
from xml.etree import ElementTree

EXTRACT_LIST = 'P_ExtractFilesList_x64'
# Basler's installer program, unpacked beside the package to run it; the
# package is added by pnputil, so it is not carried.
INSTALLER_PROGRAM = 'dpinst.exe'
# The package's files, under their installed names: what Package.wxs installs
# to drivers\basler_usb\, one component each. An MSI whose package is other
# than these is refused, since a file laid out and not installed, or installed
# and not laid out, is met only when Windows refuses the package on a PC.
PACKAGE_FILES = (
    'plnu3v.sys',
    'plnu3v.inf',
    'plnu3v.cat',
    'PylonUsbRes.dll',
    'WdfCoInstaller01009.dll',
)
_WXS = '{http://wixtoolset.org/schemas/v4/wxs}'


def _refuse(subject: str, message: str) -> SystemExit:
    return SystemExit(f'FATAL: Basler USB driver MSI {subject}: {message}')


def lay_out(wxs_path: str, package_dir: str) -> list[str]:
    """Copy the driver package's files out of a decompiled MSI.

    Args:
        wxs_path: The ``.wxs`` ``wix msi decompile -x`` wrote for Basler's
            driver MSI.
        package_dir: The folder to write the package into; created, and
            refused if it holds anything already.

    Returns:
        The installed names written, in the MSI's order.

    Raises:
        SystemExit: The MSI lists no package (no ``P_ExtractFilesList_x64``),
            lists a package other than ``PACKAGE_FILES``, or lists a stream
            the decompile wrote no file for; or the folder is not empty.
    """
    root = ElementTree.parse(wxs_path).getroot()
    listing = [p.get('Value') for p in root.iter(f'{_WXS}Property') if p.get('Id') == EXTRACT_LIST]
    if len(listing) != 1 or not listing[0]:
        raise _refuse(wxs_path, f'holds no {EXTRACT_LIST}: it is not the driver MSI read here')
    pairs = []
    for entry in listing[0].split(';'):
        stream, sep, name = entry.partition('=')
        if not sep or not stream or not name:
            raise _refuse(wxs_path, f'{EXTRACT_LIST} entry {entry!r} is not <stream>=<file>')
        pairs.append((stream, name))
    package = [(stream, name) for stream, name in pairs if name.lower() != INSTALLER_PROGRAM]
    if sorted(name for _, name in package) != sorted(PACKAGE_FILES):
        raise _refuse(
            wxs_path,
            f'{EXTRACT_LIST} lists the package {[name for _, name in package]}, not '
            f'{list(PACKAGE_FILES)}: the installer carries those (Package.wxs)',
        )
    exported = {b.get('Id'): b.get('SourceFile') for b in root.iter(f'{_WXS}Binary')}
    folder = os.path.dirname(os.path.abspath(wxs_path))
    sources = []
    for stream, name in package:
        source = exported.get(stream)
        if not source or not os.path.isfile(os.path.join(folder, source)):
            raise _refuse(wxs_path, f'stream {stream} ({name}) was not exported by the decompile')
        sources.append((os.path.join(folder, source), name))
    os.makedirs(package_dir, exist_ok=True)
    if os.listdir(package_dir):
        raise _refuse(package_dir, 'the package folder is not empty')
    for source, name in sources:
        shutil.copyfile(source, os.path.join(package_dir, name))
    return [name for _, name in sources]


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == 'lay-out':
        print(' '.join(lay_out(sys.argv[2], sys.argv[3])))
    else:
        raise SystemExit(
            "usage: basler_usb_driver.py lay-out <the decompiled .wxs> <the package's folder>"
        )
