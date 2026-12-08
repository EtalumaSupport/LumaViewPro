"""The Windows binaries the repository commits into the app.

Every Windows binary Etaluma builds ships signed by Etaluma. A signed
build signs the executables PyInstaller makes; a binary committed into the
app (today the Classic's ``libusb-1.0.dll``, built by Etaluma from libusb's
source with a patch) is signed once, by ``build.ps1 -SignCommittedBinaries``,
and committed signed. Windows' Smart App Control refuses to load an
unsigned file the cloud has never seen, and a binary only Etaluma ships is
always one: the refusal is a "Bad Image" dialog where the library loads,
and no Classic runs.

A binary is found by its header, not its name, so one committed later is
found without anyone listing it. The app's tree is ``src/``, laid out at
the install's root by the release spec (``contents_directory='.'``), so a
file's path under ``src/`` is its path under the install folder. The
build's clone has no ``.git``, so the walk reads the files on disk.

Run by ``build.ps1``::

    python committed_binaries.py <the clone's root>

It prints each binary's path under ``src/``, one a line, ``/`` separated.
"""

from __future__ import annotations

import os
import sys

APP_TREE = 'src'
# The DOS header: 'MZ', and at offset 0x3C the offset of the PE signature.
_DOS_MAGIC = b'MZ'
_PE_OFFSET_AT = 0x3C
_PE_SIGNATURE = b'PE\0\0'


def is_windows_binary(path: str) -> bool:
    """Whether *path* is a Windows executable (an exe, DLL or .pyd), read from its header."""
    with open(path, 'rb') as f:
        header = f.read(_PE_OFFSET_AT + 4)
        if len(header) < _PE_OFFSET_AT + 4 or not header.startswith(_DOS_MAGIC):
            return False
        f.seek(int.from_bytes(header[_PE_OFFSET_AT:], 'little'))
        return f.read(len(_PE_SIGNATURE)) == _PE_SIGNATURE


def windows_binaries(root: str) -> list[str]:
    """Every Windows binary under *root*'s ``src/``, as sorted ``/``-separated paths under it."""
    tree = os.path.join(root, APP_TREE)
    found = []
    for folder, dirs, files in os.walk(tree):
        dirs.sort()
        for name in files:
            path = os.path.join(folder, name)
            if os.path.isfile(path) and not os.path.islink(path) and is_windows_binary(path):
                found.append(os.path.relpath(path, tree).replace(os.sep, '/'))
    return sorted(found)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('usage: committed_binaries.py <the clone root>')
    for relative in windows_binaries(sys.argv[1]):
        print(relative)
