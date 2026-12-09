# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The 5.0 firmware's builds this LumaViewPro carries: where they are, and which is which.

Each build is a folder of compiled modules, the two-statement ``main.py``
that starts them, and a ``MANIFEST.json`` naming the board, the build and
every file with its size and hash; the Firmware repo's
``tools/build_firmware_mpy.py`` writes them. They sit in the build's
``data`` folder, beside the board INI files, because every build ships
that folder whole: the simulator boots a simulated board from one, and an
LED board in the field is updated to one, so both read them here.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from _lumascope.lib.build_files import build_root

BUILDS: Final = build_root() / 'data' / 'firmware' / 'el0940'

MOTOR_BUILD: Final = 'motor'
# The LED build for the boards in the field, on the MicroPython they carry.
FIELD_LED_BUILD: Final = 'led-field'
# The same modules for a new unit's MicroPython, the latest.
FACTORY_LED_BUILD: Final = 'led-factory'
# An LED build for each MicroPython an LED board runs.
LED_BUILDS: Final = (FIELD_LED_BUILD, FACTORY_LED_BUILD)


# Where a .mpy file's header states its format's version.
_MPY_VERSION_AT = 1


@dataclass(frozen=True)
class FirmwarePackage:
    """One build as it is installed: what its manifest states, and its files.

    Attributes:
        board: The board the build is for, as its ``INFO`` states it.
        build: The build's id, as its ``INFO`` states it.
        micropython: The MicroPython its files were compiled by, the one
            the simulator boots it on.
        mpy_version: The .mpy format its compiled files are in, which a
            runtime loads only when its own is the same.
        files: Every file of the build by name, ``main.py`` among them.
    """

    board: str
    build: str
    micropython: str
    mpy_version: int
    files: Mapping[str, bytes]


def read_package(build: str) -> FirmwarePackage:
    """The build named ``build``, read from its folder.

    Raises:
        OSError: the folder, its manifest or a file it names cannot be read.
        ValueError: the manifest is not JSON, a file is not the size and
            hash the manifest states, or its compiled files are not all in
            one .mpy format.
    """
    folder = BUILDS / build
    manifest = json.loads((folder / 'MANIFEST.json').read_text())
    files = {}
    for name, stated in manifest['files'].items():
        data = (folder / name).read_bytes()
        if len(data) != stated['size'] or hashlib.sha256(data).hexdigest() != stated['sha256']:
            raise ValueError(f'{folder / name} is not the file the build manifest states')
        files[name] = data
    versions = {data[_MPY_VERSION_AT] for name, data in files.items() if name.endswith('.mpy')}
    if len(versions) != 1:
        raise ValueError(f'{folder}: its compiled files are in .mpy formats {sorted(versions)}')
    return FirmwarePackage(
        board=manifest['board'],
        build=manifest['build'],
        micropython=manifest['micropython'],
        mpy_version=versions.pop(),
        files=MappingProxyType(files),
    )
