# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The FX2 driver's libusb load, run against the real bundled library.

The fake-module tests in ``test_fx2_driver.py`` prove the load's decisions;
they cannot see what ctypes does with the handles. pyusb and python-libusb1
each declare argument types on the functions of the library handle they
hold, so one handle shared between them leaves pyusb calling with
python-libusb1's structure types, and every descriptor read raises
ArgumentError -- no FX2 connects, and no hardware is needed to see it. A
fresh interpreter decides the driver's gate, then reads the declarations
each binding now has.

And the load is the first reach's, never the import's: on a Windows PC
whose Smart App Control refuses the unsigned DLL, a load stops the process
on Windows' modal box, so importing the package -- which every host and the
source installer's check do -- must load no library.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

# The probe prints its answers and the parent asserts them, so a failure
# names every value the child read.
_PROBE = """
import usb.backend.libusb1 as ub
from _lumascope.drivers import fx2driver
fx2driver._gate()
backend = ub._lib_object
argtypes = backend.lib.libusb_get_device_descriptor.argtypes
print('refusal', fx2driver._FX2_GATE.library_refusal)
print('own-declarations', argtypes[1]._type_ is ub._libusb_device_descriptor)
print('file', backend.lib._name)
"""


_IMPORT_PROBE = """
import usb1
import usb.backend.libusb1 as ub
import lumascope
from _lumascope.drivers import fx2driver
print('pyusb', ub._lib_object)
print('usb1', usb1.libusb1.__dict__.get('libusb'))
print('banner', fx2driver.fx2_gate_lines()[0][1])
"""


def _answers(probe: str = _PROBE) -> dict[str, str]:
    result = subprocess.run(
        [sys.executable, '-c', probe],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    return dict(line.split(' ', 1) for line in result.stdout.splitlines() if ' ' in line)


def test_pyusb_keeps_its_own_declarations_after_the_driver_loads_libusb():
    answers = _answers()
    assert answers['refusal'] == 'None'
    assert answers['own-declarations'] == 'True', answers
    library = Path(answers['file'])
    assert (library.parent.name, library.stem) == (_folder(), 'libusb-1.0'), answers


def _folder() -> str:
    # Windows runs on the DLL LumaViewPro builds, every other host on the wheel's.
    return 'libusb_windows' if sys.platform == 'win32' else 'libusb_package'


@pytest.mark.slow
def test_importing_the_package_loads_no_usb_library():
    answers = _answers(_IMPORT_PROBE)
    assert (answers['pyusb'], answers['usb1']) == ('None', 'None'), answers
    assert answers['banner'] == (
        '[FX2 Driver] bundled libusb not loaded yet: it is loaded at the first '
        'reach for a Lumascope Classic'
    ), answers
