# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""FX2 driver for Lumascope Classic (LS620 / LS560 / LS460 / LS720).

Cypress FX2 USB2 chip + Aptina MT9P031 image sensor, with LED control via
I2C through the same USB device. One physical device, two LumaViewPro
driver roles (camera + LED board).

Architecture
------------

Three objects live in this file, over one seam:

1. ``_FX2Connection`` -- module-level singleton that owns the device:
   discovery, firmware upload, control transfers, I2C, sensor register
   writes, and the stream (``start_stream`` / ``stop_stream``, the bytes
   arriving in its ``stream``). Every USB library call it makes goes
   through its transport, chosen once per host by ``_platform_transport``:
   ``_LibusbTransport`` (macOS / Linux) or ``_WinUsbTransport`` (Windows),
   which is the same transport with Windows' driver bindings.
   Constructed lazily the first time any driver calls
   ``_FX2Connection.get()``. Raises ``_FX2AbsentError`` when no FX2 is on
   the bus, which each driver reports as found=False like every other
   absent board, and raises on any other failure, which the registry ranks
   as a driver that failed. Private to the FX2 drivers and the simulated FX2
   (``src/_lumascope/drivers/simulated_fx2.py``), which builds one on its own transport.

2. ``FX2Camera`` -- registered as ``@camera_registry.register('fx2', ...)``.
   Implements the Camera ABC. Pulls ``_FX2Connection.get()`` in ``__init__``
   so the camera and LED end up sharing the same USB handle, unless it is
   handed a connection: a simulated FX2 (``src/_lumascope/drivers/simulated_fx2.py``) hands
   both drivers the connection on its device.

3. ``FX2LEDController`` -- registered as ``@led_registry.register('fx2', ...)``.
   Satisfies LEDBoardProtocol. Thin command translator: no state tracking,
   no ``led_ma`` dict, no state queries. Source of truth for LED state is
   ``IlluminationAPI._led_state``. The class exists only to convert LVP's
   (channel, mA) calls into FX2 I2C byte sequences.

The camera and LED objects both hold a reference to the same connection:
on hardware the ``_FX2Connection._instance`` singleton -- proven viable by
``TestRegistryAccommodatesCompositeHardware`` in tests/test_driver_registry.py
-- and in the simulator the one connection the simulated FX2 hands both.
Neither driver touches a USB library or the connection's private state.

Dependencies
------------

- ``pyusb``  (firmware upload + control transfers)
- ``libusb1`` (isochronous streaming, and control while it runs -- python-libusb1 binding)
- ``_lumascope.drivers.windows_usb`` (Windows only: which driver Windows bound, through SetupAPI)
- the native ``libusb-1.0`` library itself, one versioned copy per host and
  never a host copy: on Windows x64 ``_lumascope.drivers.libusb_windows``'s
  DLL (libusb 1.0.30 with libusb PR #1967, which the wheel lacks), elsewhere
  ``libusb-package``'s

The native library, loaded at the first reach
---------------------------------------------

pyusb and python-libusb1 are pinned on every host and imported here
unconditionally; a run without them is refused before this module loads.
Importing them loads no native library. The bundled one is loaded at the
first library call a process makes (``_gate``), never at import: on a
Windows PC whose Smart App Control refuses an unsigned DLL, the refusal
stops the process on Windows' own modal box, so a process that never
reaches a Classic must never load it. On Windows a connect asks Windows'
own device list first and says no FX2 is here without the library. When
the bundled copy cannot be used, the drivers decline at the try
(``DriverDeclinedError``) with why, so auto-detect never runs an FX2
that cannot run and non-FX2 scopes are unaffected.

The driver reads no application settings.

References
----------

- Reference port: ``git show 4.0.0-LVCtest:src/_lumascope/drivers/fx2driver.py``
- MT9P031 datasheet (DS_F, pages 35-36) for gain register layout
- MT9P031 developer guide (DG_A, page 7) for blue-strip workaround
- FX2 Technical Reference Manual for vendor request 0xA0 (VR_ANCHOR_DLD)
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import math
import os
import platform
import sys
import threading
import time
from typing import Any, ClassVar, NamedTuple, NoReturn
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator

import numpy as np
import usb.core
import usb.util
import usb1

from _lumascope.lib.build_files import build_root
from _lumascope.lib.lumascope_error import INTERNAL_FAULT_SENTENCE, Fault, RefusalCause
from _lumascope.lib.log_helpers import camera_logger as _cam_log
from _lumascope.lib.log_helpers import logger
from _lumascope.lib.log_helpers import VERBOSE

from _lumascope.drivers import libusb_windows
from _lumascope.drivers.camera import (
    AutoGainProfile,
    Camera,
    FrameGrid,
    HandOver,
    ImageHandlerBase,
    link_info,
    no_hardware_auto_mode,
)
from _lumascope.drivers.exceptions import (
    BoardNoReplyError,
    BoardPortFailedError,
    CameraFirmwareMissingError,
    CameraNoAnswerError,
    CameraReadFailedError,
    CameraRunningLumaViewFirmwareError,
    CameraSetupFailedError,
    CameraStreamStartFailedError,
    CameraStreamStopFailedError,
    CameraUsbNotFoundError,
    CameraUsbOpenFailedError,
    CameraWriteFailedError,
    HardwareError,
    _PartAbsentError,
)
from _lumascope.drivers.usb_census import CensusDevice, UsbCensus
from _lumascope.drivers.usb_driver_binding import (
    CENSUS_VENDORS,
    DEVICE_NAMES,
    FX2_BOOTLOADER,
    FX2_FIRMWARE,
    FX2_LUMAVIEW,
    DeviceBinding,
    refuse_unusable,
)
from _lumascope.drivers.registry import (
    DeclinedDriver,
    DriverDeclinedError,
    camera_registry,
    led_registry,
)

# Wire-level logging for the FX2 (LumaviewClassic LS560/620/720) USB
# control-transfer + I2C path. Without this, every i2c_write to set LED
# brightness, every objective turret move, every sensor register write
# happens with zero serial.log trace -- invisible from the supported
# debug surface. Adds the same `serial.log` line shape SerialBoard uses
# (`{label} {op} -> {result} ({elapsed_ms}ms)`), so a single grep on
# `serial.log` covers RP2040 LED + RP2040 motor + sim + FX2 in one
# place.
_serial_log = logging.getLogger('LVP.serial')

# USB device-descriptor fields worth recording for a found device. These
# are read from the descriptor the backend already holds, so naming them
# costs no bus traffic.
#
# manufacturer / product / serial_number are deliberately ABSENT: pyusb
# fetches those lazily via string-descriptor control transfers, and a
# control transfer that does not return is the exact failure this log
# line exists to help attribute -- so reading them here could hang the
# connect path on the machine we most need a log from.
_USB_DESCRIPTOR_FIELDS = (
    'address',
    'bDeviceClass',
    'bDeviceProtocol',
    'bDeviceSubClass',
    'bMaxPacketSize0',
    'bNumConfigurations',
    'bcdDevice',
    'bcdUSB',
    'bus',
    'idProduct',
    'idVendor',
    'port_number',
    'port_numbers',
    'speed',
)


# libusb_speed (libusb.h): low, full, high, super, super+. 0 is unknown, absent
# here so it reads as not reported.
_LIBUSB_SPEED_MBPS = {1: 1.5, 2: 12.0, 3: 480.0, 4: 5000.0, 5: 10000.0}


def describe_usb_device(dev: Any) -> str:
    """Render what libusb can tell us about a found FX2 device.

    Bus, address, port chain and negotiated speed are the fields that
    place the device on a particular host controller -- the attribution
    a support bundle cannot otherwise carry, since nobody can inspect
    the machine afterwards.

    pyusb sets every one of these fields on the ``Device`` when it is
    made, from the descriptor the backend read; a field the backend does
    not populate is None and left out.

    Args:
        dev: A ``usb.core.Device`` returned by ``usb.core.find``.

    Returns:
        str: Space-separated ``Name=value`` pairs, sorted by name so two
            bundles from one machine diff cleanly.
    """
    parts = []
    for name in _USB_DESCRIPTOR_FIELDS:
        value = getattr(dev, name)
        if value is None:
            continue
        # IDs and the BCD fields are conventionally read in hex: bcdUSB
        # 0x0200 is "USB 2.0" at a glance where 512 is not, and the USB
        # generation a device negotiated is part of placing it on a host
        # controller.
        if name in ('idVendor', 'idProduct', 'bcdUSB', 'bcdDevice'):
            parts.append(f'{name}=0x{value:04X}')
        else:
            parts.append(f'{name}={value!r}')
    return ' '.join(parts)


# Vendor-request integer -> human-readable name. Populated lazily after
# the VR_* constants below are defined.
_VR_NAMES: dict[int, str] = {}


def _vr_name(req: int) -> str:
    """Return a human-readable name for a vendor request, or hex fallback."""
    return _VR_NAMES.get(req, f'VR_0x{req:02X}')


# Why the FX2 drivers did not load, as a person reads it: each refusal of
# the bundled libusb is one of these three.
_CLASSIC_MODELS = 'Lumascope Classic (LS460, LS560, LS620, LS720)'
_NO_CLASSIC_HERE = f'This computer cannot run a {_CLASSIC_MODELS}.'
_LIBRARY_NOT_LOADED = (
    "This installation's USB library is missing or did not load: reinstall LumaViewPro "
    f'if this is a {_CLASSIC_MODELS}.'
)
_ANOTHER_LIBRARY_FIRST = (
    f"Another USB library was loaded before LumaViewPro's own. {INTERNAL_FAULT_SENTENCE}"
)


def _no_wheel_for(system: str, machine: str) -> bool:
    """Whether libusb-package ships no library for a computer outside Windows: 32-bit ARM Linux.

    *system* is ``sys.platform``, *machine* ``platform.machine()``.
    """
    machine = machine.lower()
    return (
        system.startswith('linux') and machine.startswith('arm') and not machine.startswith('arm64')
    )


def _library_for(system: str, machine: str):
    """The bundled libusb file this computer runs the Classic on.

    *system* is ``sys.platform``, *machine* ``platform.machine()``. Windows
    x64 runs on ``libusb_windows``'s DLL, any other Windows on none, every
    other host on libusb-package's library.

    Returns ``(path, None, None)``, or ``(None, reason, person_words)`` when
    there is no file to load: the reason for the log, the words for the person.
    """
    if system == 'win32':
        if machine.lower() != 'amd64':
            return None, f'no libusb is built for Windows on {machine}', _NO_CLASSIC_HERE
        path = libusb_windows.library_path()
        if not path.is_file():
            return None, f'the Windows libusb is not in this install: {path}', _LIBRARY_NOT_LOADED
        return str(path), None, None
    try:
        import libusb_package
    except ImportError:
        return (
            None,
            (
                'libusb-package is not installed (pip install -r requirements.txt; '
                'it has no wheel for 32-bit ARM Linux)'
            ),
            _NO_CLASSIC_HERE if _no_wheel_for(system, machine) else _LIBRARY_NOT_LOADED,
        )
    lib_path = libusb_package.get_library_path()
    if lib_path is None:
        return None, 'libusb-package holds no library file in this install', _LIBRARY_NOT_LOADED
    return str(lib_path), None, None


def _load_bundled_libusb(usb1_module):
    """Bind pyusb and python-libusb1 to the bundled libusb (``_library_for``).

    ``usb1_module`` is python-libusb1.

    Returns ``(path, backend, None, None)`` when both bindings run on the
    bundled file, ``backend`` the pyusb backend bound to it, or
    ``(None, None, reason, person_words)`` when they cannot: the reason
    for the log, the words for the person. Which libusb a host happens to have
    (Homebrew's, a distro's, a stray DLL) must never decide what the driver
    runs on, so there is no fallback: ``libusb_package.get_libusb1_backend``
    would fall back to the system search when its own file is missing, so
    the path is taken and checked here instead.

    Ordering invariant: pyusb keeps one backend per process, bound by the
    first ``get_backend`` call, and python-libusb1 loads its library once
    (``loadLibrary`` returns False, it does not raise, when another is
    already loaded). This must run before anything else in the process
    touches either binding (``_gate`` is asked before every library call);
    the checks below catch it if something did.
    """
    path, reason, words = _library_for(sys.platform, platform.machine())
    if path is None:
        return None, None, reason, words
    try:
        import usb.backend.libusb1

        backend = usb.backend.libusb1.get_backend(find_library=lambda _name: path)
    except (ImportError, OSError) as ex:
        return None, None, f'the bundled libusb at {path} did not load: {ex}', _LIBRARY_NOT_LOADED
    if backend is None:
        return None, None, f'the bundled libusb at {path} did not load', _LIBRARY_NOT_LOADED
    if backend.lib._name != path:
        return (
            None,
            None,
            f'another libusb was loaded before the bundled one: {backend.lib._name}',
            _ANOTHER_LIBRARY_FIRST,
        )
    # Its own handle to the same file: each binding declares argument types
    # on the functions of the handle it holds, so one shared handle leaves
    # pyusb calling with python-libusb1's declarations and every descriptor
    # read fails. The OS loader still maps the file once.
    try:
        usb1_handle = ctypes.CDLL(path)
    except OSError as ex:
        return (
            None,
            None,
            f'the bundled libusb at {path} did not load for python-libusb1: {ex}',
            _LIBRARY_NOT_LOADED,
        )
    if not usb1_module.loadLibrary(usb1_handle):
        return (
            None,
            None,
            'python-libusb1 had already loaded another libusb',
            _ANOTHER_LIBRARY_FIRST,
        )
    return path, backend, None, None


class _Fx2Gate(NamedTuple):
    """Whether this install can reach FX2 hardware, and why not.

    FX2 (LumaviewClassic) drivers run pyusb and python-libusb1 on the
    bundled libusb-1.0 native library, on every platform. On a system where
    that library is not in use, FX2 hardware fundamentally cannot be reached,
    so the drivers decline at the try (``DriverDeclinedError``) rather than
    raise NoBackendError mid-connect with a traceback on systems that simply
    don't have LVC hardware: this driver class isn't applicable to this install.

    Attributes:
        library_path: The bundled libusb both bindings run on; None when it
            is not in use.
        library_refusal: Why the bundled libusb is not in use; None when it is.
        refusal_words: The same, as a person reads it; None when it is in use.
        library_version: The bundled libusb's version as libusb names itself
            (``1.0.30.12037-etaluma.1``); None where it is not in use.
        backend: The pyusb backend bound to the bundled libusb, which every
            pyusb search is handed; None where it is not in use.
    """

    library_path: str | None
    library_refusal: str | None
    refusal_words: str | None
    library_version: str | None
    backend: Any = None

    @property
    def available(self) -> bool:
        """The FX2 drivers can run: the bundled libusb is in use."""
        return self.library_path is not None

    @property
    def unavailable_reason(self) -> str | None:
        """Why not, in a few words, for the registry to carry beside the
        drivers that declined: an LS460 / LS560 / LS620 / LS720 whose camera is
        not found then says which driver did not load."""
        return None if self.available else f'bundled libusb not in use: {self.library_refusal}'


def _fx2_gate(usb1_module) -> _Fx2Gate:
    """Decide the gate: whether both bindings run on the bundled libusb.

    Binds the bundled libusb (``_load_bundled_libusb``, with its ordering
    invariant), so it runs once a process, from ``_gate``. ``usb1_module``
    is python-libusb1.
    """
    library_path, backend, library_refusal, refusal_words = _load_bundled_libusb(usb1_module)
    return _Fx2Gate(
        library_path=library_path,
        library_refusal=library_refusal,
        refusal_words=refusal_words,
        library_version=None if library_path is None else _version_text(usb1_module.getVersion()),
        backend=backend,
    )


def _version_text(version) -> str:
    """python-libusb1's ``getVersion()`` as libusb names itself: ``1.0.30.12037-etaluma.1``.

    Its ``rc`` is bytes, so a Windows build's tag reads in the gate line as
    the tag and not as a bytes literal.
    """
    return f'{version.major}.{version.minor}.{version.micro}.{version.nano}{version.rc.decode()}'


def _gate_lines(gate: _Fx2Gate) -> list[tuple[int, str]]:
    """Why the FX2 drivers decline, or which libusb is loaded.

    Returns:
        ``(level, line)`` pairs, each at INFO: logged once when the gate is
        decided, and stated by the environment banner when it was decided
        before the banner.
    """
    if not gate.available:
        line = (
            f'[FX2 Driver] bundled libusb not in use: {gate.library_refusal} -- '
            'FX2 (LumaviewClassic) drivers decline.'
        )
    else:
        line = (
            f'[FX2 Driver] libusb {gate.library_version or "(version unread)"} '
            f'loaded from {gate.library_path}'
        )
    return [(logging.INFO, line)]


# The gate, decided by ``_gate`` at this process's first library call; None
# until then. Never decided at import: importing the package must load no
# native library (see the module docstring).
_FX2_GATE: _Fx2Gate | None = None
_FX2_GATE_LOCK = threading.Lock()


def _gate() -> _Fx2Gate:
    """This process's gate, deciding it on the first call: the one load of the bundled libusb.

    Asked before every pyusb or python-libusb1 call, so the bundled library
    binds before anything else touches either binding, and once: two
    threads reaching at once load it once. The decision is logged once.
    """
    global _FX2_GATE
    gate = _FX2_GATE
    if gate is not None:
        return gate
    with _FX2_GATE_LOCK:
        if _FX2_GATE is None:
            decided = _fx2_gate(usb1)
            for level, line in _gate_lines(decided):
                logger.log(level, line)
            _FX2_GATE = decided
        return _FX2_GATE


def _library() -> _Fx2Gate:
    """The decided gate, for a library call; a gate that refused declines the FX2 drivers.

    Raises:
        DriverDeclinedError: The bundled libusb is not in use, naming why.
    """
    gate = _gate()
    if not gate.available:
        raise DriverDeclinedError(
            DeclinedDriver(REGISTRY_NAME, gate.unavailable_reason, gate.refusal_words)
        )
    return gate


def fx2_gate_lines() -> list[tuple[int, str]]:
    """This process's FX2 gate, as ``(level, line)`` pairs for the environment banner.

    The decided gate's line, or, before any library call, that the library
    is loaded at the first reach for a Classic.
    """
    gate = _FX2_GATE
    if gate is None:
        return [
            (
                logging.INFO,
                '[FX2 Driver] bundled libusb not loaded yet: it is loaded at the first '
                'reach for a Lumascope Classic',
            )
        ]
    return _gate_lines(gate)


def fx2_readiness() -> dict[str, bool]:
    """Each term of the availability gate, deciding it if no library call has yet.

    Keys name what an installer installs: ``libusb-package``, the native
    library both bindings run on (the bindings themselves are pinned, so a
    run without them never reaches here). ``scripts/install_mac.sh`` reports
    these rather than probing on its own, so what it prints is what the
    driver will do.
    """
    return {'libusb-package': _gate().available}


def fx2_readiness_line() -> str:
    """One line for an installer: ready or not, and each gate term's state."""
    gate = _gate()
    terms = ', '.join(
        f'{name} {"present" if present else "missing"}' for name, present in fx2_readiness().items()
    )
    verdict = 'ready' if gate.available else 'NOT ready'
    line = f'FX2 (LS460/LS560/LS620/LS720) support: {verdict} -- {terms}'
    if not gate.available:
        line += f' ({gate.library_refusal})'
    return line


# The FX2's name in the camera and LED registries: one board carrying both, so
# a decline under this name is the same board's in each.
REGISTRY_NAME = 'fx2'


# ---------------------------------------------------------------------------
# USB constants
# ---------------------------------------------------------------------------

VID = 0x04B4
PID_BOOT = 0x8613  # FX2 bootloader (before firmware upload)
PID_APP = 0xEA17  # Running firmware
PID_LUMAVIEW = 0x1004  # Running LumaView's firmware: told, never driven

# Vendor request codes -- FX2 firmware vendor command handler
VR_ANCHOR_DLD = 0xA0  # Cypress standard: firmware upload
VR_I2C_WRITE = 0xB3
VR_I2C_MT9P031_READ = 0xB4  # Async MT9P031 register read (5s timeout OK)
VR_INIT_GPIF = 0xB9
# VR_IMAGE_SENSOR_CLK_MANAGED_WRITE (0xBA) was defined here as
# VR_SENSOR_CLK_WRITE and used by sensor_reg_write. It switches IFCLK
# to internal, does the I2C write, then switches back -- which disrupts
# ISO streaming because the GPIF pixel clock depends on IFCLK. Removed
# 2026-04-15 after finding it was the root cause of visible image
# corruption on every gain/exposure slider drag. LVC defines the same
# constant in `I2C_Control.cs:52` but never calls it; LVC's production
# path uses VR_I2C_WRITE (0xB3) for sensor writes via
# `AptinaMT9P031_Control.WriteWord16 -> I2C_Control.Write`. We now
# match LVC.
VR_SET_IFCLK_SRC = 0xBB
VR_CODE_VERSION = 0xBC
VR_START_STREAMING = 0xBD
VR_STOP_STREAMING = 0xBE

# How long a vendor control write may take before it is a timeout, in ms.
# Every control write passes it: libusb1's own default, 0, waits forever,
# and the stream's stop runs at close and in the exit hook.
CONTROL_TIMEOUT_MS = 5000

# Populate _VR_NAMES once constants are defined (used by serial.log
# emission below for human-readable trace lines).
_VR_NAMES.update(
    {
        VR_ANCHOR_DLD: 'VR_ANCHOR_DLD',
        VR_I2C_WRITE: 'VR_I2C_WRITE',
        VR_I2C_MT9P031_READ: 'VR_I2C_MT9P031_READ',
        VR_INIT_GPIF: 'VR_INIT_GPIF',
        VR_SET_IFCLK_SRC: 'VR_SET_IFCLK_SRC',
        VR_CODE_VERSION: 'VR_CODE_VERSION',
        VR_START_STREAMING: 'VR_START_STREAMING',
        VR_STOP_STREAMING: 'VR_STOP_STREAMING',
    }
)

# Vendor requests that the i2c_write wrapper routes through
# control_transfer_*. Logged at the i2c_write layer (with addr/data); the
# control_transfer_* layer skips them to avoid double-emission.
_I2C_VR_REQUESTS = frozenset({VR_I2C_WRITE})

# I2C addresses
I2C_SENSOR = 0x5D  # MT9P031 image sensor
I2C_LED = 0x2A  # Peripheral controller (LEDs)


# ---------------------------------------------------------------------------
# Image sensor constants
# ---------------------------------------------------------------------------

IMG_WIDTH = 1900
IMG_HEIGHT = 1900
FRAME_BYTES = IMG_WIDTH * IMG_HEIGHT  # raw pixel count (8-bit mono)
FRAME_DELIM = b'\x01\xfe\x00\xff'  # injected between frames by GpifWaveform_Isr


# Column_Size over the window's width. RR R0x04 asks for Column_Size in the
# form 4n - 1, and the window's width is a multiple of 4, so it is w - 1 or
# w + 3. The sensor outputs Column_Size + 1 columns and the wire drops the
# first two of them, so w - 1 leaves w - 2 pixels a row, too few.
COLUMN_SIZE_OVER_WIDTH = 3


def column_size_for(w: int) -> int:
    """The Column_Size the driver writes for a ``w``-wide window."""
    return w + COLUMN_SIZE_OVER_WIDTH


class FrameLayout(NamedTuple):
    """Where a frame's pixels sit in the bytes streamed between two delimiters.

    For a ``w`` x ``h`` window the driver writes ``column_size_for(w)`` and
    Row_Size h + 1, and the sensor outputs W = Column_Size + 1 columns and
    H = h + 2 rows (DS Table 8). The wire carries each output row as
    ``stride`` (Column_Size) bytes: output columns 2 to W - 1 as pixels, then
    a 0 sync byte. A row carries more pixels than the window's ``w``; the
    ``w`` stored are the first of them, from byte ``column``: with
    Mirror_Column clear, as the driver leaves it, the columns are read out in
    numerical order from Column_Start (RR R0x020), so the extra ones come
    last. With Mirror_Row clear, as the driver leaves it, the rows are read
    out in numerical order from Row_Start to Row_Start + Row_Size; set, they
    are read out the other way, the row skipped first and the row not stored
    last trade ends, and the ``h`` stored are the same sensor rows, reversed.
    After ``FRAME_DELIM``
    comes the first output row, which the parser skips (``skip`` bytes, one
    more than a row), then the ``h`` stored rows, then the last output row,
    which it does not store. Both unstored rows carry sensor data. The row's
    length, its sync byte and the two dropped columns were measured on an
    LS620 with the sensor's test patterns, at 1900, 1896 and 1000 wide. A
    whole frame is ``frame_bytes`` long; anything else between two frame
    ends is damaged.
    """

    stride: int
    column: int
    skip: int
    needed: int
    frame_bytes: int


def frame_layout(w: int, h: int) -> FrameLayout:
    """The wire layout of a ``w`` x ``h`` window: what the parser reads and a device sends.

    Raises:
        ValueError: The window's frame is an even number of bytes. The stream
            finds a frame's end as the one packet that is not a whole number
            of ISO transactions, and the delimiter as the one 4-byte packet;
            that needs every frame's length odd, so its last packet is never
            whole and never 4 bytes. It is odd when both sides are multiples
            of 4, as ``set_frame_size`` rounds them.
    """
    stride = column_size_for(w)
    # The window leads the row; the extra columns trail it.
    column = 0
    skip = stride + 1
    needed = skip + h * stride
    frame_bytes = needed + stride
    if frame_bytes % 2 == 0:
        raise ValueError(
            f'a {w}x{h} window streams {frame_bytes} bytes a frame; the stream can find '
            f'the end only of an odd-length frame (sides that are multiples of 4)'
        )
    return FrameLayout(stride, column, skip, needed, frame_bytes)


# MT9P031 register addresses
REG_ROW_START = 0x01
REG_COL_START = 0x02
REG_ROW_SIZE = 0x03
REG_COL_SIZE = 0x04
REG_OUTPUT_CONTROL = 0x07
REG_EXPOSURE = 0x09
REG_RESTART = 0x0B
REG_RESET = 0x0D
REG_PLL_CTRL = 0x10
REG_PLL_CFG1 = 0x11
REG_PLL_CFG2 = 0x12
REG_READ_MODE2 = 0x20
REG_GLOBAL_GAIN = 0x35
REG_ROW_BLACK = 0x49

# Read Mode 2's readout-order bits (RR R0x020): each reverses its axis.
MIRROR_ROW = 0x8000
MIRROR_COLUMN = 0x4000

# Read Mode 2 as connect writes it: Mirror_Row and Mirror_Column clear, Row_BLC
# on, the value the soft reset before it leaves. Every camera delivers a frame
# with row 0 at the top of the picture; Basler and IDS reverse their rows and
# columns at the sensor to do it. The FX2 scopes' optics put the image on this
# sensor so that it reads correctly with its rows in numerical order shown
# top-down, as LumaView Classic showed it, so here the sensor reverses neither.
# A USAF target facing the objective then reads as it does on an LS850. The
# driver cannot read the register back; the reset and this write both set it.
READ_MODE2 = 0x0040

# The Row Black Target written at connect, and the black level the camera
# reports: one value, so the report cannot drift from the write.
ROW_BLACK_TARGET = 0x0000

# R0x10 with its reserved bits 7:4 at their default 0x5: Power_PLL, then
# Power_PLL and Use_PLL.
_PLL_POWERED = 0x0051
_PLL_IN_USE = 0x0053

# DS p23's soft standby sequences. Each pauses the sensor at row 0 before
# Chip_Enable (R0x07 bit 1) changes and ends in a Restart, so the frame the
# standby interrupted is abandoned rather than resumed corrupted.
_ENTER_SOFT_STANDBY = (
    (REG_RESTART, 0x0002),
    (REG_RESTART, 0x0003),
    (REG_OUTPUT_CONTROL, 0x1F82),
    (REG_OUTPUT_CONTROL, 0x1F80),
    (REG_RESTART, 0x0001),
)
_LEAVE_SOFT_STANDBY = (
    (REG_RESTART, 0x0002),
    (REG_RESTART, 0x0003),
    (REG_OUTPUT_CONTROL, 0x1F80),
    (REG_OUTPUT_CONTROL, 0x1F82),
    (REG_RESTART, 0x0001),
)

# The largest value Shutter_Width_Lower (R0x09) holds. It is not the sensor's
# limit: Shutter_Width_Upper (R0x08) extends the shutter width past it, and the
# driver does not write R0x08.
MAX_EXPOSURE_ROWS = 65535


# ---------------------------------------------------------------------------
# The sensor's timing, as the MT9P031 data sheet states it
# ---------------------------------------------------------------------------
# Every time the driver records or publishes is computed here from the
# registers it writes, so an exposure means the same integration at every
# window and the simulator's timing is the sensor's, not a copy of it.

# The sensor's EXTCLK: 24 MHz from the main board (the Series 600 image sensor
# interface spec, "Clock signal (24 MHz) from main to sensor"). The LS620
# bench agrees: frame periods at three widths and three clock settings land
# within 0.4% of the data sheet at 24 MHz, and 7.7% off at 12 MHz.
EXTCLK_HZ = 24_000_000

# The PLL fields connect() writes. The data sheet's divisors are one more than
# the register fields: f_PIXCLK = f_EXTCLK x M / ((N_divider + 1) x
# (P1_divider + 1)) = 24 x 27 / (2 x 14) = 23.14 MHz, with the VCO at 324 MHz
# and f_EXTCLK / N at 12 MHz, both inside their ranges. P1_divider is odd:
# an even value gives a system clock that is not 50:50.
_PLL_M = 27
_PLL_N_DIVIDER = 1
_PLL_P1_DIVIDER = 13

# Horizontal timing at Row_Bin 0 and Column_Bin 0, with Row_BLC on (the
# driver's Read Mode 2): HBMIN = 346 x (Row_Bin + 1) + 64 + WDC / 2, WDC = 80
# dark columns; a row is never shorter than 41 + 346 x (Row_Bin + 1) + 99
# clocks per half. Horizontal_Blank (R0x05) is never written, so its default
# 0 gives HB = 1, under HBMIN.
_HBMIN = 450
_HALF_ROW_MIN = 486
_HB = 1
# Vertical_Blank (R0x06) is never written: its default 25 gives VB = 26 rows.
_VB = 26
# Shutter overhead SO = 208 x (Row_Bin + 1) + 98 + min(SD, SDmax) - 94 = 213
# with Shutter_Delay (R0x0C) at its default 0 (SD = 1); it costs 2 x SO
# pixel clocks.
_SHUTTER_OVERHEAD_CLOCKS = 2 * 213


def pixel_clock_hz(m: int, n_divider: int, p1_divider: int) -> float:
    """f_PIXCLK for the PLL register fields, as the data sheet's PLL section gives it."""
    return EXTCLK_HZ * m / ((n_divider + 1) * (p1_divider + 1))


_PIXEL_CLOCK_HZ = pixel_clock_hz(_PLL_M, _PLL_N_DIVIDER, _PLL_P1_DIVIDER)


def _output_size(size_register: int) -> int:
    """The pixels the sensor outputs for a Column_Size or Row_Size (no skip): W or H."""
    return 2 * -(-(size_register + 1) // 2)


def row_time_s(column_size: int) -> float:
    """tROW for a Column_Size: 2 x tPIXCLK x max(W/2 + max(HB, HBMIN), 486)."""
    half_row = max(_output_size(column_size) // 2 + max(_HB, _HBMIN), _HALF_ROW_MIN)
    return 2 * half_row / _PIXEL_CLOCK_HZ


def exposure_s(shutter_width: int, column_size: int) -> float:
    """tEXP = SW x tROW - SO x 2 x tPIXCLK, the integration a shutter width gives."""
    return (
        max(1, shutter_width) * row_time_s(column_size) - _SHUTTER_OVERHEAD_CLOCKS / _PIXEL_CLOCK_HZ
    )


def shutter_width_for(exposure_seconds: float, column_size: int) -> int:
    """The Shutter_Width_Lower whose integration is nearest ``exposure_seconds``."""
    rows = round(
        (exposure_seconds + _SHUTTER_OVERHEAD_CLOCKS / _PIXEL_CLOCK_HZ) / row_time_s(column_size)
    )
    return max(1, min(MAX_EXPOSURE_ROWS, rows))


def frame_time_s(column_size: int, row_size: int, shutter_width: int) -> float:
    """tFRAME = (H + max(VB, VBMIN)) x tROW, VBMIN = max(8, SW - H) + 1.

    A shutter width past H + 25 rows stretches the frame: the sensor adds
    blanking rows until the integration fits.
    """
    h = _output_size(row_size)
    vbmin = max(8, shutter_width - h) + 1
    return (h + max(_VB, vbmin)) * row_time_s(column_size)


# ---------------------------------------------------------------------------
# LED channel mapping
# ---------------------------------------------------------------------------
# LVP convention uses integer channels. The FX2 peripheral controller at
# I2C 0x2A takes ASCII bytes A-D. This mapping lives INSIDE the driver by
# design: the ASCII byte format must never leak above the driver layer.

_CH_TO_I2C = {
    0: 0x43,  # 'C', the Classic's Blue
    1: 0x42,  # 'B', Green
    2: 0x41,  # 'A', Red
    3: 0x44,  # 'D', BF
}


# ---------------------------------------------------------------------------
# ISO streaming parameters (matches C# ReadISOStream_WinUsb reference config)
# ---------------------------------------------------------------------------

ISO_ALT_INTERFACE = 3  # Alt interface 3 = ISO IN, 3x1024/microframe
ISO_NUM_TRANSFERS = 16  # Pending transfers in flight
ISO_NUM_PACKETS = 256  # ISO packets per transfer (C# reference uses 256)
ISO_MAX_PACKET_SIZE = 3072  # 3 x 1024 bytes per microframe
# The size of one transaction on the ISO endpoint (EP2's 1024-byte buffers).
# A microframe's packet is a whole number of them, except where the firmware
# commits a frame's last bytes early (INPKTEND): that short packet is where
# the device ends each frame. The delimiter written after a frame comes
# alone, as a 4-byte packet.
ISO_TRANSACTION_SIZE = 1024

# Each stream whose stop left a transfer in flight, as (context, handle,
# transfers), kept until the process exits: the operating system may still
# write into those transfers' buffers (``_LibusbTransport._abandon``).
_ABANDONED_STREAMS: list[tuple[Any, Any, list]] = []


# ---------------------------------------------------------------------------
# Intel HEX parser
# ---------------------------------------------------------------------------


def parse_intel_hex(hex_path: str) -> tuple[bytes, int]:
    """Parse an Intel HEX file into a flat byte array.

    The FX2 8051 program space is 16 KB (0x4000). Unwritten locations stay
    0xFF. Only record type 0 (data) and type 1 (EOF) are handled; other
    record types are skipped.

    Returns:
        (data, end_addr): data is a 16 KB bytes object, end_addr is the
        highest address that was actually written (used to size the
        firmware upload -- everything past end_addr stays 0xFF).
    """
    buf = bytearray(0x4000)
    for i in range(len(buf)):
        buf[i] = 0xFF
    end_addr = 0

    with open(hex_path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line[0] != ':':
                continue
            count = int(line[1:3], 16)
            addr = int(line[3:7], 16)
            record_type = int(line[7:9], 16)
            if record_type == 1:  # EOF
                break
            if record_type != 0:  # only handle data records
                continue
            for i in range(count):
                byte_val = int(line[9 + i * 2 : 11 + i * 2], 16)
                buf[addr] = byte_val
                addr += 1
            if addr > end_addr:
                end_addr = addr

    return bytes(buf), end_addr


# ---------------------------------------------------------------------------
# Gain conversion -- MT9P031 datasheet (DS_F, pages 35-36) and register
# reference (RR_A pages 16-17).
# ---------------------------------------------------------------------------
# Global Gain register (0x35) bit fields:
#   Bits [14:8] = Digital_Gain     -- legal values [0, 120] per RR_A
#   Bit  [6]    = Analog_Multiplier (0 or 1)
#   Bits [5:0]  = Analog_Gain      -- legal values [8, 63] per RR_A
#
# Analog gain:  AG = (1 + Analog_Multiplier) x (Analog_Gain / 8)
# Digital gain: DG = 1 + (Digital_Gain / 8)
# Total gain:   AG x DG
#
# The driver writes only the settings DS Table 15 recommends, analog
# maximized before digital:
#   1-4x:     analog 8-32, no multiplier -- the best noise
#   4.25-8x:  analog 17-32 with the multiplier
#   9-128x:   analog 32 with the multiplier, digital 1-120
# 128x (42.144 dB) is the largest; Digital_Gain's legal maximum is 120.


def _table_15_gain_registers() -> tuple[int, ...]:
    """Every global gain register value DS Table 15 recommends, lowest gain first."""
    analog_only = range(8, 33)
    with_multiplier = [(1 << 6) | analog for analog in range(17, 33)]
    with_digital = [(digital << 8) | (1 << 6) | 32 for digital in range(1, 121)]
    return (*analog_only, *with_multiplier, *with_digital)


def _gain_db_to_register(db: float) -> int:
    """The DS Table 15 setting nearest ``db``, in dB."""
    return min(_GAIN_REGISTERS, key=lambda reg: abs(_register_to_gain_db(reg)[1] - float(db)))


def _register_to_gain_db(reg: int) -> tuple[float, float]:
    """Convert MT9P031 global gain register value to (linear_multiplier, dB)."""
    digital_val = (reg >> 8) & 0x7F
    analog_mult = (reg >> 6) & 1
    analog_val = reg & 0x3F
    ag = (1 + analog_mult) * (analog_val / 8)
    dg = 1 + digital_val / 8
    total = ag * dg
    db = 20 * math.log10(total) if total > 0 else 0.0
    return total, db


_GAIN_REGISTERS = _table_15_gain_registers()
GAIN_MIN_DB = _register_to_gain_db(_GAIN_REGISTERS[0])[1]
GAIN_MAX_DB = _register_to_gain_db(_GAIN_REGISTERS[-1])[1]


# ---------------------------------------------------------------------------
# StreamStats -- frame rate / throughput diagnostics
# ---------------------------------------------------------------------------


class StreamStats:
    """Accumulates streaming diagnostics. Thread-safe."""

    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        """Clear every counter and the deque histories. Thread-safe."""
        with self._lock:
            self._frame_times: deque = deque(maxlen=120)
            self._partial_count = 0
            self._partial_sizes: deque = deque(maxlen=32)
            self._shifted_count = 0
            self._shifted_sizes: deque = deque(maxlen=32)
            self._good_count = 0
            self._total_bytes = 0
            self._usb_failures: Counter[str] = Counter()
            self._delimiters_missing = 0
            self._delimiters_wrong = 0
            self._start_time = time.monotonic()
            self._delimiters_seen = 0

    def record_good_frame(self) -> None:
        """Record a successfully-parsed full frame. Thread-safe."""
        with self._lock:
            now = time.monotonic()
            self._frame_times.append(now)
            self._good_count += 1
            self._delimiters_seen += 1

    def record_partial_frame(self, size: int) -> None:
        """Frame between two delimiters was undersized (bytes dropped before
        next delimiter). Discarded by the grab loop.

        Args:
            size: Observed inter-delimiter buffer size in bytes.
        """
        with self._lock:
            self._partial_count += 1
            self._partial_sizes.append(size)
            self._delimiters_seen += 1

    def record_shifted_frame(self, size: int) -> None:
        """Frame between two delimiters was the wrong size -- either oversized
        (likely a missed delimiter caused two frames to be concatenated, or a
        false-positive delimiter elsewhere in pixel data inflated the buffer)
        OR sized between `needed` and `expected` (off-by-some-rows, also wrong).
        Distinct from `partial` because the failure mechanism is different: a
        partial frame is lost bytes BEFORE the next delimiter; a shifted frame
        is wrong-but-still-bigger-than-minimum, indicating the parser found
        bytes from outside the intended frame. Both are discarded.

        Args:
            size: Observed inter-delimiter buffer size in bytes.
        """
        with self._lock:
            self._shifted_count += 1
            self._shifted_sizes.append(size)
            self._delimiters_seen += 1

    def rejected(self) -> tuple[int, int]:
        """Return ``(shifted, partial)``: the frames discarded so far. Thread-safe."""
        with self._lock:
            return self._shifted_count, self._partial_count

    def record_counts(self, counts: StreamCounts) -> None:
        """Add what the stream counted since it was last asked. Thread-safe."""
        with self._lock:
            self._total_bytes += counts.arrived
            self._usb_failures.update(counts.usb_failures)
            self._delimiters_missing += counts.delimiters_missing
            self._delimiters_wrong += counts.delimiters_wrong

    def get_fps(self) -> tuple[float, float]:
        """Return ``(current_fps, avg_fps)``. Current = last 2 seconds.

        Returns:
            tuple[float, float]: ``(current_fps, average_fps)``.
        """
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._start_time
            avg_fps = self._good_count / elapsed if elapsed > 0 else 0.0
            cutoff = now - 2.0
            recent = sum(1 for t in self._frame_times if t > cutoff)
            cur_fps = recent / 2.0
            return cur_fps, avg_fps

    def summary(self) -> dict:
        """Return a snapshot dict of every counter + derived rates.

        Returns:
            dict: Keys include ``elapsed_s``, ``good_frames``,
                ``partial_frames``, ``shifted_frames``, ``total_MB``,
                ``throughput_MBps``, ``fps_current``, ``fps_average``,
                ``usb_errors``, ``usb_failures`` (each cause and its count),
                ``delimiters_missing``, ``delimiters_wrong``.
        """
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._start_time
            recent_partials = list(self._partial_sizes)
            recent_shifted = list(self._shifted_sizes)
            failures = dict(self._usb_failures)
        cur_fps, avg_fps = self.get_fps()
        return {
            'elapsed_s': round(elapsed, 1),
            'good_frames': self._good_count,
            'partial_frames': self._partial_count,
            'partial_sizes': recent_partials,
            'shifted_frames': self._shifted_count,
            'shifted_sizes': recent_shifted,
            'delimiters_seen': self._delimiters_seen,
            'total_MB': round(self._total_bytes / (1024 * 1024), 1),
            'throughput_MBps': round(self._total_bytes / (1024 * 1024) / elapsed, 2)
            if elapsed > 0
            else 0,
            'fps_current': round(cur_fps, 1),
            'fps_average': round(avg_fps, 2),
            'usb_errors': sum(failures.values()),
            'usb_failures': failures,
            'delimiters_missing': self._delimiters_missing,
            'delimiters_wrong': self._delimiters_wrong,
        }


# ---------------------------------------------------------------------------
# _ByteStream -- the streamed bytes, between the transport and the parser
# ---------------------------------------------------------------------------


class StreamCounts(NamedTuple):
    """What a stream counted between two asks."""

    arrived: int
    usb_failures: Counter[str]
    delimiters_missing: int
    delimiters_wrong: int

    @property
    def usb_errors(self) -> int:
        """Every failed packet, transfer and read, whatever its cause."""
        return sum(self.usb_failures.values())


class _ByteStream:
    """The device's packets, assembled into frames where the device ends them. Thread-safe.

    The transport hands over each ISO packet, and each failure, in the order
    they arrived. A packet that is not a whole number of ISO transactions is
    the frame's last: the firmware commits a frame's tail early, and that
    short packet arrives at the end of every frame. The 4-byte delimiter the
    firmware writes between frames comes as a packet of its own and is
    checked but never framed on, since at some windows the firmware loses it
    or writes 4 other bytes in its place, which glued two frames into one
    when frames were found by it. A failure marks the frame it falls in, so
    a frame that lost bytes on USB is never stored, whatever its length.

    The grab loop takes the frames ended since it last asked, all of them,
    and flushes at a window change. Every access goes through these methods,
    so a reader can never be left feeding a buffer the parser no longer reads.

    A frame is numbered where it ends, by the handler the stream was started
    for (``restart``): that is where the driver first has it, so a frame
    still waiting for the grab loop when a write goes out is placed before
    the write. The count is the handler's, so this stream, which outlives
    every handler, never resets it.
    """

    def __init__(self):
        self._lock = threading.Lock()
        # A frame longer than this can be stored at no window: the bound on
        # a frame whose end never comes.
        self._longest = frame_layout(IMG_WIDTH, IMG_HEIGHT).frame_bytes
        self._frame = bytearray()
        self._damaged = False
        self._ended: list[tuple[bytearray, bool, HandOver]] = []
        # The handler's hand_over, set by each restart; no packet arrives
        # before the first, since the transport is fed only once started.
        self._hand_over: Callable[[], HandOver] | None = None
        # Whether the last packet ended a frame, so the next one is due to
        # be the delimiter.
        self._delimiter_due = False
        # The causes already logged this stream: each is logged the first
        # time it comes, and only counted after that.
        self._causes_logged: set[str] = set()
        self._zero_counts()
        # When bytes last arrived: an unplug stops them without any error,
        # so the silence is how the driver hears it.
        self._last_arrival = time.monotonic()

    def _zero_counts(self) -> None:
        self._arrived = 0
        self._usb_failures: Counter[str] = Counter()
        self._delimiters_missing = 0
        self._delimiters_wrong = 0

    def packet(self, data: bytes | bytearray) -> None:
        """One ISO packet's bytes, as it arrived from the device."""
        if not data:
            return
        with self._lock:
            self._arrived += len(data)
            self._last_arrival = time.monotonic()
            if len(data) == len(FRAME_DELIM):
                if data != FRAME_DELIM:
                    self._delimiters_wrong += 1
                self._delimiter_due = False
                return
            if self._delimiter_due:
                self._delimiters_missing += 1
                self._delimiter_due = False
            self._frame.extend(data)
            if len(data) % ISO_TRANSACTION_SIZE:
                self._end_frame()
                self._delimiter_due = True
            elif len(self._frame) > self._longest:
                self._end_frame()

    def fail(self, cause: str) -> None:
        """A packet, transfer or read that failed: its bytes are missing from the frame.

        ``cause`` is what the host's USB stack said, its status or error
        code, so a stream that loses data says why; the first failure of
        each cause in a stream is logged, the rest counted.
        """
        with self._lock:
            self._usb_failures[cause] += 1
            self._damaged = True
            first = cause not in self._causes_logged
            self._causes_logged.add(cause)
        if first:
            logger.warning('[FX2 Conn  ] a USB transfer lost data: %s', cause)

    def _end_frame(self) -> None:
        self._ended.append((self._frame, self._damaged, self._hand_over()))
        self._frame = bytearray()
        self._damaged = False

    def take_frames(self) -> list[tuple[bytearray, bool, HandOver]]:
        """The frames ended since the last call, oldest first, each with whether it is damaged and its hand-over."""
        with self._lock:
            ended, self._ended = self._ended, []
            return ended

    def take_counts(self) -> StreamCounts:
        """What arrived and what went wrong since the last call."""
        with self._lock:
            counts = StreamCounts(
                self._arrived,
                self._usb_failures,
                self._delimiters_missing,
                self._delimiters_wrong,
            )
            self._zero_counts()
            return counts

    def seconds_since_arrival(self, now: float) -> float:
        """How long, at ``now`` (``time.monotonic()``), since a byte last arrived."""
        with self._lock:
            return now - self._last_arrival

    def _clear(self) -> None:
        self._frame = bytearray()
        self._damaged = False
        self._ended = []
        self._delimiter_due = False

    def flush(self) -> None:
        """Drop the frames ended and the one in assembly. What arrived stays counted: it did arrive."""
        with self._lock:
            self._clear()

    def restart(self, hand_over: Callable[[], HandOver]) -> None:
        """A new stream: nothing assembled and nothing counted from the last one.

        ``hand_over`` numbers each frame as it ends: the handler the stream
        now feeds (``ImageHandlerBase.hand_over``), so the ordinal lives and
        dies with the handler, never with this stream. The silence is timed
        from here, so a stream is not heard as silent before its first bytes
        have had time to come.
        """
        with self._lock:
            self._hand_over = hand_over
            self._clear()
            self._zero_counts()
            self._causes_logged.clear()
            self._last_arrival = time.monotonic()


# ---------------------------------------------------------------------------
# Transports -- every USB library call the driver makes
# ---------------------------------------------------------------------------


def _is_usb_timeout(error: BaseException) -> bool:
    """Whether ``error`` is a control transfer the device did not answer in time.

    A transfer runs through one of two libraries, each with its own
    timeout: pyusb's ``USBTimeoutError`` and python-libusb1's
    ``USBErrorTimeout``. A device gone from the bus is neither: pyusb
    reports it as a plain ``USBError``, python-libusb1 as
    ``USBErrorNoDevice`` or ``USBErrorNotFound``, siblings of its timeout. The library classes are
    read here, at the failure, rather than captured at import.
    """
    return isinstance(error, (usb.core.USBTimeoutError, usb1.USBErrorTimeout))


# What the USB libraries raise for a call the device or the host did not
# complete: pyusb's ``USBError`` is an ``OSError``; python-libusb1's
# ``USBError`` is its own. Anything else a call raises is the driver's own
# defect, and a handler around a USB call catches only these.
_USB_ERRORS: tuple[type[BaseException], ...] = (OSError, usb1.USBError)


def _camera_write_failed(request: int, error: BaseException) -> Exception:
    """The fault for a camera vendor write ``request`` the transport raised ``error`` on.

    A timeout is the camera not answering: it is still on the bus and may
    take the same write sent again, which a refusal or a removal would not.
    Anything else is a write the camera did not take. Both name the request
    and carry the library's own words.
    """
    words = f'{_vr_name(request)} write: {type(error).__name__}: {error}'
    if _is_usb_timeout(error):
        return CameraNoAnswerError(f'The camera did not answer the {words}')
    return CameraWriteFailedError(f'The camera did not take the {words}')


def _led_write_failed(request: int, error: BaseException) -> Exception:
    """The fault for an LED vendor write ``request`` the transport raised ``error`` on.

    The LED shares the camera's USB path, and its failures are the faults
    every LED board raises: a timeout is the board not answering, anything
    else a write that did not reach it.
    """
    words = f'{_vr_name(request)} write: {type(error).__name__}: {error}'
    if _is_usb_timeout(error):
        return BoardNoReplyError(f'The LED board did not answer the {words}')
    return BoardPortFailedError(f'The LED board did not take the {words}')


def _raise_if_no_answer(setting: str, error: BaseException) -> None:
    """Raise ``CameraNoAnswerError`` naming ``setting`` for a write that was not answered.

    Any other failure returns, for the caller's own handling.

    Raises:
        CameraNoAnswerError: ``error`` is the funnel's no-answer
            (``_camera_write_failed``).
    """
    if isinstance(error, CameraNoAnswerError):
        raise CameraNoAnswerError(
            f'The camera did not answer the {setting} write: {error}'
        ) from error


@contextlib.contextmanager
def _usb_call_failed(what: str) -> Iterator[None]:
    """Raise a USB library failure inside the block as the camera's open failure, ``what`` naming the step.

    For the connect's calls: the device was looked for, found or written
    to, and the library did not complete the call. Anything else leaves as
    itself.

    Raises:
        CameraUsbOpenFailedError: A USB call in the block failed.
    """
    try:
        yield
    except _USB_ERRORS as e:
        raise CameraUsbOpenFailedError(f'The FX2 failed {what}: {type(e).__name__}: {e}') from e


class _PyusbTransport:
    """Discovery, the firmware upload and idle control, through pyusb.

    The base of the stream's transport, which adds the stream. While a
    stream runs, the pyusb handle is released -- only one handle on the
    device at a time -- and control goes through the stream's handle, then
    comes back to a reopened pyusb handle when the stream stops.
    """

    def __init__(self):
        self._dev = None

    @staticmethod
    def bindings(identity: str) -> list[DeviceBinding] | None:
        """Each device of ``identity`` and the driver the host has bound to it.

        None on macOS and Linux: libusb reaches any USB device there, and
        the host binds no driver to one.
        """
        return None

    def find(self, pid: int) -> Any:
        """The FX2 enumerated under ``pid``, or None.

        Raises:
            DriverDeclinedError: The bundled libusb is not in use.
        """
        return usb.core.find(idVendor=VID, idProduct=pid, backend=_library().backend)

    def describe(self, dev: Any) -> str:
        """The found device's place on the host, for the log."""
        return describe_usb_device(dev)

    def vendor_devices(self) -> str:
        """Every Cypress device the USB library sees, and the library it sees through, for the log.

        Said when no FX2 was found: a Classic that Windows lists and that is
        absent here is one LumaViewPro's libusb cannot open, which tells a
        driver fault from a scope not plugged in.
        """
        gate = _library()
        library = _library_name(gate)
        try:
            devices = _library_devices(gate, {VID})
        except (*_USB_ERRORS, usb.core.NoBackendError) as e:
            return f'the Cypress (0x{VID:04X}) devices {library} sees are unreadable: {e}'
        seen = '; '.join(describe_usb_device(d) for d in devices) or 'none'
        return f'the Cypress (0x{VID:04X}) devices {library} sees: {seen}'

    def write_to(self, dev: Any, request: int, value: int, index: int, data: bytes) -> None:
        """A vendor OUT request to a found device that is not opened: the bootloader."""
        dev.ctrl_transfer(0x40, request, value, index, data)

    def open(self, dev: Any) -> None:
        """Detach the kernel driver, configure, claim interface 0; idle control goes here.

        Raises:
            usb.core.USBError: A step was refused. A device another program
                holds is refused here (ACCESS at the detach and the claim on
                macOS), and is never written to: the host passes control
                requests to a device this process has not claimed, so a
                sensor set-up past a refused claim resets the holder's camera.
        """
        try:
            # On macOS/Linux, detach the kernel driver if it grabbed the
            # interface. Windows has none to detach: pyusb raises NotImplementedError.
            try:
                if dev.is_kernel_driver_active(0):
                    dev.detach_kernel_driver(0)
                    logger.info('[FX2 Conn  ] detached kernel driver from interface 0')
            except NotImplementedError:
                pass
            dev.set_configuration()
            usb.util.claim_interface(dev, 0)
        except BaseException:
            # The steps open the library's handle; a refused one leaves it
            # held by nothing that would close it.
            usb.util.dispose_resources(dev)
            raise

        self._dev = dev
        logger.info('[FX2 Conn  ] USB device configured, interface 0 claimed')

    def control_out(self, request: int, value: int, index: int, data: bytes, timeout: int) -> int:
        """A vendor OUT request on the opened device; returns the bytes written."""
        return self._dev.ctrl_transfer(0x40, request, value, index, data, timeout=timeout)

    def _release_idle(self) -> None:
        try:
            usb.util.dispose_resources(self._dev)
        except _USB_ERRORS as e:
            logger.warning(
                '[FX2 Conn  ] the idle pyusb handle was not released: %s: %s',
                type(e).__name__,
                e,
            )

    def _reopen_idle(self) -> None:
        try:
            dev = self.find(PID_APP)
            if dev is not None:
                self.open(dev)
        except _USB_ERRORS as e:
            logger.warning('[FX2 Conn  ] pyusb handle reopen failed: %s', e)

    def link_speed_mbps(self) -> float | None:
        """The speed the opened device negotiated, from libusb; None when no
        device is open or libusb reports the speed unknown."""
        if self._dev is None:
            return None
        return _LIBUSB_SPEED_MBPS.get(self._dev.speed)

    def close(self) -> None:
        """Release the pyusb handle. Idempotent; a release the library refuses is logged."""
        if self._dev is not None:
            try:
                usb.util.dispose_resources(self._dev)
            except _USB_ERRORS as e:
                logger.warning(
                    '[FX2 Conn  ] the pyusb handle was not released: %s: %s',
                    type(e).__name__,
                    e,
                )
            self._dev = None


class _LibusbTransport(_PyusbTransport):
    """The ISO stream, and control while it runs, through python-libusb1, on every host."""

    # How long a stop waits for its canceled transfers. The slowest return
    # recorded is 29 ms (Windows, 2026-11-25) and 10 ms (macOS); a transfer
    # not back by then was not back 7 minutes later.
    TRANSFERS_BACK_WITHIN_S = 1.0

    def __init__(self):
        super().__init__()
        self._ctx = None
        self._handle = None
        self._transfers: list = []
        self._event_thread: threading.Thread | None = None
        self._streaming = False
        self._stream: _ByteStream | None = None
        self._on_gone = None

    def control_out(self, request: int, value: int, index: int, data: bytes, timeout: int) -> int:
        if self._handle is not None:
            return self._handle.controlWrite(0x40, request, value, index, data, timeout=timeout)
        return super().control_out(request, value, index, data, timeout)

    def start_stream(self, stream: _ByteStream, on_gone: Callable[[], None]) -> None:
        """Stream ISO packets, and each failed transfer or packet, into ``stream``.

        ``on_gone`` is called when a transfer cannot be resubmitted because the
        device has left the bus.
        """
        self._release_idle()
        # python-libusb1 is bound to the bundled libusb before its first call.
        _library()

        # Explicit open: usb1's lazy auto-open on first use is deprecated
        # (warns at every stream start) and skips the library's shutdown
        # cleanup registration. open() returns the context; the paired
        # explicit close() lives in stop_stream.
        self._ctx = usb1.USBContext().open()
        handle = self._ctx.openByVendorIDAndProductID(VID, PID_APP)
        if handle is None:
            raise CameraUsbNotFoundError(
                'The FX2 left the bus before its stream could start',
            )
        # Held as soon as it is opened, so a step below that raises leaves
        # it where stop_stream closes it. Control goes through this handle
        # while streaming -- the pyusb handle is released.
        self._handle = handle
        try:
            if handle.kernelDriverActive(0):
                handle.detachKernelDriver(0)
        except usb1.USBErrorNotSupported:
            # macOS and Windows: the host binds no kernel driver to detach.
            pass
        except usb1.USBError as e:
            # The claim below then fails with its own error; this line is
            # its cause.
            logger.warning(
                '[FX2 Conn  ] the kernel driver was not detached: %s: %s', type(e).__name__, e
            )
        handle.claimInterface(0)
        handle.setInterfaceAltSetting(0, ISO_ALT_INTERFACE)

        self._stream = stream
        self._on_gone = on_gone
        self._streaming = True

        # Submit ISO transfers BEFORE sending VR_START_STREAMING. Transfers
        # must be pending when data starts flowing or the FIFO overflows
        # while we're still queuing up.
        self._transfers = []
        for _ in range(ISO_NUM_TRANSFERS):
            xfer = handle.getTransfer(iso_packets=ISO_NUM_PACKETS)
            xfer.setIsochronous(
                0x82,
                ISO_MAX_PACKET_SIZE * ISO_NUM_PACKETS,
                callback=self._iso_callback,
                timeout=5000,
                iso_transfer_length_list=[ISO_MAX_PACKET_SIZE] * ISO_NUM_PACKETS,
            )
            xfer.submit()
            self._transfers.append(xfer)

        # USB event pump in a dedicated thread -- libusb1 needs someone
        # to call handleEventsTimeout() to process ISO completions.
        self._event_thread = threading.Thread(target=self._usb_event_loop, daemon=True)
        self._event_thread.start()

        # Now start streaming -- transfers are ready to receive data.
        handle.controlWrite(0x40, VR_START_STREAMING, 0, 0, b'', timeout=CONTROL_TIMEOUT_MS)

        logger.info(
            '[FX2 Conn  ] streaming started (ISO alt %d, EP 0x82, %d transfers x %d packets)',
            ISO_ALT_INTERFACE,
            ISO_NUM_TRANSFERS,
            ISO_NUM_PACKETS,
        )

    def stop_stream(self) -> None:
        """Stop the ISO stream and give control back to a reopened pyusb handle.

        The event thread is joined, every transfer canceled, and events
        handled until each transfer is back or ``TRANSFERS_BACK_WITHIN_S``
        passes; then STOP is sent and the handle and context are closed.
        A transfer still out at the bound never comes back -- Windows keeps
        one from a Classic unplugged mid-stream and refuses its cancel -- and
        python-libusb1's close waits on it without end, so that stream's
        chain is abandoned instead (``_abandon``). Also undoes a start that
        raised part way, so each step runs only on what was opened.

        Raises:
            CameraStreamStopFailedError: The camera did not take STOP, so it
                may still be streaming until it is reopened. Every other step
                has run.
        """
        self._streaming = False
        # Joined before the cancels: a callback already past its streaming
        # check would resubmit a transfer the loop below had canceled.
        if self._event_thread is not None:
            self._event_thread.join(timeout=3.0)
            self._event_thread = None

        refused = Counter()
        for xfer in self._transfers:
            try:
                xfer.cancel()
            except usb1.USBError as e:
                # Windows refuses every one (LIBUSB_ERROR_NOT_FOUND), and
                # most come back all the same, completing with their error.
                refused[type(e).__name__] += 1
        still_out = self._transfers_still_out()

        stop_refused = None
        if self._handle is not None:
            try:
                self._handle.controlWrite(
                    0x40, VR_STOP_STREAMING, 0, 0, b'', timeout=CONTROL_TIMEOUT_MS
                )
            except usb1.USBError as e:
                # The handle is closed below whatever the camera answered; the
                # camera may still be streaming until it is reopened, so the
                # stop raises once every step has run.
                stop_refused = e
            # Released and closed apart: an interface whose claim failed
            # refuses the release, and its handle is closed all the same.
            try:
                self._handle.releaseInterface(0)
            except usb1.USBError as e:
                logger.warning(
                    '[FX2 Conn  ] interface 0 was not released: %s: %s', type(e).__name__, e
                )
        refusals = ', '.join(f'{count} {name}' for name, count in refused.items()) or 'none'
        if still_out:
            self._abandon(still_out, refusals)
        else:
            if refused:
                logger.debug(
                    '[FX2 Conn  ] every USB transfer came back; cancels refused: %s', refusals
                )
            if self._handle is not None:
                try:
                    self._handle.close()
                except usb1.USBError as e:
                    logger.warning(
                        '[FX2 Conn  ] the stream handle did not close: %s: %s',
                        type(e).__name__,
                        e,
                    )
            # Paired with the explicit open() at stream start: dropping the
            # reference without close() leaks the libusb context until GC.
            # Every transfer is back and the handle closed above, so close()
            # is safe here.
            if self._ctx is not None:
                self._ctx.close()
        self._transfers = []
        self._ctx = None
        self._handle = None
        self._stream = None
        self._on_gone = None

        self._reopen_idle()
        if stop_refused is not None:
            raise CameraStreamStopFailedError(
                f'The camera stream did not stop: VR_STOP_STREAMING: '
                f'{type(stop_refused).__name__}: {stop_refused}'
            ) from stop_refused

    def _transfers_still_out(self) -> list:
        """Handle events until every transfer is back or the bound passes; those still out.

        Called with the event thread joined, so a transfer's ``isSubmitted()``
        is python-libusb1's own record of it in flight.
        """
        deadline = time.monotonic() + self.TRANSFERS_BACK_WITHIN_S
        while True:
            out = [xfer for xfer in self._transfers if xfer.isSubmitted()]
            if not out or time.monotonic() >= deadline:
                return out
            try:
                self._ctx.handleEventsTimeout(tv=0.05)
            except usb1.USBError:
                # No event can be handled, so no transfer can come back.
                return out

    def _abandon(self, still_out: list, refusals: str) -> None:
        """Leave this stream's python-libusb1 chain open: closing it waits on ``still_out`` forever.

        Every close on the chain waits for its transfers, at the call, at
        collection, and at interpreter exit, so each finalizer is detached:
        the transfers', the handle's, the device's and the context's. A
        detached one still listed by a live parent fails that parent's own
        assertion, so none is left out. The objects are kept for the life of
        the process, since the operating system may still own the transfers'
        buffers; it frees them at exit. The transfers' finalizers are reached
        through the handle's table and the context's under its mangled name:
        python-libusb1's internals at the ``libusb1==3.4.0`` pin, which
        ``tests/test_an_unplugged_fx2_closes_at_once.py`` runs on.
        """
        handle, ctx = self._handle, self._ctx
        for finalizer in list(handle._finalizer_dict.values()):
            finalizer.detach()
        handle.close.detach()
        handle.getDevice().close.detach()
        ctx._USBContext__close.detach()
        _ABANDONED_STREAMS.append((ctx, handle, list(self._transfers)))
        logger.error(
            '[FX2 Conn  ] the stream stopped with %d of %d USB transfers never back '
            '(cancels refused: %s); its USB resources stay open until LumaViewPro exits',
            len(still_out),
            len(self._transfers),
            refusals,
        )

    def _iso_callback(self, transfer):
        """libusb1 callback -- called when an ISO transfer completes.

        Each packet goes to the stream as a packet, since a packet's length
        is where the device marks a frame's end. A failed packet, and a
        transfer that failed whole, go to the stream in their place: their
        bytes are missing from the frame they fell in.

        A transfer that ends once the stop has begun is the stop's, whatever
        its status: Windows ends each one the stop takes back as failed, not
        canceled, and the stream it would count against is over.
        """
        if not self._streaming:
            return
        status = transfer.getStatus()
        if status == usb1.TRANSFER_CANCELLED:
            return
        if status == usb1.TRANSFER_COMPLETED:
            for packet_status, buf in transfer.iterISO():
                if packet_status != usb1.TRANSFER_COMPLETED:
                    self._stream.fail(f'ISO packet failed, libusb status {packet_status}')
                else:
                    self._stream.packet(buf)
        else:
            self._stream.fail(f'ISO transfer failed, libusb status {status}')
        # Resubmit for continuous streaming.
        if self._streaming:
            try:
                transfer.submit()
            except usb1.USBError as e:
                # A dead transfer is one fewer in flight; when all are
                # gone the stream silently freezes (the preview keeps
                # showing the last frame). ERROR level so a frozen-
                # preview post-mortem finds the cause next to the
                # display-stall watchdog warning. Bounded by the
                # transfer count -- this is not a per-frame loop.
                logger.error(
                    '[FX2 Conn  ] _iso_callback: transfer resubmit failed; '
                    'grab loop will stall if this persists: %s: %s',
                    type(e).__name__,
                    e,
                )
                # Unplugged, the resubmit is refused at once: the fastest
                # word the driver gets that the device is gone, and the one
                # LumaView Classic stopped its stream on.
                if isinstance(e, (usb1.USBErrorNoDevice, usb1.USBErrorNotFound)):
                    self._on_gone()

    def _usb_event_loop(self):
        """Pump libusb1 events in a dedicated thread.

        handleEventsTimeout(tv=0.1) blocks up to 100 ms per call, so even
        when the device dies and every call raises, this loop degrades to
        a ~10 Hz idle poll -- it does not hot-spin. The first failure of each
        run of them is logged, so a stream that stalls has its cause beside
        the stall.
        """
        failing = False
        while self._streaming:
            try:
                self._ctx.handleEventsTimeout(tv=0.1)
                failing = False
            except usb1.USBError as e:
                if not self._streaming:
                    break
                if not failing:
                    failing = True
                    logger.error(
                        '[FX2 Conn  ] libusb event handling failed; the stream gets '
                        'no transfers while it does: %s: %s',
                        type(e).__name__,
                        e,
                    )


class _WinUsbTransport(_LibusbTransport):
    """Windows: the libusb transport, with the driver bindings Windows keeps.

    The stream and control run through libusb as on macOS and Linux, over
    the WinUSB driver Windows binds to the device; only which driver is
    bound is Windows' own, read through SetupAPI.
    """

    @staticmethod
    def bindings(identity: str) -> list[DeviceBinding]:
        """Each device of ``identity``, present or seen before, and its driver, through SetupAPI.

        Raises:
            CameraUsbLookupFailedError: A SetupAPI call failed.
        """
        from _lumascope.drivers.windows_usb import device_bindings

        return device_bindings(identity)


def _platform_transport_class() -> type[_PyusbTransport]:
    """The transport class for this host. The platform is decided here and nowhere else."""
    return _WinUsbTransport if sys.platform == 'win32' else _LibusbTransport


def _platform_transport() -> _PyusbTransport:
    """The transport for this host."""
    return _platform_transport_class()()


def host_bindings(identity: str) -> list[DeviceBinding] | None:
    """Each device of ``identity`` and the driver this host has bound to it.

    Read through the host's transport class, so it answers whether or not
    an FX2 came up, and needs no USB library: None where the host binds no
    driver to a device (macOS, Linux).

    Raises:
        CameraUsbLookupFailedError: The bindings could not be read.
    """
    return _platform_transport_class().bindings(identity)


def _library_name(gate: _Fx2Gate) -> str:
    """The USB library this process reads the bus through, for the log."""
    return f'libusb {gate.library_version or "(version unread)"} from {gate.library_path}'


def _library_devices(gate: _Fx2Gate, vendor_ids: set[int]) -> list[Any]:
    """Every device of ``vendor_ids`` the USB library sees, in the order it lists them.

    The one enumeration of the bus through the bundled libusb, which this
    module alone loads.

    Raises:
        usb.core.USBError, usb.core.NoBackendError: The library could not
            list the bus.
    """
    return list(
        usb.core.find(
            find_all=True,
            custom_match=lambda d: d.idVendor in vendor_ids,
            backend=gate.backend,
        )
    )


def usb_library_census(vendor_ids: Iterable[int]) -> UsbCensus:
    """Each present device of ``vendor_ids`` the bundled USB library sees, as the census.

    Its bus and port path, and the speed it negotiated; the library cannot
    say what its port could do, and the host binds no driver to it. A
    bundled libusb not in use, or one that cannot list the bus, gives a
    census that says why.
    """
    gate = _gate()
    if not gate.available:
        return UsbCensus(
            source='the USB library',
            devices=(),
            unreadable=f'the USB library is not in use: {gate.library_refusal}',
        )
    library = _library_name(gate)
    try:
        devices = _library_devices(gate, set(vendor_ids))
    except (*_USB_ERRORS, usb.core.NoBackendError) as e:
        # Told in the census itself: the bus is not known, not empty.
        return UsbCensus(source=library, devices=(), unreadable=f'could not list the bus: {e}')
    return UsbCensus(
        source=library, devices=tuple(_census_device(d) for d in devices), unreadable=None
    )


def _census_device(device: Any) -> CensusDevice:
    """A device the library listed, as the census records it.

    pyusb sets each field read here on the ``Device`` when it is made; one
    the backend does not populate is None.
    """
    fields = {
        name: getattr(device, name)
        for name in ('idVendor', 'idProduct', 'bus', 'port_numbers', 'speed')
    }
    ports = fields['port_numbers']
    location = None
    if fields['bus'] is not None:
        location = f'bus {fields["bus"]}' + (
            f' port {".".join(str(p) for p in ports)}' if ports else ''
        )
    vendor_id = f'{fields["idVendor"]:04X}' if fields['idVendor'] is not None else None
    return CensusDevice(
        vendor_id=vendor_id,
        product_id=f'{fields["idProduct"]:04X}' if fields['idProduct'] is not None else None,
        vendor=CENSUS_VENDORS.get(vendor_id) if vendor_id else None,
        instance_id=None,
        location=location,
        present=True,
        driver=None,
        speed_mbps=_LIBUSB_SPEED_MBPS.get(fields['speed']),
        port_best_mbps=None,
        unreadable=(),
    )


# ---------------------------------------------------------------------------
# _FX2Connection -- module-level singleton owning the device
# ---------------------------------------------------------------------------


class _FX2AbsentError(Fault, RuntimeError):
    """No FX2 is on the bus, under either the application or the bootloader PID.

    Told apart from every other connection failure because it is not one: the
    registry tries the FX2 drivers on every scope, most of which have no FX2,
    and a driver that raises is ranked above one that reports found=False. So
    each FX2 driver turns this, and only this, into found=False; an FX2 that is
    present and fails (a firmware upload that does not re-enumerate) still
    raises with its own message.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'fx2_absent': None}
    title = 'Camera Not Found'
    person_words = (
        "No camera was found on USB. Please check its USB cable and the microscope's power, "
        'then restart LumaViewPro.'
    )


def release_connection() -> None:
    """End this process's FX2 connection and forget its outcome
    (``_FX2Connection.release``); the real scope's close calls it."""
    _FX2Connection.release()


def connection_failure() -> Exception | None:
    """Why this process's one attempt to connect the FX2 failed; None when it
    was not made or succeeded.

    ``_FX2AbsentError`` when no FX2 is on the bus. The scope reads it after
    the camera and the LED board have each met it, to tell them as one
    failure.
    """
    return _FX2Connection._failure


class _FX2Connection:
    """Singleton owning the FX2 USB device, through a platform transport.

    Lazily constructed on first ``_FX2Connection.get()``. Private -- outside
    the FX2 drivers only the simulated FX2 builds one, on its own transport.
    ``FX2Camera`` and ``FX2LEDController`` reach it through ``get()`` in their
    ``__init__``, or through the connection they are handed, and are the only
    objects that talk to it: every USB library call is the transport's, and
    the bytes the device streams arrive in ``stream``.

    Why a singleton:
        The FX2 chip is one USB device with two functional sub-devices
        (camera + LED). pyusb cannot share a device handle across two
        independent driver objects safely, and the B2 driver registry
        constructs camera and LED separately -- so both registered
        drivers share the same underlying connection via this module-level
        instance. Proven viable by
        ``tests/test_driver_registry.py::TestRegistryAccommodatesCompositeHardware``.

    Its life is the real scope's: the scope's close ends it (``release()``),
    since a process drives one real scope at a time.
    """

    _instance: _FX2Connection | None = None
    # The first attempt's failure, raised to every later caller: the camera
    # and the LED board are one device, so one bring-up makes one attempt
    # and both meet its one outcome, never a second 15 s wait for a
    # bootloader that did not re-enumerate. Cleared, with the connection,
    # by ``release()`` when the scope that made the attempt ends.
    _failure: Exception | None = None
    _instance_lock = threading.Lock()

    FIRMWARE_RE_ENUM_TIMEOUT = 15.0  # seconds to wait for re-enumeration
    FIRMWARE_CHUNK_SIZE = 0x800  # vendor req 0xA0 upload chunk
    # The gap between the two bus probes that call the device unplugged: one
    # enumeration can miss a device that is there.
    CONFIRM_GAP_S = 0.5

    @classmethod
    def get(cls) -> _FX2Connection:
        """Return the singleton, constructing it on first call.

        Raises on construction failure (no FX2 hardware, a firmware
        upload timeout, etc.) -- the registry catches the exception and
        falls through to the next candidate driver. The first call's
        failure is held and raised again to every later call
        until the scope that made it releases it (``connection_failure``,
        ``release``).

        Returns:
            _FX2Connection: The shared singleton instance.

        Raises:
            _FX2AbsentError: No Lumascope FX2 device is on the bus.
            CameraUsbNotFoundError: The firmware was uploaded and the device
                did not re-enumerate within the timeout window.
            CameraUsbOpenFailedError: A USB call finding, opening or
                uploading to the device failed.
            CameraUsbDriverUnusableError: A device is bound to a driver that
                cannot serve it.
            CameraRunningLumaViewFirmwareError: The Classic is still running
                LumaView's firmware.
            CameraUsbLookupFailedError: The bindings could not be read.
            CameraFirmwareMissingError: The firmware file is not in the
                installation.
            DriverDeclinedError: The bundled libusb is not in use.
        """
        if cls._instance is not None:
            return cls._instance
        with cls._instance_lock:
            if cls._instance is None:
                if cls._failure is not None:
                    raise cls._failure
                try:
                    cls._instance = cls(_platform_transport())
                except Exception as failure:
                    cls._failure = failure
                    raise
            return cls._instance

    @classmethod
    def release(cls) -> None:
        """End the connection a real scope made: stop its stream, close the
        device, and forget the attempt's outcome, so the next ``get()``
        makes a new one.

        Called by the real scope that owns the attempt, when it is closed or
        its construction is abandoned: a process drives one real scope
        (``take_scope_lock``), and the lock is given back only there, so
        every later real bring-up in the process comes after a release and
        finds a Classic plugged in or repaired since. The outcome is forgotten
        whatever the device said: a stop the camera refused is logged, and
        the device is closed whatever the stop did, so a defect in the stop
        leaves no handle open. Does nothing when no attempt was made.
        """
        with cls._instance_lock:
            connection = cls._instance
            cls._instance = None
            cls._failure = None
        if connection is None:
            return
        try:
            connection.stop_stream()
        except CameraStreamStopFailedError as e:
            logger.warning('[FX2 Conn  ] releasing the connection: %s', e)
        finally:
            connection._teardown()
        logger.info('[FX2 Conn  ] connection released')

    def __init__(self, transport: _PyusbTransport):
        self._transport = transport
        # Held around every control transfer and around the stream's start
        # and stop, the moments the transport moves control between the
        # pyusb handle and the stream's, so no transfer meets a half-made
        # switch.
        self._lock = threading.Lock()
        self.stream = _ByteStream()
        # Whether the stream is running, decided under _lock: the removal's
        # teardown and the application's own shutdown can both stop it, and
        # a transport stopped twice fails on state its first stop released.
        self._streaming = False
        # The device has left the bus. Written once, by report_removed();
        # read by the LED, which shares the device. Never cleared: a
        # replugged scope is a new process.
        self.removed = False
        self._removed_lock = threading.Lock()
        # Told the reason once when the device is found gone; the camera
        # sets it, so its own removal follows the connection's.
        self.on_removed: Callable[[str], None] | None = None
        # Set from the transport's event thread when a transfer finds the
        # device gone; taken by the grab loop, which confirms it on the bus.
        self._gone_reported = threading.Event()

        try:
            self._connect()
        except Exception:
            self._teardown()
            raise

    # -- connection ---------------------------------------------------------

    def _connect(self):
        """Find the device, upload firmware if needed, open it.

        Each identity's binding is checked before that identity is used,
        never the other's: the bootloader's identity is every EEPROM-less
        Cypress FX2's, so another vendor's board unbound there says nothing
        about a Lumascope already running its firmware.

        Where the host lists its own devices (Windows), both identities are
        read first, and with no device of either plugged in no FX2 is here:
        said from that list, without loading the USB library, which a PC
        with no Classic must never load (the module docstring).

        A Classic found under neither, still running LumaView's firmware, is
        refused as that, never as absent: its words say how to free it.
        """
        transport = self._transport
        listed = {
            identity: transport.bindings(identity) for identity in (FX2_FIRMWARE, FX2_BOOTLOADER)
        }
        if all(
            devices is not None and not any(device.present for device in devices)
            for devices in listed.values()
        ):
            running_lumaview = [d for d in transport.bindings(FX2_LUMAVIEW) if d.present]
            if running_lumaview:
                self._refuse_lumaview_firmware(running_lumaview[0].describe())
            seen = '; '.join(
                f'{DEVICE_NAMES[identity]}: {device.describe()}'
                for identity, devices in listed.items()
                for device in devices
            )
            logger.info(
                '[FX2 Conn  ] no FX2 found; Windows lists no device of either identity '
                'plugged in (seen before: %s)',
                seen or 'none',
            )
            raise _FX2AbsentError(
                f'No Lumascope FX2 device found (Windows lists no device under PID '
                f'0x{PID_APP:04X} or 0x{PID_BOOT:04X})'
            )
        self._check_bindings(FX2_FIRMWARE, listed[FX2_FIRMWARE])
        with _usb_call_failed('opening the running firmware'):
            dev = transport.find(PID_APP)
            if dev is not None:
                logger.info('[FX2 Conn  ] device: %s', transport.describe(dev))
                transport.open(dev)
                logger.info(
                    '[FX2 Conn  ] device found running firmware (PID 0x%04X)',
                    PID_APP,
                )
                return

        self._check_bindings(FX2_BOOTLOADER, listed[FX2_BOOTLOADER])
        with _usb_call_failed('finding the bootloader'):
            dev = transport.find(PID_BOOT)
        if dev is None:
            with _usb_call_failed("finding LumaView's firmware"):
                running_lumaview = transport.find(PID_LUMAVIEW)
            if running_lumaview is not None:
                self._refuse_lumaview_firmware(transport.describe(running_lumaview))
            logger.info('[FX2 Conn  ] no FX2 found; %s', transport.vendor_devices())
            raise _FX2AbsentError(
                f'No Lumascope FX2 device found (checked PID 0x{PID_APP:04X} and 0x{PID_BOOT:04X})'
            )

        logger.info(
            '[FX2 Conn  ] bootloader found (PID 0x%04X), uploading firmware...',
            PID_BOOT,
        )
        # The file is read outside the USB calls: a file that cannot be read
        # is the installation's, not the device's.
        hex_path = _FX2Connection.find_firmware_path()
        data, end_addr = parse_intel_hex(hex_path)
        with _usb_call_failed('uploading the firmware'):
            self._upload_firmware(dev, hex_path, data, end_addr)

        # Wait for re-enumeration under the new application PID.
        deadline = time.monotonic() + self.FIRMWARE_RE_ENUM_TIMEOUT
        while time.monotonic() < deadline:
            time.sleep(0.5)
            with _usb_call_failed('finding the uploaded firmware'):
                dev = transport.find(PID_APP)
            if dev is not None:
                logger.info('[FX2 Conn  ] device: %s', transport.describe(dev))
                # The running firmware is a new device, bound on its own.
                self._check_bindings(FX2_FIRMWARE, transport.bindings(FX2_FIRMWARE))
                with _usb_call_failed('opening the uploaded firmware'):
                    transport.open(dev)
                logger.info(
                    '[FX2 Conn  ] firmware loaded, re-enumerated as PID 0x%04X',
                    PID_APP,
                )
                return

        logger.info('[FX2 Conn  ] the uploaded firmware not found; %s', transport.vendor_devices())
        raise CameraUsbNotFoundError(
            f'The FX2 did not re-enumerate as PID 0x{PID_APP:04X} after its firmware '
            f'upload (waited {self.FIRMWARE_RE_ENUM_TIMEOUT:.0f}s)'
        )

    @staticmethod
    def _refuse_lumaview_firmware(device: str) -> NoReturn:
        """Refuse a Classic found running LumaView's firmware, naming ``device``.

        Its driver is never checked: on Windows it is on LumaView's, which
        the binding check would call a wrong driver and offer to repair.

        Raises:
            CameraRunningLumaViewFirmwareError: Always.
        """
        logger.info(
            "[FX2 Conn  ] a Classic still running LumaView's firmware (PID 0x%04X): %s",
            PID_LUMAVIEW,
            device,
        )
        raise CameraRunningLumaViewFirmwareError(
            f"Lumascope Classic still running LumaView's firmware (PID 0x{PID_LUMAVIEW:04X}): "
            f'{device}'
        )

    def _check_bindings(self, identity: str, devices: list[DeviceBinding] | None) -> None:
        """Log which driver each device of ``identity`` is bound to; refuse
        one not on LumaViewPro's package.

        ``devices`` is the transport's read of ``identity`` (``bindings``),
        None where the host binds no driver to a device.

        Windows binds each identity on its own, and pyusb sees a device only
        through a driver libusb can drive, so a device on no driver or the
        wrong one would otherwise read as no camera at all.

        Raises:
            CameraUsbDriverUnusableError: A present device is on no driver
                or another package, naming each such device.
        """
        if devices is None:
            return
        for binding in devices:
            logger.info('[FX2 Conn  ] %s: %s', DEVICE_NAMES[identity], binding.describe())
        refuse_unusable({identity: devices})

    @staticmethod
    def find_firmware_path() -> str:
        """Locate the FX2 firmware hex file among the build's files.

        Two hex files ship with the driver:

        - ``LumascopeClassic.hex`` (45068 bytes) -- **patched** variant
          with a modified product string ("LS Classic") to improve
          device enumeration after firmware upload. Confirmed identical
          (SHA256 ``c15a9294...``) to ``LumascopeClassic_patched.hex`` in
          the ``LumaviewClassic`` development repo. This is the primary
          production firmware.
        - ``Lumascope600.hex`` (28434 bytes) -- original smaller firmware
          (AUTOIN=1024). Kept as a fallback for any unit that refuses
          to re-enumerate with the patched variant.

        History note: the ``4.0.0-LVCtest`` integration branch in LVP
        shipped the **unpatched** ``LumascopeClassic_original.hex``
        (SHA256 ``4d457a86...``) under the name ``LumascopeClassic.hex``
        -- a packaging mismatch that the LVC upstream later corrected.
        Stage 3 of the 4.1.0-dev port intentionally copies the patched
        variant from ``LumaviewClassic/firmware/LumascopeClassic.hex``,
        NOT from the ``4.0.0-LVCtest`` branch. If this file is ever
        re-copied from anywhere, verify its SHA256 matches.

        Search order (first hit wins):
          1. ``<build root>/firmware/LumascopeClassic.hex``   (patched -- preferred)
          2. ``<build root>/firmware/Lumascope600.hex``       (original -- fallback)

        The build root is ``_lumascope.lib.build_files.build_root``: the checkout in a
        source run, the bundle's folder in a PyInstaller build, where the
        release spec puts ``firmware/``.
        """
        firmware = build_root() / 'firmware'
        candidates = [str(firmware / name) for name in ('LumascopeClassic.hex', 'Lumascope600.hex')]
        for path in candidates:
            if os.path.isfile(path):
                return path

        raise CameraFirmwareMissingError(candidates)

    def _upload_firmware(self, dev, hex_path: str, data: bytes, end_addr: int):
        """Upload the firmware image read from ``hex_path`` to the FX2 via vendor request 0xA0."""
        logger.info('[FX2 Conn  ] firmware: %s (%d bytes)', hex_path, end_addr)

        write_to = self._transport.write_to

        # Put 8051 into reset
        write_to(dev, VR_ANCHOR_DLD, 0xE600, 0, b'\x01')

        # Send firmware data in chunks
        addr = 0
        chunk = self.FIRMWARE_CHUNK_SIZE
        while addr < end_addr:
            remaining = end_addr - addr
            length = min(chunk, remaining)
            write_to(dev, VR_ANCHOR_DLD, addr, 0, data[addr : addr + length])
            addr += length

        # Release 8051 from reset -- firmware boots and the device re-enumerates
        write_to(dev, VR_ANCHOR_DLD, 0xE600, 0, b'\x00')
        logger.info('[FX2 Conn  ] firmware upload complete, 8051 released')

    # -- control transfers --------------------------------------------------

    def control_transfer_out(
        self,
        request: int,
        value: int = 0,
        index: int = 0,
        data: bytes = b'',
        timeout: int = CONTROL_TIMEOUT_MS,
        *,
        fault_for: Callable[[int, BaseException], Exception],
    ) -> int:
        """Thread-safe vendor OUT control transfer.

        While streaming, the pyusb handle is closed -- only one handle
        on the device at a time. The transport routes through whichever
        streaming handle is currently live (libusb1's), or the pyusb handle
        otherwise. Callers don't need to care which path is active.

        Args:
            request: USB vendor request code.
            value: 16-bit ``wValue`` field.
            index: 16-bit ``wIndex`` field.
            data: Payload bytes.
            timeout: Timeout in milliseconds.
            fault_for: The fault of the part that wrote, for a write the
                transport raised on (``_camera_write_failed``,
                ``_led_write_failed``): the camera and the LED share this
                path, and a failure names the one whose write it was.

        Returns:
            int: Bytes written, as reported by the underlying USB layer.

        Raises:
            Exception: What ``fault_for`` gives for a write the USB library
                did not complete (``_USB_ERRORS``); anything else the
                transport raises is the driver's own and leaves as itself.
        """
        t_start = time.monotonic()
        try:
            with self._lock:
                result = self._transport.control_out(request, value, index, data, timeout)
        except _USB_ERRORS as e:
            elapsed_ms = (time.monotonic() - t_start) * 1000
            if request not in _I2C_VR_REQUESTS:
                _serial_log.error(
                    f'[FX2] {_vr_name(request)} OUT value=0x{value:04X} '
                    f'index=0x{index:04X} len={len(data)} -> EXCEPTION: '
                    f'{type(e).__name__}: {e} ({elapsed_ms:.1f}ms)'
                )
            self._raise_failed(fault_for(request, e), e, f'{_vr_name(request)} write')
        elapsed_ms = (time.monotonic() - t_start) * 1000
        # Skip log emission for I2C ops -- the i2c_write wrapper logs
        # with richer detail (addr + data bytes).
        if request not in _I2C_VR_REQUESTS:
            _serial_log.log(
                VERBOSE,
                f'[FX2] {_vr_name(request)} OUT value=0x{value:04X} '
                f'index=0x{index:04X} len={len(data)} -> result={result} '
                f'({elapsed_ms:.1f}ms)',
            )
        return result

    def i2c_write(self, addr: int, data: Iterable[int] | bytes) -> int:
        """Write the LED's bytes to the I2C bus via vendor request 0xB3.

        The LED's write: a failure raises the LED board's fault
        (``_led_write_failed``). The sensor writes through
        ``sensor_reg_write``, with the camera's.

        Returns the result of the underlying control transfer (number of
        bytes written from pyusb / libusb1). Callers that want to detect
        short writes (e.g., LED command diagnostics) can compare to
        `len(data)`. Pre-2026-04-15 this method discarded the result,
        which masked silent short-write failures in `_led_write`.

        Args:
            addr: I2C device address (used as ``wIndex``).
            data: Bytes to write.

        Returns:
            int: Number of bytes written, as reported by the USB layer.
        """
        t_start = time.monotonic()
        try:
            result = self.control_transfer_out(
                VR_I2C_WRITE, value=0, index=addr, data=bytes(data), fault_for=_led_write_failed
            )
        except Exception as e:
            elapsed_ms = (time.monotonic() - t_start) * 1000
            _serial_log.error(
                f'[FX2 I2C] WRITE addr=0x{addr:02X} data={bytes(data)!r} '
                f'-> EXCEPTION: {type(e).__name__}: {e} ({elapsed_ms:.1f}ms)'
            )
            raise
        elapsed_ms = (time.monotonic() - t_start) * 1000
        _serial_log.log(
            VERBOSE,
            f'[FX2 I2C] WRITE addr=0x{addr:02X} data={bytes(data)!r} '
            f'-> result={result} ({elapsed_ms:.1f}ms)',
        )
        return result

    def sensor_reg_write(self, reg: int, value: int) -> None:
        """Write 16-bit value to an MT9P031 register via VR_I2C_WRITE (0xB3).

        Wire format matches LVC exactly (`AptinaMT9P031_Control.cs::Write`):
        3 bytes `[reg, high, low]` sent as a VR_I2C_WRITE control transfer
        with `index = I2C_SENSOR` (0x5d). The FX2 firmware's `VR_I2C_WRITEb3`
        handler (vendor_req_parse.c:129) parses `wIndexL` as the I2C address,
        `wLengthL` as the byte count, truncates to 3 bytes max, and writes
        the received payload to I2C without touching IFCLK.

        WARNING -- do NOT route sensor writes through 0xBA
        (VR_IMAGE_SENSOR_CLK_MANAGED_WRITE). That variant switches IFCLK to
        internal, does the I2C write, then switches back. The GPIF pixel
        clock depends on IFCLK, so every 0xBA call disrupts streaming and
        produces visible image corruption on the next ISO frame. Our Stage
        3 port originally used 0xBA because the firmware comment for it
        says "sensor clock managed write" -- a misleading name. LVC defines
        the constant but never calls it from any production code path; the
        real production path is plain VR_I2C_WRITE (0xB3). Fixed
        2026-04-15.

        Args:
            reg: MT9P031 register address (one byte).
            value: 16-bit value to write.
        """
        high = (value >> 8) & 0xFF
        low = value & 0xFF
        data = bytes([reg, high, low])
        self.control_transfer_out(
            VR_I2C_WRITE, value=0, index=I2C_SENSOR, data=data, fault_for=_camera_write_failed
        )

    # -- the stream ---------------------------------------------------------

    def start_stream(self, hand_over: Callable[[], HandOver]) -> None:
        """Start the device streaming into ``stream``, emptied first, its frames numbered by ``hand_over``."""
        with self._lock:
            self.stream.restart(hand_over)
            self._gone_reported.clear()
            # A start that raised part way is undone here, by the one that
            # began it: the camera stops only a stream it started, so a
            # reader left running would be reached by no stop, and the next
            # start would open a second beside it.
            try:
                self._transport.start_stream(self.stream, self._gone_reported.set)
            except (*_USB_ERRORS, HardwareError) as error:
                # What the USB library or the transport raised, a timeout or
                # a device gone before its stream's handle opened among it,
                # is a stream that did not start, as every camera's start
                # says it.
                self._undo_start()
                fault = CameraStreamStartFailedError(
                    f'The camera stream did not start: {type(error).__name__}: {error}'
                )
                self._raise_failed(fault, error, 'stream start')
            except BaseException:
                # The driver's own defect, or an interrupt: undone, and it
                # leaves as itself.
                self._undo_start()
                raise
            self._streaming = True

    def _undo_start(self) -> None:
        """Stop what a start that raised had opened; the start's failure is the one raised.

        A STOP the camera refuses here is logged, not raised: the start has
        already failed, and its failure is what the caller is told.
        """
        try:
            self._transport.stop_stream()
        except CameraStreamStopFailedError as e:
            logger.warning('[FX2 Conn  ] undoing the failed start: %s', e)

    def stop_stream(self) -> None:
        """Stop the stream; control returns to the idle handle. Does nothing when stopped.

        A device that has left the bus cannot take STOP and streams nothing,
        so its refusal is the removal, reported, and not a failed stop.

        Raises:
            CameraStreamStopFailedError: The camera, still on the bus, did not
                take STOP; every other step of the stop has run.
        """
        with self._lock:
            if not self._streaming:
                return
            self._streaming = False
            try:
                self._transport.stop_stream()
            except CameraStreamStopFailedError as e:
                if not (self.removed or self.off_the_bus()):
                    raise
                self.report_removed('off the bus on two probes after a refused STOP')
                logger.info('[FX2 Conn  ] STOP not taken by a device off the bus: %s', e)

    # -- presence -----------------------------------------------------------

    def take_gone_report(self) -> bool:
        """Whether a transfer found the device gone since the last call."""
        reported = self._gone_reported.is_set()
        self._gone_reported.clear()
        return reported

    def link_speed_mbps(self) -> float | None:
        """The negotiated USB speed of the opened device, from its transport."""
        return self._transport.link_speed_mbps()

    def device_present(self) -> bool | None:
        """Whether the device is enumerated on the bus; None when the bus could not be read.

        Enumeration only: nothing is opened, so this is safe while the stream
        runs on its own handle.
        """
        try:
            return self._transport.find(PID_APP) is not None
        except (*_USB_ERRORS, usb.core.NoBackendError) as e:
            logger.warning('[FX2 Conn  ] bus enumeration failed: %s: %s', type(e).__name__, e)
            return None

    def off_the_bus(self) -> bool:
        """Whether the device is absent on two bus probes ``CONFIRM_GAP_S`` apart.

        The one test of an unplug, for the grab loop's silence and for a
        transfer that failed. A device found present, or a bus that could not
        be read, on the first probe answers False at once.
        """
        if self.device_present() is not False:
            return False
        time.sleep(self.CONFIRM_GAP_S)
        return self.device_present() is False

    def report_removed(self, reason: str) -> None:
        """Record that the device has left the bus, and tell ``on_removed`` once."""
        with self._removed_lock:
            if self.removed:
                return
            self.removed = True
        if self.on_removed is not None:
            self.on_removed(reason)

    def _raise_failed(self, fault: Exception, cause: BaseException, what: str) -> NoReturn:
        """Raise ``fault`` from ``cause``, a transfer the device did not take.

        The libraries say a gone device in words of their own, and the
        simulated FX2 in none of theirs, so the bus is asked instead: a
        device no longer on it is reported removed before the fault is
        raised, and its caller finds the camera removed rather than a
        refusal. Without a stream nothing else would notice.
        """
        if self.off_the_bus():
            self.report_removed(f'off the bus on two probes after a failed {what}')
        raise fault from cause

    # -- teardown ----------------------------------------------------------

    def _teardown(self):
        """Release USB resources. Idempotent; a release the library refuses is logged.

        Called from ``__init__`` on construction failure and from
        ``release()``, which also forgets ``_instance``.
        """
        self._transport.close()


# ---------------------------------------------------------------------------
# _UnplugWatch -- hearing an unplug in a stream that sends no error
# ---------------------------------------------------------------------------


class _StreamEnd(NamedTuple):
    """Why the grab loop ends the stream.

    Attributes:
        gone: Whether the bus says the device left it: an unplug. False for a
            stream silent past the ceiling with the device still listed.
        reason: The evidence, in words, for the log.
    """

    gone: bool
    reason: str


class _UnplugWatch:
    """Decides, from the grab loop, when the FX2's stream has ended.

    An unplug sends the driver no error: the bytes stop. Two things raise a
    suspicion -- no byte for ``SILENCE_S``, or a transfer that found the
    device gone -- and the bus decides it (``_FX2Connection.off_the_bus``).
    A device still enumerated is probed at most every ``PROBE_INTERVAL_S``
    while the silence lasts, and a stream silent for ``CEILING_S`` is dead
    whatever the bus says, since an enumeration can keep listing a device
    that has gone; it is not called unplugged, since the bus did not say so.

    Silence, not missing frames: a device whose frames all misalign stores
    none but keeps sending bytes, and it is not unplugged.
    """

    # Every gap a working stream shows is well under this: the first frame
    # arrives 0.3-0.5 s after a start, and a window change drops buffered
    # bytes without stopping their arrival.
    SILENCE_S = 2.0
    PROBE_INTERVAL_S = 1.0
    CEILING_S = 30.0

    def __init__(self, connection: _FX2Connection):
        self._connection = connection
        self._suspected = False
        self._last_probe: float | None = None

    def verdict(self, now: float) -> _StreamEnd | None:
        """Why the stream is judged ended at ``now``, or None."""
        silent_s = self._connection.stream.seconds_since_arrival(now)
        if self._connection.take_gone_report():
            self._suspected = True
        if silent_s >= self.SILENCE_S:
            self._suspected = True
        if not self._suspected:
            return None
        if silent_s >= self.CEILING_S:
            return _StreamEnd(
                gone=False, reason=f'no byte for {silent_s:.0f} s, still listed on the bus'
            )
        if self._last_probe is not None and now - self._last_probe < self.PROBE_INTERVAL_S:
            return None
        self._last_probe = now
        if self._connection.off_the_bus():
            return _StreamEnd(
                gone=True,
                reason=f'off the bus on two probes, {silent_s:.1f} s after the last byte',
            )
        self._suspected = silent_s >= self.SILENCE_S
        return None


# ---------------------------------------------------------------------------
# FX2Camera -- Camera ABC implementation
# ---------------------------------------------------------------------------


@camera_registry.register(REGISTRY_NAME, priority=80)
class FX2Camera(Camera):
    """Camera driver for Lumascope Classic (MT9P031 via FX2 USB).

    Registered at priority 80 (below pylon/ids/sim at 100) so LS820/LS850
    units with a Basler camera are preferred on auto-detect. On LS620/LS720
    where no pylon/ids camera is present, those drivers raise and the
    registry falls through to FX2.

    Shares its USB connection with ``FX2LEDController`` via the module-
    level ``_FX2Connection`` singleton -- both drivers call
    ``_FX2Connection.get()`` in their constructors and end up pointing
    at the same handle without any coordination from Lumascope.__init__.
    """

    # The FX2 sensor delivers Mono8 only (set_pixel_format accepts no other
    # format; the grab loop builds uint8 buffers). Override the base 16-bit
    # default so capability consumers (buffer sizing, save-format selection)
    # treat FX2 frames as 8-bit from the start, matching IDSCamera.
    native_bit_depth = 8

    # How often to log streaming stats (seconds). Set to 0 to disable.
    STATS_LOG_INTERVAL = 10.0

    # How long bytes may arrive with no frame stored before the stream is
    # reported unframeable. A working stream at the full window stores about
    # four frames a second (measured at 50 ms exposure), and a window change
    # costs it a few, so 5 s is about twenty frames' worth.
    FRAMING_STALL_S = 5.0

    # Frame size bounds
    FRAME_SIZE_MIN = 100
    FRAME_SIZE_STEP = 4

    # A typical microscopy starting point.
    DEFAULT_EXPOSURE_MS = 50.0

    def __init__(self, *, connection: _FX2Connection | None = None, **kwargs):
        # The connection is taken in connect(), which the Camera base class
        # calls at the end of its __init__ and which is where the base class
        # has a driver that cannot find its camera leave itself inactive
        # (found=False). A simulated FX2 hands its own connection to both
        # drivers; the registry passes none, and the camera shares the
        # process's device through _FX2Connection.get().
        self._given_connection = connection
        self._fx2: _FX2Connection | None = None

        # Streaming state -- initialized here so connect() can see them
        # even though connect() runs inside super().__init__().
        self._grabbing = False
        self._grab_thread: threading.Thread | None = None
        self._width = IMG_WIDTH
        self._height = IMG_HEIGHT
        # The exposure asked for, kept so every window gets the shutter width
        # that integrates it; the driver's default until init_camera_config()
        # applies it, since connect() sets the window first.
        self._exposure_ms = self.DEFAULT_EXPOSURE_MS
        self._gain_reg = 0x0008  # default = 1.0x = 0 dB

        self.stream_stats = StreamStats()

        # Camera base class calls self.connect() at the end of its init.
        super().__init__()

    # -- Connection --------------------------------------------------------

    def _connect(self) -> bool:
        """Called by Camera base class during construction.

        Initializes the MT9P031 sensor, creates the frame handler, loads
        the camera profile, and applies default exposure/gain via
        ``init_camera_config()``. Returns the camera CONFIGURED but NOT
        grabbing -- the camera-lifecycle split: streaming begins exactly
        once via ``open_and_start()`` (the start gate). ScopeDisplay polls
        assuming the camera is grabbing, so the live view stays blank until
        the gate is released; the bring-up sites release it via
        ``scope.imaging.enable_streaming()`` after configuration (the
        blank-view failure that bit the first LS620 GUI launch 2026-04-15).
        """
        if self._fx2 is None:
            # No FX2 on the bus leaves the camera inactive, so found=False, as
            # for every other camera; an FX2 that is present and fails, or a
            # missing USB library, raises and the registry ranks it as such.
            try:
                self._fx2 = (
                    self._given_connection
                    if self._given_connection is not None
                    else _FX2Connection.get()
                )
            except _FX2AbsentError as e:
                logger.debug('[FX2 Cam   ] %s', e)
                return False
        # Before the first transfer, so a device gone during bring-up is
        # this camera's removal too.
        self._fx2.on_removed = lambda reason: self._on_stream_ended(
            _StreamEnd(gone=True, reason=reason)
        )
        self.model_name = 'MT9P031-LS620'
        # The connection is open from here: a fault is the camera's set-up.
        try:
            self._init_sensor()
            self.cam_image_handler = ImageHandlerBase()
            # Fresh handler starts with an empty dispatch list; re-push any durable
            # listeners so a reconnect keeps delivering frames to recording / plugins.
            self._reapply_frame_callbacks()
            self._active = True
            self._load_profile()
            self.init_camera_config()
        except HardwareError as e:
            raise CameraSetupFailedError(
                f'FX2 camera found, its set-up failed: {type(e).__name__}: {e}'
            ) from e
        logger.info('[FX2 Cam   ] connected: %s', self.model_name)
        return True

    def _disconnect(self) -> bool:
        try:
            self.stop_grabbing()
        except CameraStreamStopFailedError as e:
            # The stream's handle is closed whatever the camera answered, so
            # the disconnect goes on.
            _cam_log.warning('fx2 stop_grabbing during disconnect: %s; continuing', e)
        self._active = None
        # Clear the start gate + last-frame buffer so a same-instance reconnect
        # starts clean (re-grabs, no stale image).
        self._reset_lifecycle_state()
        logger.info('[FX2 Cam   ] disconnected')
        return True

    # One second, deliberately: as long as these units need, and no longer.
    # The stream stays clean far past it (an LS620 ran to the register's
    # 65535 rows), but the API's fixed 5 s wait for a new capture and the
    # stream check's bound after a long-to-short exposure change both
    # misfire above a few seconds, and 65535 rows is only 2.8 s at the
    # narrowest window. Past the readout (about 233 ms at 1900 wide, 84 ms
    # at 1000, 32 ms at 500) the sensor adds blanking rows and the frame
    # stretches to the exposure (frame_time_s), which the stream handles.
    _SAFE_EXPOSURE_MAX_MS = 1000

    # The FX2 has no SDK to ask: its ranges are the MT9P031 datasheet's and
    # the driver's row time, answered here rather than stored.

    @property
    def min_exposure(self) -> float:
        """The shortest exposure the sensor gives now, in milliseconds: one
        shutter row at the window in force (a narrower window's row is
        shorter)."""
        return exposure_s(1, column_size_for(self._width)) * 1000.0

    @property
    def max_exposure(self) -> float:
        """The longest exposure the driver writes, in milliseconds."""
        return float(self._SAFE_EXPOSURE_MAX_MS)

    @property
    def min_gain(self) -> float:
        """The least gain the driver writes, in dB."""
        return GAIN_MIN_DB

    @property
    def max_gain(self) -> float:
        """The most gain the driver writes, in dB."""
        return GAIN_MAX_DB

    # -- Sensor init -------------------------------------------------------

    def _init_sensor(self):
        """Initialize MT9P031 sensor: reset, PLL, read mode, black target, window.

        Uses individual 3-byte register writes because the FX2 firmware's
        I2C handler truncates writes longer than 3 bytes. 10 ms sleep
        between writes is conservative -- the sensor responds much faster
        but this matches the LVC reference that hardware-validated at
        63/63 frames.

        WARNING: do NOT send VR_INIT_GPIF here. Per the firmware
        disassembly (see LumaviewClassic/docs/STREAMING_ANALYSIS.md
        sec.3.2), VR_INIT_GPIF calls TD_Init() -> Init_GPIF() -> SetISOInterface()
        internally, which resets EP2 configuration. The sensor writes here
        go through plain VR_I2C_WRITE, which never touches IFCLK, so no
        GPIF re-init is needed.
        """
        # A soft reset (DS p21) returns every register but Chip_Enable,
        # Synchronize_Changes and the PLL fields to its power-on default, so
        # nothing an earlier writer left (a crashed session, LumaView
        # Classic, a bench test) outlives this connect. Every register the
        # driver relies on at its default, the black-level calibration's
        # R0x62 among them, is established here.
        self._write_sensor_registers(((REG_RESET, 0x0001), (REG_RESET, 0x0000)))
        self._program_pll(_PLL_P1_DIVIDER)
        # Do NOT send VR_INIT_GPIF here -- see docstring warning.

        # Blue-strip fix per MT9P031 developer guide (DG_A page 7).
        # Prevents a blue strip artifact when bright light hits the top
        # or bottom of the sensor array. Recommended even at slower
        # pixel clocks where it may not be strictly necessary.
        self._write_sensor_registers(((0x7F, 0x0000),))

        # Read Mode 2 sets the orientation the frames are delivered in
        # (READ_MODE2). Mirror_Row causes a bad frame when written (RR
        # R0x020); this write comes before the stream starts.
        self._write_sensor_registers(((REG_READ_MODE2, READ_MODE2),))
        # The Row Black Target is 0, not its default 0xA8: the default gives
        # every image a floor of about 10.5 counts in 8 bits, the dark floor
        # LumaView images once had and were better without. The cost, measured
        # on an LS620 with the light path covered: the sensor clips the lower
        # half of its read noise to zero, invisible at 0 dB (dark noise 0.28
        # counts), while at 24 dB 64% of dark pixels read 0 and the dark mean
        # reads 0.64 counts, a sub-count bias on faint signal at high gain.
        self._write_sensor_registers(((REG_ROW_BLACK, ROW_BLACK_TARGET),))

        # Set default window to full 1900x1900 -- also configures the
        # col_size/row_size registers correctly with centering.
        try:
            self.set_frame_size(IMG_WIDTH, IMG_HEIGHT)
        except CameraWriteFailedError as e:
            # The neighboring init register writes raise on a USB failure and
            # abort connect(); the window apply must not be quieter. Swallowed
            # here, connect() would report success with the sensor still at
            # its power-on window and the ISO frame parser desynced on the
            # mismatched byte count -- garbage live view with no error.
            raise CameraWriteFailedError(
                f'The camera did not take its initial window during sensor init: {e}'
            ) from e

        logger.info('[FX2 Cam   ] MT9P031 sensor initialized (reset, PLL, window)')

    def _program_pll(self, p1_divider: int) -> None:
        """Run the sensor from the PLL at ``p1_divider``, as DS p22-23 programs it.

        The PLL fields are written in soft standby: DS p22 calls writing them
        while the sensor streams undefined. The documents leave one ordering
        open: their PLL steps power the PLL before the fields are written, yet
        standby powers it down. This is LumaView Classic's answer: Power_PLL,
        standby, M/N and P1, out of standby, Power_PLL again, the VCO's lock
        wait (DS: 1 ms), then Use_PLL.
        """
        self._write_sensor_registers(
            (
                (REG_PLL_CTRL, _PLL_POWERED),
                *_ENTER_SOFT_STANDBY,
                (REG_PLL_CFG1, (_PLL_M << 8) | _PLL_N_DIVIDER),
                (REG_PLL_CFG2, p1_divider),
                *_LEAVE_SOFT_STANDBY,
                (REG_PLL_CTRL, _PLL_POWERED),
                (REG_PLL_CTRL, _PLL_IN_USE),
            )
        )

    def _write_sensor_registers(self, writes) -> None:
        """Write ``(register, value)`` pairs in order, 10 ms apart.

        One write per I2C transaction: the FX2 firmware's I2C handler
        truncates a write longer than 3 bytes. The 10 ms gap is longer than
        any the documents ask for (the PLL's 1 ms lock wait the longest) and
        is the gap LumaView Classic's bring-up ran with.
        """
        for reg, value in writes:
            self._fx2.sensor_reg_write(reg, value)
            time.sleep(0.01)

    # -- Streaming start / stop --------------------------------------------

    def _start_grabbing(self) -> None:
        if self._grabbing:
            _cam_log.info('fx2 start_grabbing SKIPPED: already grabbing')
            return
        _cam_log.info('fx2 start_grabbing')
        self.stream_stats.reset()
        self._fx2.start_stream(self.cam_image_handler.hand_over)
        # After the stream started, so a start that raised leaves the camera
        # not grabbing and the next start tries again; before the grab thread
        # that checks it.
        self._grabbing = True
        self._grab_thread = threading.Thread(target=self._grab_loop, daemon=True)
        self._grab_thread.start()

    def _stop_grabbing(self) -> None:
        """Stop the stream and the grab thread, and log the stream's counts.

        Raises:
            CameraStreamStopFailedError: The camera did not take STOP, so it
                may still be streaming; the grab thread is joined and the
                counts logged all the same.
        """
        if not self._grabbing:
            _cam_log.info('fx2 stop_grabbing SKIPPED: not grabbing')
            return
        _cam_log.info('fx2 stop_grabbing')
        self._grabbing = False
        # The device's stop alone is timed, never the grab thread's join that
        # follows, which waits on LVP's thread, not on the camera.
        t0 = time.perf_counter()
        stop_failed = None
        try:
            self._fx2.stop_stream()
        except CameraStreamStopFailedError as e:
            stop_failed = e
        else:
            self._record_stop(time.perf_counter() - t0)

        if self._grab_thread is not None:
            self._grab_thread.join(timeout=3.0)
            self._grab_thread = None
        # What arrived after the grab loop's last pass belongs to this stream.
        self.stream_stats.record_counts(self._fx2.stream.take_counts())

        s = self.stream_stats.summary()
        causes = '; '.join(f'{cause} x{n}' for cause, n in s['usb_failures'].items())
        causes = f' ({causes})' if causes else ''
        logger.info(
            '[FX2 Cam   ] streaming stopped: %d frames in %.1fs (%.1f fps avg), '
            '%d partial, %d shifted, %d USB errors%s, %.1f MB total, '
            'delimiters %d missing / %d wrong',
            s['good_frames'],
            s['elapsed_s'],
            s['fps_average'],
            s['partial_frames'],
            s['shifted_frames'],
            s['usb_errors'],
            causes,
            s['total_MB'],
            s['delimiters_missing'],
            s['delimiters_wrong'],
        )
        if stop_failed is not None:
            raise stop_failed

    def _is_grabbing(self) -> bool:
        return self._grabbing and self._grab_thread is not None and self._grab_thread.is_alive()

    # -- Grab loop ---------------------------------------------------------

    def _grab_loop(self):
        """Store the frames the connection's stream assembles, each checked against the window."""
        stats = self.stream_stats
        stream = self._fx2.stream
        last_stats_log = time.monotonic()
        first_frame_logged = False
        watch = _UnplugWatch(self._fx2)
        # When the last frame was stored, and the discards counted by then:
        # bytes that keep arriving while nothing is stored are a stream the
        # parser cannot frame, said once per episode.
        last_stored = time.monotonic()
        rejected_at_store = stats.rejected()
        framing_reported = False

        while self._grabbing:
            ended = watch.verdict(time.monotonic())
            if ended is not None:
                if ended.gone:
                    self._fx2.report_removed(ended.reason)
                else:
                    self._on_stream_ended(ended)
                return

            # Re-read dimensions every iteration -- the UI can call
            # set_frame_size() between frames.
            w = self._width
            h = self._height
            layout = frame_layout(w, h)

            # Recorded before the idle pass returns: a failed transfer carries
            # no bytes, so an unplug's failures come in a pass with none.
            counts = stream.take_counts()
            stats.record_counts(counts)
            frames = stream.take_frames()
            if not frames and not counts.arrived:
                time.sleep(0.005)
                continue

            for frame_data, damaged, handed_over in frames:
                # Only a frame of exactly its window's length, with nothing
                # lost on USB, is stored: the length is fixed for a window,
                # and anything else would be reshaped from a misaligned
                # offset into a corrupt image. A frame of another length
                # (from the old window after a change, rows too many, or
                # two frames run together) is shifted; one cut short or
                # missing bytes is partial.
                if damaged:
                    stats.record_partial_frame(len(frame_data))
                elif len(frame_data) == layout.frame_bytes:
                    raw = np.frombuffer(frame_data, dtype=np.uint8)
                    remaining = raw[layout.skip :]
                    raw_2d = np.lib.stride_tricks.as_strided(
                        remaining, shape=(h, layout.stride), strides=(layout.stride, 1)
                    )
                    image = raw_2d[:, layout.column : layout.column + w].copy()
                    # The FX2 sensor is 8-bit only, so the delivered array's
                    # container width IS its payload depth; stamp it from the
                    # frame so depth and pixels stay paired.
                    # On the link the frame is its whole layout, the rows
                    # the parser skips included, plus the delimiter before it.
                    self.cam_image_handler._store_frame(
                        image,
                        handed_over=handed_over,
                        significant_bits=image.dtype.itemsize * 8,
                        wire_bytes=len(FRAME_DELIM) + len(frame_data),
                    )
                    stats.record_good_frame()
                    last_stored = time.monotonic()
                    rejected_at_store = stats.rejected()
                    framing_reported = False

                    if not first_frame_logged:
                        first_frame_logged = True
                        logger.info(
                            '[FX2 Cam   ] first frame: %dx%d, stride=%d, %d bytes, mean=%.1f',
                            w,
                            h,
                            layout.stride,
                            len(frame_data),
                            float(image.mean()),
                        )
                elif len(frame_data) > layout.needed:
                    stats.record_shifted_frame(len(frame_data))
                else:
                    stats.record_partial_frame(len(frame_data))

            now = time.monotonic()
            if not framing_reported and now - last_stored >= self.FRAMING_STALL_S:
                framing_reported = True
                shifted, partial = stats.rejected()
                logger.warning(
                    '[FX2 Cam   ] no frame stored for %.0f s while bytes keep arriving: '
                    '%d shifted and %d partial frames discarded, window %dx%d',
                    now - last_stored,
                    shifted - rejected_at_store[0],
                    partial - rejected_at_store[1],
                    w,
                    h,
                )

            # Periodic stats logging.
            if self.STATS_LOG_INTERVAL > 0 and (now - last_stats_log) >= self.STATS_LOG_INTERVAL:
                last_stats_log = now
                s = stats.summary()
                logger.info(
                    '[FX2 Cam   ] stream: %.1f fps (avg %.2f), '
                    '%d good / %d partial / %d shifted, '
                    '%.1f MB/s, %d errors, delimiters %d missing / %d wrong',
                    s['fps_current'],
                    s['fps_average'],
                    s['good_frames'],
                    s['partial_frames'],
                    s['shifted_frames'],
                    s['throughput_MBps'],
                    s['usb_errors'],
                    s['delimiters_missing'],
                    s['delimiters_wrong'],
                )

    def _on_stream_ended(self, ended: _StreamEnd) -> None:
        """The stream has ended: mark the camera removed, then tear down.

        Run by the grab loop for a stream silent past the ceiling, and, for
        an unplug, as the connection's ``on_removed`` by whichever thread
        found the device gone: the grab loop, which returns right after, or
        the caller of a transfer that failed. The teardown runs on the base
        Camera's thread, because stopping the stream joins the grab loop.
        Only an unplug is recorded on the connection, which the LED, on the
        same device, reads: a device the bus still lists is not gone. The
        connection records it before it calls here, so whoever waits on the
        camera finds the LED's answer already given.
        """
        self._mark_disconnected()
        if ended.gone:
            logger.warning(
                '[FX2 Cam   ] the FX2 was unplugged (%s); replug it and restart LumaViewPro',
                ended.reason,
            )
        else:
            logger.warning(
                '[FX2 Cam   ] the FX2 stopped streaming and did not recover (%s); '
                'restart LumaViewPro',
                ended.reason,
            )
        self._schedule_async_teardown()

    # -- Frame size --------------------------------------------------------

    def _frame_grid(self) -> FrameGrid:
        """Windows from 100 to 1900 in steps of FRAME_SIZE_STEP (4).

        Both sides a multiple of 4 is what makes a frame's length odd, which
        the stream needs to find its end (``frame_layout``). There is no
        active-flag guard: connect() configures the initial window BEFORE the
        active flag is set, and with no SDK to consult, a failing USB register
        write IS the disconnected signal.
        """
        return FrameGrid(
            step=(self.FRAME_SIZE_STEP, self.FRAME_SIZE_STEP),
            max_size=(IMG_WIDTH, IMG_HEIGHT),
            size_min=(self.FRAME_SIZE_MIN, self.FRAME_SIZE_MIN),
        )

    def _set_hardware_window(self, plan) -> None:
        """Set the sensor readout window to the planned acquisition.

        The sizes written are one larger than the window; the sensor outputs
        two more columns and rows than the window, of which the wire keeps
        the window (``frame_layout``). The sensor centers the window itself
        (``_column_start``, ``_row_start``).

        Raises:
            CameraWriteFailedError: A sensor-register write failed -- the
                same failure contract the Camera base class documents and
                the pylon / IDS drivers implement.
            CameraNoAnswerError: A register write timed out. Nothing is read
                back, so each of the five writes decides whether the window
                was applied.

        The row time follows the window's width, so the same shutter width
        integrates a different time at each window. The shutter width is
        written again after the window, from the exposure asked for, so the
        exposure stays the setting at every window, as on every other camera.
        It takes effect two frames after the window (the data sheet's shutter
        latency), inside the frames a window change already discards.
        """
        w, h = plan.acq_width, plan.acq_height

        # The sensor outputs one column and one row more than the sizes
        # written (DS Table 8), and the parser keeps w of those columns and
        # h of those h + 2 rows (frame_layout).
        sensor_w = column_size_for(w)
        sensor_h = h + 1
        col_start = self._column_start(sensor_w)
        row_start = self._row_start(h)

        try:
            # Individual 3-byte writes -- firmware truncates multi-byte I2C.
            self._fx2.sensor_reg_write(REG_ROW_START, row_start)
            self._fx2.sensor_reg_write(REG_COL_START, col_start)
            self._fx2.sensor_reg_write(REG_ROW_SIZE, sensor_h)
            self._fx2.sensor_reg_write(REG_COL_SIZE, sensor_w)
            self._fx2.sensor_reg_write(
                REG_EXPOSURE, shutter_width_for(self._exposure_ms / 1000.0, sensor_w)
            )
        except HardwareError as e:
            # The window fields mutate only after all five writes land, so a
            # failed apply never lets get_frame_size() report geometry the
            # sensor never took.
            logger.error(
                '[FX2 Cam   ] set_frame_size(%dx%d) register write failed: %s: %s '
                '(sensor window may be partially applied until the next '
                'successful set_frame_size)',
                w,
                h,
                type(e).__name__,
                e,
            )
            # A partial apply (some of the four registers landed) leaves the
            # sensor window indeterminate; buffered stream data may match no
            # known geometry and would desync the frame parser, so drop it on
            # the failure path too.
            self._fx2.stream.flush()
            _raise_if_no_answer('frame size', e)
            raise CameraWriteFailedError(
                f'The camera did not take the {w}x{h} window: {type(e).__name__}: {e}'
            ) from e

        self._width = w
        self._height = h

        # Flush the stream -- data captured with the old window is
        # now misaligned and would desync the frame parser.
        self._fx2.stream.flush()

        logger.info(
            '[FX2 Cam   ] window %dx%d (sensor %dx%d, row_start=%d, col_start=%d)',
            w,
            h,
            sensor_w,
            sensor_h,
            row_start,
            col_start,
        )

    def _hardware_frame_size(self):
        return {'width': self._width, 'height': self._height}

    def get_max_frame_size(self):
        return {'width': IMG_WIDTH, 'height': IMG_HEIGHT}

    # -- Pixel format ------------------------------------------------------

    def set_pixel_format(self, pixel_format: str) -> None:
        """Mono8 is the one format offered (``Camera.set_pixel_format``).

        Raises:
            CameraWriteFailedError: Any other format; nothing was written.
        """
        # MT9P031 is 12-bit but the FX2 firmware streams top 8 bits only.
        if pixel_format != 'Mono8':
            raise CameraWriteFailedError(
                f'The camera does not offer the pixel format {pixel_format} '
                '(it streams Mono8 only); nothing was written'
            )

    def get_pixel_format(self) -> str:
        return 'Mono8'

    def get_supported_pixel_formats(self) -> tuple:
        return ('Mono8',)

    # -- Exposure ----------------------------------------------------------

    def exposure_t(self, exposure_ms: float) -> float:
        """Set exposure time in milliseconds, returning the microseconds
        actually in effect.

        The request is quantized onto the sensor's row-time grid below, so
        the applied value routinely differs from what was asked for -- by up
        to a full row. The caller records a chunk-match target from this
        return; a request-derived target would not describe any exposure this
        sensor can produce.

        The shutter width is the one whose integration at the current
        window is nearest the request (``shutter_width_for``, from the data
        sheet's tEXP). The request is kept, so a window change writes the
        width that integrates it there.

        NOTE on effect timing: MT9P031 has a 2-frame pipeline delay
        between writing the shutter width register and seeing the new
        exposure in output frames. Callers that depend on exact timing
        (autofocus, protocol captures) must wait >=2 frames after an
        exposure change before relying on the new value.

        Raises:
            CameraWriteFailedError: The camera is not connected, so no
                register write is attempted and nothing is recorded, as
                ``write_node`` answers on the other drivers; or the
                register write failed.
            CameraNoAnswerError: The register write timed out; the exposure
                recorded stays the one before.
        """
        # connect() sets the active flag before init_camera_config() writes
        # the defaults.
        if not self.is_connected():
            raise CameraWriteFailedError(
                f'Exposure {exposure_ms} ms was not written: no camera is open'
            )
        target_ms = float(exposure_ms)
        rows = shutter_width_for(target_ms / 1000.0, column_size_for(self._width))
        _cam_log.log(
            VERBOSE,
            f'fx2 sensor_reg_write(REG_EXPOSURE={REG_EXPOSURE:#x}, rows={rows}) (={target_ms}ms)',
        )
        try:
            self._fx2.sensor_reg_write(REG_EXPOSURE, rows)
        except Exception as e:
            _raise_if_no_answer('exposure', e)
            raise
        self._exposure_ms = target_ms
        return self.get_exposure_t() * 1000.0

    def get_exposure_t(self) -> float:
        """The integration the sensor holds, in ms: the request to within a row."""
        sensor_w = column_size_for(self._width)
        shutter_width = shutter_width_for(self._exposure_ms / 1000.0, sensor_w)
        return exposure_s(shutter_width, sensor_w) * 1000.0

    @staticmethod
    def _column_start(column_size: int) -> int:
        """The Column_Start that centers a window of ``column_size`` on the active array.

        RR R0x02 requires the form 4n with Mirror_Column clear, as the driver
        leaves it; this is the nearest such value to the centered start, the
        lower of two equally near.
        """
        centered = (2592 - column_size) // 2 + 16
        return ((centered + 1) // 4) * 4

    @staticmethod
    def _row_start(h: int) -> int:
        """The Row_Start of an ``h``-row window: LumaView Classic's.

        The window centered on the 1944-row active array, which starts at row
        54, made even by rounding up, as Classic made it.
        """
        start = (1944 - h) // 2 + 54
        return start + start % 2

    def auto_exposure_t(self, state: bool = True) -> NoReturn:
        raise no_hardware_auto_mode('FX2', 'auto_exposure_t', 'auto-exposure')

    # -- Gain --------------------------------------------------------------

    def gain(self, g: float) -> float:
        """Set gain in dB: the DS Table 15 setting nearest the request.

        A failed register write RAISES out of ``sensor_reg_write`` rather than
        returning, so this never answers refused. It answers with the gain the
        register now encodes, which differs from the request by the
        quantization step, or is 0 dB or 128x (42.144 dB) for a request
        outside them. The register value is recorded only once the write has
        gone out, so after a failed write ``get_gain`` still reports the gain
        the camera last took.

        Returns:
            float: See ``Camera.gain``.

        Raises:
            CameraWriteFailedError: The camera is not connected, so nothing
                was written, as ``exposure_t`` answers; or the register
                write failed.
            CameraNoAnswerError: The register write timed out.
        """
        if not self.is_connected():
            raise CameraWriteFailedError(f'Gain {g} dB was not written: no camera is open')
        reg = _gain_db_to_register(g)
        _cam_log.log(
            VERBOSE,
            f'fx2 sensor_reg_write(REG_GLOBAL_GAIN={REG_GLOBAL_GAIN:#x}, reg={reg:#x}) (={g}dB requested)',
        )
        try:
            self._fx2.sensor_reg_write(REG_GLOBAL_GAIN, reg)
        except Exception as e:
            _raise_if_no_answer('gain', e)
            raise
        self._gain_reg = reg
        return _register_to_gain_db(reg)[1]

    def get_gain(self):
        _, db = _register_to_gain_db(self._gain_reg)
        return db

    def get_black_level(self) -> float | None:
        """The Row Black Target written at connect (R0x49, sensor counts).

        Not read back: the driver has no sensor register read path, and
        nothing else writes the register. The black level is not offered
        for setting; the FX2 line keeps LumaView Classic's sensor setup.
        """
        if not self.active:
            return None
        return float(ROW_BLACK_TARGET)

    def get_link_info(self) -> dict | None:
        """USB 2.0, at the speed libusb reports the device negotiated. See
        ``Camera.get_link_info``."""
        if not self.active:
            return None
        try:
            speed = self._fx2.link_speed_mbps()
        except _USB_ERRORS as e:
            raise CameraReadFailedError(f'Link speed read failed: {type(e).__name__}: {e}') from e
        # libusb answers no speed while it does not know one.
        return link_info(transport='USB2', link_speed=None if speed is None else (speed, 'Mbps'))

    def auto_gain(
        self,
        state: bool = True,
        target_brightness: float = 0.5,
        min_gain_db: float | None = None,
        max_gain_db: float | None = None,
        ae_max_exposure_ms: float | None = None,
        ae_min_exposure_ms: float | None = None,
        profile: AutoGainProfile = AutoGainProfile.MINIMIZE_GAIN,
    ) -> NoReturn:
        raise no_hardware_auto_mode('FX2', 'auto_gain', 'auto-gain')

    def auto_gain_once(
        self,
        state: bool = True,
        target_brightness: float = 0.5,
        min_gain_db: float | None = None,
        max_gain_db: float | None = None,
        ae_max_exposure_ms: float | None = None,
        ae_min_exposure_ms: float | None = None,
        profile: AutoGainProfile = AutoGainProfile.MINIMIZE_GAIN,
    ) -> NoReturn:
        raise no_hardware_auto_mode('FX2', 'auto_gain_once', 'auto-gain')

    # -- Misc (no-op or trivial) ------------------------------------------

    def init_camera_config(self) -> None:
        """Apply the start-up exposure and gain.

        Each step runs whatever the other did: a step the camera did not
        take is logged and named in ``config_not_applied``, which bring-up
        reports, and the camera stays connected with the rest applied.
        """
        self.config_not_applied = self._apply_config_steps(
            [
                (
                    f'exposure {self.DEFAULT_EXPOSURE_MS:g} ms',
                    lambda: self.exposure_t(self.DEFAULT_EXPOSURE_MS),
                ),
                ('gain 0 dB', lambda: self.gain(0.0)),  # 0 dB = 1x gain
            ]
        )

    def get_all_temperatures(self) -> dict:
        return {}  # MT9P031 has no temperature sensor

    def _set_hardware_binning(self, size: int) -> None:
        """Binning 1 is the one factor offered (only 1x1 in this port).

        Raises:
            CameraWriteFailedError: Any other factor; nothing was written.
        """
        if size != 1:
            raise CameraWriteFailedError(
                f'Binning {size} is not offered (this camera bins 1 only); nothing was written'
            )

    def get_binning_size(self) -> int:
        return 1

    def set_test_pattern(self, enabled: bool = False, pattern: str = 'Black') -> NoReturn:
        """The MT9P031 has a test pattern register, but this driver does not
        write it, so no pattern is offered.

        Raises:
            CameraWriteFailedError: Always; nothing was written.
        """
        raise CameraWriteFailedError(
            'A test pattern is not offered (this camera has none wired); nothing was written'
        )


# ---------------------------------------------------------------------------
# FX2LEDController -- thin command translator, no state
# ---------------------------------------------------------------------------


@led_registry.register(REGISTRY_NAME, priority=80)
class FX2LEDController:
    """LED controller for Lumascope Classic via FX2 I2C at address 0x2A.

    **Thin command translator.** The LVC reference carried a ``led_ma``
    dict and client-side state tracking read back from it. That existed
    because the pre-4.1 GUI owned LED state. In 4.1 the API owns state via
    ``IlluminationAPI._led_state`` / ``led_states`` / ``restore_led_state``,
    so this driver keeps no LED state and answers no state queries.

    **LED channel -> I2C ASCII byte mapping** lives in this class only:
    LVP integer channels 0/1/2/3 -> ASCII bytes 0x43/0x42/0x41/0x44
    ('C'/'B'/'A'/'D') which the FX2 peripheral controller uses on the
    wire. Never leak the ASCII form above the driver -- that's a
    project-memory directive.
    """

    # The LEDs are driven over I2C, not text: the diagnostic door sends nothing.
    takes_text_commands: ClassVar[bool] = False

    # Channel count is fixed at 4 by the hardware. Which layer each
    # address lights, and per-model LED presence (e.g. LS560 having only
    # BF + Ex488), is the unit's layer identity's (scopes.json Layers),
    # NOT hidden here. The driver reports what the FX2 protocol supports.

    # Full-scale drive current of the Classic LED peripheral, shared by
    # all four channels; the brightness byte is linear in current up to
    # it. 840 mA is the hardware owner's figure (2026-09-12), pending an
    # ammeter confirm on an LS620 -- if the sweep disagrees, this one
    # constant is the fix. The FX2 has no current readback, so nothing in
    # software can check delivered against requested.
    _MAX_MA = 840

    # The peripheral frames a command as [0xFF, channel, brightness]. A
    # brightness byte of 0xFF repeats the preamble and the frame is
    # dropped -- the channel goes DARK at the top of the scale, not
    # bright. Full scale therefore encodes as 0xFE (~837 mA), under one
    # LSB of the wire's resolution.
    _BRIGHTNESS_MAX = 0xFE

    def __init__(self, *, connection: _FX2Connection | None = None):
        # Attributes the Lumascope API / SerialBoard pattern expects to
        # be able to read directly without method calls. ``driver`` is
        # a truthy sentinel; ``found`` means an FX2 is attached;
        # ``port`` is a human-readable tag for the settings UI.
        self.driver = True
        self.port = 'FX2-USB'
        # The FX2's LED peripheral has no firmware of its own and no INFO
        # command, so no version, no date and no answer. The scope's model
        # says it is an FX2 scope.
        self.firmware_version = None
        self.firmware_date = None
        self.firmware_responding = False

        # The registry passes no connection, so this takes the singleton. A
        # simulated FX2 hands in the connection its camera shares. No FX2 on
        # the bus is found=False, as for every other board; an FX2 that is
        # present and fails raises.
        try:
            self._fx2 = connection if connection is not None else _FX2Connection.get()
        except _FX2AbsentError as e:
            logger.debug('[FX2 LED   ] %s', e)
            self._fx2 = None
            self.found = False
            return
        self.found = True

    # -- I2C write primitive ----------------------------------------------

    def _led_write(self, channel: int, brightness: int):
        """Send the 3-byte I2C LED command: 0xFF, ASCII channel, brightness.

        The FX2 firmware's I2C handler truncates writes longer than 3
        bytes, so we split into three single-byte writes with a 10 ms
        sleep between each. This matches the LVC reference that was
        hardware-validated on LS620 macOS.

        A byte the wire reports short raises: the command did not reach the
        LED, so the channel is not known to be lit or dark. A failed write
        leaves as the fault ``i2c_write`` raised, which ``i2c_write`` logs,
        for its caller to report.

        NOTE: the 3x 10 ms delays (30 ms total per LED command) are
        the known root cause of the slider-corruption effect, a frame
        corrupted while an LED slider is dragged. During streaming, each
        LED command holds the FX2 USB connection for 30 ms, during which ISO data keeps
        arriving but cannot be drained. If the UI sends dozens of LED
        writes per second (Kivy slider drags), the ISO buffer can
        desync the frame parser. Stage 3.5 will verify and fix --
        leading candidate is a debounce on the UI side (16 ms minimum
        between writes).

        Raises:
            _PartAbsentError: ``channel`` is not one of this board's LEDs;
                nothing was sent.
            BoardNoReplyError: The LED board did not answer a byte.
            BoardPortFailedError: A byte did not reach the LED board, or
                the wire wrote less than the byte.
        """
        if channel not in _CH_TO_I2C:
            raise _PartAbsentError(
                f'LED channel {channel}: the Classic drives channels {tuple(_CH_TO_I2C)}'
            )
        writes = [
            (0xFF, 'preamble'),
            (_CH_TO_I2C[channel], 'channel'),
            (brightness & 0xFF, 'brightness'),
        ]
        for byte_val, label in writes:
            result = self._fx2.i2c_write(I2C_LED, [byte_val])
            if result != 1:
                raise BoardPortFailedError(
                    f'The LED board did not take the {label} byte 0x{byte_val:02X} '
                    f'(channel {channel}): wrote {result!r} of 1 byte'
                )
            time.sleep(0.01)

    def _ma_to_brightness(self, mA) -> int:
        """Convert mA to the 0-0xFE brightness byte (0xFF is the preamble).

        The nearest byte, a half going up. A request above zero but under one
        byte's current is byte 1: rounding it to 0 would leave a channel dark
        that was asked to light.
        """
        if float(mA) <= 0:
            brightness = 0
        else:
            nearest = math.floor(float(mA) * 255.0 / self._MAX_MA + 0.5)
            brightness = max(1, min(self._BRIGHTNESS_MAX, nearest))
        return brightness

    # -- Channel discovery (B3) --------------------------------------------

    def available_channels(self) -> tuple[int, ...]:
        return tuple(_CH_TO_I2C)  # (0, 1, 2, 3)

    def max_ma(self) -> int:
        return self._MAX_MA

    def max_total_ma(self) -> int | None:
        # The peripheral limits each channel and nothing across them.
        return None

    def commanded_ma(self, mA: float) -> float:
        return self._ma_to_brightness(mA) * self._MAX_MA / 255.0

    def supports_firmware_stim(self) -> bool:
        # The LED peripheral has no firmware of its own to run a pulse train.
        return False

    # -- Core LED control --------------------------------------------------

    def led_on(self, channel: int, mA: int, block: bool = False, timeout_s: float = 5.0) -> None:
        brightness = self._ma_to_brightness(mA)
        self._led_write(channel, brightness)

    def led_off(self, channel: int):
        self._led_write(channel, 0)

    def leds_off(self) -> None:
        """Turn off every LED channel.

        Every channel is sent its off command even when an earlier one fails,
        so one write that did not reach the board never leaves the channels
        after it lit; the first failure is raised once all have been tried,
        carrying the later ones as its notes.

        Raises:
            HardwareError: A channel's off command did not reach the board
                (the first that did not).
        """
        first: HardwareError | None = None
        for ch in _CH_TO_I2C:
            try:
                self._led_write(ch, 0)
            except HardwareError as e:
                if first is None:
                    first = e
                else:
                    first.add_note(f'channel {ch}: {e}')
        if first is not None:
            raise first

    # -- Connection no-ops (USB owned by _FX2Connection) ------------------

    def connect(self):
        pass

    def disconnect(self):
        pass

    def is_connected(self) -> bool:
        # The LED is on the camera's USB device: when the camera's grab loop
        # finds the device unplugged, the LED is gone with it.
        return self._fx2 is not None and not self._fx2.removed

    def serial_identity(self) -> None:
        """The LED is on the camera's USB device, no serial port.

        Returns:
            None.
        """
        return None

    # -- Diagnostics / protocol completeness ------------------------------

    def get_status(self):
        return 'FX2-Classic LED controller'

    def wait_until_on(self, timeout: float = 5.0):
        pass  # no serial handshake to wait for

    def read_led_current(self, channel: int):
        return None  # no ADC feedback on FX2 LED peripheral
