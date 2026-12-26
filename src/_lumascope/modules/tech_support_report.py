# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""
Tech Support Report Generator for LumaViewPro.

Collects comprehensive diagnostic information and bundles it into a ZIP file
in the folder its caller names (the GUI names the user's Desktop) for
emailing to support@etaluma.com.

A report is made by ``ScopeSession.make_support_report``, the one way every
client makes one: the GUI's "Generate Support Report" button, REST, the SDK
and a script. The report is built on that session and its scope, and every
folder it collects from is that session's: the captures from its live
folder, the data and the logs from its installation (``scope.installation_path``),
the logs from this process's own log folder too. A script's session may run
on an installation that is not the process's.

A board's config files are not collected: the report says so for each
board, in ``firmware_configs/<board>_config.txt``.
"""

import contextlib
import dataclasses
import enum
import json
import logging
import os
import pathlib
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

import psutil

from _lumascope.lib.real_numbers import is_finite_number, is_integer_number
from _lumascope.drivers import motorconfig
from _lumascope.drivers.exceptions import CameraUsbLookupFailedError, HardwareError
from _lumascope.drivers.usb_census import CensusDevice, read_device_list
from _lumascope.drivers.usb_driver_binding import (
    BoundDriver,
    DeviceBinding,
    UsbIdentityState,
    setupapi_log_excerpt,
    signing_facts,
    store_inf_folder,
)
from _lumascope import lvp_logger
from _lumascope.lvp_logger import collect_installed_packages, logging_started
from _lumascope.modules import recording_frames
from _lumascope.modules import wall_time
from _lumascope.modules import host_network, windows_update
from _lumascope.modules.exceptions import (
    HARDWARE_STATE_REASONS,
    AxisStateUnknownError,
    CameraSettingFailedError,
    HardwareCommandRefusedError,
    SUPPORT_ADDRESS,
    HomingFailedError,
    MoveNotCompletedError,
    SupportReportNotSavedError,
)
from _lumascope.modules.lumascope_api.bring_up import REASON_PHRASES
from _lumascope.modules.lumascope_api.diagnostics import (
    LedBoardInfo,
    LedBoardState,
    LedCommandSet,
    LedSelftest,
    LedSenseReading,
    LedSenseRefusal,
)
from _lumascope.lib.led_selftest import LedSelftestFinding
from _lumascope.modules.path_utils import (
    CaptureLocationError,
    folder_to_make,
    get_log_dir,
    require_capture_location,
    resolve_data_file,
    written_whole,
)
from _lumascope.modules.protocol import Protocol
from _lumascope.modules.axes import Axis, MotorDriverChip
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.video_recording import MANIFEST_FILENAME
from _lumascope.modules.protocol_execution_record import ProtocolExecutionRecord
from _lumascope.modules.api_surface import ProgressCallback, api, api_fields

if TYPE_CHECKING:
    from _lumascope.modules.lumascope_api.illumination import IlluminationAPI
    from _lumascope.modules.lumascope_api.motion import MotionAPI

# Under LVP, never ``__name__``: a session's logging hangs the bundle on
# LumaViewPro's own logger, LVP, so a logger named for this
# module would write nowhere a support bundle collects.
logger = logging.getLogger('LVP.support_report')

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REPORT_VERSION = '1.0.0'

RECENT_PROTOCOL_COUNT = 10

RECENT_VIDEO_RECEIPT_COUNT = 20

# What a section holds in place of what it collects when the live folder is
# not there to read.
LIVE_FOLDER_NOT_READ = 'LIVE_FOLDER_NOT_READ.txt'

# A board's config file in the report, for a board that has files.
_CONFIG_FILES_NOT_COLLECTED = (
    "Config files: not read. This release of LumaViewPro does not collect a board's config files.\n"
)

LOG_DELIMITER = (
    '\n'
    + '=' * 72
    + '\n=== TECH SUPPORT REPORT GENERATION STARTED -- {timestamp} ===\n'
    + '=' * 72
    + '\n'
)

# Camera bandwidth test defaults
BANDWIDTH_TEST_FRAMES = 5000
BANDWIDTH_TEST_TIMEOUT_S = 300  # 5 min -- generous for slow cameras

# Disk speed test defaults
DISK_SPEED_TEST_MB = 256  # Write this many MB
DISK_SPEED_WARN_MBPS = 100  # Warn below this (video recording will lag)

# LED leakage threshold (mA with all LEDs off)
LED_LEAKAGE_WARN_MA = 0.5

# Serial latency test
SERIAL_LATENCY_ITERATIONS = 100

# TMC5072 register addresses (read addresses = write addr | 0x00, but TMC
# uses bit 7 for R/W: addr & 0x7F to read).  These are per-motor within
# the TMC5072 dual driver; motor 0 and motor 1 offsets differ by 0x10.
# The DRVSTAT and SPI commands in firmware abstract this, but for a raw
# register dump we document the key diagnostic registers here.
TMC5072_DIAG_REGISTERS = {
    'GSTAT': 0x01,  # Global status (reset, driver error, UV)
    'CHOPCONF0': 0x6C,  # Motor 0 chopper config
    'CHOPCONF1': 0x7C,  # Motor 1 chopper config
    'DRV_STATUS0': 0x6F,  # Motor 0 driver status (open load, short, OT)
    'DRV_STATUS1': 0x7F,  # Motor 1 driver status
}


# The value of an ``"api_key"`` member in a settings file, on its bytes: a
# string -- escapes allowed, and cut off by a truncation -- or a bare value
# up to its delimiter. Bytes, not text: a rejected file may not decode.
_API_KEY_VALUE = re.compile(rb'("api_key"\s*:\s*)("(?:[^"\\]|\\.)*(?:"|\\?\Z)|[^,}\]\s]+)', re.S)

# Each ZIP's name: the token after the serial number, and the word in the
# serial's place when the motor board stated none at connect. A full report
# carries "TSR" so support can tell it at a glance from the logs-only zip a
# user sends with an error report (`SNlogs-<ts>.zip`, `SN<sn>-<ts>.zip`).
_ZIP_NAMES = {
    'tsr': ('-TSR-', 'UNKNOWN'),
    'logs_only': ('-', 'logs'),
}


def _without_api_keys(data: bytes) -> bytes:
    """*data* with every ``"api_key"`` member's value blanked, and every byte outside a value kept.

    A null stays null. Any section's key is blanked, a plugin's own among
    them: without parsing, the bytes cannot say which section one is in.
    """
    return _API_KEY_VALUE.sub(
        lambda m: m.group(1) + (b'null' if m.group(2) == b'null' else b'""'), data
    )


# The one part of an installation's data folder a report leaves out: the
# GUI's pictures, which every installation of a release holds byte for byte.
DATA_FOLDER_NOT_COPIED = ('icons',)

# What the report says of each state of a Classic USB identity, above its devices.
_IDENTITY_STATE_WORDS = {
    UsbIdentityState.NO_DEVICE: 'no device plugged in',
    UsbIdentityState.OURS_STARTED: "on LumaViewPro's driver, started",
    UsbIdentityState.NOT_USABLE: (
        "NOT usable: not on LumaViewPro's driver, or not started (each device says)"
    ),
}


def _data_folder_not_copied(
    data_dir: pathlib.Path, unread: list[str]
) -> Callable[[str, list[str]], set[str]]:
    """``copytree``'s ignore for ``data_dir``: bytecode anywhere; at its top ``DATA_FOLDER_NOT_COPIED`` and every unread file.

    A file at the top of ``data_dir`` that its reader reads from elsewhere
    (``resolve_data_file`` answers the build's on an installed build) is a
    copy an earlier build of the version left there: it is named in
    ``unread`` instead of carried as if it were read.
    """
    bytecode = shutil.ignore_patterns('__pycache__', '*.pyc')
    root = data_dir.parent

    def ignore(folder: str, names: list[str]) -> set[str]:
        skipped = set(bytecode(folder, names))
        if pathlib.Path(folder) == data_dir:
            skipped.update(name for name in names if name in DATA_FOLDER_NOT_COPIED)
            elsewhere = sorted(
                name
                for name in names
                if name not in skipped
                and resolve_data_file(name, installation_path=root) != data_dir / name
            )
            unread.extend(elsewhere)
            skipped.update(elsewhere)
        return skipped

    return ignore


# ---------------------------------------------------------------------------
# Recent Protocols
# ---------------------------------------------------------------------------


def get_recent_protocols(
    candidates: Iterable[pathlib.Path], n: int = RECENT_PROTOCOL_COUNT
) -> list[dict]:
    """Return the N most recently modified protocol files among ``candidates``.

    Returns list of dicts sorted by mtime descending::

        [{'path': Path, 'modified': datetime, 'name': str, 'size': int}, ...]

    The candidates are ``search_folder``'s; one reached by two paths is
    listed once, and one gone by the time it is read is passed over.
    """
    protocol_files = []
    seen = set()

    for proto_file in candidates:
        real = proto_file.resolve()
        if real in seen:
            continue
        seen.add(real)
        try:
            with open(proto_file, encoding='utf-8') as f:
                head = f.read(2048)
            stat = proto_file.stat()
        except (OSError, UnicodeDecodeError):
            continue
        # LVP protocols are TSV-native: Protocol.to_file() writes a TSV
        # whose first row is the PROTOCOL_FILE_HEADER banner, and a run
        # in progress auto-writes its protocol (as unsaved_protocol.tsv)
        # into the run directory -- so TSV matching is what surfaces a
        # running protocol that was never explicitly saved. JSON is also
        # accepted for legacy / exported protocols.
        is_tsv_protocol = proto_file.suffix == '.tsv' and Protocol.PROTOCOL_FILE_HEADER in head
        is_json_protocol = proto_file.suffix == '.json' and any(
            k in head for k in ('"steps"', '"sequences"', '"scan"', '"protocol"', '"Protocol"')
        )
        if is_tsv_protocol or is_json_protocol:
            protocol_files.append(
                {
                    'path': proto_file,
                    'modified': wall_time.local_time(stat.st_mtime_ns),
                    'name': proto_file.stem,
                    'size': stat.st_size,
                }
            )

    protocol_files.sort(key=lambda x: x['modified'], reverse=True)
    return protocol_files[:n]


# ---------------------------------------------------------------------------
# System Information
# ---------------------------------------------------------------------------


# The manifests of a recording saved as frames, now and before the engine.
_FRAMES_MANIFESTS = frozenset({MANIFEST_FILENAME, 'session_manifest.json'})

_MP4_MANIFEST_SUFFIX = '_manifest.json'


def _is_mp4_manifest(name: str) -> bool:
    """The ``<name>_manifest.json`` an MP4 recording writes beside its ``<name>.mp4``."""
    return name.endswith(_MP4_MANIFEST_SUFFIX) and name not in _FRAMES_MANIFESTS


def _is_manifest_file(name: str) -> bool:
    """Matches every manifest generation and leg by ONE rule: the
    canonical recording_manifest.json, the legacy session_manifest.json,
    and the per-recording <name>_manifest.json the MP4 leg writes into
    the flat Manual folder."""
    return 'manifest' in name and name.endswith('.json')


def _is_recording_folder(name: str, files: Iterable[str]) -> bool:
    """Whether a folder of this name, holding these files, is a video recording's.

    By NAME (a protocol video step's own folder) or by CONTENT (an engine
    manifest, frame files, or a manual recording's MP4). Content-matching
    keeps manual Video_* folders in the census and, deliberately,
    recordings whose manifest was lost or not written yet -- a recording
    that cannot prove its own delivery is exactly the one a support bundle
    must surface. A video built afterwards is no recording; a protocol
    step's MP4 without its manifest is named as one is, and is not found.
    """
    return recording_frames.is_video_recording_dir_name(name) or any(
        _is_manifest_file(file)
        or recording_frames.is_video_frame(file)
        or recording_frames.is_manual_mp4(file)
        for file in files
    )


@dataclasses.dataclass(frozen=True)
class FolderSearch:
    """What one walk of a folder found for the bundle.

    Attributes:
        protocol_candidates: Every file a protocol could be, by its suffix.
        recordings: The video recording folders under it, newest first.
        not_read: Why the folder was not searched; None when it was.
    """

    protocol_candidates: tuple[pathlib.Path, ...] = ()
    recordings: tuple[pathlib.Path, ...] = ()
    not_read: str | None = None


def search_folder(folder: pathlib.Path) -> FolderSearch:
    """Walk ``folder`` once for the protocols and the recordings in it.

    A folder that cannot be read, or is gone by the time it is, is passed
    over: a run writes and moves beside a logs zip. A linked folder is
    judged as a recording and not walked into.
    """
    candidates = []
    recordings = []

    def judge(path: pathlib.Path, files: Iterable[str]) -> None:
        if not _is_recording_folder(path.name, files):
            return
        try:
            recordings.append((path.stat().st_mtime, path))
        except OSError:
            pass

    for root, folders, files in os.walk(folder):
        here = pathlib.Path(root)
        candidates.extend(here / name for name in files if name.endswith(('.tsv', '.json')))
        if here != folder:
            judge(here, files)
        for name in folders:
            linked = here / name
            if not linked.is_symlink():
                continue
            try:
                judge(linked, os.listdir(linked))
            except OSError:
                pass
    recordings.sort(key=lambda found: found[0], reverse=True)
    return FolderSearch(tuple(candidates), tuple(path for _, path in recordings))


def video_recording_inventory(path: pathlib.Path) -> dict:
    """Provable summary of one recording folder, no pixels shipped.

    Frame count plus min/max frame numbers let support see truncation and
    gaps directly (count < max-min+1 means dropped frames); manifests and
    MP4 sizes travel as names/bytes only. A folder of MP4 recordings alone
    was never going to hold frame files, so its frame figures are None, not
    0: a 0 is a recording whose frames are gone. ``mp4s_not_there`` names
    the MP4 of each manifest that has none beside it.
    """
    frame_names = []
    frame_total_bytes = 0
    manifests = []
    mp4s = []
    other_file_count = 0
    for p in sorted(path.iterdir()):
        if not p.is_file():
            continue
        try:
            size = p.stat().st_size
        except FileNotFoundError:
            continue
        if recording_frames.is_video_frame(p.name):
            frame_names.append(p.name)
            frame_total_bytes += size
        elif _is_manifest_file(p.name):
            manifests.append(p.name)
        elif p.name.lower().endswith('.mp4'):
            mp4s.append({'name': p.name, 'bytes': size})
        else:
            other_file_count += 1
    frame_numbers = []
    for name in frame_names:
        try:
            frame_numbers.append(recording_frames.frame_number(name))
        except ValueError:
            pass
    mp4s_written = [
        f'{name.removesuffix(_MP4_MANIFEST_SUFFIX)}.mp4'
        for name in manifests
        if _is_mp4_manifest(name)
    ]
    mp4s_alone = bool(mp4s or mp4s_written) and not (
        frame_names
        or _FRAMES_MANIFESTS.intersection(manifests)
        or recording_frames.is_video_recording_dir_name(path.name)
    )
    there = {mp4['name'] for mp4 in mp4s}
    return {
        'folder': str(path),
        'frame_count': None if mp4s_alone else len(frame_names),
        'frame_number_min': min(frame_numbers) if frame_numbers else None,
        'frame_number_max': max(frame_numbers) if frame_numbers else None,
        'frame_total_bytes': None if mp4s_alone else frame_total_bytes,
        'manifests': manifests,
        'mp4s': mp4s,
        'mp4s_not_there': [name for name in mp4s_written if name not in there],
        'other_file_count': other_file_count,
    }


def _receipt_lines(number: int, folder: pathlib.Path, inventory: dict, record) -> str:
    """One recording folder's entry in the receipts' index."""
    lines = [f'{number:2d}. {folder.name}', f'    Path:      {folder}']
    if inventory['frame_count'] is not None:
        lines.append(
            f'    Frames:    {inventory["frame_count"]}'
            f' (numbers {inventory["frame_number_min"]}..{inventory["frame_number_max"]},'
            f' {inventory["frame_total_bytes"]} bytes)'
        )
    lines.append(f'    Manifests: {", ".join(inventory["manifests"]) or "NONE"}')
    lines.append(f'    MP4s:      {len(inventory["mp4s"])}')
    lines.extend(f'      {mp4["name"]} ({mp4["bytes"]} bytes)' for mp4 in inventory['mp4s'])
    lines.extend(
        f'      {name}: its manifest is here, the MP4 is not'
        for name in inventory['mp4s_not_there']
    )
    lines.append(f'    Execution record: {record.name if record else "none"}')
    return '\n'.join(lines) + '\n'


def find_execution_record(recording_dir: pathlib.Path, max_up: int = 3):
    """The owning protocol run's execution record, or None.

    The record lives at the run root; a protocol recording folder sits
    below it (typically run/<Color>/<step>_video), so walk up a bounded
    number of levels. Manual recordings have no owning run and return
    None.
    """
    node = recording_dir
    for _ in range(max_up):
        node = node.parent
        candidate = node / ProtocolExecutionRecord.DEFAULT_FILENAME
        if candidate.is_file():
            return candidate
    return None


def _run(args: list[str], timeout: float = 10) -> str:
    """What a host command said, for the report: its output, or why there is none.

    A command that prints nothing -- a type its OS no longer has, a refusal
    written only to stderr -- is said as such, with its exit status and its
    stderr, so an empty answer never reaches the report as an empty field.
    """
    try:
        r = subprocess.run(args, capture_output=True, text=True, errors='replace', timeout=timeout)
    except (OSError, subprocess.SubprocessError) as e:
        return f'Error: {e}'
    out = r.stdout.strip()
    if out:
        return out
    said = f'`{" ".join(args)}` answered nothing (exit {r.returncode})'
    err = r.stderr.strip()
    return f'{said}: {err}' if err else said


# What the report reads of a Windows host through WMI: each field's class and
# the properties written for it, in this order. Read in-process, not through
# `wmic`, which current Windows 11 no longer has.
_WINDOWS_SYSTEM_CLASSES = {
    'cpu_detail': (
        'Win32_Processor',
        ('Name', 'NumberOfCores', 'NumberOfLogicalProcessors', 'MaxClockSpeed'),
    ),
    'ram_detail': ('Win32_PhysicalMemory', ('Capacity', 'Speed', 'Manufacturer')),
    'disk_drives': ('Win32_DiskDrive', ('Model', 'Size', 'InterfaceType', 'MediaType', 'Status')),
    'disk_partitions': (
        'Win32_LogicalDisk',
        ('DeviceID', 'Size', 'FreeSpace', 'FileSystem', 'VolumeName'),
    ),
    'display': (
        'Win32_VideoController',
        ('Name', 'CurrentHorizontalResolution', 'CurrentVerticalResolution', 'CurrentRefreshRate'),
    ),
}


def _read_windows_system_classes() -> dict[str, str]:
    """Each Windows field of the report, by its key: its value, or why it has none.

    A class Windows refuses, or one with no instances, says so in its own
    field and the others are still read; when WMI cannot be reached at all,
    every field says why.
    """
    try:
        import pythoncom
        import pywintypes
        import win32com.client
    except ImportError as e:
        return dict.fromkeys(_WINDOWS_SYSTEM_CLASSES, f'WMI not read: {type(e).__name__}: {e}')
    try:
        pythoncom.CoInitialize()
    except pywintypes.com_error as e:
        return dict.fromkeys(_WINDOWS_SYSTEM_CLASSES, f'WMI not read: COM not started: {e}')
    try:
        return _wmi_texts(win32com.client.GetObject, pywintypes.com_error)
    finally:
        pythoncom.CoUninitialize()


def _wmi_texts(get_object, com_error) -> dict[str, str]:
    """Each Windows field's text, read through WMI.

    Windows reports on the console a COM object released after COM is left,
    so the WMI object lives only in this call, gone before the caller leaves
    COM.
    """
    try:
        wmi = get_object('winmgmts:')
    except com_error as e:
        return dict.fromkeys(_WINDOWS_SYSTEM_CLASSES, f'WMI not read: {e}')
    return {
        key: _wmi_class_text(wmi, wmi_class, properties, com_error)
        for key, (wmi_class, properties) in _WINDOWS_SYSTEM_CLASSES.items()
    }


def _wmi_class_text(wmi, wmi_class: str, properties: tuple[str, ...], com_error) -> str:
    """One class's instances as ``Property=Value`` lines, a blank line between them.

    A null is written ``Property=`` with nothing after it, as `wmic` wrote one.
    """
    try:
        instances = [
            '\n'.join(
                f'{name}={"" if (value := getattr(instance, name)) is None else value}'
                for name in properties
            )
            for instance in wmi.ExecQuery(f'SELECT {", ".join(properties)} FROM {wmi_class}')
        ]
    except com_error as e:
        return f'{wmi_class} not read: {e}'
    return '\n\n'.join(instances) if instances else f'{wmi_class}: no instances'


def _collect_system_info():
    """Collect OS, CPU, RAM, disks, power/sleep config."""
    info = {
        'platform': platform.platform(),
        'os': platform.system(),
        'os_version': platform.version(),
        'os_release': platform.release(),
        'architecture': platform.machine(),
        'python_version': sys.version,
        'python_executable': sys.executable,
        'cpu': platform.processor() or 'Unknown',
        'cpu_cores': psutil.cpu_count(),
        'ram_total_gb': round(psutil.virtual_memory().total / 1024**3, 1),
    }

    is_win = platform.system() == 'Windows'
    is_mac = platform.system() == 'Darwin'
    windows = _read_windows_system_classes() if is_win else None

    # CPU detail
    if is_win:
        info['cpu_detail'] = windows['cpu_detail']
    elif is_mac:
        info['cpu_detail'] = _run(['sysctl', '-n', 'machdep.cpu.brand_string'])
    else:
        try:
            with open('/proc/cpuinfo', encoding='utf-8') as f:
                info['cpu_detail'] = f.read()[:2000]
        except OSError:
            pass

    # RAM detail
    if is_win:
        info['ram_detail'] = windows['ram_detail']
    elif not is_mac:
        try:
            with open('/proc/meminfo', encoding='utf-8') as f:
                info['ram_detail'] = f.read()[:1000]
        except OSError:
            pass

    # Disks
    if is_win:
        info['disk_drives'] = windows['disk_drives']
        info['disk_partitions'] = windows['disk_partitions']
    elif is_mac:
        info['disk_usage'] = _run(['df', '-h'])
        info['disk_drives'] = _run(['diskutil', 'list'], timeout=15)[:3000]
    else:
        info['disk_usage'] = _run(['df', '-h'])

    # Power / sleep configuration
    if is_win:
        # Targeted: just the sleep timeout and USB selective suspend
        info['power_sleep_ac'] = _run(
            [
                'powercfg',
                '/query',
                'SCHEME_CURRENT',
                '238c9fa8-0aad-41ed-83f4-97be242c8f20',  # Sleep subgroup
                '29f6c1db-86da-48c5-9fdb-f2b67b1f44da',
            ],  # Sleep after (AC)
            timeout=5,
        )
        info['power_sleep_dc'] = _run(
            [
                'powercfg',
                '/query',
                'SCHEME_CURRENT',
                '238c9fa8-0aad-41ed-83f4-97be242c8f20',
                '9d7815a6-7ee4-497e-8888-515a05f02364',
            ],  # Sleep after (DC)
            timeout=5,
        )
        info['usb_selective_suspend'] = _run(
            [
                'powercfg',
                '/query',
                'SCHEME_CURRENT',
                '2a737441-1930-4402-8d77-b2bebba308a3',  # USB subgroup
                '48e6b7a6-50f5-4782-a5d4-53bb8f07e226',
            ],  # USB selective suspend
            timeout=5,
        )
        # Also grab the human-readable active power scheme
        info['power_scheme'] = _run(['powercfg', '/getactivescheme'], timeout=5)
    elif is_mac:
        info['power_settings'] = _run(['pmset', '-g'])

    # Screen resolution and DPI scaling (Kivy rendering issues)
    if is_win:
        info['display'] = windows['display']
        # DPI scaling -- read from the registry
        info['dpi_scaling'] = _run(
            ['reg', 'query', r'HKCU\Control Panel\Desktop\WindowMetrics', '/v', 'AppliedDPI'],
            timeout=5,
        )
        # Also try the per-monitor DPI awareness setting
        info['dpi_awareness'] = _run(
            ['reg', 'query', r'HKCU\Control Panel\Desktop', '/v', 'LogPixels'], timeout=5
        )
    elif is_mac:
        info['display'] = _run(['system_profiler', 'SPDisplaysDataType'], timeout=10)

    # Python package versions (critical dependencies). Resolved through the
    # stdlib metadata API, never by shelling out to `pip freeze`: in a frozen
    # build sys.executable IS the application, so that subprocess either
    # re-launches LVP or burns its full timeout, and pip need not be
    # importable there at all. The launch banner already resolves the
    # inventory this way, so both records now come from one implementation.
    try:
        all_packages = '\n'.join(
            f'{name}=={version}' for name, version in collect_installed_packages().items()
        )
        info['pip_freeze'] = all_packages
        # Also extract the critical ones for the summary
        critical = [
            'kivy',
            'pypylon',
            'ids-peak',
            'ids_peak',
            'numpy',
            'pyserial',
            'Pillow',
            'pillow',
            'scipy',
            'opencv',
            'cv2',
            'psutil',
            'requests',
            'fastapi',
        ]
        critical_pkgs = []
        for line in all_packages.split('\n'):
            pkg_lower = line.lower()
            if any(c in pkg_lower for c in critical):
                critical_pkgs.append(line.strip())
        info['critical_packages'] = critical_pkgs
    except Exception as e:
        info['pip_freeze'] = f'Error: {e}'

    # Camera SDK versions (separate from Python bindings)
    # Basler Pylon
    try:
        from _lumascope.drivers.pyloncamera import pylon_versions

        info['pylon_version'] = pylon_versions()['version']
    except Exception as e:
        # The import failure text is the diagnostic (a bundling gap in a
        # frozen build names its missing module/DLL here); the registry
        # query only says whether the SDK installer ever ran.
        info['pylon_import_error'] = f'{type(e).__name__}: {e}'
        if is_win:
            info['pylon_install'] = _run(
                ['reg', 'query', r'HKLM\SOFTWARE\Basler\pylon', '/ve'], timeout=5
            )
        else:
            info['pylon_install'] = 'pypylon not importable'

    # IDS Peak
    try:
        from _lumascope.drivers.idscamera import ids_peak_version
        from _lumascope.modules.app_environment import IDS_VERSION_UNKNOWN

        info['ids_peak_version'] = ids_peak_version() or IDS_VERSION_UNKNOWN
    except Exception as e:
        info['ids_peak_import_error'] = f'{type(e).__name__}: {e}'
        if is_win:
            info['ids_peak_install'] = _run(
                ['reg', 'query', r'HKLM\SOFTWARE\IDS\ids peak', '/ve'], timeout=5
            )
        else:
            info['ids_peak_install'] = 'ids_peak not importable'

    # Windows event log -- recent USB/driver errors
    if is_win:
        info['recent_usb_events'] = _run(
            [
                'wevtutil',
                'qe',
                'System',
                '/q:*[System[(EventID=219 or EventID=507 or EventID=112) '
                'and TimeCreated[timediff(@SystemTime) <= 604800000]]]',
                '/f:text',
                '/c:50',
            ],
            timeout=10,
        )

    return info


def _census_line(device) -> str:
    """A published census device in the census's own words, as bring-up logs it."""
    fields = {
        f.name: getattr(device, f.name) for f in dataclasses.fields(device) if f.name != 'driver'
    }
    driver = None if device.driver is None else BoundDriver(**dataclasses.asdict(device.driver))
    return CensusDevice(**fields, driver=driver).describe()


def _collect_usb_devices():
    """The OS's own USB dump off Windows, and the serial ports. Returns (label, text_content) tuples.

    Windows' own view, Device Manager's whole list, is written beside the
    USB census (``_step_usb_census``), read through the same walk.
    """
    devices = []

    system = platform.system()
    if system == 'Darwin':
        # macOS 26 has SPUSBHostDataType alone, with every device under its
        # bus; the macOS 14 floor may have SPUSBDataType alone. Both are asked,
        # and the one a host lacks says it answered nothing.
        for data_type in ('SPUSBHostDataType', 'SPUSBDataType'):
            devices.append((data_type, _run(['system_profiler', data_type], timeout=15)))
    elif system != 'Windows':
        devices.append(('lsusb', _run(['lsusb', '-v'], timeout=15)[:5000]))

    # pyserial port enumeration (always)
    try:
        from serial.tools import list_ports

        ports = []
        for port in list_ports.comports(include_links=True):
            ports.append(
                {
                    'device': port.device,
                    'description': port.description,
                    'hwid': port.hwid,
                    'vid': f'0x{port.vid:04X}' if port.vid else None,
                    'pid': f'0x{port.pid:04X}' if port.pid else None,
                    'serial_number': port.serial_number,
                    'manufacturer': port.manufacturer,
                    'product': port.product,
                    'location': port.location,
                }
            )
        devices.append(('pyserial_ports', json.dumps(ports, indent=2)))
    except Exception as e:
        devices.append(('pyserial_error', str(e)))

    return devices


# ---------------------------------------------------------------------------
# Motorconfig Validator
# ---------------------------------------------------------------------------


def validate_motorconfig(config_data: bytes | str | dict) -> dict:
    """Validate motorconfig.json for syntax and sanity.

    Each figure the file states is judged by the rules LVP reads it by
    (``motorconfig.figure_problem``), and each refusal is an error; a
    figure the file does not state is not judged.

    Args:
        config_data: bytes, str, or dict.

    Returns dict: {'valid': bool, 'warnings': [], 'errors': [], 'parsed': dict|None};
    ``valid`` is False when there is any error.
    """
    result = {'valid': True, 'warnings': [], 'errors': [], 'parsed': None}

    # Parse
    if isinstance(config_data, bytes):
        config_data = config_data.decode('utf-8', 'replace')
    if isinstance(config_data, str):
        try:
            parsed = json.loads(config_data)
        except json.JSONDecodeError as e:
            result['valid'] = False
            result['errors'].append(f'Invalid JSON: {e}')
            return result
    elif isinstance(config_data, dict):
        parsed = config_data
    else:
        result['valid'] = False
        result['errors'].append(f'Unexpected type: {type(config_data).__name__}')
        return result

    result['parsed'] = parsed
    if not isinstance(parsed, dict):
        result['valid'] = False
        result['errors'].append(f'Not a JSON object: {type(parsed).__name__}')
        return result

    if 'Serial Number' not in parsed:
        result['warnings'].append("Missing expected key: 'Serial Number'")

    sn = parsed.get('Serial Number', '')
    if sn and not isinstance(sn, str):
        result['errors'].append(f'Serial Number should be string, got {type(sn).__name__}')
    elif isinstance(sn, str) and len(sn) < 2:
        result['warnings'].append(f"Serial Number seems too short: '{sn}'")

    # Each figure the file states, by the rules LVP reads it by. A board's
    # file states few of them; one it leaves out is the shipped default's.
    for section in motorconfig.JUDGED_SECTIONS:
        if section not in parsed:
            continue
        figures = parsed[section]
        if not isinstance(figures, dict):
            result['errors'].append(f'{section}: not a mapping, got {type(figures).__name__}')
            continue
        for key, figure in figures.items():
            problem = motorconfig.figure_problem(section, figure)
            if problem is not None:
                result['errors'].append(f'{section}.{key}: {problem}')
    travel = parsed.get(motorconfig.TRAVEL)
    margin = parsed.get(motorconfig.MARGIN)
    if isinstance(travel, dict) and isinstance(margin, dict):
        for axis in motorconfig.LIMITED_AXES:
            if axis not in travel or axis not in margin:
                continue
            pair = (travel[axis], margin[axis])
            # A figure refused alone is already written above.
            if motorconfig.figure_problem(motorconfig.TRAVEL, pair[0]) is None and (
                motorconfig.figure_problem(motorconfig.MARGIN, pair[1]) is None
            ):
                problem = motorconfig.unusable_travel(*pair)
                if problem is not None:
                    result['errors'].append(f'{axis} travel limit: {problem}')

    # Teststand should not be active on customer units
    ts = parsed.get('Teststand', {})
    if isinstance(ts, dict) and ts.get('Enabled'):
        result['warnings'].append(
            'Teststand mode is ENABLED -- should not be active on customer units'
        )

    result['valid'] = not result['errors']
    return result


# ---------------------------------------------------------------------------
# Camera Bandwidth Test
# ---------------------------------------------------------------------------


class CameraBandwidthTest:
    """Stress-test USB camera bandwidth.

    Thin wrapper around ``Lumascope.run_camera_bandwidth_test()`` for
    backward compat with existing report-generation call sites. The actual
    test loop lives at the API layer (LAYER-D / LV-23) so the bandwidth
    numbers reflect the production capture path.
    """

    def __init__(self, scope, num_frames=BANDWIDTH_TEST_FRAMES):
        self.scope = scope
        self.num_frames = num_frames

    def run(self, progress_callback: ProgressCallback | None = None) -> dict:
        """Run test. Returns results dict."""
        return self.scope.diagnostics.run_camera_bandwidth_test(
            num_frames=self.num_frames,
            timeout_s=BANDWIDTH_TEST_TIMEOUT_S,
            progress_cb=progress_callback,
        )


# ---------------------------------------------------------------------------
# Firmware Diagnostics
# ---------------------------------------------------------------------------


class MotorBoardPresence(enum.Enum):
    """What the report can say about the motor board; the value is what it writes.

    "Not connected" and "this model has none" read the same at the driver
    (both are the null board), and a report that says the first about an
    LS620 sends support after a cable that does not exist.
    """

    CONNECTED = 'Motor board connected'
    MISSING = 'Motor board not connected'
    NOT_ON_THIS_MODEL = 'No motor board on this model'


# What a motor text section says on a board that has no text channel.
NO_MOTOR_TEXT = 'Not supported on this motor board (no text command channel)'

# What a typed motor read writes when the board's firmware does not offer it.
NOT_OFFERED = 'not offered by this motor firmware'


def _firmware_version_line(version: str | None) -> str:
    """A board file's firmware version line: the version the board stated at connect.

    Read at connect, so a board with no text command channel, which the
    report cannot send INFO, still has its firmware named.
    """
    return f'Firmware version (read at connect): {version or "not known"}\n'


def _record_lines(record) -> str:
    """A board's record (``MotorBoardInfo``, ``LedBoardInfo``) a field to a
    line; a field the board did not state is written as such, never as None."""
    lines = []
    for field in dataclasses.fields(record):
        value = getattr(record, field.name)
        if value is None:
            shown = 'not stated'
        elif isinstance(value, dict):
            shown = _by_axis(value)
        else:
            shown = str(value)
        lines.append(f'  {field.name}: {shown}\n')
    return ''.join(lines)


def _by_axis(drivers: dict) -> str:
    """Each axis's motor driver as the board's check found it, on one line."""
    return ', '.join(f'{axis} {driver}' for axis, driver in drivers.items())


def _write_driver_check(f, checked: object) -> None:
    """Write what the board's check of its motor drivers found, or that it
    was not read; nothing for a board that makes none."""
    if isinstance(checked, _NotOnThisBoard):
        return
    shown = _by_axis(checked) if isinstance(checked, dict) else checked
    f.write(f'\nMotor Driver Check: {shown}\n')


def _scan_text(addresses: tuple[int, ...]) -> str:
    """An I2C scan as written: each address that answered in hex, as a
    datasheet states it."""
    return ', '.join(f'0x{address:02X}' for address in addresses) or 'no device answered'


def _currents_text(currents: dict[int, LedSenseReading | LedSenseRefusal]) -> str:
    """Each LED channel's measured current and cathode, or why the board
    measured none, a channel to a line."""
    lines = []
    for channel, read in sorted(currents.items()):
        if isinstance(read, LedSenseRefusal):
            lines.append(f'  CH{channel}: not measured: {read.board_words}')
            continue
        current = _current_text(read.current_ma)
        lines.append(f'  CH{channel}: {current}, cathode {read.cathode_v:.3f} V')
    return '\n'.join(lines)


# What the selftest found of a channel it did not read up the levels.
_SELFTEST_FOUND = {
    LedSelftestFinding.ABSENT: 'no LED',
    # One word of the board's for a channel misread while dark and for one
    # whose calibration is off: the state section says which.
    LedSelftestFinding.MISREAD: 'not tested: the board trusts no reading of it',
    LedSelftestFinding.UNTESTED: 'not tested: the selftest ended before it',
}


def _selftest_text(selftest: LedSelftest) -> str:
    """An LED selftest as written: each channel, a fitted one with every
    level it was driven at and what was read there, then how it ended."""
    lines = []
    for channel, tested in selftest.channels.items():
        if tested.found is not LedSelftestFinding.FITTED:
            lines.append(f'CH{channel}: {_SELFTEST_FOUND[tested.found]}')
            continue
        lines.append(f'CH{channel}: LED fitted')
        lines += [
            f'  at {level.commanded_ma:g} mA: read {_current_text(level.current_ma)}'
            for level in tested.levels
        ]
    if selftest.ended_short is None:
        lines.append('\nEnded: every channel was reached')
    else:
        lines.append(f'\nEnded early: {selftest.ended_short}')
    return '\n'.join(lines)


def _current_text(current_ma: float | None) -> str:
    """A current the LED board's ADC measured, as written."""
    return 'past what the board measures' if current_ma is None else f'{current_ma:.1f} mA'


# What the board says of a channel that read a current with nothing lit.
_CURRENT_WHILE_DARK = 'current while dark, or sense railed'


def _channels_text(channels: tuple[int, ...]) -> str:
    return ', '.join(f'CH{channel}' for channel in channels)


def _adc_fault(state: LedBoardState) -> str | None:
    """Why the LED board's ADC measures no channel at all; None when it
    measures some."""
    if state.wrong_adc_id is not None:
        return f'missing or wrong, it gave ID 0x{state.wrong_adc_id:04X}'
    if len(state.misread_channels) == len(state.commanded_ma):
        return 'bad, it gave no channel a dark reading with nothing lit'
    return None


def _write_led_state(f, state: object) -> None:
    """Write what the LED board counts as lit, whether its ADC is there and
    which channels' calibration it judges wrong, or that it was not read;
    nothing for a board that does not say."""
    if state is None:
        return
    f.write('\nLED Board State (its own count, no measurement):\n')
    if isinstance(state, _NotRead):
        f.write(f'  {state}\n')
        return
    for channel, ma in state.commanded_ma.items():
        f.write(f'  CH{channel}: {ma:g} mA\n')
    fault = _adc_fault(state)
    if fault is not None:
        f.write(f'  ADC: {fault}; no current is measured\n')
    elif state.misread_channels:
        f.write(
            f'  ADC: ok but for {_channels_text(state.misread_channels)}: {_CURRENT_WHILE_DARK}; '
            'no current is measured there\n'
        )
    else:
        f.write('  ADC: ok\n')
    if state.off_nominal_channels:
        f.write(
            f'  Calibration: {_channels_text(state.off_nominal_channels)}: drive or sense gain '
            'off nominal; driven by the default figures, and no current is measured there\n'
        )
    f.write(f'  Job running: {state.job or "none"}\n')


def _write_dark_verdict(f, state: LedBoardState) -> None:
    """Write the leakage check of a board that judges its own dark channels:
    its verdict on each, with no line of the report's."""
    fault = _adc_fault(state)
    for channel in state.commanded_ma:
        if fault is not None:
            verdict = 'not measured  [NOT MEASURED]'
        elif channel in state.misread_channels:
            verdict = f'{_CURRENT_WHILE_DARK}  [WARN]'
        else:
            verdict = 'no current while dark  [PASS]'
        f.write(f'  CH{channel}: {verdict}\n')
    if fault is not None:
        overall = f'INCOMPLETE -- the ADC is {fault}'
    elif state.misread_channels:
        overall = 'WARN -- a channel may leak'
    else:
        overall = 'PASS'
    f.write(f'\nOverall: {overall}\n')


def _write_axis_section(f, heading: str, entries: dict, show=str) -> None:
    """Write one per-axis section, or the one statement standing for it."""
    f.write(f'{heading}:\n')
    if 'not_applicable' in entries:
        f.write(f'  {_statement(entries["not_applicable"])}\n')
        return
    if 'error' in entries:
        f.write(f'  {entries["error"]}\n')
        return
    for ax, value in entries.items():
        f.write(f'  {ax}: {show(value)}\n')


def _write_fans(f, reading: object, tachometer_shared: bool | None) -> None:
    """Write the fans as the board stated them, or the one statement standing for them.

    *tachometer_shared* is the scope's ``capabilities.tachometer_shared``:
    the count is then neither fan's speed, and the line says so.
    """
    f.write('\nFans:\n')
    if isinstance(reading, _NotOnThisBoard):
        f.write(f'  {_statement(reading.sentence)}\n')
        return
    if isinstance(reading, _NotRead):
        f.write(f'  {reading}\n')
        return
    on_off, percent = reading.on_off_fan, reading.pwm_fan_pct
    f.write(f'  On/off fan: {"not fitted" if on_off is None else on_off}\n')
    f.write(f'  PWM fan: {"not fitted" if percent is None else f"{percent} %"}\n')
    if reading.tachometer_rpm is not None:
        shared = ' (the fans share one tachometer line)' if tachometer_shared else ''
        f.write(f'  Tachometer: {reading.tachometer_rpm} rpm{shared}\n')


def _driver_status(value) -> str:
    """An axis's driver status as written: its DRV_STATUS word in hex, as the
    register read writes it, a read that did not go through, or that the
    firmware does not offer it."""
    if value is None:
        return NOT_OFFERED
    if is_integer_number(value):
        return f'0x{value:08X}'
    return str(value)


def _unread_text(unread: dict) -> str:
    """The one statement an ``_unread_*`` entry makes, for a step that writes text."""
    (text,) = unread.values()
    return text


@dataclasses.dataclass(frozen=True)
class _NotRead:
    """A board or camera read that did not go through, in the hardware's words.

    A type of its own, never a string, so a step that times, parses or
    counts a reply tells it from one by what it is.
    """

    words: str

    def __str__(self) -> str:
        return f'not read: {self.words}'


def _hardware_reading(read: Callable[[], object]) -> object:
    """One hardware read of a step: its answer, or ``_NotRead`` with the hardware's words.

    The report's one catch for a read (``FirmwareDiagnostics._what_the_hardware_said``):
    a board or camera that did not answer, is not there or cannot carry the
    command is written in the report, never lost with the whole report.
    """
    answer = []
    said = FirmwareDiagnostics._what_the_hardware_said(lambda: answer.append(read()))
    return answer[0] if said is None else _NotRead(said)


@dataclasses.dataclass(frozen=True)
class _NotOnThisBoard:
    """A read the connected board does not offer, in the refusal's own sentence.

    Neither a fault nor a pass: the section states it and moves on.
    """

    sentence: str

    def __str__(self) -> str:
        return self.sentence


def _capability_reading(read: Callable[[], object]) -> object:
    """One read the board may not offer: its answer, ``_NotOnThisBoard``, or ``_NotRead``.

    The API refuses a read the board lacks as a part this scope does not
    have (``'not_on_this_scope'``); every other outcome is
    ``_hardware_reading``'s.
    """
    lacked = []

    def attempt():
        try:
            return read()
        except HardwareCommandRefusedError as e:
            if e.missing is None or e.reason != 'not_on_this_scope':
                raise
            lacked.append(str(e))
            return None

    answer = _hardware_reading(attempt)
    return _NotOnThisBoard(lacked[0]) if lacked else answer


def _statement(text: str) -> str:
    """``text`` as a written sentence: ended by one full stop."""
    return text if text.endswith('.') else f'{text}.'


class FirmwareDiagnostics:
    """Talks to LED and motor boards to collect diagnostic data.

    All serial I/O is routed through the Lumascope API
    (``send_diagnostic_command`` / ``send_diagnostic_command_multiline``)
    so the API layer owns Rule-13 logging and Rule-14 error visibility.
    Driver objects are NOT held on this class (LAYER-D / LV-32 / LV-40).
    """

    def __init__(self, scope):
        self._scope = scope

    @property
    def scope(self):
        return self._scope

    @property
    def led_board(self) -> 'IlluminationAPI':
        """Backward-compat accessor returning a stable per-scope reference
        used by ``_target_str`` identity matching only. New diagnostic
        code MUST go through ``send_diagnostic_command``. Returns the
        post-Wave-7 illumination sub-API namespace (was ``scope.led``
        pre-Wave-7 -- that attribute no longer exists)."""
        return self._scope.illumination

    @property
    def motor_board(self) -> 'MotionAPI':
        """Backward-compat accessor returning a stable per-scope reference
        used by ``_target_str`` identity matching only. New diagnostic
        code MUST go through ``send_diagnostic_command``."""
        return self._scope.motion

    def _led_ok(self) -> bool:
        """True when a real LED board is connected to this scope.

        The probe is the scope's ``led_connected``: the sub-API namespace
        ``scope.illumination`` is non-None even when only a NullLEDBoard is
        installed, so its truthiness says nothing.
        """
        return self._scope.led_connected

    def motor_board_presence(self) -> MotorBoardPresence:
        """Whether this scope's motor board is connected, missing, or never fitted.

        The scope's ``has_motor_board`` tells a manual scope from one whose
        board did not come up.
        """
        if self._scope.motor_connected:
            return MotorBoardPresence.CONNECTED
        if not self._scope.has_motor_board:
            return MotorBoardPresence.NOT_ON_THIS_MODEL
        return MotorBoardPresence.MISSING

    def _unread_motor_board(self) -> dict | None:
        """None when the motor board can be read; else the entry saying why it was not.

        A missing board is an ``error``; a model with none is
        ``not_applicable``, which the report writes as a statement.
        """
        presence = self.motor_board_presence()
        if presence is MotorBoardPresence.CONNECTED:
            return None
        if presence is MotorBoardPresence.NOT_ON_THIS_MODEL:
            return {'not_applicable': presence.value}
        return {'error': presence.value}

    def _unread_motor_text(self) -> dict | None:
        """None when a text command can be sent to the motor board; else the entry saying why not.

        A board that is not there answers as ``_unread_motor_board`` does. A
        connected board with no text command channel (the TMCM-6110, which
        speaks binary datagrams) cannot carry the command: ``not_applicable``.
        Asked by each section that sends the board text, never by the homing
        test, which goes through the API on every board.
        """
        unread = self._unread_motor_board()
        if unread is not None:
            return unread
        if self._scope.diagnostics.motor_info.command_set is None:
            return {'not_applicable': NO_MOTOR_TEXT}
        return None

    def _no_motor_text(self) -> str | None:
        """The statement for a motor board that cannot carry text, or None.

        For the sections that send the board text without first asking
        whether it is there: a missing board still answers through the
        command channel's own stand-in.
        """
        unread = self._unread_motor_text()
        if unread is not None and 'not_applicable' in unread:
            return unread['not_applicable']
        return None

    def _unread_led(self, needs_v2: bool) -> dict | None:
        """None when an LED board command can be sent; else the entry saying why not.

        An unconnected board is an ``error``. A board that cannot carry the
        command -- no text command channel (an FX2 scope's LED peripheral),
        or firmware older than the command -- is ``not_applicable``: the
        check was not possible, which is neither a fault nor a pass.
        """
        if not self._led_ok():
            return {'error': 'LED board not connected'}
        command_set = self._scope.diagnostics.led_info.command_set
        if command_set is None:
            return {'not_applicable': 'Not supported on this LED board (no text command channel)'}
        if needs_v2 and command_set != LedCommandSet.V2:
            return {'not_applicable': 'Not supported by this LED firmware (needs v2 or later)'}
        return None

    @staticmethod
    def _what_the_hardware_said(action: Callable[[], object]) -> str | None:
        """Run one hardware call of a step: None when it went through, else its words.

        What is caught is what the hardware says, as ``run_homing_test``'s
        home catches it: a board fault, a setting the camera did not take,
        and a refusal for the board's state or a part this scope does not
        have. Any other refusal (a lane, a claim) re-raises: it is the
        report's own defect, not the board's.
        """
        try:
            action()
        except (HardwareError, CameraSettingFailedError) as e:
            return str(e)
        except HardwareCommandRefusedError as e:
            if e.reason not in HARDWARE_STATE_REASONS and e.missing is None:
                raise
            return str(e)
        return None

    def _enter_engineering(self) -> str | None:
        """Enter LED engineering mode via the diagnostics sub-API.

        Routes through ``scope.diagnostics.enter_led_engineering_mode``
        so the driver-canonical FACTORY + Y handshake (with end-marker
        detection + post-Y drain) is the single canonical implementation.

        Returns:
            None once the board is in engineering mode, else the words
            saying why it is not.
        """
        return self._what_the_hardware_said(
            lambda: self._scope.diagnostics.enter_led_engineering_mode(timeout_s=5)
        )

    def _exit_engineering(self) -> None:
        """Exit LED engineering mode via the diagnostics sub-API.

        Driver-canonical exit drains and sleeps after Q so the LED
        firmware actually transitions out of eng mode. Called from a
        step's ``finally``, so a failed exit never replaces the step's
        result: it is logged at error, which the bundle's logs carry.
        """
        failed = self._what_the_hardware_said(self._scope.diagnostics.exit_led_engineering_mode)
        if failed is not None:
            logger.error(f'[TSR] LED engineering mode exit failed: {failed}')

    def _cmd(self, target, command, timeout_s=None):
        """Send command and return the board's reply, or ``_NotRead``.

        Args:
            target: 'led' or 'motor' (or, for backward compat, a board
                object -- used by older call sites; routed back to the
                target string by introspection).
            command: Firmware command string.
            timeout_s: Per-call serial timeout in seconds.
        """
        target_str = self._target_str(target)
        return _hardware_reading(
            lambda: self._scope.diagnostics.send_diagnostic_command(
                target_str, command, timeout_s=timeout_s
            )
        )

    def _read_multiline(self, target, command, timeout_s=60, end_markers=None):
        """Send command and read multi-line response (for LEDREADS etc.), or ``_NotRead``."""
        target_str = self._target_str(target)
        return _hardware_reading(
            lambda: self._scope.diagnostics.send_diagnostic_command_multiline(
                target_str, command, timeout_s=timeout_s, end_markers=end_markers
            )
        )

    def _target_str(self, target):
        """Resolve a target (string or board object) to 'led' / 'motor'.

        Older call sites passed ``self.led_board`` or ``self.motor_board``
        as the first argument. Map those back to the canonical string.
        """
        if isinstance(target, str):
            return target
        if target is None:
            return None
        # Board object -- match by identity to the API's references.
        # Post-Wave-7 the LED namespace is ``scope.illumination``; the
        # legacy ``scope.led`` attribute was retired. Motor namespace
        # remained ``scope.motion``.
        if target is getattr(self._scope, 'illumination', None):
            return 'led'
        if target is getattr(self._scope, 'motion', None):
            return 'motor'
        return None

    # -- High-level collectors --

    def get_led_info(self) -> object:
        """The LED board's INFO, asked now as text; for a board that takes no
        text and stated its facts at connect, that record, a ``LedBoardInfo``;
        else the statement of why there is neither."""
        unread = self._unread_led(needs_v2=False)
        if unread is not None:
            identity = self._scope.diagnostics.led_info
            return _unread_text(unread) if identity.build is None else identity
        return self._read_multiline(
            self.led_board,
            'INFO',
            timeout_s=5,
            end_markers=['RESET CAUSE', 'POWER-ON', 'HARD', 'WDT', 'CALIBRATION'],
        )

    def get_motor_info(self) -> object | None:
        """The motor board's INFO, asked now; None for a board with no text
        channel, whose INFO, when it has one, is in its record (``motor_info``)."""
        if self._no_motor_text() is not None:
            return None
        return self._cmd(self.motor_board, 'INFO')

    def get_motor_fullinfo(self) -> str:
        """The motor board's FULLINFO, asked now, for the report's motor section.

        The report's name does not come from here: the serial number is the
        one the board stated at connect, ``motor_info.serial_number``.
        """
        no_text = self._no_motor_text()
        if no_text is not None:
            return no_text
        return self._cmd(self.motor_board, 'FULLINFO')

    def run_led_selftest(self) -> object:
        """The LED board's selftest: a ``LedSelftest``, ``_NotRead``, or the
        statement of why this board runs none."""
        unread = self._unread_led(needs_v2=True)
        if unread is not None and 'not_applicable' not in unread:
            return _unread_text(unread)
        selftest = _capability_reading(self._scope.diagnostics.run_led_selftest)
        if isinstance(selftest, _NotOnThisBoard):
            return selftest.sentence if unread is None else _unread_text(unread)
        return selftest

    def get_led_readings(self) -> object:
        """Every channel's measured current: a v2 board's own text, a
        ``LedSenseReading`` or ``LedSenseRefusal`` by channel from a board
        the API measures, or the statement of why there is neither."""
        unread = self._unread_led(needs_v2=True)
        if unread is not None:
            if 'not_applicable' not in unread:
                return _unread_text(unread)
            currents = _hardware_reading(self._scope.diagnostics.measure_led_currents_ma)
            if isinstance(currents, _NotRead):
                return currents
            # A board that measures none answers None for every channel.
            return _unread_text(unread) if None in currents.values() else currents
        return self._read_multiline(
            self.led_board,
            'LEDREADS',
            timeout_s=30,
            end_markers=['LED7 LED_K', 'AIN1)', 'ERROR'],
        )

    def get_driver_check(self) -> object:
        """Every axis's motor driver, checked now: a ``MotorAxisDriver`` by axis,
        ``_NotOnThisBoard`` for a board that makes no check, or ``_NotRead``.

        Asked before ``get_driver_status_all``: a check clears the shutdown
        its chip latched, and each status read has a 5.0 board check again,
        so only the first states a driver that shut down and recovered.
        """
        return _capability_reading(self._scope.diagnostics.read_motor_drivers)

    def get_driver_status_all(self) -> dict:
        """DRVSTAT for all 4 axes (raw 32-bit register values).

        Returns ``{axis: int | None | _NotRead}``. None means the firmware
        does not offer DRVSTAT_<axis> (legacy firmware). A board that
        reports no driver status (the TMCM-6110) says so:
        ``{'not_applicable': ...}``.
        """
        result = {}
        for ax in 'XYZT':
            status = _capability_reading(
                lambda ax=ax: self._scope.diagnostics.read_motor_drv_status(ax)
            )
            if isinstance(status, _NotOnThisBoard):
                return {'not_applicable': status.sentence}
            result[ax] = status
        return result

    def get_fans(self) -> object:
        """The fans as the board states them now: a ``FanState``, ``_NotOnThisBoard``
        for a board that drives none, or ``_NotRead``. Asked of the driver
        directly, so it answers while another activity holds the scope; it
        sets no fan.
        """
        return _capability_reading(self._scope.motion.read_fans)

    def get_motor_positions_all(self) -> dict:
        """Each axis's count, target and limit switches, as the board states them now.

        A board that does not report them when asked (the TMCM-6110) says
        so, ``{'not_applicable': ...}``; a read that did not go through is
        ``{'error': ...}``.
        """
        positions = _capability_reading(self._scope.diagnostics.read_motor_positions)
        if isinstance(positions, _NotOnThisBoard):
            return {'not_applicable': positions.sentence}
        if isinstance(positions, _NotRead):
            return {'error': str(positions)}
        return {axis.value: position.to_dict() for axis, position in positions.items()}

    def get_i2c_scan(self) -> object:
        """The LED board's I2C scan: a v2 board's own text, the addresses that
        answered from a board the API scans, or the statement of why there is
        neither."""
        unread = self._unread_led(needs_v2=True)
        if unread is not None:
            if 'not_applicable' not in unread:
                return _unread_text(unread)
            scan = _capability_reading(self._scope.diagnostics.scan_led_i2c)
            return _unread_text(unread) if isinstance(scan, _NotOnThisBoard) else scan
        return self._cmd(self.led_board, 'I2CSCAN')

    def get_led_state(self) -> object | None:
        """What the LED board counts as lit now, a ``LedBoardState``, or
        ``_NotRead``; None with no board, which the other LED sections say,
        and for a board that does not state it."""
        if not self._led_ok():
            return None
        state = _capability_reading(self._scope.diagnostics.read_led_state)
        return None if isinstance(state, _NotOnThisBoard) else state

    # -- New hardware diagnostics --

    def measure_serial_latency(
        self, target: str, command: str = 'INFO', iterations: int = SERIAL_LATENCY_ITERATIONS
    ) -> dict:
        """Send a command N times and measure round-trip latency.

        Only a board's reply is timed: a command refused with no board
        there, or a read that timed out, would report a fast link that
        never carried a byte.

        Returns dict with min/max/mean/std_dev in milliseconds, plus
        the raw timings list.
        """
        timings = []
        errors = 0
        for _ in range(iterations):
            t0 = time.monotonic()
            resp = self._cmd(target, command)
            t1 = time.monotonic()
            if isinstance(resp, _NotRead):
                errors += 1
            else:
                timings.append((t1 - t0) * 1000)  # ms
        if not timings:
            return {'error': f'All {iterations} calls failed', 'errors': errors}
        return {
            'iterations': iterations,
            'errors': errors,
            'min_ms': round(min(timings), 2),
            'max_ms': round(max(timings), 2),
            'mean_ms': round(statistics.mean(timings), 2),
            'std_dev_ms': round(statistics.stdev(timings), 2) if len(timings) > 1 else 0,
            'timings_ms': [round(t, 2) for t in timings],
        }

    def read_motor_driver_registers(self) -> dict:
        """Read the motor driver chips' key diagnostic registers.

        Only an EL-0940's TMC5072 pair answers them; a board that reads no
        register (the TMCM-6110) says so, ``{'not_applicable': ...}``.
        Returns dict per chip (XY, ZT), each register its unsigned word in
        hex, ``0x81060029``, or ``_NotRead``.
        """
        unread = self._unread_motor_board()
        if unread is not None:
            return unread
        results = {}
        for chip in MotorDriverChip:
            registers = {}
            for reg_name, addr in TMC5072_DIAG_REGISTERS.items():
                word = _capability_reading(
                    lambda chip=chip, addr=addr: self._scope.diagnostics.read_motor_register(
                        chip, addr
                    )
                )
                if isinstance(word, _NotOnThisBoard):
                    return {'not_applicable': word.sentence}
                registers[reg_name] = word if isinstance(word, _NotRead) else f'0x{word:08X}'
            results[chip.value] = registers
        return results

    def check_led_leakage(self) -> dict:
        """Read every LED channel's current with the LEDs off, on a board that
        does not judge its own (``get_led_state``).

        Passes only when every channel was read and is under the threshold:
        a read the board did not answer is the step's error, in the board's
        words; a channel with no current sensing is NOT MEASURED; and a
        board that could not carry the check is ``not_applicable``, never a
        pass. Requires engineering mode (enters/exits automatically).
        """
        unread = self._unread_led(needs_v2=True)
        if unread is not None:
            return {**unread, 'passed': False}
        try:
            failed = self._enter_engineering()
            if failed is not None:
                return {
                    'error': (
                        f'The LED board did not enter engineering mode; no current was read: {failed}'
                    ),
                    'passed': False,
                }
            currents = {}
            failed = self._what_the_hardware_said(
                lambda: currents.update(self._scope.diagnostics.measure_led_currents_ma())
            )
            if failed is not None:
                return {
                    'error': f'The LED board did not report its currents: {failed}',
                    'passed': False,
                }
        finally:
            self._exit_engineering()
        if not currents:
            return {'error': 'The LED board reported no channels to read', 'passed': False}

        by_address = {}
        for address in sorted(currents):
            sensed = currents[address]
            reading = None if sensed is None else sensed.current_ma
            if sensed is None:
                status = 'NOT MEASURED'
            elif reading is None or abs(reading) > LED_LEAKAGE_WARN_MA:
                status = 'WARN'
            else:
                status = 'PASS'
            by_address[f'CH{address}'] = {'i_sens_mA': reading, 'status': status}
        passed = all(c['status'] == 'PASS' for c in by_address.values())
        return {'channels': by_address, 'passed': passed}

    def run_homing_test(self) -> dict:
        """Home the axes this scope has and verify positions match expected.

        Returns dict with per-axis results including final position
        and whether homing completed successfully. An axis the scope does
        not have gets no row: a row there would pass a check that was
        never run.
        """
        unread = self._unread_motor_board()
        if unread is not None:
            return unread

        caps = self._scope.capabilities
        if not caps.axes:
            # With no rows the verdict would be a PASS for nothing homed.
            return {'error': 'The motor board is connected but reports no axes to home'}
        results = {'axes': {}, 'passed': True}

        # The homes go through the motion API, never as raw commands: a raw
        # home moves the hardware behind MotionAPI, which then reports axis
        # states and a turret slot that are no longer true -- and the turret
        # home also parks Z first, which a raw THOME does not.
        motion = self._scope.motion

        def _home(axis):
            try:
                # The plain home: the report reads the axes where the home
                # left them, whatever the person's restore setting says.
                motion.home(axis, restore=False)
            except (HomingFailedError, MoveNotCompletedError, AxisStateUnknownError) as e:
                # A move is the turret home's Z park or restore, whose outcome
                # is the turret's result; the turret home is refused while an
                # axis the home before it left unknown has no position.
                return f'Error: {e}'
            except HardwareCommandRefusedError as e:
                if e.reason not in HARDWARE_STATE_REASONS:
                    raise
                return f'Error: {e}'
            return 'OK'

        # The board's own count and target after each home, read live, a
        # cross-check on what the API reports.
        def _record(axes, home_response):
            after = _capability_reading(self._scope.diagnostics.read_motor_positions)
            for axis in axes:
                if isinstance(after, dict):
                    position = after.get(Axis(axis))
                    actual = 'not stated' if position is None else position.count_usteps
                    target = 'not stated' if position is None else position.target_usteps
                else:
                    actual = target = str(after)
                results['axes'][axis] = {
                    'home_response': home_response,
                    'actual_after': actual,
                    'target_after': target,
                }

        # Home Z first (safety -- move Z up before XY)
        if caps.has_focus:
            _record('Z', _home('Z'))

        # Home XY (the full home, which is what homes X and Y)
        if caps.has_xy_stage:
            _record('XY', _home('ALL'))

        # The turret's own home last: it parks Z, a move, so it runs only
        # once every axis has a position, which only the full home gives a
        # scope whose home had failed.
        if caps.has_turret:
            _record('T', _home('T'))

        # Check for errors in responses
        for _ax, data in results['axes'].items():
            if 'Error' in str(data.get('home_response', '')):
                results['passed'] = False
                data['status'] = 'FAIL'
            else:
                data['status'] = 'OK'

        return results

    # NOTE: Motor repeatability testing requires optical feedback (e.g. a
    # test target on the stage imaged by the camera) because there are no
    # encoders -- ACTUAL_R just reads the TMC5072 step counter which will
    # always agree with TARGET_R. True mechanical repeatability (backlash,
    # missed steps) must be measured optically. This is planned as a future
    # QC feature with a calibration target.


# ---------------------------------------------------------------------------
# Main Report Generator
# ---------------------------------------------------------------------------


class SupportReportKind(enum.StrEnum):
    """Which ZIP a support request saved: the full support report, or the logs alone.

    Each member carries the phrase a sentence names it by and the title
    its saved notice is shown under.
    """

    phrase: str
    notice_title: str

    def __new__(cls, value: str, phrase: str, notice_title: str) -> 'SupportReportKind':
        member = str.__new__(cls, value)
        member._value_ = value
        member.phrase = phrase
        member.notice_title = notice_title
        return member

    SUPPORT_REPORT = 'support_report', 'support report', 'Support Report Saved'
    LOGS_ZIP = 'logs_zip', 'logs zip', 'Logs Zip Saved'


@api_fields('path', 'kind')
@dataclasses.dataclass(frozen=True)
class SupportReportSaved:
    """A support report or logs zip that was saved, and the words that say where.

    Attributes:
        path: The ZIP.
        kind: Which ZIP it is.
    """

    path: pathlib.Path
    kind: SupportReportKind

    @api
    @property
    def title(self) -> str:
        """The title the saved report's notice is shown under.

        Raises:
            Nothing.
        """
        return self.kind.notice_title

    @api
    @property
    def message(self) -> str:
        """Where the ZIP is and where to send it; the folder is the one it was written to.

        Raises:
            Nothing.
        """
        return (
            f'Saved to {self.path.parent}:\n{self.path.name}\n\n'
            f'Please email this file to {SUPPORT_ADDRESS}.'
        )


class TechSupportReport:
    """Generate a comprehensive diagnostic ZIP for Etaluma tech support."""

    def __init__(self, session):
        # Store scope as primary interface -- avoid extracting raw driver
        # objects at this level.  FirmwareDiagnostics handles board access.
        #
        # A session is what lets the report hold the scope: it takes the
        # session's diagnostic claim around its hardware steps and its disk
        # test, so a run or a recording cannot start underneath a homing or
        # beside the test's writes, and a report asked for while anything
        # else holds the scope is refused. The report is built on its
        # session alone, so none is made without the claim.
        self._session = session
        self.scope = session.scope

        # FirmwareDiagnostics routes all serial I/O through the
        # Lumascope API, on the session's scope.
        self.diag = FirmwareDiagnostics(scope=self.scope)

        self._meta = {}

    def _camera_active(self) -> bool:
        """True when the scope's camera is connected."""
        return self.scope.camera_connected

    def _live_folder(self, section: pathlib.Path, skipped: str) -> pathlib.Path | None:
        """The session's live folder, or None with why written into ``section``, which exists.

        A live folder that is not there (an unplugged drive, a deleted
        folder) is said, by name, in each section that would have read it;
        nothing is collected from anywhere in its place.
        """
        try:
            return require_capture_location(self._session.setting('live_folder'))
        except CaptureLocationError as e:
            self._write_not_read(section, skipped, str(e))
            return None

    @staticmethod
    def _write_not_read(section: pathlib.Path, skipped: str, why: str) -> None:
        """Say in ``section`` that the live folder was not there to read, and why."""
        (section / LIVE_FOLDER_NOT_READ).write_text(f'{skipped}: {why}\n')

    def _search_live_folder(self) -> FolderSearch:
        """The one walk of the session's live folder that every bundle's captures come from."""
        try:
            return search_folder(require_capture_location(self._session.setting('live_folder')))
        except CaptureLocationError as e:
            return FolderSearch(not_read=str(e))

    def _data_folder(self) -> pathlib.Path:
        """The data folder of the session's installation."""
        return self.scope.installation_path / 'data'

    def generate(
        self,
        callback: Callable[[int, str], None] | None = None,
        include_bandwidth_test: bool = False,
        *,
        output_dir: str | pathlib.Path,
    ) -> pathlib.Path:
        """Make the full report and return the ZIP's path.

        The scope is held for the hardware steps and the disk test, and let
        go before the PC is read and the files are copied.

        Raises:
            PathRefusedError: ``'not_a_folder'``, a file is at
                ``output_dir`` or above it; refused before the report starts.
            DiagnosticRefusedError: ``'scope_held'``, a run, a recording, a
                home or another diagnostic holds the scope. Nothing was
                written.
            ControlSessionRefusedError: ``'control_session_held'``, a
                control session is held by someone else. Nothing was written.
            SessionClosingError: ``'session_closing'``, the session's close
                has begun. Nothing was written.
            SupportReportNotSavedError: no ZIP was saved; chained from the
                failure, whose words it carries. What the hardware says
                when it fails (a board fault, a refusal for its state or a
                part the scope lacks) is written into the report and does
                not raise. A step's other failures are written in by some
                steps and raise from others; a failed copy of the data
                folder raises: it is where a stored API key is blanked, so
                a copy that went wrong is not shipped as if it had not.
        """
        output_dir = folder_to_make(output_dir)
        cb = callback or (lambda pct, msg: None)
        with contextlib.ExitStack() as held:
            # Outside the catch below: a refusal reaches the caller as itself.
            held.enter_context(self._session.diagnostic_claim())
            try:
                return self._generate(cb, include_bandwidth_test, output_dir, held)
            except Exception as e:
                raise SupportReportNotSavedError(SupportReportKind.SUPPORT_REPORT, e) from e

    def _generate(self, cb, include_bw, output_dir, held: contextlib.ExitStack):
        """Make the report under the claim ``held`` holds, letting it go once the disk test is done."""
        cb(0, 'Starting report generation...')
        self._write_log_delimiter()

        with tempfile.TemporaryDirectory(prefix='lvp_report_') as tmp:
            tmp = pathlib.Path(tmp)

            # 1-9. Firmware, board, motion and camera steps  (0-48%)
            sn = self._run_scope_steps(tmp, cb, include_bw=include_bw)

            # 10. Disk speed test  (48-53%)
            cb(49, 'Testing disk write speed...')
            self._step_disk_speed(tmp)

            self._let_the_scope_go(tmp, held)

            # 11. System info  (53-57%)
            cb(54, 'Collecting system information...')
            self._step_system_info(tmp)

            # 12. USB devices  (57-60%)
            cb(58, 'Scanning USB devices...')
            self._step_usb_devices(tmp)

            # 13-16. What every bundle carries  (60-72%)
            self._run_every_bundles_steps(tmp, cb, 60, 72)

            # 19. Metadata + ZIP  (94-100%)
            cb(95, 'Writing metadata...')
            self._step_metadata(tmp, sn, 'tsr')

            cb(97, 'Creating ZIP file...')
            zip_path = self._create_zip(tmp, sn, output_dir)

            cb(100, f'Done -- {zip_path.name}')
            return zip_path

    def _let_the_scope_go(self, tmp, held: contextlib.ExitStack) -> None:
        """Release the claim, writing down what the hardware says as the shown channel's settings go back.

        The claim's end puts them on the camera, and a camera that does not
        take them is what a report is made to show, so its words go in the
        report. The claim is released either way.
        """
        said = self.diag._what_the_hardware_said(held.pop_all().close)
        if said is not None:
            (tmp / 'hardware_checks' / 'channel_settings_not_put_back.txt').write_text(
                "The shown channel's settings were not all put back after the tests.\n"
                f'{_statement(said)}\n',
                encoding='utf-8',
            )

    # -- Steps ---------------------------------------------------------------

    def _step_firmware_info(self, tmp):
        d = tmp / 'firmware_info'
        d.mkdir()

        led_info = self.diag.get_led_info()
        with open(d / 'led_info.txt', 'w', encoding='utf-8') as f:
            if isinstance(led_info, LedBoardInfo):
                f.write(f'{Board.LED.label} (read at connect):\n{_record_lines(led_info)}\n')
                led_info = led_info.to_dict()
            else:
                f.write(f'{Board.LED.label} INFO:\n{led_info}\n\n')
            f.write(_firmware_version_line(self.scope.diagnostics.led_info.firmware_version))

        if self._no_motor_board_on_this_model():
            motor_info = MotorBoardPresence.NOT_ON_THIS_MODEL.value
            sn = None
            self._write_no_motor_board(d)
        else:
            info = self.diag.get_motor_info()
            fullinfo = self.diag.get_motor_fullinfo()
            # Read at connect, so a board with no text channel, which INFO
            # and FULLINFO cannot ask, still states its firmware and serial,
            # and a 5.0 board everything its INFO stated.
            identity = self.scope.diagnostics.motor_info
            sn = identity.serial_number
            motor_info = identity.to_dict() if info is None else info
            with open(d / 'motor_info.txt', 'w', encoding='utf-8') as f:
                f.write(f'{Board.MOTOR.label} (read at connect):\n{_record_lines(identity)}\n')
                if info is not None:
                    f.write(f'{Board.MOTOR.label} INFO:\n{info}\n\n')
                f.write(f'{Board.MOTOR.label} FULLINFO:\n{fullinfo}\n')

            positions = self.diag.get_motor_positions_all()
            checked = self.diag.get_driver_check()
            drvstat = self.diag.get_driver_status_all()
            fans = self.diag.get_fans()
            with open(d / 'motor_status.txt', 'w', encoding='utf-8') as f:
                _write_axis_section(
                    f, 'Motor Positions', positions, lambda v: json.dumps(v, default=str)
                )
                _write_axis_section(f, '\nMotor Driver Status', drvstat, _driver_status)
                _write_driver_check(f, checked)
                _write_fans(f, fans, self.scope.capabilities.tachometer_shared)

        i2c = self.diag.get_i2c_scan()
        if isinstance(i2c, tuple):
            i2c = _scan_text(i2c)
        led_readings = self.diag.get_led_readings()
        readings_heading = 'LED Readings (baseline, all off)'
        if isinstance(led_readings, dict):
            # The report turns no LED off, and a lit one reads as lit.
            readings_heading = 'LED Readings (measured now, whatever is lit)'
            led_readings = _currents_text(led_readings)
        with open(d / 'peripherals.txt', 'w', encoding='utf-8') as f:
            f.write(f'I2C Scan: {i2c}\n\n')
            f.write(f'{readings_heading}:\n{led_readings}\n')
            _write_led_state(f, self.diag.get_led_state())

        self._meta['serial_number'] = sn
        self._meta['led_info'] = str(led_info)
        self._meta['motor_info'] = str(motor_info)
        return sn

    def _step_configbackup(self, tmp):
        """Say, for each board, why its config files are not in the report.

        A board's files are read through a file session on its port
        (`board_files`), which opens the port itself and restarts the
        firmware; no driver a scope holds has a way to its files, so this
        release reads none and says so, rather than naming a cause that
        did not happen.
        """
        d = tmp / 'firmware_configs'
        d.mkdir()

        # A board that has no files to read says so, as the report's other
        # LED files do: an FX2 scope's LED peripheral has no filesystem.
        unread_led = self.diag._unread_led(needs_v2=False)
        if unread_led is not None and 'not_applicable' in unread_led:
            (d / 'led_config.txt').write_text(f'{unread_led["not_applicable"]}.\n')
        else:
            (d / 'led_config.txt').write_text(_CONFIG_FILES_NOT_COLLECTED)
        if self._no_motor_board_on_this_model():
            (d / 'motor_config.txt').write_text(f'{MotorBoardPresence.NOT_ON_THIS_MODEL.value}.\n')
        else:
            (d / 'motor_config.txt').write_text(_CONFIG_FILES_NOT_COLLECTED)

    def _run_scope_steps(self, tmp, cb, *, include_bw):
        """Steps 1-9: every step that talks to the scope. Returns the serial number.

        Run under the session's diagnostic claim, which ``generate`` takes.
        ``include_bw`` adds the camera bandwidth test, step 9.
        """
        # 1. Firmware info + serial number  (0-5%)
        cb(1, 'Querying firmware...')
        sn = self._step_firmware_info(tmp)

        # 2. Why each board's config files are not collected  (5-10%)
        cb(6, 'Noting firmware config files...')
        self._step_configbackup(tmp)

        # 3. LED selftest  (10-15%)
        cb(11, 'Running LED selftest...')
        self._step_firmware_tests(tmp)

        # 4. LED leakage check  (15-18%)
        cb(16, 'Checking LED leakage...')
        self._step_led_checks(tmp)

        # 5. Motor driver register dump  (18-20%)
        cb(19, 'Reading motor driver registers...')
        self._step_motor_driver_registers(tmp)

        # 6. Serial latency measurement  (23-27%)
        cb(24, 'Measuring serial latency...')
        self._step_serial_latency(tmp)

        # 7. Homing test  (27-35%)
        cb(28, 'Homing all axes...')
        self._step_homing_test(tmp)

        # 8. Camera diagnostics (temp)  (38-41%)
        cb(39, 'Checking camera...')
        self._step_camera_diagnostics(tmp)

        # 9. Bandwidth test (optional)  (41-48%)
        # With no camera, camera_info/no_camera.txt says why there is no test.
        if include_bw:
            cb(41, 'Running camera bandwidth test (this takes a while)...')
            if self._camera_active():
                self._step_bandwidth(tmp, cb)
        return sn

    def _no_motor_board_on_this_model(self) -> bool:
        return self.diag.motor_board_presence() is MotorBoardPresence.NOT_ON_THIS_MODEL

    @staticmethod
    def _write_no_motor_board(directory):
        """The motor files of a scope built without a motor board: one statement each."""
        absent = f'{MotorBoardPresence.NOT_ON_THIS_MODEL.value}.\n'
        with open(directory / 'motor_info.txt', 'w', encoding='utf-8') as f:
            f.write(absent)
        with open(directory / 'motor_status.txt', 'w', encoding='utf-8') as f:
            f.write(absent)

    def _step_firmware_tests(self, tmp):
        d = tmp / 'firmware_tests'
        d.mkdir()

        selftest = self.diag.run_led_selftest()
        with open(d / 'led_selftest.txt', 'w', encoding='utf-8') as f:
            shown = _selftest_text(selftest) if isinstance(selftest, LedSelftest) else selftest
            f.write(f'LED SELFTEST:\n\n{shown}\n')

    def _step_led_checks(self, tmp):
        """Check LED leakage: the board's own verdict where it states one,
        else each channel's current with all LEDs off."""
        d = tmp / 'hardware_checks'
        d.mkdir()

        state = self.diag.get_led_state()
        if state is not None:
            with open(d / 'led_leakage.txt', 'w', encoding='utf-8') as f:
                f.write("LED Leakage Check (the board's own, at its start with nothing lit)\n")
                f.write('=' * 40 + '\n\n')
                if isinstance(state, _NotRead):
                    f.write(
                        f'Error: The LED board did not state its dark channels: {state.words}\n'
                    )
                else:
                    _write_dark_verdict(f, state)
            return

        leakage = self.diag.check_led_leakage()
        with open(d / 'led_leakage.txt', 'w', encoding='utf-8') as f:
            f.write('LED Leakage Check (all LEDs off)\n' + '=' * 40 + '\n\n')
            if 'not_applicable' in leakage:
                f.write(f'{leakage["not_applicable"]}.\n')
            elif 'error' in leakage:
                f.write(f'Error: {leakage["error"]}\n')
            else:
                statuses = set()
                for ch, data in leakage['channels'].items():
                    val = data['i_sens_mA']
                    st = data['status']
                    statuses.add(st)
                    if val is not None:
                        f.write(f'  {ch}: {val:7.3f} mA  [{st}]\n')
                    else:
                        f.write(f'  {ch}: not measured  [{st}]\n')
                if leakage['passed']:
                    overall = 'PASS'
                elif 'WARN' in statuses:
                    overall = 'WARN -- leakage detected'
                else:
                    overall = 'INCOMPLETE -- a channel could not be read'
                f.write(f'\nOverall: {overall}\n')
                f.write(f'(Threshold: {LED_LEAKAGE_WARN_MA} mA)\n')

    def _step_motor_driver_registers(self, tmp):
        """Dump the motor driver chips' key diagnostic registers."""
        d = tmp / 'hardware_checks'
        d.mkdir(exist_ok=True)

        regs = self.diag.read_motor_driver_registers()
        with open(d / 'motor_driver_registers.txt', 'w', encoding='utf-8') as f:
            f.write('Motor Driver Registers\n' + '=' * 40 + '\n\n')
            if 'not_applicable' in regs:
                f.write(f'{_statement(regs["not_applicable"])}\n')
            elif 'error' in regs:
                f.write(f'Error: {regs["error"]}\n')
            else:
                for chip, registers in regs.items():
                    f.write(f'--- {chip} chip ---\n')
                    for reg_name, value in registers.items():
                        f.write(f'  {reg_name:16s}: {value}\n')
                    f.write('\n')
        with open(d / 'motor_driver_registers.json', 'w', encoding='utf-8') as f:
            json.dump(regs, f, indent=2, default=str)

    def _step_serial_latency(self, tmp):
        """Measure serial round-trip latency on both boards."""
        d = tmp / 'hardware_checks'
        d.mkdir(exist_ok=True)

        # Run latency test once per board, write both text and JSON from same data
        results = {
            Board.LED: self.diag._unread_led(needs_v2=False)
            or self.diag.measure_serial_latency('led', 'INFO')
        }
        results[Board.MOTOR] = self.diag._unread_motor_text() or self.diag.measure_serial_latency(
            'motor', 'INFO'
        )

        with open(d / 'serial_latency.txt', 'w', encoding='utf-8') as f:
            f.write('Serial Round-Trip Latency\n' + '=' * 40 + '\n\n')
            for board, latency in results.items():
                f.write(f'--- {board.label} ({SERIAL_LATENCY_ITERATIONS}x INFO) ---\n')
                if 'not_applicable' in latency:
                    f.write(f'  {latency["not_applicable"]}.\n\n')
                elif 'error' in latency:
                    f.write(f'  Error: {latency["error"]}\n\n')
                else:
                    f.write(f'  Min:     {latency["min_ms"]:7.2f} ms\n')
                    f.write(f'  Max:     {latency["max_ms"]:7.2f} ms\n')
                    f.write(f'  Mean:    {latency["mean_ms"]:7.2f} ms\n')
                    f.write(f'  Std dev: {latency["std_dev_ms"]:7.2f} ms\n')
                    f.write(f'  Errors:  {latency["errors"]}\n\n')
                    # Flag suspicious results
                    if latency['max_ms'] > 100:
                        f.write(
                            f'  ** WARNING: max latency {latency["max_ms"]}ms '
                            f'-- possible USB suspend or contention **\n\n'
                        )
                    if latency['std_dev_ms'] > 20:
                        f.write(
                            f'  ** WARNING: high variance (std={latency["std_dev_ms"]}ms) '
                            f'-- unstable USB connection **\n\n'
                        )

        with open(d / 'serial_latency.json', 'w', encoding='utf-8') as f:
            summary = {
                board: {k: v for k, v in lat.items() if k != 'timings_ms'}
                for board, lat in results.items()
            }
            json.dump(summary, f, indent=2, default=str)

    def _step_homing_test(self, tmp):
        """Home all axes and record results."""
        d = tmp / 'motion_tests'
        d.mkdir()

        homing = self.diag.run_homing_test()
        with open(d / 'homing_test.txt', 'w', encoding='utf-8') as f:
            f.write('Homing Test\n' + '=' * 40 + '\n\n')
            if 'not_applicable' in homing:
                f.write(f'{homing["not_applicable"]}.\n')
            elif 'error' in homing:
                f.write(f'Error: {homing["error"]}\n')
            else:
                f.write(f'Overall: {"PASS" if homing["passed"] else "FAIL"}\n\n')
                for ax, data in homing.get('axes', {}).items():
                    f.write(f'  {ax} axis:\n')
                    f.write(f'    Home response: {data.get("home_response")}\n')
                    f.write(f'    Actual after:  {data.get("actual_after")}\n')
                    f.write(f'    Target after:  {data.get("target_after")}\n')
                    f.write(f'    Status:        {data.get("status")}\n\n')
        with open(d / 'homing_test.json', 'w', encoding='utf-8') as f:
            json.dump(homing, f, indent=2, default=str)

    def _step_camera_diagnostics(self, tmp):
        """Read camera sensor temperature and basic info via the API."""
        d = tmp / 'camera_info'
        d.mkdir()

        if not self._camera_active():
            (d / 'no_camera.txt').write_text('No camera available.\n')
            return

        camera = self.scope.camera
        capabilities = self.scope.capabilities

        def frame_size() -> str:
            size = camera.read_frame_size()
            return f'{size.width}x{size.height}'

        # A read the camera did not answer is written as such, and the rest
        # still are. Temperatures are flattened into the block, one
        # 'Temperature_<name>' entry per sensor, the layout the bundle has
        # always had.
        info: dict = {
            'model': capabilities.camera_model,
            'resolution': _hardware_reading(frame_size),
            'pixel_format': _hardware_reading(camera.read_pixel_format),
            'gain_db': _hardware_reading(camera.read_gain_db),
            'exposure_ms': _hardware_reading(camera.read_exposure_ms),
            'max_gain_db': _hardware_reading(
                lambda: getattr(camera.setting_limits, 'max_gain_db', None)
            ),
            'max_exposure_ms': _hardware_reading(
                lambda: getattr(camera.setting_limits, 'max_exposure_ms', None)
            ),
            # Whether the camera was power-cycled since a fault: a fault that
            # survives a reconnect clears only on a power cycle or a reset. On
            # a Basler USB camera it counts from LumaViewPro's reset at connect.
            'uptime_s': _hardware_reading(self.scope.diagnostics.read_camera_uptime_s),
        }

        def host_adapter() -> str | None:
            link = self.scope.diagnostics.read_camera_link()
            if link is None or link.host_address is None:
                return None
            facts = host_network.read_adapter(link.host_address)
            return host_network.log_line(facts, link.host_address)

        # The link, and for a GigE camera this PC's adapter it streams to:
        # a stream lost on one PC and clean on another is often the adapter.
        info['link'] = _hardware_reading(self.scope.diagnostics.read_camera_link)
        info['host_adapter'] = _hardware_reading(host_adapter)
        temperatures = _hardware_reading(self.scope.diagnostics.read_camera_temperatures_degc)
        if isinstance(temperatures, _NotRead):
            info['Temperatures'] = temperatures
        else:
            for name, temp_c in (temperatures or {}).items():
                info[f'Temperature_{name}'] = temp_c

        with open(d / 'camera_info.txt', 'w', encoding='utf-8') as f:
            f.write('Camera Information\n' + '=' * 40 + '\n\n')
            f.write(f'Camera model: {capabilities.camera_model}\n\n')
            for key, val in info.items():
                label = key.replace('get_', '').replace('_', ' ').title()
                f.write(f'  {label}: {val}\n')
                # Flag hot cameras
                if 'temperature' in key.lower() and is_finite_number(val):
                    if val > 60:
                        f.write(
                            f'    ** WARNING: sensor temperature {val}degC '
                            f'is high -- check cooling/ventilation **\n'
                        )
                    elif val > 45:
                        f.write(
                            f'    ** Note: sensor at {val}degC '
                            f'(elevated, may affect image noise) **\n'
                        )
        with open(d / 'camera_info.json', 'w', encoding='utf-8') as f:
            json.dump(info, f, indent=2, default=str)

    def _step_disk_speed(self, tmp):
        """Write a test file to the capture drive, measure MB/s."""
        d = tmp / 'disk_speed'
        d.mkdir()

        test_dir = self._live_folder(d, 'Disk speed not tested')
        if test_dir is None:
            return

        results = {
            'test_directory': str(test_dir),
            'test_size_mb': DISK_SPEED_TEST_MB,
        }

        test_file = test_dir / '.lvp_disk_speed_test.tmp'
        try:
            # Generate random-ish data (compressible data would give
            # misleadingly fast results on SSDs with compression)
            chunk = os.urandom(1024 * 1024)  # 1 MB of random data

            # Write test
            start = time.monotonic()
            with open(test_file, 'wb') as f:
                for _ in range(DISK_SPEED_TEST_MB):
                    f.write(chunk)
                f.flush()
                os.fsync(f.fileno())
            write_elapsed = time.monotonic() - start
            write_mbps = DISK_SPEED_TEST_MB / write_elapsed

            results['write_mbps'] = round(write_mbps, 1)
            results['write_elapsed_s'] = round(write_elapsed, 2)
            results['passed'] = write_mbps >= DISK_SPEED_WARN_MBPS

            # Check free space while we're at it
            try:
                usage = shutil.disk_usage(test_dir)
                results['disk_total_gb'] = round(usage.total / (1024**3), 1)
                results['disk_free_gb'] = round(usage.free / (1024**3), 1)
                results['disk_used_pct'] = round(usage.used / usage.total * 100, 1)
            except Exception as e:
                logger.debug(
                    '[TSR] disk_speed_test: disk_usage(%s) failed; '
                    'disk space fields omitted from report: %s: %s',
                    test_dir,
                    type(e).__name__,
                    e,
                )

        except Exception as e:
            results['error'] = str(e)
            results['passed'] = False
        finally:
            # Clean up test file
            try:
                test_file.unlink(missing_ok=True)
            except Exception:
                pass

        with open(d / 'disk_speed.txt', 'w', encoding='utf-8') as f:
            f.write('Disk Speed Test\n' + '=' * 40 + '\n\n')
            f.write(f'Test directory: {results.get("test_directory")}\n')
            f.write(f'Test size:      {DISK_SPEED_TEST_MB} MB\n\n')
            if 'error' in results:
                f.write(f'Error: {results["error"]}\n')
            else:
                f.write(
                    f'Write speed: {results.get("write_mbps", "?")} MB/s '
                    f'({results.get("write_elapsed_s", "?")}s)\n\n'
                )
                if 'disk_free_gb' in results:
                    f.write(f'Disk total:  {results["disk_total_gb"]} GB\n')
                    f.write(f'Disk free:   {results["disk_free_gb"]} GB\n')
                    f.write(f'Disk used:   {results["disk_used_pct"]}%\n\n')
                f.write(f'Result: {"PASS" if results.get("passed") else "FAIL"}\n')
                if not results.get('passed'):
                    f.write(
                        f'** Write speed below {DISK_SPEED_WARN_MBPS} MB/s -- '
                        f'video recording may drop frames **\n'
                    )
        with open(d / 'disk_speed.json', 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, default=str)

    def _step_runtime_census(self, tmp):
        # A DLL-load failure is invisible after the fact unless the bundle
        # records which copy of each runtime DLL the process actually
        # loaded (an app-local file beside the exe shadows System32) and
        # what runtime files ship beside the exe. Previously this census
        # ran only when the IDS preload failed, so a working-but-degraded
        # process left no record at all.
        #
        # Best-effort by design: this section exists to diagnose loader
        # problems, so it must never be the reason a support bundle fails
        # -- generate()'s catch-all would discard the entire bundle over a
        # diagnostics section. A failure is written INTO the artifact,
        # where support reads it, instead of raised.
        d = tmp / 'runtime_census'
        d.mkdir()
        lines = []
        try:
            from _lumascope.modules.app_environment import loaded_module_census

            lines.append('Process-resident camera-stack / C-runtime modules')
            lines.append('(path shows WHICH copy won the loader search):')
            resident = loaded_module_census()
            lines.extend(f'  {p}' for p in resident)
            if not resident:
                lines.append('  (none matched, or not a Windows host)')
        except Exception as e:
            lines.append(f'  loaded-module census failed: {type(e).__name__}: {e}')
        try:
            exe_dir = pathlib.Path(sys.executable).resolve().parent
            lines.append('')
            lines.append(f'C-runtime files on disk under {exe_dir}:')
            from _lumascope.modules.app_environment import crt_dll_pattern

            crt_pattern = crt_dll_pattern()
            found_any = False
            for p in sorted(exe_dir.rglob('*.dll')):
                if crt_pattern.match(p.name):
                    lines.append(f'  {p.relative_to(exe_dir)}  ({p.stat().st_size} bytes)')
                    found_any = True
            if not found_any:
                lines.append('  (none)')
        except Exception as e:
            lines.append(f'  on-disk CRT listing failed: {type(e).__name__}: {e}')
        with open(d / 'runtime_census.txt', 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')

    def _step_system_info(self, tmp):
        d = tmp / 'system_info'
        d.mkdir()

        info = _collect_system_info()
        with open(d / 'system_info.json', 'w', encoding='utf-8') as f:
            json.dump(info, f, indent=2, default=str)

        with open(d / 'summary.txt', 'w', encoding='utf-8') as f:
            f.write(f'OS:      {info.get("platform")}\n')
            f.write(f'Python:  {info.get("python_version")}\n')
            f.write(f'CPU:     {info.get("cpu")}\n')
            if 'cpu_detail' in info:
                f.write(f'         {info["cpu_detail"][:200]}\n')
            f.write(f'RAM:     {info["ram_total_gb"]} GB\n')
            f.write(f'\nPower scheme: {info.get("power_scheme", "N/A")}\n')
            if 'usb_selective_suspend' in info:
                f.write(f'USB selective suspend:\n{info["usb_selective_suspend"]}\n')

            # Display / DPI
            if 'display' in info:
                f.write(f'\nDisplay:\n{info["display"][:500]}\n')
            if 'dpi_scaling' in info:
                f.write(f'DPI scaling: {info["dpi_scaling"]}\n')

            # Camera SDKs
            if 'pylon_version' in info:
                f.write(f'\nBasler Pylon SDK: {info["pylon_version"]}\n')
            elif 'pylon_install' in info:
                f.write(f'\nBasler Pylon: {info["pylon_install"]}\n')
            if 'ids_peak_version' in info:
                f.write(f'IDS Peak SDK: {info["ids_peak_version"]}\n')
            elif 'ids_peak_install' in info:
                f.write(f'IDS Peak: {info["ids_peak_install"]}\n')

            # Critical Python packages
            critical = info.get('critical_packages', [])
            if critical:
                f.write('\nCritical Python packages:\n')
                for pkg in critical:
                    f.write(f'  {pkg}\n')

            # Recent USB events
            usb_events = info.get('recent_usb_events', '')
            if usb_events and 'Error' not in usb_events[:20]:
                f.write('\nRecent USB/driver events (last 7 days):\n')
                f.write(usb_events[:3000] if usb_events else '  None found\n')

        # Also write full pip freeze as separate file for easy diff
        pip_freeze = info.get('pip_freeze', '')
        if pip_freeze and 'Error' not in pip_freeze[:10]:
            with open(d / 'pip_freeze.txt', 'w', encoding='utf-8') as f:
                f.write(pip_freeze)

    def _step_usb_devices(self, tmp):
        d = tmp / 'usb_devices'
        d.mkdir()

        for label, content in _collect_usb_devices():
            safe = label.replace(' ', '_').replace('/', '_')
            with open(d / f'{safe}.txt', 'w', encoding='utf-8') as f:
                f.write(content if isinstance(content, str) else str(content))

    def _step_usb_census(self, tmp):
        """What is on the USB bus of each vendor a Lumascope is built from, read now.

        The census bring-up logs, read again through the API: each device,
        its port, its driver and whether Windows started it, its speed and
        its port's; or why the bus could not be read. On Windows, Device
        Manager's whole list beside it, from the same walk: every present
        device, its class, status and problem code.
        """
        d = tmp / 'usb_census'
        d.mkdir()
        census = self.scope.diagnostics.read_usb_census()
        lines = [f'USB census, read through {census.source}', '=' * 40, '']
        if census.unreadable is not None:
            lines.append(f'Unreadable: {census.unreadable}')
        lines.extend(_census_line(device) for device in census.devices)
        if census.unreadable is None and not census.devices:
            lines.append('No device of a Lumascope vendor is on the bus.')
        (d / 'usb_census.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        with open(d / 'usb_census.json', 'w', encoding='utf-8') as f:
            json.dump(census.to_dict(), f, indent=2)
        if platform.system() == 'Windows':
            (d / 'device_list.txt').write_text(
                '\n'.join(read_device_list()) + '\n', encoding='utf-8'
            )

    def _step_camera_usb_bindings(self, tmp):
        """Which driver Windows has bound to each USB identity of a Lumascope Classic.

        The read the camera's connect makes, so the report shows why a
        Classic did not come up on a wrong or missing driver.
        """
        d = tmp / 'camera_usb_bindings'
        d.mkdir()
        lines = ['Lumascope Classic USB driver bindings', '=' * 40, '']
        try:
            bindings = self.scope.diagnostics.read_camera_usb_bindings()
        except CameraUsbLookupFailedError as e:
            lines.append(f'The bindings could not be read: {e}')
            bindings = None
        else:
            if bindings is None:
                lines.append('Not read: this host binds no driver to a USB device.')
        for identity in bindings or ():
            lines.append(
                f'{identity.name} ({identity.hardware_id}): {_IDENTITY_STATE_WORDS[identity.state]}'
            )
            for device in identity.devices:
                described = DeviceBinding(**dataclasses.asdict(device)).describe()
                lines.append(f'  {described}')
            if not identity.devices:
                lines.append('  no device of this identity seen')
        (d / 'camera_usb_bindings.txt').write_text('\n'.join(lines) + '\n')
        if bindings is not None:
            with open(d / 'camera_usb_bindings.json', 'w', encoding='utf-8') as f:
                json.dump([identity.to_dict() for identity in bindings], f, indent=2)

    def _step_windows_drivers(self, tmp):
        """What Windows decided about each driver install of a census vendor's device, and what it signs drivers by.

        The newest sections of Windows' own driver install log naming a
        Lumascope vendor's device (``setupapi_log_excerpt``), and the
        Windows build, Secure Boot and test signing (``signing_facts``):
        why a package did not bind or did not start is written there and
        nowhere LumaViewPro can ask afterwards.
        """
        d = tmp / 'windows_drivers'
        d.mkdir()
        if platform.system() != 'Windows':
            (d / 'windows_drivers.txt').write_text('Not read: this host is not Windows.\n')
            return
        facts = signing_facts(windows_update.read_local_machine_value)
        (d / 'signing.txt').write_text(
            ''.join(f'{name}: {fact}\n' for name, fact in facts.items()), encoding='utf-8'
        )
        (d / 'setupapi_excerpt.txt').write_text(
            setupapi_log_excerpt(store_inf_folder()) + '\n', encoding='utf-8'
        )

    def _step_windows_update(self, tmp):
        """What Windows says now about the updates that can stop a run: the facts ``WindowsUpdateNotice`` is judged from.

        A run lost to a driver install or an update restart is read here
        beside the PC's state; a read Windows refuses raises, and the step's
        guard writes why.
        """
        d = tmp / 'windows_update'
        d.mkdir()
        started = time.monotonic()
        facts = windows_update.read_windows_update()
        text = (
            'Not read: this host is not Windows.'
            if facts is None
            else windows_update.log_line(facts, time.monotonic() - started)
        )
        (d / 'windows_update.txt').write_text(text + '\n', encoding='utf-8')

    def _step_data_folder(self, tmp):
        """Copy the installation's data folder but its icons and unread files, every ``current.json*``'s stored ``api_key`` value blanked.

        The live settings file, each one set aside as rejected and a
        temporary a power cut left (``path_utils.written_whole``, named
        from ``current.json``) are all copied: support reads them for what
        they hold, the corruption included, so the blank is made on their
        bytes and every other byte is kept. A copy that fails raises. A
        file gone between the listing and its copy -- the settings save
        moves its temporary onto ``current.json`` -- is
        not there to copy, and is named in ``NOT_COPIED.txt``, as is each
        file there that is read from elsewhere (``_data_folder_not_copied``).
        """
        data_dir = self._data_folder()
        if not data_dir.is_dir():
            return
        dest = tmp / 'data'
        gone = []
        unread = []

        def copy(src: str, dst: str) -> None:
            try:
                if os.path.basename(src).startswith('current.json'):
                    with open(src, 'rb') as f:
                        data = f.read()
                    with open(dst, 'wb') as f:
                        f.write(_without_api_keys(data))
                else:
                    shutil.copy2(src, dst)
            except FileNotFoundError:
                if os.path.exists(src):
                    raise
                gone.append(os.path.relpath(src, data_dir))

        shutil.copytree(
            data_dir,
            dest,
            dirs_exist_ok=True,
            ignore=_data_folder_not_copied(data_dir, unread),
            copy_function=copy,
        )
        notes = []
        if unread:
            notes.append(
                'Read from the build, not from this folder; a copy an earlier build of the '
                'version left here:\n' + ''.join(f'{name}\n' for name in unread)
            )
        if gone:
            notes.append(
                'Gone from the data folder between its listing and its copy:\n'
                + ''.join(f'{name}\n' for name in gone)
            )
        if notes:
            dest.mkdir(parents=True, exist_ok=True)
            (dest / 'NOT_COPIED.txt').write_text('\n'.join(notes))

    def _step_live_settings(self, tmp):
        """The settings the session is running on, its stored ``api_key`` values blanked.

        Beside the data folder's ``current.json``, which is what was last
        saved: a script's session saves nothing, a write is kept unsaved
        while the settings are provisional, and a save follows a write by a
        second, so the file on disk can differ from what the session runs on.
        """
        snapshot = json.dumps(self._session.settings_snapshot, indent=4)
        (tmp / 'live_settings.json').write_bytes(_without_api_keys(snapshot.encode('utf-8')))

    def _step_logs(self, tmp):
        # A process that declined its log files wrote none: the folder, if
        # there is one, is another LumaViewPro process's, and the report says
        # so rather than pass it off as this one's.
        if logging_started() == 'declined':
            (tmp / 'logs').mkdir(exist_ok=True)
            (tmp / 'logs' / 'NOT_THIS_PROCESS.txt').write_text(
                'This process started no log files (configure_logging(log_files=False)). '
                "Any logs here are another LumaViewPro process's.\n"
            )
        # This process's log files are where its logger writes them; the
        # session's characterization runs and probes write under the
        # session's installation (``get_log_dir(installation_path)``). One
        # folder unless a script's session runs on another installation.
        self._copy_logs(pathlib.Path(lvp_logger.log_dir).parent, tmp / 'logs')
        session_logs = get_log_dir(self.scope.installation_path)
        if session_logs.resolve() != get_log_dir().resolve():
            self._copy_logs(session_logs.parent, tmp / 'session_installation_logs')

    @staticmethod
    def _copy_logs(logs_dir: pathlib.Path, dest: pathlib.Path) -> None:
        if not logs_dir.is_dir():
            return
        try:
            shutil.copytree(logs_dir, dest, dirs_exist_ok=True)
        except Exception as e:
            dest.mkdir(exist_ok=True)
            (dest / 'ERROR.txt').write_text(f'Copy failed: {e}\n')

    def _step_captures(self, tmp):
        """What the live folder holds for a bundle, its protocols and its recordings, from one walk."""
        live = self._search_live_folder()
        self._step_protocols(tmp, live)
        self._step_video_receipts(tmp, live)

    def _step_protocols(self, tmp, live: FolderSearch):
        d = tmp / 'recent_protocols'
        d.mkdir()

        if live.not_read is not None:
            self._write_not_read(d, 'Protocols in the live folder not collected', live.not_read)
        protocols = get_recent_protocols(
            (*search_folder(self._data_folder()).protocol_candidates, *live.protocol_candidates),
            RECENT_PROTOCOL_COUNT,
        )
        if not protocols:
            (d / 'none_found.txt').write_text('No protocol files found.\n')
            return

        # Same-named protocols are the normal case (every run folder emits
        # protocol_record.tsv / protocol_post_record.tsv), so copying by bare
        # basename silently overwrote all but one. One numbered bundle name is
        # derived per entry and shared by the copied file, the index entry,
        # and the metadata mirror, so the three cannot disagree.
        for i, p in enumerate(protocols, 1):
            p['bundle_name'] = f'{i:02d}_{p["name"]}{p["path"].suffix}'

        with open(d / '_index.txt', 'w', encoding='utf-8') as f:
            f.write(f'Most Recent {len(protocols)} Protocols\n{"=" * 40}\n\n')
            for i, p in enumerate(protocols, 1):
                f.write(f'{i:2d}. {p["bundle_name"]}\n')
                f.write(f'    Modified: {p["modified"]}\n')
                f.write(f'    Path:     {p["path"]}\n')
                f.write(f'    Size:     {p["size"]} bytes\n\n')

        for p in protocols:
            try:
                shutil.copy2(p['path'], d / p['bundle_name'])
            except Exception as e:
                logger.warning(f'Could not copy protocol {p["path"]}: {e}')

        self._meta['recent_protocols'] = [
            {'name': pathlib.Path(p['bundle_name']).stem, 'modified': p['modified'].isoformat()}
            for p in protocols
        ]

    def _step_video_receipts(self, tmp, live: FolderSearch):
        """Video receipts: per recent recording, the manifests, a frames
        inventory, and the owning run's execution record -- enough for a
        bundle to prove delivered-vs-configured without shipping frames."""
        d = tmp / 'video_receipts'
        d.mkdir()
        if live.not_read is not None:
            self._write_not_read(d, 'No video receipts collected', live.not_read)
            return
        recordings = live.recordings[:RECENT_VIDEO_RECEIPT_COUNT]
        if not recordings:
            (d / 'none_found.txt').write_text(
                'No video recording folders found in capture directory.\n'
            )
            return
        meta_rows = []
        index_lines = [f'Most Recent {len(recordings)} Video Recording Folders\n{"=" * 40}\n']
        for i, rec in enumerate(recordings, 1):
            bundle = d / f'{i:02d}_{rec.name}'
            try:
                bundle.mkdir()
                inventory = video_recording_inventory(rec)
                (bundle / 'inventory.json').write_text(json.dumps(inventory, indent=2))
                for name in inventory['manifests']:
                    shutil.copy2(rec / name, bundle / name)
                record = find_execution_record(rec)
                if record is not None:
                    shutil.copy2(record, bundle / record.name)
                index_lines.append(_receipt_lines(i, rec, inventory, record))
                meta_rows.append(
                    {
                        'folder': rec.name,
                        'frame_count': inventory['frame_count'],
                        'manifest_count': len(inventory['manifests']),
                        'has_execution_record': record is not None,
                    }
                )
            except Exception as e:
                (d / f'{i:02d}_{rec.name}_ERROR.txt').write_text(f'Receipt failed: {e}\n')
                index_lines.append(
                    f'{i:2d}. {rec.name}\n    Path:      {rec}\n    Receipt failed: {e}\n'
                )
        (d / '_index.txt').write_text('\n'.join(index_lines))
        self._meta['video_receipts'] = meta_rows

    def _step_bandwidth(self, tmp, cb):
        d = tmp / 'bandwidth_test'
        d.mkdir()

        def bw_cb(pct, msg):
            cb(41 + int(pct * 0.07), f'Bandwidth: {msg}')

        bw = CameraBandwidthTest(self.scope)
        # A camera lost under the test's load is the case the test exists to
        # diagnose: its words go in the summary, and the report is saved.
        results = _hardware_reading(lambda: bw.run(progress_callback=bw_cb))
        if isinstance(results, _NotRead):
            with open(d / 'summary.txt', 'w', encoding='utf-8') as f:
                f.write('Camera Bandwidth Test\n' + '=' * 40 + '\n\n')
                f.write(f'Result: not run to its end; the camera said: {results.words}\n')
            return

        with open(d / 'results.json', 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, default=str)

        with open(d / 'summary.txt', 'w', encoding='utf-8') as f:
            f.write('Camera Bandwidth Test\n' + '=' * 40 + '\n\n')
            f.write(f'Resolution:      {results.get("resolution", "?")}\n')
            f.write(f'Pixel format:    {results.get("pixel_format", "?")}\n\n')
            f.write(f'Frames requested: {results["num_frames_requested"]}\n')
            f.write(f'Frames received:  {results["num_frames_received"]}\n')
            f.write(f'Frames failed:    {results["num_frames_failed"]}\n')
            for reason, count in sorted(results['failed_by_reason'].items()):
                f.write(f'  {reason}: {count}\n')
            f.write('\n')
            total_mb = results['total_bytes'] / (1024 * 1024)
            f.write(f'Total data:   {total_mb:.1f} MB\n')
            f.write(f'Elapsed:      {results["elapsed_seconds"]:.1f} s\n')
            f.write(f'Throughput:   {results["mb_per_second"]:.1f} MB/s\n')
            f.write(f'Actual FPS:   {results["fps_actual"]:.1f}\n\n')
            f.write(f'Result: {"PASS" if results["passed"] else "FAIL"}\n')
            if results['errors']:
                f.write(f'\nErrors ({len(results["errors"])}):\n')
                for err in results['errors']:
                    f.write(f'  - {err}\n')

    def _step_metadata(self, tmp, sn, report_type):
        """Write the bundle's ``report_metadata.json``; ``report_type`` is ``_create_zip``'s, ``'tsr'`` or ``'logs_only'``."""
        meta = {
            'report_type': report_type,
            'report_version': REPORT_VERSION,
            'generated_at': wall_time.now().isoformat(),
            'serial_number': sn,
            'lvp_version': self._get_lvp_version(),
            'generator': 'tech_support_report.py',
            'contents': sorted(d.name for d in tmp.iterdir() if d.is_dir()),
        }
        meta.update(self._meta)
        with open(tmp / 'report_metadata.json', 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2, default=str)

    # -- Helpers -------------------------------------------------------------

    def _write_log_delimiter(self):
        # The logging call IS the write to the main log: the root logger
        # owns the lumaviewpro.log file handler and this module's logger
        # propagates to it. A direct file append here was a second
        # writer that landed in whichever log file happened to have the
        # newest mtime -- usually the camera.log firehose, never
        # reliably the main log the marker is meant for.
        ts = wall_time.now().isoformat()
        logger.info(LOG_DELIMITER.format(timestamp=ts))

    def _get_lvp_version(self):
        from _lumascope.modules.path_utils import read_version

        version, build_timestamp = read_version()
        if version:
            return f'{version} ({build_timestamp})' if build_timestamp else version
        return 'Unknown'

    def _run_every_bundles_steps(self, tmp, cb, start, end):
        """The steps both bundles carry, the one place either names them; progress from ``start`` to ``end``.

        A step added to one entry point and not the other is missing from
        that bundle until someone reads one and asks: a logs-only bundle
        from the field once lacked the runtime census that way. The
        hardware-free diagnostics run first, so what they log is in the
        logs copied after them. A copy step raises: the data folder's copy
        is where a stored API key is blanked.
        """
        steps = (
            (lambda: self._run_hardware_free_steps(tmp), 'Recording runtime census...'),
            (lambda: self._step_data_folder(tmp), 'Copying data folder...'),
            (lambda: self._step_live_settings(tmp), 'Recording the live settings...'),
            (lambda: self._step_logs(tmp), 'Copying log files...'),
            (
                lambda: self._step_captures(tmp),
                'Collecting recent protocols and video recording receipts...',
            ),
        )
        for i, (step, words) in enumerate(steps):
            cb(start + (end - start) * i // len(steps), words)
            step()

    def _run_hardware_free_steps(self, tmp):
        """Diagnostics that touch no hardware -- run for EVERY bundle shape.

        The line that matters is hardware contact, not report size. A
        logs-only capture exists so support can ask for files without
        driving the stage or the camera; these steps drive neither
        of them, so withholding them buys nothing and costs the reader
        the record. This member is the single home for that class: add a
        hardware-free step HERE and both bundle shapes get it, rather
        than to one entry point and not the other. A copy every bundle
        carries (logs, data, protocols) goes in ``_run_every_bundles_steps``.

        A neighbor deliberately does NOT qualify: `_step_system_info`
        duplicates the launch banner already present in every log.

        Each step is guarded on its own: a raise out of either bundle path
        means no archive at all, so an unguarded diagnostic here could cost
        the user the very bundle it was added to enrich. A failure is recorded INTO the artifact,
        where support reads it.
        """
        for step, name in (
            (self._step_runtime_census, 'runtime_census'),
            (self._step_bring_up, 'bring_up'),
            (self._step_plugins, 'plugins'),
            (self._step_usb_census, 'usb_census'),
            (self._step_camera_usb_bindings, 'camera_usb_bindings'),
            (self._step_windows_drivers, 'windows_drivers'),
            (self._step_windows_update, 'windows_update'),
        ):
            try:
                step(tmp)
            except Exception as e:
                try:
                    (tmp / f'{name}_ERROR.txt').write_text(f'{name} failed: {e}\n')
                except OSError:
                    pass

    def _step_bring_up(self, tmp):
        """What bring-up found: each part and why it is not up, the substitutions, the settings set aside.

        The session's record.
        """
        record = self._session.bring_up_record
        body = dataclasses.asdict(record)
        for part in body['parts']:
            part['reason_words'] = REASON_PHRASES.get(part['reason']) if part['reason'] else None
        (tmp / 'bring_up.json').write_text(json.dumps(body, indent=2, default=str))

    def _step_plugins(self, tmp):
        """The loaded plugins, the ones that did not load and why, and their runtime errors."""
        health = self._session.plugin_health
        if health is None:
            body = {'plugins': None, 'why': 'no plugin registry on this host'}
        else:
            body = dataclasses.asdict(health)
        (tmp / 'plugins.json').write_text(json.dumps(body, indent=2, default=str))

    def generate_logs_only(
        self,
        callback: Callable[[int, str], None] | None = None,
        *,
        output_dir: str | pathlib.Path,
    ) -> pathlib.Path:
        """Quick zip of logs + data + recent protocols + video receipts.
        No hardware tests.

        For sending diagnostic files to support when the issue is log-only
        (e.g. post-incident log review) and running the full report would
        exercise hardware needlessly. Video receipts ride along because
        they are small (manifests + inventories, no pixel data) and a
        video complaint usually arrives through this quick bundle, not
        the full report. Returns the ZIP's path.

        Raises:
            PathRefusedError: ``'not_a_folder'``, a file is at
                ``output_dir`` or above it; refused before the zip starts.
            SupportReportNotSavedError: no ZIP was saved; chained from the
                failure, whose words it carries.
        """
        output_dir = folder_to_make(output_dir)
        cb = callback or (lambda pct, msg: None)
        try:
            with tempfile.TemporaryDirectory(prefix='lvp_logs_') as tmp:
                tmp = pathlib.Path(tmp)

                self._run_every_bundles_steps(tmp, cb, 5, 85)

                cb(85, 'Writing metadata...')
                # The serial the board stated at connect: asking the board now
                # is refused while a run or a control session holds the scope.
                sn = self.scope.diagnostics.motor_info.serial_number
                self._step_metadata(tmp, sn, 'logs_only')

                cb(95, 'Creating ZIP file...')
                zip_path = self._create_zip(
                    tmp,
                    sn,
                    output_dir,
                    report_type='logs_only',
                )
                cb(100, f'Done -- {zip_path.name}')
                return zip_path
        except Exception as e:
            raise SupportReportNotSavedError(SupportReportKind.LOGS_ZIP, e) from e

    def _create_zip(self, tmp, sn: str | None, output_dir, report_type='tsr'):
        output_dir = pathlib.Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        token, no_serial = _ZIP_NAMES[report_type]
        clean_sn = ''.join(c for c in sn if c.isalnum() or c in '-_') if sn is not None else ''
        ts = wall_time.now().strftime('%Y-%m-%d-%H%M%S')
        zip_path = output_dir / f'SN{clean_sn or no_serial}{token}{ts}.zip'

        with (
            written_whole(zip_path) as partial,
            zipfile.ZipFile(partial, 'w', zipfile.ZIP_DEFLATED) as zf,
        ):
            # Include a privacy notice describing what data is collected
            zf.writestr(
                'PRIVACY_NOTICE.txt',
                (
                    'LumaViewPro Tech Support Report\n'
                    '================================\n\n'
                    'This ZIP contains diagnostic information to help Etaluma\n'
                    'troubleshoot your microscope system. It includes:\n\n'
                    '  - OS version, CPU model, RAM, disk info\n'
                    '  - Connected USB devices and display configuration\n'
                    '  - LumaViewPro settings, logs, and firmware versions\n'
                    '  - Power/sleep configuration\n\n'
                    'Please review the contents before sharing. Remove any\n'
                    'files you are not comfortable sending.\n\n'
                    f'Contact: {SUPPORT_ADDRESS}\n'
                ),
            )
            for fp in sorted(tmp.rglob('*')):
                if fp.is_file():
                    zf.write(fp, fp.relative_to(tmp))

        logger.info(f'Report saved: {zip_path}')
        return zip_path
