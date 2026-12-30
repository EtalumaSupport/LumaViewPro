# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Application environment initialization -- paths, version, platform detection."""

import datetime
import logging
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import typing
from dataclasses import dataclass

from _lumascope.modules import wall_time

if typing.TYPE_CHECKING:
    from _lumascope.modules.lvp_lock import InstanceLock

_logger = logging.getLogger('LVP.app_environment')


@dataclass
class AppEnvironment:
    """Immutable snapshot of application environment determined at startup."""

    installation_path: str
    version: str
    build_timestamp: str
    windows_machine: bool
    num_cores: int


def init_environment() -> AppEnvironment:
    """Determine paths, version, and platform, and set the process's environment. Called once at startup.

    Returns an AppEnvironment with all resolved values.
    """
    # matplotlib searches the system's fonts when it first builds its font
    # manager. LumaViewPro chooses no font, so every figure draws in
    # matplotlib's own DejaVu Sans whatever the system holds, and the search
    # is a scan of every installed font: an installed build, whose
    # matplotlib cache folder is deleted at exit, scanned them at every
    # launch. Set before anything imports matplotlib's font manager.
    os.environ['MPL_IGNORE_SYSTEM_FONTS'] = '1'

    windows_machine = os.name == 'nt'

    from _lumascope.modules.path_utils import get_source_root, read_version

    version, build_timestamp = read_version()

    # The data root is path_utils'; an installed build's is seeded by the
    # program's logging start, which runs before this.
    installation_path = str(get_source_root())

    num_cores = os.cpu_count()

    return AppEnvironment(
        installation_path=installation_path,
        version=version,
        build_timestamp=build_timestamp,
        windows_machine=windows_machine,
        num_cores=num_cores,
    )


# Kivy reads these at its import, before any LumaViewPro setting exists: a
# level set on Kivy's logger after the import does not hold, since the
# import sets it from the user's ~/.kivy/config.ini.
KIVY_ENVIRONMENT: dict[str, str] = {
    # Its parser exits on an argument it does not know, and a packaged
    # build's bootloader shows nothing for that exit; LumaViewPro reads its
    # own flags before Kivy loads.
    'KIVY_NO_ARGS': '1',
    # LumaViewPro's log files hold Kivy's records; Kivy writes no console
    # or ~/.kivy/logs copy of its own.
    'KIVY_NO_CONSOLELOG': '1',
    'KIVY_NO_FILELOG': '1',
    # Kivy's warnings and errors reach the bundle and its INFO startup block
    # does not, whatever a PC's config.ini says.
    'KCFG_KIVY_LOG_LEVEL': 'warning',
}


def set_kivy_environment() -> None:
    """Set Kivy's environment, before the process's first Kivy import.

    Assigned, not defaulted, so a value left in a shell cannot change
    what Kivy does on one PC.
    """
    os.environ.update(KIVY_ENVIRONMENT)


def close_launch_splash() -> None:
    """Close the splash an installed build shows while it starts; nothing on a source run.

    PyInstaller's bootloader shows it before Python runs, above every other
    window, and only the program takes it down: each GUI's launcher calls
    this before it shows a window or a box.
    """
    from _lumascope.lib.build_files import frozen

    if not frozen():
        return
    # Provided by the bootloader, so it exists in a frozen build alone.
    import pyi_splash  # type: ignore

    pyi_splash.close()


def take_sim_launch_value(argv: list[str], flag: str, *, simulate: bool) -> str | None:
    """The value of the simulator launch flag ``--<flag>=<value>``, or None
    when it is not given.

    Every ``--<flag>=`` argument is removed from ``argv`` first, refused or
    not, because Kivy exits on a flag it does not know.

    Raises:
        ValueError: the flag is given more than once, or without ``--simulate``.
    """
    prefix = f'--{flag}='
    given = [arg for arg in argv if arg.startswith(prefix)]
    for arg in given:
        argv.remove(arg)
    if not given:
        return None
    if len(given) > 1:
        raise ValueError(f'give --{flag} once')
    if not simulate:
        raise ValueError(f'--{flag} needs --simulate')
    return given[0][len(prefix) :]


# What the banner and the support report state for the IDS SDK's version
# when the binding imports with no ids_peak distribution behind it.
IDS_VERSION_UNKNOWN = 'version unknown (no ids_peak distribution)'


def restart_command(launch_argv: list[str]) -> list[str]:
    """The command that starts this program again with the arguments it was launched with.

    Args:
        launch_argv: ``sys.argv`` as the launch gave it, before any flag was
            taken from it, so a simulated launch starts again simulated.
    """
    from _lumascope.lib.build_files import frozen

    # A frozen build's argv[0] is its executable, which sys.executable names.
    arguments = launch_argv[1:] if frozen() else launch_argv
    return [sys.executable, *arguments]


def start_again(instance_lock: 'InstanceLock', launch_argv: list[str]) -> subprocess.Popen:
    """Give the instance lock back and start this program again, once its window has closed.

    The new process takes the lock as it starts, so it is given back first;
    a scope's take still held means the close did not end, and the new
    process would refuse to start as a second copy.

    Returns:
        subprocess.Popen: The program started again, left running when this
            process exits.

    Raises:
        RuntimeError: this process still holds a take of the lock.
        OSError: the program could not be started.
    """
    from _lumascope.lib.build_files import frozen
    from _lumascope.modules import lvp_lock

    instance_lock.close()
    if lvp_lock.held_by_this_process():
        raise RuntimeError(
            'LumaViewPro did not start again: its scope still holds the instance lock'
        )
    environment = dict(os.environ)
    if frozen():
        # PyInstaller's way to start a frozen program as an independent copy
        # of itself: without it the new bootloader reads the variables this
        # one set and takes the new process for this one's subprocess.
        environment['PYINSTALLER_RESET_ENVIRONMENT'] = '1'
    command = restart_command(launch_argv)
    _logger.info(f'[LVP Main  ] starting again: {command}')
    return subprocess.Popen(command, env=environment)


def camera_sdk_probe() -> list[str]:
    """Describe the camera-SDK Python bindings by IMPORTING their drivers.

    A metadata read would say a binding is installed and nothing of whether
    it loads; probing by import answers the only question the driver layer
    cares about (can this SDK be used?) and carries the exact failure reason
    when it cannot. Each version is its driver module's one reader
    (``pylon_versions``, ``ids_peak_version``).

    Returns:
        Human-readable one-line descriptions, one per SDK, suitable for
        the startup banner and support bundles.
    """
    lines = []

    try:
        from _lumascope.drivers.pyloncamera import pylon_versions
    except Exception as e:
        lines.append(f'pypylon: not importable ({type(e).__name__}: {e})')
    else:
        versions = pylon_versions()
        lines.append(
            f'pypylon binding: {versions["pypylon_version"]} / Pylon SDK: {versions["version"]}'
        )

    try:
        from _lumascope.drivers.idscamera import ids_peak_version
    except Exception as e:
        lines.append(f'ids_peak: not importable ({type(e).__name__}: {e})')
    else:
        lines.append(f'ids_peak: {ids_peak_version() or IDS_VERSION_UNKNOWN}')

    lines.extend(_CAMERA_SDK_PRELOAD_REPORT)
    return lines


_CAMERA_SDK_PRELOAD_REPORT: list[str] = []


# C-runtime DLL families the censuses report, as bare stems so a version
# bump (msvcp140 -> msvcp150) cannot silently drop a family from view.
# A runtime that ships but is missing from this tuple is invisible in the
# exact report that exists to find shadowing, so the list is deliberately
# wider than the set the app ships today: vcomp140 (OpenMP) and the
# legacy msvcr* both shadow the same way msvcp does.
#
# api-ms-win-crt-* is deliberately EXCLUDED: ~40 OS-provided stubs that
# resolve from System32 on every process and never shadow, so listing
# them buries the entries that carry information.
C_RUNTIME_DLL_FAMILIES = (
    'concrt',
    'msvcp',
    'msvcr',
    'ucrtbase',
    'vcomp',
    'vcruntime',
)

# Camera-stack modules worth reporting alongside the C runtimes -- the
# SDKs whose native loads are what a shadowed runtime actually breaks.
_CAMERA_STACK_FAMILIES = (
    'gcbase',
    'genapi',
    'ids_',
    'log4cpp',
    'mathparser',
    'nodemapdata',
    'pylon',
    'python3',
    'tbb',
    'xmlparser',
)


def crt_dll_pattern() -> re.Pattern:
    """Filename matcher for C-runtime DLLs, version-agnostic.

    Matches the bare family plus any version/hash suffix, so both
    ``MSVCP140.dll`` and numpy's ``msvcp140-<hash>.dll`` are caught.
    """
    families = '|'.join(C_RUNTIME_DLL_FAMILIES)
    return re.compile(rf'^({families})[a-z0-9_\-]*\.dll$', re.IGNORECASE)


def loaded_module_census() -> list[str]:
    """Full paths of process-resident DLLs relevant to the camera stacks.

    The paths answer the question no log line otherwise can: WHICH copy of
    a DLL won the loader's search -- an app-local file beside the exe
    shadows System32 for the whole process, so two machines with identical
    installs can load different runtimes.
    """
    if os.name != 'nt':
        return []
    import ctypes
    from ctypes import wintypes

    psapi = ctypes.WinDLL('psapi')
    kernel32 = ctypes.WinDLL('kernel32')
    # Without declared argtypes, ctypes passes integer arguments as 32-bit
    # C ints -- an HMODULE is a 64-bit pointer, so any module mapped above
    # 4 GiB got a truncated handle, GetModuleFileNameExW failed on it, and
    # the module silently vanished from the census. ASLR routinely maps
    # DLLs that high, so the census could read as clean while missing the
    # very modules it exists to report.
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.EnumProcessModulesEx.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.HMODULE),
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.DWORD,
    ]
    psapi.EnumProcessModulesEx.restype = wintypes.BOOL
    psapi.GetModuleFileNameExW.argtypes = [
        wintypes.HANDLE,
        wintypes.HMODULE,
        wintypes.LPWSTR,
        wintypes.DWORD,
    ]
    psapi.GetModuleFileNameExW.restype = wintypes.DWORD

    process = kernel32.GetCurrentProcess()
    needed = wintypes.DWORD()
    module_handles = (wintypes.HMODULE * 2048)()
    ok = psapi.EnumProcessModulesEx(
        process, module_handles, ctypes.sizeof(module_handles), ctypes.byref(needed), 0x03
    )
    if not ok:
        return ['<module census unavailable>']
    count = min(needed.value // ctypes.sizeof(wintypes.HMODULE), len(module_handles))
    interesting = re.compile(
        '|'.join(_CAMERA_STACK_FAMILIES + C_RUNTIME_DLL_FAMILIES),
        re.IGNORECASE,
    )
    paths = []
    buffer = ctypes.create_unicode_buffer(1024)
    for handle in module_handles[:count]:
        if psapi.GetModuleFileNameExW(process, handle, buffer, len(buffer)) and interesting.search(
            os.path.basename(buffer.value)
        ):
            paths.append(buffer.value)
    return paths


INSTALLER_LOG_PATTERN = 'LumaViewPro*.log'
_MAX_CAPTURED_INSTALLER_LOGS = 10

# Each startup's captures land in their own folder under ``install/``, named
# for the capture's time; the newest three are kept, so the logs of the last
# three installs travel in a support bundle and older ones do not.
INSTALL_CAPTURES_KEPT = 3
_CAPTURE_FOLDER_FORMAT = '%Y-%m-%d-%H%M%S'

# MSI writes its verbose log as UTF-16, so every character costs two bytes
# for no added information -- a single install log runs ~6 MB where the
# same text is ~3 MB. These land in the user's Documents folder and stay
# there, so the copy transcodes to UTF-8 rather than storing the wide
# form. Byte-order marks, little- and big-endian.
_UTF16_BOMS = (b'\xff\xfe', b'\xfe\xff')


def _transcode_utf16_to_utf8(source: pathlib.Path, target: pathlib.Path) -> bool:
    """Write ``source`` to ``target`` as UTF-8 when it is UTF-16.

    Returns True when the transcode happened. A file that is not UTF-16,
    or that will not decode as the BOM claims, returns False so the
    caller copies the bytes verbatim -- a log that cannot be transcoded
    is still evidence, and halving its size is never worth losing it.
    """
    try:
        raw = source.read_bytes()
    except OSError:
        return False
    if raw[:2] not in _UTF16_BOMS:
        return False
    try:
        # 'utf-16' reads the BOM to pick the endianness and drops it.
        text = raw.decode('utf-16')
    except (UnicodeDecodeError, ValueError):
        return False
    target.write_bytes(text.encode('utf-8'))
    # Carry the source's timestamps across: the recapture check below
    # compares mtime, which is the only field that survives a transcode.
    shutil.copystat(source, target)
    return True


def capture_installer_logs(
    log_dir: str | pathlib.Path,
    *,
    temp_dir: str | pathlib.Path | None = None,
    max_files: int = _MAX_CAPTURED_INSTALLER_LOGS,
) -> list[str]:
    """Move the Windows installer's own logs into the application log folder.

    The installer writes to the user TEMP directory, so a support bundle
    never carries them: an install that silently failed to replace a
    binary is then indistinguishable from an application defect. Windows
    also sweeps TEMP on its own schedule, so the capture happens at every
    startup rather than on request.

    Each log is captured once: once its copy is complete the TEMP original
    is deleted, so a later start, or the next version's fresh data folder,
    never collects it again. A log that cannot be deleted (an install still
    writing it) stays, is named in a warning, and is taken at a later start.

    Only an installed build captures, and it asks the process's runtime
    itself rather than taking a caller's word. The logs describe installs,
    and any other run logs into the folder it was launched from: capturing
    there would take an install's log away from the installed build's
    folder.

    MSI's verbose log is UTF-16; it is transcoded to UTF-8 on the way in
    (see ``_transcode_utf16_to_utf8``), which halves what the user's
    Documents folder carries and loses nothing.

    Each start's captures go into their own folder,
    ``install/<YYYY-MM-DD-HHMMSS>/``, and only the newest
    ``INSTALL_CAPTURES_KEPT`` folders are kept. A capture is grouped by the
    start that took it, never by the logs' names: the elevated step's log
    carries its own time, so names would split one install in two.

    Args:
        log_dir: Application log folder; logs land in a capture folder under
            its ``install`` subfolder.
        temp_dir: Directory to scan. Defaults to the system temp folder.
        max_files: Newest-first cap, so a long-lived TEMP cannot turn
            startup into a large copy.

    Returns:
        Names copied by THIS call. A log still in TEMP that was already
        captured is recognized by modification time and only deleted; one
        that grew since (an install still writing when the app started) is
        recaptured. Timestamp rather than size, because a transcoded copy
        is never the size of its source -- and a same-size content change
        would slip past a size comparison anyway.
    """
    from _lumascope.modules import path_utils

    copied: list[str] = []
    if path_utils.app_runtime() != path_utils.AppRuntime.INSTALLED:
        return copied
    source_dir = (
        pathlib.Path(temp_dir) if temp_dir is not None else pathlib.Path(tempfile.gettempdir())
    )
    install_dir = pathlib.Path(log_dir) / 'install'
    _fold_flat_captures(install_dir)
    try:
        candidates = [path for path in source_dir.glob(INSTALLER_LOG_PATTERN) if path.is_file()]
    except OSError as e:
        _logger.warning(f'Could not scan {source_dir} for installer logs: {e}')
        return copied

    # A log captured before and still in TEMP -- it grew, or Windows would
    # not let it be deleted -- belongs to the install it was first taken
    # with, so it is recaptured into that folder; every other log goes into
    # this capture's own folder.
    captured_before = {
        path.name: path for folder in _capture_folders(install_dir) for path in folder.iterdir()
    }
    this_capture = install_dir / wall_time.now().strftime(_CAPTURE_FOLDER_FORMAT)
    candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    for source in candidates[:max_files]:
        target = captured_before.get(source.name, this_capture / source.name)
        try:
            if not (target.exists() and target.stat().st_mtime_ns == source.stat().st_mtime_ns):
                target.parent.mkdir(parents=True, exist_ok=True)
                if not _transcode_utf16_to_utf8(source, target):
                    shutil.copy2(source, target)
                copied.append(source.name)
        except OSError as e:
            _logger.warning(f'Could not capture installer log {source.name}: {e}')
            continue
        try:
            source.unlink()
        except OSError as e:
            _logger.warning(f'Installer log {source.name} captured but left in {source_dir}: {e}')

    if copied:
        _logger.info(f'Captured {len(copied)} installer log(s) into {install_dir}')
    for old in _capture_folders(install_dir)[:-INSTALL_CAPTURES_KEPT]:
        shutil.rmtree(old)
        _logger.info(
            f'Removed the installer logs of {old.name}: '
            f'only the last {INSTALL_CAPTURES_KEPT} are kept'
        )
    return copied


def _capture_folders(install_dir: pathlib.Path) -> list[pathlib.Path]:
    """The capture folders under ``install_dir``, oldest first.

    A folder's name is its capture's time, so the names sort in time order.
    """
    if not install_dir.is_dir():
        return []
    folders = []
    for path in install_dir.iterdir():
        try:
            datetime.datetime.strptime(path.name, _CAPTURE_FOLDER_FORMAT)
        except ValueError:
            continue
        if path.is_dir():
            folders.append(path)
    return sorted(folders, key=lambda path: path.name)


def _fold_flat_captures(install_dir: pathlib.Path) -> None:
    """Move logs captured before capture folders existed into one of their own.

    Earlier versions captured every install's logs straight into
    ``install/``; they are moved into a folder stamped with the newest of
    them, so they are counted, and in time removed, like any other capture.
    """
    if not install_dir.is_dir():
        return
    flat = [path for path in install_dir.iterdir() if path.is_file()]
    if not flat:
        return
    newest = max(path.stat().st_mtime_ns for path in flat)
    folder = install_dir / wall_time.local_time(newest).strftime(_CAPTURE_FOLDER_FORMAT)
    folder.mkdir(exist_ok=True)
    for path in flat:
        path.replace(folder / path.name)


def preload_camera_sdks() -> None:
    """Import the IDS camera stack while the process is still nearly empty.

    The IDS image-processing library initializes cleanly in a bare process
    (on-machine loader probes passed in every import order and environment
    variant) but its DLL initialization routine fails once the
    application's full DLL population -- pylon, Kivy/SDL, numpy, cv2 -- is
    resident. Importing the stack here, before any of those load, gives it
    the process state it is known to survive. ids_peak_ipl goes first: its
    package __init__ registers the DLL directory the core binding and the
    extension bridge resolve against.

    Failures are recorded per stage with a resident-module census so a
    support bundle names the failing stage without another on-site
    round-trip; camera_sdk_probe() folds the report into the startup
    banner. Machines without the IDS wheels (dev Macs, sim boxes) record
    nothing -- the probe's own line already reports absence.

    Runs once a process: an installed Qt window's runtime hook calls it
    before its launcher does, and the report describes the first call's
    process, the one that was nearly empty.
    """
    if _CAMERA_SDK_PRELOAD_REPORT:
        return
    stages = (
        ('ids_peak_ipl', 'import ids_peak_ipl'),
        ('ids_peak', 'from ids_peak import ids_peak'),
        ('ids_peak_ipl_extension', 'from ids_peak import ids_peak_ipl_extension'),
    )
    for name, statement in stages:
        try:
            if name == 'ids_peak_ipl':
                import ids_peak_ipl  # noqa: F401
            elif name == 'ids_peak':
                from ids_peak import ids_peak  # noqa: F401
            else:
                from ids_peak import ids_peak_ipl_extension  # noqa: F401
        except ModuleNotFoundError:
            return
        except Exception as e:
            _CAMERA_SDK_PRELOAD_REPORT.append(
                f'ids preload FAILED at {name} ({statement}): {type(e).__name__}: {e}'
            )
            for path in loaded_module_census():
                _CAMERA_SDK_PRELOAD_REPORT.append(f'  resident: {path}')
            return
    _CAMERA_SDK_PRELOAD_REPORT.append('ids preload: all stages imported in clean process state')
