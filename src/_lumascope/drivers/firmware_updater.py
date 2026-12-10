# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""
Firmware updater for RP2040-based Etaluma boards.

Handles the complete firmware update cycle for field-deployed instruments:
  1. Verify current firmware version
  2. Back up all config files (a file session, `board_files`)
  3. Send FWUPDATE command -> board enters BOOTSEL/UF2 mode
  4. Detect RPI-RP2 USB mass storage drive
  5. Copy UF2 file -> board auto-flashes and reboots
  6. Wait for serial port to reappear
  7. Verify new firmware version
  8. Restore config files if needed (a file session, each write hashed on the board)
  9. Run post-update health check

Designed for RELIABILITY over speed. These instruments are deployed
worldwide -- a bricked unit requires expensive shipping for repair.

Usage::

    from _lumascope.drivers.firmware_updater import update_firmware, BoardType

    result = update_firmware(
        board_type=BoardType.MOTOR,
        uf2_path=Path('motor_firmware_v2.1.0.uf2'),
        backup_dir=Path('firmware_backups') / time.strftime('%Y%m%d_%H%M%S'),
        progress_callback=my_progress_fn,
    )
    if result.success:
        print(f"Updated to {result.new_version}")

Safety invariants:
  - Config backup MUST succeed before any destructive action
  - UF2 write is atomic (RP2040 bootloader handles it)
  - Only one board updated at a time (both appear as 'RPI-RP2')
  - Configs verified via SHA256 after write
"""

import hashlib
import json
import logging
import platform
import re
import shutil
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from collections.abc import Callable
from typing import ClassVar

import serial
import serial.tools.list_ports as list_ports

from _lumascope.lib.lumascope_error import Fault, RefusalCause
from _lumascope.drivers.board_files import BoardFiles, firmware_stated
from _lumascope.drivers.exceptions import BoardNoReplyError, BoardPortFailedError, HardwareError
from _lumascope.drivers.serial_backend import (
    EL0940_LED_USB_ID,
    EL0940_MOTOR_USB_ID,
    PYSERIAL,
    SerialBackend,
)
from _lumascope.drivers.serialboard import SerialBoard

# Under LVP, never ``__name__``: a session's logging hangs the bundle on
# LumaViewPro's own logger, LVP, so a logger named for this
# module would write nowhere a support bundle collects.
logger = logging.getLogger('LVP.firmware_updater')

# ---------------------------------------------------------------------------
# Enums and data classes
# ---------------------------------------------------------------------------


class BoardType(Enum):
    LED = 'led'
    MOTOR = 'motor'


class UpdateStage(Enum):
    """Stages reported to the progress callback."""

    PREFLIGHT = 'preflight'
    CHECKING_VERSION = 'checking_version'
    BACKING_UP_CONFIG = 'backing_up_config'
    SENDING_FWUPDATE = 'sending_fwupdate'
    WAITING_BOOTSEL = 'waiting_bootsel'
    COPYING_UF2 = 'copying_uf2'
    WAITING_REBOOT = 'waiting_reboot'
    VERIFYING_VERSION = 'verifying_version'
    RESTORING_CONFIG = 'restoring_config'
    POST_UPDATE_TEST = 'post_update_test'
    COMPLETE = 'complete'
    FAILED = 'failed'


class _UpdateError(Fault, Exception):
    """Firmware update failure with stage and recoverability info."""

    causes: ClassVar[dict[str, RefusalCause | None]] = {'update_failed': None}
    title = 'Firmware Update Failed'
    person_words = (
        'The firmware update did not complete. Keep the microscope connected and '
        'powered, and send a support report.'
    )

    def __init__(self, message: str, stage: UpdateStage, recoverable: bool = True):
        super().__init__(message)
        self.stage = stage
        self.recoverable = recoverable


@dataclass
class BoardConfig:
    board_type: BoardType
    vid: int
    pid: int
    label: str
    line_ending: bytes
    config_files: list[str]
    uf2_prefix: str

    # True if RP2040 has direct USB (BOOTSEL accessible via software).
    # False for LED boards where RP2040 connects via UART through a USB
    # hub chip -- BOOTSEL mode is not accessible, so UF2 flashing requires
    # physical BOOTSEL button or SWD.
    has_direct_usb: bool = True

    # Timeouts -- LED goes through USB hub, may be slower
    bootsel_timeout: float = 30.0
    serial_reappear_timeout: float = 30.0


@dataclass
class UpdateResult:
    success: bool
    board_type: BoardType
    old_version: str | None = None
    new_version: str | None = None
    config_backup_path: Path | None = None
    error_message: str | None = None
    error_stage: UpdateStage | None = None
    warnings: list[str] = field(default_factory=list)


# Progress callback: (stage, human-readable message, progress 0.0-1.0)
ProgressCallback = Callable[[UpdateStage, str, float], None]

# ---------------------------------------------------------------------------
# Board configurations
# ---------------------------------------------------------------------------

BOARD_CONFIGS = {
    BoardType.LED: BoardConfig(
        board_type=BoardType.LED,
        vid=EL0940_LED_USB_ID[0],
        pid=EL0940_LED_USB_ID[1],
        label='LED',
        line_ending=b'\r\n',
        config_files=['cal.json'],
        uf2_prefix='led_firmware',
        has_direct_usb=False,  # UART via USB hub -- no BOOTSEL access
        bootsel_timeout=45.0,
        serial_reappear_timeout=45.0,
    ),
    BoardType.MOTOR: BoardConfig(
        board_type=BoardType.MOTOR,
        vid=EL0940_MOTOR_USB_ID[0],
        pid=EL0940_MOTOR_USB_ID[1],
        label='Motor',
        line_ending=b'\n',
        config_files=[
            'motorconfig.json',
            'xymotorconfig.ini',
            'ztmotorconfig.ini',
            'ztmotorconfig2.ini',
            'ztmotorconfig3.ini',
        ],
        uf2_prefix='motor_firmware',
        bootsel_timeout=30.0,
        serial_reappear_timeout=30.0,
    ),
}

# ---------------------------------------------------------------------------
# Timing constants -- conservative for field reliability
# ---------------------------------------------------------------------------

BOOTSEL_POLL_INTERVAL = 1.0  # Poll interval for drive detection
SERIAL_POLL_INTERVAL = 1.0  # Poll interval for port detection
POST_UF2_SETTLE_TIME = 3.0  # Wait after UF2 copy for drive to disappear
DRIVE_DISAPPEAR_TIMEOUT = 15.0  # Max wait for BOOTSEL drive to vanish
POST_REBOOT_SETTLE_TIME = 5.0  # Wait after port reappears before opening
SERIAL_OPEN_RETRIES = 3  # Attempts to open serial port after reboot


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _report_progress(callback, stage, message, progress):
    """Safely invoke progress callback."""
    if callback is not None:
        try:
            callback(stage, message, progress)
        except Exception as e:
            logger.error(f'Progress callback error ({callback!r}): {e}')


def _find_serial_port(vid, pid):
    """Find serial port by USB VID/PID. Returns port device string or None."""
    for port in list_ports.comports():
        if port.vid == vid and port.pid == pid:
            return port.device
    return None


def _create_board(config, backend: SerialBackend, port=None, timeout=2.0):
    """Create a connected SerialBoard for the given board config.

    Uses SerialBoard's production connect logic: drain stale data,
    firmware recovery (Ctrl-C/B/D), version detection.

    Args:
        config: BoardConfig for this board type.
        backend: Where the port comes from.
        port: Explicit serial port path. If None, searches by VID/PID.
        timeout: Serial read/write timeout.

    Returns:
        Connected SerialBoard instance.

    Raises:
        _UpdateError if board cannot be found or connected.
    """
    board = SerialBoard(
        vid=config.vid,
        pid=config.pid,
        label=f'[FW-{config.label}]',
        timeout=timeout,
        write_timeout=timeout,
        port=port,
        backend=backend,
    )

    if not board.found:
        raise _UpdateError(
            f'{config.label} board not found. Check USB cable and power.',
            stage=UpdateStage.CHECKING_VERSION,
        )

    board.connect()

    if board.driver is None:
        raise _UpdateError(
            f'Cannot open serial port for {config.label} board. '
            f'Close any other applications using the port (Thonny, etc).',
            stage=UpdateStage.CHECKING_VERSION,
        )

    return board


def _let_go(board) -> str:
    """Disconnect ``board`` for a file session on its port, which opens the
    port itself; the port's name to open it with, read before the
    disconnect clears the name."""
    port = board.port
    board.disconnect()
    return port


def _parse_uf2_version(uf2_path):
    """Extract version from UF2 filename.

    Examples:
        led_firmware_v2.1.0.uf2  -> '2.1.0'
        motor_firmware_2026-03-09.uf2 -> '2026-03-09'
    """
    stem = uf2_path.stem
    # Semantic version
    m = re.search(r'v?(\d+\.\d+\.\d+)', stem)
    if m:
        return m.group(1)
    # Date version
    m = re.search(r'(\d{4}-\d{2}-\d{2})', stem)
    if m:
        return m.group(1)
    return stem


# ---------------------------------------------------------------------------
# BOOTSEL drive detection (cross-platform)
# ---------------------------------------------------------------------------


def _detect_bootsel_drive():
    """Detect RPI-RP2 BOOTSEL USB mass storage drive.

    Returns mount point Path, or None if not found.
    """
    system = platform.system()
    if system == 'Darwin':
        return _detect_bootsel_macos()
    elif system == 'Windows':
        return _detect_bootsel_windows()
    elif system == 'Linux':
        return _detect_bootsel_linux()
    else:
        logger.warning(f'Unsupported platform for BOOTSEL detection: {system}')
        return None


def _detect_bootsel_macos():
    """macOS: check /Volumes/RPI-RP2."""
    rpi_path = Path('/Volumes/RPI-RP2')
    if rpi_path.is_dir():
        # Verify it's a real RP2040 BOOTSEL by checking for INFO_UF2.TXT
        info_file = rpi_path / 'INFO_UF2.TXT'
        if info_file.exists():
            logger.info(f'BOOTSEL drive found: {rpi_path}')
            return rpi_path
    return None


def _detect_bootsel_windows():
    """Windows: scan drive letters for volume label 'RPI-RP2'."""
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        buf = ctypes.create_unicode_buffer(256)
        for letter in 'DEFGHIJKLMNOPQRSTUVWXYZ':
            drive = f'{letter}:\\'
            result = kernel32.GetVolumeInformationW(drive, buf, 256, None, None, None, None, 0)
            if result and buf.value == 'RPI-RP2':
                drive_path = Path(drive)
                info_file = drive_path / 'INFO_UF2.TXT'
                if info_file.exists():
                    logger.info(f'BOOTSEL drive found: {drive_path}')
                    return drive_path
    except OSError as e:
        logger.warning(f'Windows BOOTSEL detection error: {e}')
    return None


def _detect_bootsel_linux():
    """Linux: check common mount points for RPI-RP2."""
    import os

    candidates = [
        Path(f'/media/{os.getenv("USER", "")}/RPI-RP2'),
        Path('/media/RPI-RP2'),
        Path('/mnt/RPI-RP2'),
        Path('/run/media/' + os.getenv('USER', '') + '/RPI-RP2'),
    ]
    for path in candidates:
        if path.is_dir():
            info_file = path / 'INFO_UF2.TXT'
            if info_file.exists():
                logger.info(f'BOOTSEL drive found: {path}')
                return path
    return None


def _wait_for_bootsel_drive(timeout=30.0):
    """Poll for BOOTSEL drive to appear. Returns mount path or None."""
    logger.info(f'Waiting for BOOTSEL drive (timeout={timeout}s)...')
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        drive = _detect_bootsel_drive()
        if drive is not None:
            return drive
        time.sleep(BOOTSEL_POLL_INTERVAL)
    logger.error(f'BOOTSEL drive not found within {timeout}s')
    return None


def _wait_for_drive_disappear(drive_path, timeout=DRIVE_DISAPPEAR_TIMEOUT):
    """Wait for BOOTSEL drive to disappear (indicates UF2 was accepted)."""
    logger.info('Waiting for BOOTSEL drive to disappear...')
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not drive_path.is_dir():
            logger.info('BOOTSEL drive disappeared -- UF2 accepted')
            return True
        time.sleep(0.5)
    logger.warning('BOOTSEL drive still present after timeout')
    return False


def _find_picotool():
    """Find picotool executable on the system.

    Returns the path to picotool if found, or None.
    Checks common install locations: PATH, Homebrew, user-specified.
    """
    import subprocess

    # Check PATH first
    for name in ['picotool', 'picotool.exe']:
        try:
            result = subprocess.run([name, 'version'], capture_output=True, timeout=5)
            if result.returncode == 0:
                logger.info(f'Found picotool in PATH: {name}')
                return name
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    # Check common Homebrew location (macOS)
    homebrew_path = Path('/opt/homebrew/bin/picotool')
    if homebrew_path.exists():
        logger.info(f'Found picotool at {homebrew_path}')
        return str(homebrew_path)

    return None


def _flash_uf2_picotool(uf2_path, picotool_path=None, reboot=True):
    """Flash UF2 file using picotool (direct USB, no mass storage mount needed).

    This is more robust than the mass storage copy method because it uses
    libusb to communicate directly with the RP2040 BOOTSEL bootloader,
    bypassing OS auto-mount issues.

    Args:
        uf2_path: Path to UF2 file to flash.
        picotool_path: Path to picotool binary. Auto-detected if None.
        reboot: If True, reboot into application mode after flashing.

    Returns True on success, False on failure.
    """
    import subprocess

    if picotool_path is None:
        picotool_path = _find_picotool()
    if picotool_path is None:
        logger.warning('picotool not found -- cannot use direct USB flash')
        return False

    try:
        # Flash the UF2
        logger.info(f'Flashing {uf2_path} via picotool...')
        result = subprocess.run(
            [picotool_path, 'load', str(uf2_path)], capture_output=True, text=True, timeout=60
        )

        if result.returncode != 0:
            logger.error(f'picotool load failed: {result.stderr}')
            return False
        logger.info(f'picotool flash complete: {result.stdout.strip()[-100:]}')

        # Reboot into application mode
        if reboot:
            time.sleep(1.0)
            result = subprocess.run(
                [picotool_path, 'reboot'], capture_output=True, text=True, timeout=10
            )
            if result.returncode != 0:
                logger.warning(f'picotool reboot failed: {result.stderr}')
                # Not fatal -- board may have auto-rebooted
            else:
                logger.info('picotool reboot: board entering application mode')

        return True

    except subprocess.TimeoutExpired:
        logger.error('picotool command timed out')
        return False
    except Exception as e:
        logger.error(f'picotool error: {e}')
        return False


def _wait_for_serial_port(vid, pid, timeout=30.0):
    """Wait for serial port with given VID/PID to appear. Returns port or None."""
    logger.info(f'Waiting for serial port VID=0x{vid:04X} PID=0x{pid:04X} (timeout={timeout}s)...')
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        port = _find_serial_port(vid, pid)
        if port is not None:
            logger.info(f'Serial port found: {port}')
            return port
        time.sleep(SERIAL_POLL_INTERVAL)
    logger.error(f'Serial port not found within {timeout}s')
    return None


# ---------------------------------------------------------------------------
# FWUPDATE command
# ---------------------------------------------------------------------------


def _send_fwupdate_command(board, board_config, backend: SerialBackend):
    """Reboot board into BOOTSEL/UF2 mode.

    Tries FWUPDATE command first (v3.0.4+ firmware). If the firmware
    doesn't recognize FWUPDATE (old/legacy firmware), falls back to
    a file session that runs ``machine.bootloader()`` directly, opened
    through ``backend``, the one ``board`` was built on.

    After this call, the board is disconnected (rebooting into BOOTSEL),
    whether it succeeded or raised.

    Raises _UpdateError if neither method succeeds.
    """
    try:
        # Try FWUPDATE command first (v3.0.4+ firmware)
        logger.info(f'Sending FWUPDATE to {board_config.label} board')
        try:
            resp = board.exchange_command('FWUPDATE', timeout=3.0)
        except (BoardNoReplyError, BoardPortFailedError):
            # No response, or the port dropping as the board re-enumerates:
            # the board may have already rebooted (expected)
            logger.info('No response from FWUPDATE -- board may have rebooted')
        else:
            text = str(resp)
            if text.strip():
                logger.info(f'FWUPDATE response: {text.strip()[:200]}')

            # If we got "not recognized" or "not found", FWUPDATE isn't
            # supported -- fall back to machine.bootloader() in a file session
            if 'not recognized' in text.lower() or 'not found' in text.lower():
                logger.info('FWUPDATE not supported -- using the file-session fallback')
                _bootloader_by_file_session(backend, _let_go(board), board_config)

    except (HardwareError, serial.SerialException, OSError) as e:
        raise _UpdateError(
            f'FWUPDATE command failed: {e}',
            stage=UpdateStage.SENDING_FWUPDATE,
        ) from e
    finally:
        board.disconnect()


def _bootloader_by_file_session(backend: SerialBackend, port: str, board_config) -> None:
    """Enter BOOTSEL on firmware that lacks the FWUPDATE command, by running
    ``machine.bootloader()`` at the board's raw REPL.

    The board leaves USB as the code runs, so the session ends without
    reading a reply.

    Raises:
        HardwareError: the session could not be opened, or the board did
            not take the code.
    """
    logger.info('Opening a file session for the machine.bootloader() fallback')
    files = BoardFiles(backend, port, f'[FW-{board_config.label}]')
    files.leave_running('import machine\nmachine.bootloader()')
    logger.info('machine.bootloader() sent -- board entering BOOTSEL')


# ---------------------------------------------------------------------------
# Config backup and restore
# ---------------------------------------------------------------------------


def _make_backup_dir(backup_dir):
    """The caller's backup folder, made before the board is touched; None
    when the caller takes no backup.

    Raises _UpdateError at PREFLIGHT, naming the folder, when it cannot be
    made, so an unwritable folder fails the update before the board is
    taken into raw REPL.
    """
    if backup_dir is None:
        return None
    backup_dir = Path(backup_dir)
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise _UpdateError(
            f'Cannot make the backup folder {backup_dir}: {e}',
            stage=UpdateStage.PREFLIGHT,
        ) from e
    return backup_dir


def _backup_configs(backend: SerialBackend, port: str, board_config, backup_dir, callback=None):
    """Back up all config files from the board on ``port``, which no driver
    holds, through a file session, into backup_dir, which _make_backup_dir
    has made. The session restarts the firmware and has its answer before
    this returns.

    Returns dict of {filename: bytes_content}.
    Raises _UpdateError if the session cannot be opened, the board's files
    cannot be listed, a file exists on board but cannot be read, or the
    firmware does not answer afterwards (the board's HardwareError, chained).
    """
    configs = {}

    _report_progress(
        callback,
        UpdateStage.BACKING_UP_CONFIG,
        f'Opening a file session on {board_config.label} board...',
        0.12,
    )

    try:
        with BoardFiles(backend, port, f'[FW-{board_config.label}]') as files:
            # Discover what files are actually on the board
            on_board = files.names()
            logger.info(f'Files on {board_config.label} board: {on_board}')

            for filename in board_config.config_files:
                if filename not in on_board:
                    logger.info(f'Config file {filename} not on board -- skipping')
                    continue

                _report_progress(
                    callback, UpdateStage.BACKING_UP_CONFIG, f'Reading {filename}...', 0.14
                )

                data = files.read(filename)
                configs[filename] = data
                logger.info(f'Backed up {filename}: {len(data)} bytes')

    except HardwareError as failed:
        raise _UpdateError(
            f"The {board_config.label} board's configuration could not be backed up "
            f'({failed}). Update aborted -- config backup must succeed before flashing.',
            stage=UpdateStage.BACKING_UP_CONFIG,
        ) from failed

    # Save backup files to local disk; pre-flight made backup_dir
    board_dir = backup_dir / board_config.board_type.value
    board_dir.mkdir(exist_ok=True)

    manifest = {}
    for filename, data in configs.items():
        local_path = board_dir / filename
        local_path.write_bytes(data)
        sha = hashlib.sha256(data).hexdigest()
        manifest[filename] = {
            'size': len(data),
            'sha256': sha,
        }
        logger.info(f'Saved {local_path} ({len(data)} bytes, SHA256={sha[:16]}...)')

    # Save manifest
    manifest_path = board_dir / 'backup_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2))

    return configs


def _restore_configs(
    backend: SerialBackend, port: str, board_config, config_data, backup_dir, callback=None
):
    """Restore config files to the board on ``port``, which no driver holds,
    through a file session; backup_dir is the folder _backup_configs wrote
    them to, named when a restore fails.

    Only restores files that are missing or differ from the backup, each
    judged by reading it back, never by the board's listing: a flashed
    board that cannot list its files still gets every backup it lacks.
    Returns True if all files restored successfully.
    Raises _UpdateError on failure, the firmware not answering afterwards
    among them.
    """
    if not config_data:
        logger.info('No config files to restore')
        return True

    _report_progress(
        callback,
        UpdateStage.RESTORING_CONFIG,
        f'Opening a file session on {board_config.label} board...',
        0.80,
    )

    kept_in = backup_dir / board_config.board_type.value
    try:
        with BoardFiles(backend, port, f'[FW-{board_config.label}]') as files:
            for filename, data in config_data.items():
                try:
                    existing = files.read(filename)
                except HardwareError as unread:
                    # The board is flashed: a file it cannot give back, absent or
                    # unreadable, is written from the backup rather than left out.
                    logger.info(f'{filename} not read back ({unread}) -- restoring from backup')
                else:
                    if existing == data:
                        logger.info(f'{filename} survived update -- skipping restore')
                        continue
                    logger.warning(
                        f'{filename} exists but differs from backup -- restoring from backup'
                    )

                _report_progress(
                    callback, UpdateStage.RESTORING_CONFIG, f'Restoring {filename}...', 0.85
                )

                try:
                    files.write(filename, data)
                except HardwareError as failed:
                    raise _UpdateError(
                        f'Failed to restore config: {filename} ({failed}). The backup is '
                        f'in {kept_in}.',
                        stage=UpdateStage.RESTORING_CONFIG,
                    ) from failed
                logger.info(f'Restored {filename} ({len(data)} bytes)')

    except HardwareError as failed:
        raise _UpdateError(
            f"The {board_config.label} board's configuration could not be restored "
            f'({failed}). The backup is in {kept_in}.',
            stage=UpdateStage.RESTORING_CONFIG,
        ) from failed

    # A restore that only read closes quietly on a board that had no firmware
    # answering when it opened; the update still owes a running one.
    if not files.answered:
        raise _UpdateError(
            f'The {board_config.label} board kept its configuration, and no firmware answers '
            f'after the update. The backup is in {kept_in}.',
            stage=UpdateStage.RESTORING_CONFIG,
        )

    return True


# ---------------------------------------------------------------------------
# Post-update verification
# ---------------------------------------------------------------------------


def _run_post_update_test(board, board_config):
    """Run abbreviated health check after firmware update.

    Returns (passed: bool, details: str).
    """
    issues = []

    # Each check records what the board did and the rest still run: a
    # missed reply is an issue of the report, not the end of it.
    # Test 1: INFO command
    try:
        resp = board.exchange_command('INFO', response_numlines=6, timeout=2.0)
    except HardwareError as e:
        issues.append(f'INFO command got no response: {e}')
    else:
        text = '\n'.join(resp) if isinstance(resp, list) else str(resp)
        if 'Etaluma' not in text and 'EL-09' not in text and 'Firmware' not in text:
            issues.append(f'INFO response unexpected: {text.strip()[:100]}')

    # Test 2: Board-specific command
    if board_config.board_type == BoardType.LED:
        # Verify LED enable/disable works
        try:
            r = board.exchange_command('LEDS_ENT', timeout=2.0)
            r2 = board.exchange_command('LEDS_ENF', timeout=2.0)
        except HardwareError as e:
            issues.append(f'LED enable/disable got no response: {e}')
        else:
            if 'Error' in r or 'Error' in r2:
                issues.append(f'LED enable/disable error: {r} / {r2}')

    elif board_config.board_type == BoardType.MOTOR:
        # Verify FULLINFO works
        try:
            r = board.exchange_command('FULLINFO', response_numlines=6, timeout=2.0)
        except HardwareError as e:
            issues.append(f'FULLINFO got no response: {e}')
        else:
            r_str = '\n'.join(r) if isinstance(r, list) else str(r)
            if not r_str.strip():
                issues.append('FULLINFO returned empty response')
            elif 'not recognized' in r_str.lower():
                # Old firmware may not have FULLINFO -- not a failure
                logger.info('FULLINFO not recognized (old firmware format)')

    if issues:
        detail = '; '.join(issues)
        logger.warning(f'Post-update test issues: {detail}')
        return False, detail
    else:
        logger.info('Post-update test passed')
        return True, 'All checks passed'


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_available_updates(firmware_dir, board_type):
    """List available UF2 files for a board type, sorted newest first.

    Scans firmware_dir for files matching the board's UF2 prefix.
    Returns list of Path objects.
    """
    config = BOARD_CONFIGS[board_type]
    pattern = f'{config.uf2_prefix}*.uf2'
    files = sorted(firmware_dir.glob(pattern), reverse=True)
    return files


def check_update_needed(
    board_type: BoardType, uf2_path: Path, *, backend: SerialBackend = PYSERIAL
) -> tuple[bool, str | None, str]:
    """Compare board's current version against UF2 file version.

    Returns (needs_update, current_version, target_version).
    Returns (True, None, target_version) if board is not connected.
    ``backend`` is where the board's port comes from.
    """
    config = BOARD_CONFIGS[board_type]
    target = _parse_uf2_version(uf2_path)

    try:
        board = _create_board(config, backend)
    except _UpdateError:
        return True, None, target

    try:
        current = board.firmware_version or board.firmware_date
        needs_update = current != target
        return needs_update, current, target
    finally:
        board.disconnect()


def update_firmware(
    board_type: BoardType,
    uf2_path: Path | str,
    *,
    backup_dir: Path | str | None,
    progress_callback: Callable[[UpdateStage, str, float], object] | None = None,
    skip_post_test: bool = False,
    backend: SerialBackend = PYSERIAL,
) -> UpdateResult:
    """Execute the complete firmware update sequence.

    This is the main entry point. See module docstring for the full
    safety model.

    Args:
        board_type: BoardType.LED or BoardType.MOTOR
        uf2_path: Path to the UF2 file to flash
        backup_dir: The folder the board's config files are backed up
            into, made in pre-flight before the board is touched; None
            takes no backup (a fresh board with no configs). Required:
            the folder is the caller's, never one the updater picks.
        progress_callback: Optional (stage, message, progress) callback
        skip_post_test: Skip post-update verification
        backend: Where the board's port comes from, for the driver and
            for each file session on the port the driver has let go.

    Returns:
        UpdateResult with success/failure details.
    """
    config = BOARD_CONFIGS[board_type]
    uf2_path = Path(uf2_path)
    result = UpdateResult(success=False, board_type=board_type)
    # The board before the flash and the board after it; the finally closes
    # whichever is open, so no exit leaves the port held
    board = board2 = None

    try:
        # ---- Stage 1: Pre-flight checks ----
        _report_progress(progress_callback, UpdateStage.PREFLIGHT, 'Checking UF2 file...', 0.0)

        if not uf2_path.is_file():
            raise _UpdateError(
                f'UF2 file not found: {uf2_path}',
                stage=UpdateStage.PREFLIGHT,
            )

        # LED boards have no USB to the RP2040 -- UF2 flashing won't work
        if not config.has_direct_usb:
            raise _UpdateError(
                f'{config.label} board has no direct USB to the RP2040 '
                f'(UART only via USB hub). UF2 flashing is not possible '
                f'via software. Use deploy_firmware_file() to update '
                f'main.py via raw REPL, or use a physical BOOTSEL button '
                f'to flash a new UF2.',
                stage=UpdateStage.PREFLIGHT,
            )

        uf2_size = uf2_path.stat().st_size
        if uf2_size < 512:
            raise _UpdateError(
                f'UF2 file too small ({uf2_size} bytes) -- likely corrupted',
                stage=UpdateStage.PREFLIGHT,
            )

        target_version = _parse_uf2_version(uf2_path)
        logger.info(f'Target firmware version: {target_version}')

        # Check no other board is already in BOOTSEL mode
        existing_bootsel = _detect_bootsel_drive()
        if existing_bootsel is not None:
            raise _UpdateError(
                f'An RPI-RP2 drive is already mounted at {existing_bootsel}. '
                f'Cannot determine which board it belongs to. '
                f'Please eject it or power-cycle the system first.',
                stage=UpdateStage.PREFLIGHT,
            )

        backup_dir = _make_backup_dir(backup_dir)
        result.config_backup_path = backup_dir

        # ---- Stage 2: Connect and check current version ----
        _report_progress(
            progress_callback,
            UpdateStage.CHECKING_VERSION,
            f'Connecting to {config.label} board...',
            0.05,
        )

        board = _create_board(config, backend)

        current_version = board.firmware_version or board.firmware_date
        result.old_version = current_version
        logger.info(f'Current firmware: {current_version}')

        if current_version == target_version and current_version is not None:
            logger.info('Firmware already at target version -- no update needed')
            result.success = True
            result.new_version = current_version
            _report_progress(
                progress_callback, UpdateStage.COMPLETE, 'Already at target version', 1.0
            )
            return result

        # ---- Stage 3: Back up config files ----
        config_data = {}
        if backup_dir is not None:
            _report_progress(
                progress_callback, UpdateStage.BACKING_UP_CONFIG, 'Backing up config files...', 0.10
            )
            port = _let_go(board)
            config_data = _backup_configs(backend, port, config, backup_dir, progress_callback)
            logger.info(f'Backed up {len(config_data)} config files')
            # The session held the port itself; FWUPDATE needs a driver again
            board = _create_board(config, backend, port=port)
        else:
            logger.info('No backup folder named -- config backup not taken')

        # ---- Stage 4: Send FWUPDATE command ----
        _report_progress(
            progress_callback, UpdateStage.SENDING_FWUPDATE, 'Sending FWUPDATE command...', 0.25
        )
        _send_fwupdate_command(board, config, backend)
        # board is now disconnected -- rebooting into BOOTSEL

        # ---- Stage 5: Wait for BOOTSEL drive ----
        _report_progress(
            progress_callback, UpdateStage.WAITING_BOOTSEL, 'Waiting for BOOTSEL drive...', 0.30
        )
        bootsel_drive = _wait_for_bootsel_drive(timeout=config.bootsel_timeout)

        if bootsel_drive is not None:
            # ---- Stage 6: Copy UF2 file via mass storage ----
            _report_progress(
                progress_callback,
                UpdateStage.COPYING_UF2,
                f'Copying {uf2_path.name} to board...',
                0.40,
            )
            if platform.system() == 'Darwin':
                _report_progress(
                    progress_callback,
                    UpdateStage.COPYING_UF2,
                    "Note: macOS may show 'disk not ejected properly' -- "
                    'this is normal (board reboots after flashing).',
                    0.40,
                )
            logger.info(f'Copying {uf2_path} -> {bootsel_drive}')

            dest = bootsel_drive / uf2_path.name
            shutil.copy2(uf2_path, dest)
            logger.info(f'UF2 file copied ({uf2_size} bytes)')

            # Wait for drive to disappear (indicates UF2 was processed)
            time.sleep(POST_UF2_SETTLE_TIME)
            if not _wait_for_drive_disappear(bootsel_drive):
                result.warnings.append(
                    'BOOTSEL drive did not disappear after UF2 copy. '
                    'The UF2 may not have been accepted.'
                )
        else:
            # ---- Stage 6 fallback: Try picotool ----
            logger.info('BOOTSEL drive not mounted -- trying picotool')
            _report_progress(
                progress_callback,
                UpdateStage.COPYING_UF2,
                'BOOTSEL drive not mounted, trying picotool...',
                0.35,
            )
            picotool = _find_picotool()
            if picotool is not None:
                ok = _flash_uf2_picotool(uf2_path, picotool_path=picotool, reboot=True)
                if ok:
                    logger.info('UF2 flashed successfully via picotool')
                else:
                    raise _UpdateError(
                        f'picotool failed to flash {uf2_path.name}. '
                        f'The board may need a power cycle.',
                        stage=UpdateStage.COPYING_UF2,
                        recoverable=False,
                    )
            else:
                raise _UpdateError(
                    f'BOOTSEL drive did not appear within '
                    f'{config.bootsel_timeout}s and picotool is not '
                    f'installed. Install picotool (brew install picotool) '
                    f'or power-cycle the board while holding BOOTSEL.',
                    stage=UpdateStage.WAITING_BOOTSEL,
                    recoverable=False,
                )

        # ---- Stage 7: Wait for serial port to reappear ----
        _report_progress(
            progress_callback, UpdateStage.WAITING_REBOOT, 'Waiting for board to reboot...', 0.55
        )

        # Wait extra time for firmware to initialize
        time.sleep(POST_REBOOT_SETTLE_TIME)

        new_port = _wait_for_serial_port(
            config.vid,
            config.pid,
            timeout=config.serial_reappear_timeout,
        )
        if new_port is None:
            # Check if the board fell back to BOOTSEL
            bootsel_again = _detect_bootsel_drive()
            if bootsel_again is not None:
                raise _UpdateError(
                    'Board returned to BOOTSEL mode instead of booting. '
                    'The UF2 may be invalid. '
                    'You can retry with a different UF2 file.',
                    stage=UpdateStage.WAITING_REBOOT,
                    recoverable=True,
                )
            raise _UpdateError(
                f'Serial port did not reappear within '
                f'{config.serial_reappear_timeout}s. '
                f'Try power-cycling the system.',
                stage=UpdateStage.WAITING_REBOOT,
                recoverable=False,
            )

        # Wait for firmware to fully boot
        time.sleep(POST_REBOOT_SETTLE_TIME)

        # Create NEW SerialBoard for the rebooted board (port may have changed)
        board2 = _create_board(config, backend, port=new_port)

        # ---- Stage 8: Verify new firmware version ----
        _report_progress(
            progress_callback,
            UpdateStage.VERIFYING_VERSION,
            'Verifying new firmware version...',
            0.65,
        )

        new_version = board2.firmware_version or board2.firmware_date
        result.new_version = new_version
        logger.info(f'New firmware version: {new_version}')

        if new_version is None:
            result.warnings.append('Could not read firmware version after update')
        elif target_version and new_version != target_version:
            result.warnings.append(
                f'Version mismatch: expected {target_version}, got {new_version}'
            )

        # ---- Stage 9: Restore config files ----
        if config_data:
            _report_progress(
                progress_callback, UpdateStage.RESTORING_CONFIG, 'Restoring config files...', 0.75
            )
            port = _let_go(board2)
            _restore_configs(backend, port, config, config_data, backup_dir, progress_callback)
            # A driver again for the post-update test, which would otherwise
            # report an unconnected board's errors as the new firmware's
            board2 = _create_board(config, backend, port=port)
        else:
            logger.info('No config files to restore')

        # ---- Stage 10: Post-update test ----
        if not skip_post_test:
            _report_progress(
                progress_callback, UpdateStage.POST_UPDATE_TEST, 'Running post-update test...', 0.90
            )
            passed, details = _run_post_update_test(board2, config)
            if not passed:
                result.warnings.append(f'Post-update test issues: {details}')
        else:
            logger.info('Post-update test skipped by request')

        # ---- Stage 11: Success ----
        result.success = True
        _report_progress(progress_callback, UpdateStage.COMPLETE, 'Firmware update complete', 1.0)
        logger.info(f'Firmware update successful: {current_version} -> {new_version}')
        return result

    except _UpdateError as e:
        result.error_message = str(e)
        result.error_stage = e.stage
        logger.error(f'Firmware update failed at {e.stage.value}: {e}')
        _report_progress(progress_callback, UpdateStage.FAILED, str(e), 0.0)
        return result

    except Exception as e:
        result.error_message = f'Unexpected error: {e}'
        result.error_stage = UpdateStage.FAILED
        logger.error(f'Firmware update unexpected error: {e}', exc_info=True)
        _report_progress(progress_callback, UpdateStage.FAILED, f'Unexpected error: {e}', 0.0)
        return result

    finally:
        for held in (board, board2):
            if held is not None:
                held.disconnect()


def nuke_board(
    board_type: BoardType,
    nuke_uf2_path: Path | str,
    progress_callback: Callable[[UpdateStage, str, float], object] | None = None,
    *,
    backend: SerialBackend = PYSERIAL,
) -> UpdateResult:
    """Erase all flash on a board and leave it in BOOTSEL mode.

    This uses the Raspberry Pi flash_nuke UF2 which:
      1. Erases all flash memory (firmware + filesystem)
      2. Flashes the LED 3 times to confirm
      3. Reboots back into BOOTSEL mode (ready for new UF2)

    Use this to completely reset a board to factory-blank state.
    After nuke, the board will appear as RPI-RP2 USB mass storage
    and is ready for a fresh UF2 flash.

    No caller exists on the 4.0 line; the full-reflash recovery flow
    on the 4.1 development line calls this. Not dead code -- a caller
    search in this branch alone is misleading.

    Args:
        board_type: BoardType.LED or BoardType.MOTOR
        nuke_uf2_path: Path to flash_nuke UF2 (RP2040 or RP2350)
        progress_callback: Optional (stage, message, progress) callback
        backend: Where the board's port comes from, for the driver and
            for the bootloader fallback's file session.

    Returns:
        UpdateResult with success/failure.
    """
    config = BOARD_CONFIGS[board_type]
    nuke_uf2_path = Path(nuke_uf2_path)
    result = UpdateResult(success=False, board_type=board_type)

    try:
        # LED boards have no USB to the RP2040 -- nuke won't work
        if not config.has_direct_usb:
            raise _UpdateError(
                f'{config.label} board has no direct USB to the RP2040 '
                f'(UART only via USB hub). Flash nuke requires BOOTSEL '
                f'access. Use a physical BOOTSEL button.',
                stage=UpdateStage.PREFLIGHT,
            )

        # Validate nuke UF2
        if not nuke_uf2_path.is_file():
            raise _UpdateError(
                f'Flash nuke UF2 not found: {nuke_uf2_path}',
                stage=UpdateStage.PREFLIGHT,
            )

        _report_progress(
            progress_callback,
            UpdateStage.PREFLIGHT,
            f'Preparing to nuke {config.label} board...',
            0.0,
        )

        # Check if already in BOOTSEL
        bootsel_drive = _detect_bootsel_drive()
        if bootsel_drive is not None:
            logger.info(f'Board already in BOOTSEL mode at {bootsel_drive}')
        else:
            # Send FWUPDATE to enter BOOTSEL
            _report_progress(
                progress_callback, UpdateStage.SENDING_FWUPDATE, 'Entering BOOTSEL mode...', 0.10
            )

            board = _create_board(config, backend)
            _send_fwupdate_command(board, config, backend)

            # Wait for BOOTSEL drive
            _report_progress(
                progress_callback, UpdateStage.WAITING_BOOTSEL, 'Waiting for BOOTSEL drive...', 0.25
            )
            bootsel_drive = _wait_for_bootsel_drive(timeout=config.bootsel_timeout)

        if bootsel_drive is not None:
            # Copy nuke UF2 via mass storage
            _report_progress(
                progress_callback,
                UpdateStage.COPYING_UF2,
                'Erasing flash (this takes a few seconds)...',
                0.40,
            )
            if platform.system() == 'Darwin':
                _report_progress(
                    progress_callback,
                    UpdateStage.COPYING_UF2,
                    "Note: macOS may show 'disk not ejected properly' -- this is normal.",
                    0.40,
                )

            dest = bootsel_drive / nuke_uf2_path.name
            shutil.copy2(nuke_uf2_path, dest)
            logger.info(f'Nuke UF2 copied to {bootsel_drive}')
        else:
            # Fallback: try picotool
            logger.info('BOOTSEL drive not mounted -- trying picotool')
            _report_progress(
                progress_callback,
                UpdateStage.COPYING_UF2,
                'BOOTSEL drive not mounted, trying picotool...',
                0.35,
            )
            picotool = _find_picotool()
            if picotool is not None:
                ok = _flash_uf2_picotool(nuke_uf2_path, picotool_path=picotool, reboot=False)
                if ok:
                    logger.info('Nuke UF2 flashed via picotool')
                else:
                    raise _UpdateError(
                        'picotool failed to flash nuke UF2. '
                        'Hold BOOTSEL and power-cycle the board.',
                        stage=UpdateStage.COPYING_UF2,
                        recoverable=False,
                    )
            else:
                raise _UpdateError(
                    'BOOTSEL drive not found and picotool is not '
                    'installed. Install picotool (brew install picotool) '
                    'or hold BOOTSEL and power-cycle the board.',
                    stage=UpdateStage.WAITING_BOOTSEL,
                    recoverable=False,
                )

        # Wait for drive to disappear and reappear (nuke reboots to BOOTSEL)
        time.sleep(POST_UF2_SETTLE_TIME)
        _wait_for_drive_disappear(bootsel_drive)

        # Nuke reboots back into BOOTSEL -- wait for it to reappear
        _report_progress(
            progress_callback,
            UpdateStage.WAITING_REBOOT,
            'Waiting for board to return to BOOTSEL...',
            0.70,
        )
        time.sleep(3.0)
        bootsel_drive = _wait_for_bootsel_drive(timeout=15.0)

        if bootsel_drive is not None:
            result.success = True
            _report_progress(
                progress_callback,
                UpdateStage.COMPLETE,
                f'Flash erased. Board is in BOOTSEL mode at {bootsel_drive} -- ready for new UF2.',
                1.0,
            )
            logger.info('Flash nuke complete -- board in BOOTSEL mode')
        else:
            # Board may have nuked successfully but not remounted.
            # Check for serial port (would mean it booted with no firmware).
            result.success = True
            result.warnings.append(
                'BOOTSEL drive did not reappear after nuke. '
                'Board may need manual BOOTSEL entry (hold button + plug in).'
            )
            _report_progress(
                progress_callback,
                UpdateStage.COMPLETE,
                'Flash erased. Replug with BOOTSEL held to flash new firmware.',
                1.0,
            )

        return result

    except _UpdateError as e:
        result.error_message = str(e)
        result.error_stage = e.stage
        logger.error(f'Flash nuke failed: {e}')
        _report_progress(progress_callback, UpdateStage.FAILED, str(e), 0.0)
        return result

    except Exception as e:
        result.error_message = f'Unexpected error: {e}'
        result.error_stage = UpdateStage.FAILED
        logger.error(f'Flash nuke unexpected error: {e}', exc_info=True)
        _report_progress(progress_callback, UpdateStage.FAILED, f'Unexpected error: {e}', 0.0)
        return result


def deploy_firmware_file(
    board_type: BoardType,
    firmware_path: Path | str,
    *,
    backup_dir: Path | str | None,
    progress_callback: Callable[[UpdateStage, str, float], object] | None = None,
    skip_post_test: bool = False,
    backend: SerialBackend = PYSERIAL,
) -> UpdateResult:
    """Deploy main.py to a board via raw REPL (no UF2, no BOOTSEL).

    This is the primary update method for LED boards (UART-only, no USB
    to the RP2040) and an alternative method for motor boards when only
    updating the firmware Python file without changing the MicroPython
    runtime.

    The sequence:
      1. Connect to the board via serial
      2. Back up config files through a file session
      3. Write new main.py through a file session (hashed on the board,
         swapped in only then)
      4. Soft reset to boot the new firmware, and wait for its answer
      5. Read the new firmware version from that answer
      6. Run post-update health check

    No BOOTSEL mode is needed -- the board stays on USB throughout.

    Args:
        board_type: BoardType.LED or BoardType.MOTOR
        firmware_path: Path to the main.py file to deploy
        backup_dir: The folder the board's config files are backed up
            into, made in pre-flight before the board is touched; None
            takes no backup (a fresh board with no configs). Required:
            the folder is the caller's, never one the updater picks.
        progress_callback: Optional (stage, message, progress) callback
        skip_post_test: Skip post-update verification
        backend: Where the board's port comes from, for the driver and
            for each file session on the port the driver has let go.

    Returns:
        UpdateResult with success/failure details.
    """
    config = BOARD_CONFIGS[board_type]
    firmware_path = Path(firmware_path)
    result = UpdateResult(success=False, board_type=board_type)
    # The finally closes it, so no exit leaves the port held
    board = None

    try:
        # ---- Stage 1: Pre-flight checks ----
        _report_progress(progress_callback, UpdateStage.PREFLIGHT, 'Checking firmware file...', 0.0)

        if not firmware_path.is_file():
            raise _UpdateError(
                f'Firmware file not found: {firmware_path}',
                stage=UpdateStage.PREFLIGHT,
            )

        fw_data = firmware_path.read_bytes()
        if len(fw_data) < 100:
            raise _UpdateError(
                f'Firmware file too small ({len(fw_data)} bytes)',
                stage=UpdateStage.PREFLIGHT,
            )
        logger.info(f'Firmware file: {firmware_path.name} ({len(fw_data)} bytes)')

        backup_dir = _make_backup_dir(backup_dir)
        result.config_backup_path = backup_dir

        # ---- Stage 2: Connect ----
        _report_progress(
            progress_callback,
            UpdateStage.CHECKING_VERSION,
            f'Connecting to {config.label} board...',
            0.05,
        )

        # SerialBoard.connect() handles all recovery: drain stale data,
        # Thonny recovery (Ctrl-C/B/D), version detection
        board = _create_board(config, backend)

        current_version = board.firmware_version or board.firmware_date
        result.old_version = current_version
        logger.info(f'Current firmware: {current_version}')

        # The file sessions open the port themselves, so the driver lets it go
        port = _let_go(board)

        # ---- Stage 3: Back up config files ----
        config_data = {}
        if backup_dir is not None:
            _report_progress(
                progress_callback, UpdateStage.BACKING_UP_CONFIG, 'Backing up config files...', 0.10
            )
            config_data = _backup_configs(backend, port, config, backup_dir, progress_callback)
            logger.info(f'Backed up {len(config_data)} config files')
        else:
            logger.info('No backup folder named -- config backup not taken')

        # ---- Stage 4: Deploy firmware through a file session ----
        _report_progress(
            progress_callback, UpdateStage.RESTORING_CONFIG, 'Deploying firmware file...', 0.40
        )

        # The write is temp-then-rename on the board, so a failed write
        # restarts the board on its old main.py
        try:
            files = BoardFiles(backend, port, f'[FW-{config.label}]')
        except HardwareError as failed:
            raise _UpdateError(
                f'Could not open a file session for the firmware deploy: {failed}',
                stage=UpdateStage.RESTORING_CONFIG,
            ) from failed
        try:
            with files:
                try:
                    files.write('main.py', fw_data)
                except HardwareError as failed:
                    raise _UpdateError(
                        f'Failed to write main.py ({len(fw_data)} bytes): {failed}',
                        stage=UpdateStage.RESTORING_CONFIG,
                    ) from failed
                logger.info(f'Deployed main.py ({len(fw_data)} bytes, hashed on the board)')

                # ---- Stage 5: Restart the firmware and read its answer ----
                _report_progress(
                    progress_callback, UpdateStage.VERIFYING_VERSION, 'Rebooting firmware...', 0.75
                )
        except HardwareError as failed:
            # The session's close: the new main.py did not answer INFO. The
            # file it replaced is main.py.bak on the board.
            raise _UpdateError(
                f'The new main.py did not start: {failed}',
                stage=UpdateStage.VERIFYING_VERSION,
            ) from failed

        new_version = firmware_stated(files.answered)
        result.new_version = new_version
        logger.info(f'New firmware version: {new_version}')

        # A driver again for the post-update test
        board = _create_board(config, backend, port=port)

        # ---- Stage 6: Post-update test ----
        if not skip_post_test:
            _report_progress(
                progress_callback, UpdateStage.POST_UPDATE_TEST, 'Running post-update test...', 0.90
            )
            passed, details = _run_post_update_test(board, config)
            if not passed:
                result.warnings.append(f'Post-update test issues: {details}')
        else:
            logger.info('Post-update test skipped by request')

        # ---- Done ----
        result.success = True
        _report_progress(progress_callback, UpdateStage.COMPLETE, 'Firmware deploy complete', 1.0)
        logger.info(f'Firmware deploy successful: {current_version} -> {new_version}')
        return result

    except _UpdateError as e:
        result.error_message = str(e)
        result.error_stage = e.stage
        logger.error(f'Firmware deploy failed at {e.stage.value}: {e}')
        _report_progress(progress_callback, UpdateStage.FAILED, str(e), 0.0)
        return result

    except Exception as e:
        result.error_message = f'Unexpected error: {e}'
        result.error_stage = UpdateStage.FAILED
        logger.error(f'Firmware deploy unexpected error: {e}', exc_info=True)
        _report_progress(progress_callback, UpdateStage.FAILED, f'Unexpected error: {e}', 0.0)
        return result

    finally:
        if board is not None:
            board.disconnect()
