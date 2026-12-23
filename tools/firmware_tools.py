#!/usr/bin/env python3
# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Firmware management tools -- bring-up, erase, backup, restore, INI push, homing validation.

``info`` and ``homing-test`` bring the scope up as every host does
(``ScopeSession.create`` on the installation's own settings), so the driver
that speaks the board's firmware is the one used, field or 5.0; with
``--simulate field|5.0`` they run on the simulated scope at the firmware
tier, the setting changed in memory only. The file commands reach a board
through BoardFiles and the bootloader driver, which serve either firmware.
A 5.0 build is installed by src/_lumascope/drivers/firmware_updater.py,
on an LED board by its update and on a motor board by bring-up here.

Usage:
    python -m tools.firmware_tools bring-up [<unit folder>] --runtime <uf2>
                                                        # a motor board to the 5.0 build with
                                                        # the unit's file, its own files kept;
                                                        # with no folder, the board's own file
    python -m tools.firmware_tools erase --erase-image <uf2> [--without-backup]
                                                        # recovery only: backed up, erased,
                                                        # left unprovisioned; a board with
                                                        # no backup only with the flag
    python -m tools.firmware_tools backup [--board led] # backup every file on the board
    python -m tools.firmware_tools restore <folder> [--board led]
                                                        # the board backed up, then a backup
                                                        # or a plain folder of files put on it
    python -m tools.firmware_tools push-ini [--dry-run] # backup, then push latest INI files
    python -m tools.firmware_tools homing-test          # 50-cycle homing endurance
    python -m tools.firmware_tools homing-test --cycles 100 --axes Z T
    python -m tools.firmware_tools info                 # the motor board's identity; no motion
    python -m tools.firmware_tools info --simulate 5.0  # the same on the simulated scope
"""

import argparse
import contextlib
import dataclasses
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

# This checkout's own API, whatever lumascope.pth the interpreter holds.
_LVP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_LVP_ROOT / 'src'))

from _lumascope.drivers import bootloader
from _lumascope.drivers.board_files import BoardFiles, firmware_stated, stated_by_a_5_0_board
from _lumascope.drivers.exceptions import (
    BoardBootloaderError,
    FirmwareUpdateFailedError,
    HardwareError,
)
from _lumascope.drivers.firmware_packages import MOTOR_BUILD, read_package
from _lumascope.drivers.firmware_updater import (
    back_up_board,
    board_unit_file,
    install_motor_build,
    read_unit_file,
    restore_board,
)
from _lumascope.drivers.serial_backend import PYSERIAL, SerialBackend
from _lumascope.modules.axes import Axis, HomeTarget
from _lumascope.modules.exceptions import LumascopeError
from _lumascope.modules.lumascope_api._constants import SimulatorFirmware, SimulatorTier
from _lumascope.modules.path_utils import get_source_root
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.settings_init import current_json_path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _session_on_this_scope(simulate: str | None, *, move: bool):
    """The scope connected to this machine, brought up as every host brings it up.

    The settings are the installation's own ``current.json``; a root
    without one is refused, because the shipped template would configure a
    scope that is not the one on the bench. With ``simulate`` the scope is
    the simulated one at the firmware tier, its motor board on that
    firmware; nothing is saved (no settings file is given). The startup
    motion runs only when ``move``: ``info`` reads the identity the board
    gave at connect and moves nothing. Shut down on leaving. Exits 1,
    saying why, when the scope cannot be brought up.
    """
    root = get_source_root()
    current = Path(current_json_path(root))
    if not current.is_file():
        print(
            f'ERROR: no {current} -- the session would come up on the shipped template, '
            'not this installation. Start LumaViewPro once here first.'
        )
        sys.exit(1)
    # The configuration create is built from, which it copies and judges;
    # the simulated firmware is chosen in it, and nothing is saved.
    configuration = ScopeSession.load_user_settings(str(root))
    if simulate is not None:
        configuration = {
            **configuration,
            'simulator_tier': SimulatorTier.FIRMWARE.value,
            'simulator_firmware': simulate,
        }
    try:
        session = ScopeSession.create(
            configuration, installation_path=str(root), simulate=simulate is not None
        )
    except LumascopeError as e:
        print(f'ERROR: The scope did not come up: {e}')
        sys.exit(1)
    try:
        session.startup_motion(skip_motion=not move)
        yield session
    finally:
        session.shutdown()


def _board_port(board):
    """The ``board``'s port, found by its USB identity and not opened: a
    file session opens the port itself. Exits 1 when none is listed, or two."""
    try:
        port = bootloader.board_port(PYSERIAL, board)
    except BoardBootloaderError as e:
        print(f'ERROR: {e}')
        sys.exit(1)
    if port is None:
        vid, pid = bootloader.BOARD_USB_ID[board]
        print(f'ERROR: {board} board not found (VID=0x{vid:04X}, PID=0x{pid:04X})')
        sys.exit(1)
    return port


def _timestamped(kind):
    return Path(f'build/{kind}_{datetime.now().strftime("%Y%m%d_%H%M%S")}')


def _step(told: Callable[[str], None], words: str):
    """Tell a step's start; the returned call tells its end, with its time."""
    told(f'{words}...')
    started = time.monotonic()
    return lambda result='done': told(f'  {result} ({time.monotonic() - started:.1f} s)')


# ---------------------------------------------------------------------------
# info
# ---------------------------------------------------------------------------


def cmd_info(args):
    """Print the motor board's identity, as it reported it at connect."""
    with _session_on_this_scope(args.simulate, move=False) as session:
        _print_info(session)


def _print_info(session) -> None:
    identity = session.scope.diagnostics.motor_info
    stated = {
        field.name: value
        for field in dataclasses.fields(identity)
        if (value := getattr(identity, field.name)) is not None
    }
    if not stated:
        print('ERROR: No motor board identity: none is connected, or it did not answer')
        sys.exit(1)
    for name, value in stated.items():
        # The motor drivers are by axis, each printed in its own words.
        if isinstance(value, dict):
            value = ', '.join(f'{axis} {driver}' for axis, driver in value.items())
        print(f'{name}: {value}')
    unhomed = session.scope.motion.axes_without_position
    print(f'axes without a position: {", ".join(unhomed) or "none"}')


# ---------------------------------------------------------------------------
# backup
# ---------------------------------------------------------------------------


def _back_up(board, port, backup_dir):
    """Back up every file on ``board`` through a file session.

    Exits 1, saying what failed, when the session or a read fails."""
    print(f'Backing up {port} to {backup_dir}')
    try:
        backed_up = back_up_board(PYSERIAL, port, board, backup_dir)
    except (FirmwareUpdateFailedError, HardwareError) as e:
        print(f'ERROR: Backup failed: {e}')
        sys.exit(1)
    for path in backed_up:
        print(f'  {path}')
    print(f'Backup complete: {len(backed_up)} files -> {backup_dir}')


def cmd_backup(args):
    """Back up every file on the board through a file session."""
    backup_dir = Path(args.output) if args.output else _timestamped('config_backup')
    _back_up(args.board, _board_port(args.board), backup_dir)


# ---------------------------------------------------------------------------
# restore
# ---------------------------------------------------------------------------


def cmd_restore(args):
    """Back the board up, then put a backup or a plain folder on it.

    Exits 1, saying what failed and where the board's files are, when any
    step fails."""
    port = _board_port(args.board)
    backup_to = Path(args.output) if args.output else _timestamped('board_backup')
    print(f'Restoring {args.folder} to the {args.board} board on {port}')
    print(f'Backing it up first to {backup_to}')
    try:
        restored = restore_board(PYSERIAL, port, args.board, Path(args.folder), backup_to)
    except FirmwareUpdateFailedError as e:
        print(f'ERROR: {e}')
        sys.exit(1)
    print(f'MicroPython {restored.micropython}')
    if not restored.checked:
        print('Nothing recorded to compare the firmware with; it answered:')
    else:
        print('The firmware the backup recorded answered:')
    for line in restored.answered or ('(nothing)',):
        print(f'  {line}')


# ---------------------------------------------------------------------------
# erase and bring-up
# ---------------------------------------------------------------------------


# What a person reads when the erase stops for want of a backup.
NO_BACKUP_WORDS = (
    "Nothing was erased: no backup of the board's files was taken, and an erase takes "
    'every file the board holds. The board is waiting in its bootloader at {drive}; power '
    'it off and on to return it to its firmware. To erase it with no backup, run erase '
    'again with --without-backup.'
)


def erase(
    backend: SerialBackend,
    erase_image: Path,
    backup_to: Path,
    told: Callable[[str], None],
    *,
    without_backup: bool = False,
) -> Path | None:
    """The motor board backed up when a session enters it, then erased, and
    left waiting in its bootloader: unprovisioned. A recovery, for a board
    no bring-up can reach; never a step of one, since it takes every file
    the board holds of its own.

    A board no backup could be taken of (one already in its bootloader, or
    one no session entered) is left in its bootloader unerased, unless
    ``without_backup``: the erase is the one step that loses the board's
    files.

    Returns:
        Its drive, erased; None when it stopped with nothing erased, for
        want of a backup.

    Raises:
        BoardBootloaderError: the erase image refused before anything is
            touched (``judge_image``), or the bootloader step that failed,
            by its reason.
        FirmwareUpdateFailedError: ``backup_failed``; nothing on the board
            changed.
        HardwareError: the board answered, and its answer was damaged.
        OSError: the erase image cannot be read.
    """
    image = bootloader.judge_image(erase_image)
    told(f'Backup folder: {backup_to}')
    done = _step(told, 'To the bootloader')
    drive, backed_up = bootloader.to_the_bootloader(backend, backup_to, told)
    done(f'in its bootloader at {drive}')
    if backed_up is None and not without_backup:
        told(NO_BACKUP_WORDS.format(drive=drive))
        return None
    done = _step(told, f'Erasing with {erase_image.name}')
    drive = bootloader.copy_erase_image(image, drive)
    done(f'erased, waiting in its bootloader at {drive}')
    return drive


def _backup_line(backup_to: Path) -> str:
    """Whether a backup exists and where, read from the folder itself, so
    it is true however the command ended."""
    files = backup_to / 'files'
    if not files.is_dir():
        return 'No backup was taken.'
    count = sum(1 for path in files.rglob('*') if path.is_file())
    return f'Backup: {backup_to} ({count} files)'


def bring_up(
    backend: SerialBackend,
    unit_folder: Path | None,
    runtime: Path,
    backup_to: Path,
    told: Callable[[str], None],
) -> None:
    """The motor board from any state to the 5.0 build this LumaViewPro
    carries, holding the unit's ``motorconfig2.json``.

    The unit's file is ``unit_folder``'s, or with None the board's own: the
    one it holds, else one made from its field firmware's
    (``board_unit_file``), which needs a board running its firmware, not one
    waiting in its bootloader. That file and the runtime image (the
    MicroPython the build needs, for the RP2040) are read before anything on
    the board changes; then the board is
    backed up and sent to its bootloader, its MicroPython copied on, and
    the build installed with the unit's file. The board is not erased: its
    own files (`motorconfig.json`, the INIs, a calibration) stay on it, and
    the install removes the code the build does not carry.

    Raises:
        FirmwareUpdateFailedError: ``no_unit_file`` or
            ``unit_file_not_made`` before anything on the board changes, or
            the install's step that failed.
        BoardBootloaderError: the runtime image refused before anything is
            touched (``judge_image``), or the bootloader step that failed,
            by its reason.
        HardwareError: the board answered, and its answer was damaged.
        OSError, ValueError: the build carried, or the runtime image,
            cannot be read.
    """
    unit_file = None if unit_folder is None else read_unit_file(unit_folder)
    package = read_package(MOTOR_BUILD)
    image = bootloader.judge_image(runtime, runtime=package.micropython)
    if unit_file is None:
        port = bootloader.board_port(backend, 'motor')
        if port is None:
            raise FirmwareUpdateFailedError(
                'no_unit_file',
                'no motor board is listed on USB to read it from, and no folder was given',
                board='motor',
            )
        unit_file, notes = board_unit_file(backend, port)
        told(f"Unit file: the board's own; build {package.build}")
        for note in notes:
            told(f'  {note}')
    else:
        told(f'Unit file: {unit_folder / "motorconfig2.json"}; build {package.build}')
    told(f'Backup folder: {backup_to}')
    done = _step(told, 'To the bootloader')
    drive, backed_up = bootloader.to_the_bootloader(backend, backup_to, told)
    done(f'in its bootloader at {drive}')
    done = _step(told, f'MicroPython from {runtime.name}')
    port = bootloader.copy_runtime(image, drive, backend)
    done(f'answering on {port}')
    done = _step(told, f'Installing build {package.build} with the unit file')
    install_motor_build(
        backend,
        port,
        package,
        unit_file=unit_file,
        backed_up_to=backup_to if backed_up is not None else None,
    )
    done(f'build {package.build} running, its motor drivers ok')


def _run_on_the_board[T](step: Callable[[], T]) -> T:
    """Run a bring-up or an erase, and return what it returns; a failure is
    printed and exits 1."""
    try:
        return step()
    except (BoardBootloaderError, FirmwareUpdateFailedError, HardwareError, OSError) as e:
        print(f'ERROR: {e}')
        sys.exit(1)


def cmd_erase(args):
    """Back up the motor board, erase it and leave it in its bootloader.

    Exits 1 when it fails or stops with nothing erased; its last line, on
    every end, says whether a backup exists and where."""
    backup_to = Path(args.output) if args.output else _timestamped('board_backup')
    try:
        erased = _run_on_the_board(
            lambda: erase(
                PYSERIAL,
                Path(args.erase_image),
                backup_to,
                print,
                without_backup=args.without_backup,
            )
        )
        if erased is None:
            sys.exit(1)
    finally:
        print(_backup_line(backup_to))


def cmd_bring_up(args):
    """Bring the motor board up from any state to the 5.0 build."""
    backup_to = Path(args.output) if args.output else _timestamped('board_backup')
    _run_on_the_board(
        lambda: bring_up(
            PYSERIAL,
            None if args.unit_folder is None else Path(args.unit_folder),
            Path(args.runtime),
            backup_to,
            print,
        )
    )


# ---------------------------------------------------------------------------
# push-ini
# ---------------------------------------------------------------------------


def _exit_unless_it_reads_inis(opened: tuple[str, ...]) -> None:
    """Exits 1, nothing written, unless the board's firmware answered and
    is one that reads INI files: the field and 3.0 firmwares do. The 5.0
    firmware reads none, its unit's settings being its motorconfig2.json;
    a board whose firmware did not answer (a 5.0 board still starting is
    silent) cannot be told."""
    if stated_by_a_5_0_board(opened) is not None:
        print(
            'ERROR: The board runs the 5.0 firmware, which reads no INI file; its '
            "unit's settings are its motorconfig2.json, written by bring-up. Nothing was written."
        )
        sys.exit(1)
    if firmware_stated(opened) is None:
        print(
            'ERROR: No firmware answered on the board, so whether it reads INI files cannot '
            'be told. Wait for it to start, then run again. Nothing was written.'
        )
        sys.exit(1)


def cmd_push_ini(args):
    """Push latest INI files from data/firmware/ to motor board, backing the
    board up first; with ``--dry-run``, say what would be written and open
    no port.

    Exits 1, saying what failed, when the session or a write fails; a file
    the board's hash does not confirm is a failed write. Exits 1 before the
    first write, the backup kept, on a board whose firmware reads no INI
    file or did not answer."""
    ini_dir = _LVP_ROOT / 'data' / 'firmware'
    ini_files = ['xymotorconfig.ini', 'ztmotorconfig.ini', 'ztmotorconfig2.ini']

    if args.files:
        ini_files = args.files

    # Verify source files exist
    for name in ini_files:
        src = ini_dir / name
        if not src.exists():
            print(f'ERROR: Source file not found: {src}')
            sys.exit(1)

    if args.dry_run:
        for name in ini_files:
            print(f'Would write {name} ({(ini_dir / name).stat().st_size} bytes)')
        return

    port = _board_port('motor')
    _back_up('motor', port, Path(args.output) if args.output else _timestamped('config_backup'))

    try:
        print('Opening a file session...')
        with BoardFiles(PYSERIAL, port, '[INI Push]') as files:
            _exit_unless_it_reads_inis(files.opened)
            for name in ini_files:
                data = (ini_dir / name).read_bytes()
                print(f'Writing {name} ({len(data)} bytes)...')
                files.write(name, data)
                print(f'  {name}: OK (hashed on the board)')
    except HardwareError as e:
        print(f'ERROR: Push failed: {e}')
        sys.exit(1)

    print(f'Firmware running: {" ".join(files.answered)[:60]}')


# ---------------------------------------------------------------------------
# homing-test
# ---------------------------------------------------------------------------


# How far each linear axis moves off its home between cycles: the step
# counts the tool has always used, Z 3000 and X/Y 5000 microsteps, at the
# shipped microsteps per mm (Z 170666, X/Y 20157). The turret goes to
# another slot.
_MOVE_AWAY_UM = {Axis.X: 250.0, Axis.Y: 250.0, Axis.Z: 17.6}


def _home_target(axes: list[Axis]) -> HomeTarget:
    """Z and T home alone; anything else is every axis."""
    if axes == [Axis.Z]:
        return HomeTarget.Z
    if axes == [Axis.T]:
        return HomeTarget.T
    return HomeTarget.ALL


def _move_away(motion, axes: list[Axis]) -> list[str]:
    """Move each axis under test off its home through the motion API.

    Returns:
        What went wrong, one line per failed move; empty when all arrived.
    """
    errors = []
    if Axis.Z in axes:
        try:
            motion.move_z_by(_MOVE_AWAY_UM[Axis.Z])
        except LumascopeError as e:
            errors.append(f'Z move-away: {e}')
    stage = [axis for axis in (Axis.X, Axis.Y) if axis in axes]
    if stage:
        try:
            motion.move_xy_by(
                _MOVE_AWAY_UM[Axis.X] if Axis.X in stage else None,
                _MOVE_AWAY_UM[Axis.Y] if Axis.Y in stage else None,
            )
        except LumascopeError as e:
            errors.append(f'{"".join(stage)} move-away: {e}')
    if Axis.T in axes:
        try:
            motion.move_turret(2 if motion.turret_status.slot == 1 else 1)
        except LumascopeError as e:
            errors.append(f'T move-away: {e}')
    return errors


def cmd_homing_test(args):
    """Home the axes N times, each cycle's success and time, and a summary.

    Exits 1 when the scope has no axis to test, the startup home left an
    axis under test without a position, or any cycle failed.
    """
    with _session_on_this_scope(args.simulate, move=True) as session:
        passed = _homing_test(session.scope.motion, session.scope.capabilities.axes, args)
    if not passed:
        sys.exit(1)


def _homing_test(motion, present: tuple[Axis, ...], args) -> bool:
    print(f'Present axes: {" ".join(present) or "none"}')
    if args.axes:
        axes = [Axis(a) for a in args.axes]
        missing = [a for a in axes if a not in present]
        if missing:
            print(f'WARNING: Requested axes {" ".join(missing)} not present, skipping')
            axes = [a for a in axes if a in present]
    else:
        axes = list(present)

    if not axes:
        print('ERROR: No axes to test.')
        sys.exit(1)

    if axes in ([Axis.X], [Axis.Y]):
        # Neither motor firmware has a single-axis X or Y home; XY
        # homes only as part of HOME.
        print('ERROR: X and Y home only together, through HOME. Use --axes X Y.')
        sys.exit(1)

    # The startup motion's home is the first; one that failed left its axes
    # without a position, and every cycle would fail on it.
    unhomed = [a for a in axes if a in motion.axes_without_position]
    if unhomed:
        print(f'FAIL: The startup home left {" ".join(unhomed)} without a position')
        sys.exit(1)

    target = _home_target(axes)
    n_cycles = args.cycles
    print(f'\nStarting {n_cycles} homing cycles on axes {" ".join(axes)} (home {target})')
    print(f'Move between cycles: {args.move_between}')
    print(f'{"=" * 70}')

    results = []
    for cycle in range(1, n_cycles + 1):
        errors = _move_away(motion, axes) if args.move_between else []
        t0 = time.monotonic()
        try:
            motion.home(target, restore=False)
        except LumascopeError as e:
            errors.append(f'Home failed: {e}')
        dt = (time.monotonic() - t0) * 1000
        results.append({'cycle': cycle, 'errors': errors, 'home_time_ms': dt})
        status = 'FAIL' if errors else 'OK'
        extra = f'  ** {"; ".join(errors)}' if errors else ''
        print(f'[{cycle:3d}/{n_cycles}] {status}  {dt:6.0f}ms{extra}')

    return _print_homing_summary(results)


def _print_homing_summary(results) -> bool:
    """Print the summary; True when every cycle passed."""
    n = len(results)
    if n == 0:
        print('No results.')
        return True

    failures = [r for r in results if r['errors']]
    times = [r['home_time_ms'] for r in results]

    print(f'\n{"=" * 70}')
    print('HOMING ENDURANCE TEST SUMMARY')
    print(f'{"=" * 70}')
    print(f'Cycles: {n}')
    print(f'Passed: {n - len(failures)}')
    print(f'Failed: {len(failures)}')
    print(f'Pass rate: {100 * (n - len(failures)) / n:.1f}%')
    print()
    print('Homing time (ms):')
    print(f'  Min:  {min(times):.0f}')
    print(f'  Max:  {max(times):.0f}')
    print(f'  Mean: {sum(times) / len(times):.0f}')

    if failures:
        print('\nFAILURES:')
        for r in failures:
            print(f'  Cycle {r["cycle"]}: {"; ".join(r["errors"])}')

    print(f'{"=" * 70}')
    return not failures


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    # The tool owns its process, and its file commands drive the board with
    # no session, so it starts the logging itself: the board traffic lands
    # in the log folder.
    from _lumascope.lvp_logger import start_program_logging

    start_program_logging()
    parser = argparse.ArgumentParser(
        description='Firmware management tools (uses production drivers)'
    )
    sub = parser.add_subparsers(dest='command', help='Available commands')

    # info
    simulated = argparse.ArgumentParser(add_help=False)
    simulated.add_argument(
        '--simulate',
        choices=[f.value for f in SimulatorFirmware],
        default=None,
        help='Run on the simulated scope, its motor board on this firmware',
    )

    sub.add_parser(
        'info', parents=[simulated], help="The motor board's identity, the stage not moved"
    )

    # backup
    p_backup = sub.add_parser('backup', help='Backup every file on the board')
    p_backup.add_argument('--board', choices=('motor', 'led'), default='motor')
    p_backup.add_argument(
        '--output',
        '-o',
        default=None,
        help='Output directory (default: build/config_backup_<timestamp>)',
    )

    # restore
    p_restore = sub.add_parser(
        'restore', help='Back the board up, then put a backup or a plain folder of files on it'
    )
    p_restore.add_argument(
        'folder', help='A backup (MANIFEST.json and files/) or a plain folder of files'
    )
    p_restore.add_argument('--board', choices=('motor', 'led'), default='motor')
    p_restore.add_argument(
        '--output', '-o', default=None, help='Backup folder (default: build/board_backup_<time>)'
    )

    # erase
    p_erase = sub.add_parser(
        'erase',
        help='Recovery only: back up the motor board, erase it and leave it in its bootloader',
    )
    p_erase.add_argument('--erase-image', required=True, help='The erase .uf2')
    p_erase.add_argument(
        '--without-backup',
        action='store_true',
        help='Erase a board no backup could be taken of (already in its bootloader, or '
        'no session let in)',
    )
    p_erase.add_argument(
        '--output', '-o', default=None, help='Backup folder (default: build/board_backup_<time>)'
    )

    # bring-up
    p_up = sub.add_parser(
        'bring-up', help='The motor board to the 5.0 build with its unit file, its files kept'
    )
    p_up.add_argument(
        'unit_folder',
        nargs='?',
        default=None,
        help="The folder holding the unit's motorconfig2.json (default: the board's own, made "
        "from its field firmware's motorconfig.json when it holds none)",
    )
    p_up.add_argument('--runtime', required=True, help='The MicroPython .uf2')
    p_up.add_argument(
        '--output', '-o', default=None, help='Backup folder (default: build/board_backup_<time>)'
    )

    # push-ini
    p_ini = sub.add_parser('push-ini', help='Back up the motor board, then push INI files')
    p_ini.add_argument(
        '--files', nargs='+', default=None, help='Specific INI files to push (default: all 3)'
    )
    p_ini.add_argument(
        '--output',
        '-o',
        default=None,
        help='Backup folder (default: build/config_backup_<timestamp>)',
    )
    p_ini.add_argument(
        '--dry-run', action='store_true', help='Say what would be written; open no port'
    )

    # homing-test
    p_home = sub.add_parser('homing-test', parents=[simulated], help='Homing endurance test')
    p_home.add_argument(
        '--cycles', type=int, default=50, help='Number of homing cycles (default: 50)'
    )
    p_home.add_argument(
        '--axes',
        nargs='+',
        type=str.upper,
        choices=[a.value for a in Axis],
        default=None,
        help='Axes to test (default: all present)',
    )
    p_home.add_argument(
        '--move-between',
        action='store_true',
        default=True,
        help='Move away from home between cycles (default: True)',
    )
    p_home.add_argument(
        '--no-move-between',
        action='store_false',
        dest='move_between',
        help='Skip intermediate moves',
    )

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(1)

    commands = {
        'info': cmd_info,
        'backup': cmd_backup,
        'restore': cmd_restore,
        'erase': cmd_erase,
        'bring-up': cmd_bring_up,
        'push-ini': cmd_push_ini,
        'homing-test': cmd_homing_test,
    }
    commands[args.command](args)


if __name__ == '__main__':
    main()
