#!/usr/bin/env python3
# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Firmware management tools -- bring-up, erase, backup, restore, INI push, homing validation.

All tools use the production driver stack (SerialBoard/MotorBoard/LEDBoard,
BoardFiles for a board's files, and the bootloader driver for a .uf2).
A 5.0 build is installed by src/_lumascope/drivers/firmware_updater.py,
on an LED board by its update and on a motor board by bring-up here.

Usage:
    python -m tools.firmware_tools bring-up <unit folder> --runtime <uf2>
                                                        # a motor board to the 5.0 build with
                                                        # the unit's file, its own files kept
    python -m tools.firmware_tools erase --erase-image <uf2>
                                                        # recovery only: backed up, erased,
                                                        # left unprovisioned
    python -m tools.firmware_tools backup [--board led] # backup every file on the board
    python -m tools.firmware_tools restore <folder> [--board led]
                                                        # the board backed up, then a backup
                                                        # or a plain folder of files put on it
    python -m tools.firmware_tools push-ini [--dry-run] # backup, then push latest INI files
    python -m tools.firmware_tools homing-test          # 50-cycle homing endurance
    python -m tools.firmware_tools homing-test --cycles 100 --axes Z T
    python -m tools.firmware_tools info                 # show board info
"""

import argparse
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

# This checkout's own API, whatever lumascope.pth the interpreter holds.
_LVP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_LVP_ROOT / 'src'))

from _lumascope.drivers import bootloader
from _lumascope.drivers.board_files import BoardFiles
from _lumascope.drivers.exceptions import (
    BoardBootloaderError,
    FirmwareUpdateFailedError,
    HardwareError,
)
from _lumascope.drivers.firmware_packages import MOTOR_BUILD, read_package
from _lumascope.drivers.firmware_updater import (
    back_up_board,
    install_motor_build,
    read_unit_file,
    restore_board,
)
from _lumascope.drivers.motorboard import MotorBoard
from _lumascope.drivers.serial_backend import EL0940_MOTOR_USB_ID, PYSERIAL, SerialBackend
from _lumascope.modules.motor_defaults import read_motor_defaults
from _lumascope.modules.path_utils import resolve_data_file


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _connect_motor_board():
    """Connect to motor board using production MotorBoard driver."""
    board = MotorBoard(
        motorconfig_defaults=read_motor_defaults(resolve_data_file('motorconfig_defaults.json'))
    )
    if not board.found:
        vid, pid = EL0940_MOTOR_USB_ID
        print(f'ERROR: Motor board not found (VID=0x{vid:04X}, PID=0x{pid:04X})')
        sys.exit(1)
    board.connect()
    if not board.is_connected():
        print('ERROR: Failed to connect to motor board')
        sys.exit(1)
    return board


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
    """Show board info via FULLINFO."""
    board = _connect_motor_board()
    try:
        try:
            print(board.exchange_command('FULLINFO', response_numlines=1))
        except HardwareError as e:
            print(f'ERROR: No response from FULLINFO: {e}')
    finally:
        board.disconnect()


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


def erase(
    backend: SerialBackend, erase_image: Path, backup_to: Path, told: Callable[[str], None]
) -> tuple[Path, list[str] | None]:
    """The motor board backed up when a session enters it, then erased, and
    left waiting in its bootloader: unprovisioned. A recovery, for a board
    no bring-up can reach; never a step of one, since it takes every file
    the board holds of its own.

    Returns:
        Its drive, and each file's path backed up; None when no backup was
        taken.

    Raises:
        BoardBootloaderError: the bootloader step that failed, by its reason.
        FirmwareUpdateFailedError: ``backup_failed``; nothing on the board
            changed.
        HardwareError: the board answered, and its answer was damaged.
    """
    told(f'Backup folder: {backup_to}')
    done = _step(told, 'To the bootloader')
    drive, backed_up = bootloader.to_the_bootloader(backend, backup_to, told)
    done(f'in its bootloader at {drive}')
    done = _step(told, f'Erasing with {erase_image.name}')
    drive = bootloader.copy_erase_image(erase_image, drive)
    done(f'erased, waiting in its bootloader at {drive}')
    return drive, backed_up


def bring_up(
    backend: SerialBackend,
    unit_folder: Path,
    runtime: Path,
    backup_to: Path,
    told: Callable[[str], None],
) -> str:
    """The motor board from any state to the 5.0 build this LumaViewPro
    carries, holding the unit's ``motorconfig2.json``.

    The unit's file is read before anything is touched; then the board is
    backed up and sent to its bootloader, its MicroPython copied on, and
    the build installed with the unit's file. The board is not erased: its
    own files (`motorconfig.json`, the INIs, a calibration) stay on it, and
    the install removes the code the build does not carry.

    Returns:
        What the running build states of its motors.

    Raises:
        FirmwareUpdateFailedError: ``no_unit_file`` before anything is
            touched, or the install's step that failed.
        BoardBootloaderError: the bootloader step that failed, by its reason.
        HardwareError: the board answered, and its answer was damaged.
        OSError, ValueError: the build carried cannot be read.
    """
    unit_file = read_unit_file(unit_folder)
    package = read_package(MOTOR_BUILD)
    told(f'Unit file: {unit_folder / "motorconfig2.json"}; build {package.build}')
    told(f'Backup folder: {backup_to}')
    done = _step(told, 'To the bootloader')
    drive, backed_up = bootloader.to_the_bootloader(backend, backup_to, told)
    done(f'in its bootloader at {drive}')
    done = _step(told, f'MicroPython from {runtime.name}')
    port = bootloader.copy_runtime(runtime, drive, backend)
    done(f'answering on {port}')
    done = _step(told, f'Installing build {package.build} with the unit file')
    motors = install_motor_build(
        backend,
        port,
        package,
        unit_file=unit_file,
        backed_up_to=backup_to if backed_up is not None else None,
    )
    done(f'build {package.build} running, motors={motors}')
    return motors


def _run_on_the_board(step: Callable[[], object]) -> None:
    """Run a bring-up or an erase; a failure is printed and exits 1."""
    try:
        step()
    except (BoardBootloaderError, FirmwareUpdateFailedError, HardwareError, OSError) as e:
        print(f'ERROR: {e}')
        sys.exit(1)


def cmd_erase(args):
    """Back up the motor board, erase it and leave it in its bootloader."""
    backup_to = Path(args.output) if args.output else _timestamped('board_backup')
    _run_on_the_board(lambda: erase(PYSERIAL, Path(args.erase_image), backup_to, print))


def cmd_bring_up(args):
    """Bring the motor board up from any state to the 5.0 build."""
    backup_to = Path(args.output) if args.output else _timestamped('board_backup')
    _run_on_the_board(
        lambda: bring_up(
            PYSERIAL,
            Path(args.unit_folder),
            Path(args.runtime),
            backup_to,
            print,
        )
    )


# ---------------------------------------------------------------------------
# push-ini
# ---------------------------------------------------------------------------


def cmd_push_ini(args):
    """Push latest INI files from data/firmware/ to motor board, backing the
    board up first; with ``--dry-run``, say what would be written and open
    no port.

    Exits 1, saying what failed, when the session or a write fails; a file
    the board's hash does not confirm is a failed write."""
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


def _get_position_steps(board, axis):
    """Read raw step position for an axis."""
    return board.current_pos_steps(axis)


def _move_to_step(board, axis, position, timeout=30):
    """Move an axis to an absolute step position through the driver and wait.

    Returns:
        str | None: What went wrong, or None when the axis arrived.
    """
    try:
        board.move(axis, position)
        arrived = board.wait_for_position(axis, timeout=timeout)
    except HardwareError as e:
        return str(e)
    if not arrived:
        return f'{axis} move-away timeout'
    return None


def _home(board, axes):
    """Home the axes under test through the driver's own home calls, so
    the tool waits as long as LumaViewPro does and believes the same
    replies. Z and T home alone; anything else is a full HOME.

    Returns:
        tuple: (success, response, duration_ms).
    """
    t0 = time.monotonic()
    try:
        if axes == ['Z']:
            board.zhome()
        elif axes == ['T']:
            board.thome()
        else:
            board.home()
    except HardwareError as e:
        return False, str(e), (time.monotonic() - t0) * 1000
    return True, 'home complete', (time.monotonic() - t0) * 1000


def cmd_homing_test(args):
    """Run homing endurance test -- N cycles, check position repeatability."""
    # Per-axis tolerances (steps). XY Hall effect sensors have inherent
    # hysteresis; Z/T optical interrupters are very repeatable.
    TOLERANCE = {
        'X': 10000,  # ~0.5mm -- XY Hall sensor hysteresis
        'Y': 10000,
        'Z': 50,  # very repeatable (optical, slow double-pass)
        'T': 200,  # turret detent repeatability
    }

    board = _connect_motor_board()

    try:
        # Detect axes
        present = board.detect_present_axes()
        print(f'Present axes: {present}')

        if args.axes:
            axes = [a.upper() for a in args.axes]
            missing = [a for a in axes if a not in present]
            if missing:
                print(f'WARNING: Requested axes {missing} not present, skipping')
                axes = [a for a in axes if a in present]
        else:
            axes = present

        if not axes:
            print('ERROR: No axes to test.')
            sys.exit(1)

        if axes in (['X'], ['Y']):
            # Neither motor firmware has a single-axis X or Y home; XY
            # homes only as part of HOME.
            print('ERROR: X and Y home only together, through HOME. Use --axes X Y.')
            sys.exit(1)

        n_cycles = args.cycles
        move_between = args.move_between

        # Initial home to establish reference
        print('\n--- Initial home (establishing reference) ---')
        ok, resp, dt = _home(board, axes)

        if not ok:
            print(f'FAIL: Initial home failed: {resp}')
            sys.exit(1)

        ref_positions = {}
        for axis in axes:
            try:
                ref_positions[axis] = _get_position_steps(board, axis)
            except HardwareError as e:
                print(f'ERROR: Cannot read {axis} position: {e}')
                sys.exit(1)

        print(f'Reference positions: {ref_positions}')
        print(f'Initial home took {dt:.0f}ms')

        # Move-away targets
        move_targets = {}
        for axis in axes:
            if axis == 'Z':
                move_targets[axis] = ref_positions[axis] + 3000
            elif axis == 'T':
                move_targets[axis] = ref_positions[axis] + 2000
            else:  # X, Y
                move_targets[axis] = ref_positions[axis] + 5000

        print(f'\nStarting {n_cycles} homing cycles on axes {axes}')
        print(f'Move between cycles: {move_between}')
        if move_between:
            print(f'Move-away targets: {move_targets}')
        print(f'{"=" * 70}')

        results = []
        for cycle in range(1, n_cycles + 1):
            cycle_result = {
                'cycle': cycle,
                'success': True,
                'errors': [],
                'positions': {},
                'position_deltas': {},
                'home_time_ms': 0,
            }

            # Move away from home if requested
            if move_between:
                for axis in axes:
                    error = _move_to_step(board, axis, move_targets[axis], timeout=20)
                    if error:
                        cycle_result['errors'].append(error)
                time.sleep(0.2)

            # Home
            ok, resp, dt = _home(board, axes)

            cycle_result['home_time_ms'] = dt

            if not ok:
                cycle_result['success'] = False
                cycle_result['errors'].append(f'Home failed: {resp}')
            else:
                for axis in axes:
                    try:
                        pos = _get_position_steps(board, axis)
                    except HardwareError as e:
                        cycle_result['success'] = False
                        cycle_result['errors'].append(f'{axis} position read failed: {e}')
                        continue
                    cycle_result['positions'][axis] = pos
                    delta = pos - ref_positions[axis]
                    cycle_result['position_deltas'][axis] = delta
                    tol = TOLERANCE.get(axis, 200)
                    if abs(delta) > tol:
                        cycle_result['success'] = False
                        cycle_result['errors'].append(
                            f'{axis} position drift: {delta} steps '
                            f'(ref={ref_positions[axis]}, actual={pos})'
                        )

            results.append(cycle_result)

            # Print status
            status = 'OK' if cycle_result['success'] else 'FAIL'
            deltas = ' '.join(f'{a}={cycle_result["position_deltas"].get(a, "?")}' for a in axes)
            errors = '; '.join(cycle_result['errors']) if cycle_result['errors'] else ''
            extra = f'  ** {errors}' if errors else ''
            print(f'[{cycle:3d}/{n_cycles}] {status}  {dt:6.0f}ms  deltas: {deltas}{extra}')

        # Print summary
        _print_homing_summary(results, axes)

    finally:
        board.disconnect()


def _print_homing_summary(results, axes):
    """Print homing endurance test summary."""
    n = len(results)
    if n == 0:
        print('No results.')
        return

    passed = sum(1 for r in results if r['success'])
    failed = n - passed
    times = [r['home_time_ms'] for r in results]

    print(f'\n{"=" * 70}')
    print('HOMING ENDURANCE TEST SUMMARY')
    print(f'{"=" * 70}')
    print(f'Cycles: {n}')
    print(f'Passed: {passed}')
    print(f'Failed: {failed}')
    print(f'Pass rate: {100 * passed / n:.1f}%')
    print()
    print('Homing time (ms):')
    print(f'  Min:  {min(times):.0f}')
    print(f'  Max:  {max(times):.0f}')
    print(f'  Mean: {sum(times) / len(times):.0f}')
    print()

    for axis in axes:
        deltas = [r['position_deltas'].get(axis, 0) for r in results if r['success']]
        if deltas:
            print(f'{axis} position delta (steps from reference):')
            print(f'  Min:  {min(deltas)}')
            print(f'  Max:  {max(deltas)}')
            print(f'  Mean: {sum(deltas) / len(deltas):.1f}')
        else:
            print(f'{axis}: no successful cycles')

    if failed:
        print('\nFAILURES:')
        for r in results:
            if not r['success']:
                print(f'  Cycle {r["cycle"]}: {"; ".join(r["errors"])}')

    print(f'{"=" * 70}')
    return failed == 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    # The tool owns its process and drives the board with no session, so it
    # starts the logging itself: the board traffic lands in the log folder.
    from _lumascope.lvp_logger import start_program_logging

    start_program_logging()
    parser = argparse.ArgumentParser(
        description='Firmware management tools (uses production drivers)'
    )
    sub = parser.add_subparsers(dest='command', help='Available commands')

    # info
    sub.add_parser('info', help='Show motor board info')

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
        '--output', '-o', default=None, help='Backup folder (default: build/board_backup_<time>)'
    )

    # bring-up
    p_up = sub.add_parser(
        'bring-up', help='The motor board to the 5.0 build with its unit file, its files kept'
    )
    p_up.add_argument('unit_folder', help="The folder holding the unit's motorconfig2.json")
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
    p_home = sub.add_parser('homing-test', help='Homing endurance test')
    p_home.add_argument(
        '--cycles', type=int, default=50, help='Number of homing cycles (default: 50)'
    )
    p_home.add_argument(
        '--axes', nargs='+', default=None, help='Axes to test (default: all present)'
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
