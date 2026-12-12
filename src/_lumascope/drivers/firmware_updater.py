# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The install of a 5.0 build on an LED board, in one file session.

The LED board's MicroPython cannot be changed in the field, so its update is
files alone: the build's modules, a ``trial`` marker and its ``main.py``,
written through `BoardFiles` on the port the scope's LED board was on, with
no driver holding it. Three steps, each raising `FirmwareUpdateFailedError`
with its reason when it fails:

1. The board is judged and backed up, and nothing on it changes: a 5.0
   board must state the board and the ``uid`` the request recorded, the
   board's MicroPython must load the build's ``.mpy`` format, its root must
   hold no folder, and every file in it is read into the backup folder with
   a manifest of each file's size and hash.
2. The install: the markers and the temporary files of an earlier session
   removed, then ``main.py``, so a start before the install ends runs
   nothing, then every other code file that is not the build's, so no
   source module shadows a compiled one and no old ``boot.py`` runs first;
   each module written, ``trial``, and the build's ``main.py`` last; then
   the ``.bak`` of each name written removed. Every other file, a unit's
   calibration among them, stays as it was.
3. The read-back: the close restarts the board, and the firmware's own
   ``INFO`` answer must state the build installed, and the calibration
   taken when the board held one.

Nothing is restored: the install changes code alone, and the backup is for
a person, or support, to read.
"""

import ast
import hashlib
import json
import logging
import pathlib

from _lumascope.drivers.board_files import BoardFiles, stated_by_a_5_0_board
from _lumascope.drivers.exceptions import (
    BoardReportedError,
    FirmwareUpdateFailedError,
    HardwareError,
)
from _lumascope.drivers.firmware_packages import FirmwarePackage
from _lumascope.drivers.serial_backend import SerialBackend
from _lumascope.lib.lumascope_error import system_words

# Under LVP, never ``__name__``: a session's logging hangs the bundle on
# LumaViewPro's own logger, LVP, so a logger named for this
# module would write nowhere a support bundle collects.
logger = logging.getLogger('LVP.firmware_updater')

_LABEL = '[Update]'

# The markers `commands.run()` reads at a build's start: ``trial`` starts the
# build once on trial, ``tried`` is a trial that never answered.
TRIAL = 'trial'
TRIED = 'tried'

# The board's calibration, which the 5.0 LED build states it took as ``cal=1``.
_CALIBRATION = 'cal.json'

# Prints the board's MicroPython version and the .mpy format it loads. The
# runtimes before 1.19 name the format ``mpy``; its low byte is the version.
_RUNTIME_ON_BOARD = (
    'import sys\n'
    "m=getattr(sys.implementation,'_mpy',getattr(sys.implementation,'mpy',0))\n"
    "print(repr(('.'.join(str(n) for n in sys.implementation.version[:3]),m&255)))\n"
)

_CODE_SUFFIXES = ('.py', '.mpy')


def install_led_build(
    backend: SerialBackend,
    port: str,
    package: FirmwarePackage,
    *,
    uid: str | None,
    backup_to: pathlib.Path,
) -> None:
    """Install ``package`` on the LED board on ``port``.

    Args:
        backend: The serial backend the port is on.
        port: The port the scope's LED board was on, by name.
        package: The build to install.
        uid: The ``uid`` the board stated when the update was asked for, a
            5.0 board's; None for a field or 3.0 board, which states none
            and is the LED board by its port.
        backup_to: The folder the board's files are backed up to, which
            must not exist yet.

    Raises:
        FirmwareUpdateFailedError: the step that failed, by its reason.
    """
    logger.info(f'{_LABEL} {port}: installing build {package.build}, backup to {backup_to}')
    try:
        files = BoardFiles(backend, port, _LABEL)
    except HardwareError as ex:
        raise FirmwareUpdateFailedError('backup_failed', str(ex)) from ex
    with files:
        held = _judge_and_back_up(files, port, package, uid, backup_to)
        _install(files, package, held, backup_to)
        _read_back(files, package, held, backup_to)
    logger.info(f'{_LABEL} {port}: build {package.build} installed and answering')


def _judge_and_back_up(
    files: BoardFiles,
    port: str,
    package: FirmwarePackage,
    uid: str | None,
    backup_to: pathlib.Path,
) -> list[str]:
    """Step 1: the names the board held, every one now in ``backup_to``.

    Raises:
        FirmwareUpdateFailedError: ``not_the_board_asked``,
            ``runtime_not_supported``, ``board_holds_a_folder`` or
            ``backup_failed``; nothing on the board has changed.
    """
    stated = stated_by_a_5_0_board(files.opened)
    if uid is None:
        if stated is not None:
            raise FirmwareUpdateFailedError(
                'not_the_board_asked',
                f'{port} answers as a 5.0 board, and the update was asked for a board on '
                'another firmware',
            )
    elif stated is None or stated.get('board') != package.board or stated.get('uid') != uid:
        raise FirmwareUpdateFailedError(
            'not_the_board_asked', f'{port} answered {files.opened!r}, not board {uid}'
        )
    try:
        version, mpy = ast.literal_eval(files.run(_RUNTIME_ON_BOARD).decode().strip())
        listing = files.listing()
    except HardwareError as ex:
        raise FirmwareUpdateFailedError('backup_failed', str(ex)) from ex
    if mpy != package.mpy_version:
        raise FirmwareUpdateFailedError(
            'runtime_not_supported',
            f'MicroPython {version} loads .mpy format {mpy}; the firmware is format '
            f'{package.mpy_version}',
        )
    folders = [name for name, is_folder in listing if is_folder]
    if folders:
        raise FirmwareUpdateFailedError('board_holds_a_folder', ', '.join(folders))
    held = [name for name, _ in listing]
    try:
        (backup_to / 'files').mkdir(parents=True)
        backed_up = {}
        for name in held:
            data = files.read(name)
            (backup_to / 'files' / name).write_bytes(data)
            backed_up[name] = {'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
        (backup_to / 'MANIFEST.json').write_text(
            json.dumps(
                {
                    'port': port,
                    'micropython': version,
                    'mpy': mpy,
                    'answered': list(files.opened),
                    'files': backed_up,
                },
                indent=2,
            )
        )
    except (HardwareError, OSError) as ex:
        raise FirmwareUpdateFailedError('backup_failed', system_words(ex)) from ex
    logger.info(f'{_LABEL} backed up {len(held)} files to {backup_to}')
    return held


def _install(
    files: BoardFiles, package: FirmwarePackage, held: list[str], backup_to: pathlib.Path
) -> None:
    """Step 2: the build, ``trial`` and its ``main.py`` written.

    Raises:
        FirmwareUpdateFailedError: ``install_failed``.
    """
    leftovers = [name for name in held if name in (TRIAL, TRIED) or name.endswith('.tmp')]
    stray_code = [
        name
        for name in held
        if name.endswith(_CODE_SUFFIXES) and name not in package.files and name != 'main.py'
    ]
    modules = [name for name in package.files if name != 'main.py']
    try:
        files.remove(leftovers)
        files.remove(['main.py'])
        files.remove(stray_code)
        for name in modules:
            files.write(name, package.files[name])
        files.write(TRIAL, b'')
        files.write('main.py', package.files['main.py'])
        files.remove([f'{name}.bak' for name in (*modules, TRIAL, 'main.py')])
    except HardwareError as ex:
        raise FirmwareUpdateFailedError('install_failed', str(ex), backup=backup_to) from ex


def _read_back(
    files: BoardFiles, package: FirmwarePackage, held: list[str], backup_to: pathlib.Path
) -> None:
    """Step 3: the restarted firmware states the build installed.

    Raises:
        FirmwareUpdateFailedError: ``firmware_did_not_start``,
            ``firmware_did_not_answer``, ``not_the_build_installed`` or
            ``calibration_not_taken``.
    """
    try:
        answered = files.close()
    except BoardReportedError as ex:
        raise FirmwareUpdateFailedError('firmware_did_not_start', str(ex), backup=backup_to) from ex
    except HardwareError as ex:
        raise FirmwareUpdateFailedError(
            'firmware_did_not_answer', str(ex), backup=backup_to
        ) from ex
    stated = stated_by_a_5_0_board(answered)
    if stated is None or (stated.get('board'), stated.get('build')) != (
        package.board,
        package.build,
    ):
        raise FirmwareUpdateFailedError(
            'not_the_build_installed',
            f'it answered {answered!r}; the build installed is {package.build}',
            backup=backup_to,
        )
    if _CALIBRATION in held and stated.get('cal') != '1':
        raise FirmwareUpdateFailedError(
            'calibration_not_taken',
            f'the board holds {_CALIBRATION} and its firmware states cal={stated.get("cal")}',
            backup=backup_to,
        )
