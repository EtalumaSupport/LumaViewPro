# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The install of a 5.0 build on a board, through `BoardFiles`.

Two installs share their steps: the LED board's update in the field
(`install_led_build`) and a motor board's bring-up (`install_motor_build`).
Each step raises `FirmwareUpdateFailedError` with its reason when it fails:

1. The board is judged and, for the LED board, backed up in the same session,
   and nothing on it changes: a 5.0 LED board must state the board and the
   ``uid`` the request recorded, the board's MicroPython must load the
   build's ``.mpy`` format, and its root must hold no folder. The backup
   (`back_up`) reads every file into the backup folder with a manifest of
   each file's size and hash. A motor board comes to its install with its
   files backed up and its MicroPython just copied on (`bootloader.bring_up`),
   so its install judges it alone: it must run the very MicroPython the
   build names, and no failure says the board is as it was.
2. The install: the markers and the temporary files of an earlier session
   removed, then ``main.py``, so a start before the install ends runs
   nothing, then every other code file that is not the build's, so no
   source module shadows a compiled one and no old ``boot.py`` runs first;
   the unit's files written, each module, ``trial``, and the build's
   ``main.py`` last. Every other file, an LED unit's calibration and its
   own ``.bak`` files among them, stays as it was.
3. The read-back: the close restarts the board, and the firmware's own
   ``INFO`` answer must state the build installed. An LED board that held
   a calibration must state it took it; a motor board must state every motor
   driver healthy, and answer ``CONFIG``, which it refuses when it could not
   take its unit file.

The install restores nothing after itself: it changes code and the unit's
file alone. `restore_board` is the backup's reader: it puts a backup, or a
folder of files, back on a board, backing the board up first.
"""

import hashlib
import json
import logging
import pathlib
from collections.abc import Mapping
from dataclasses import dataclass

from _lumascope.drivers.board_link import REPLY_TIMEOUT_S, BoardLink
from _lumascope.drivers.board_files import BoardFiles, firmware_stated, stated_by_a_5_0_board
from _lumascope.drivers.exceptions import (
    BoardNoReplyError,
    BoardReportedError,
    FirmwareUpdateFailedError,
    HardwareError,
)
from _lumascope.drivers.firmware_packages import FirmwarePackage
from _lumascope.drivers.serial_backend import SERIAL_PORT_ERRORS, SerialBackend
from _lumascope.drivers.unit_file import (
    FIELD_UNIT_FILE,
    MOTOR_UNIT_FILE,
    judged,
    migrated,
    stated_in,
    unit_file_bytes,
)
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

_CODE_SUFFIXES = ('.py', '.mpy')


@dataclass(frozen=True)
class _OnBoard:
    """What a session read of a board before anything on it changed.

    Attributes:
        micropython: Its MicroPython's version.
        mpy: The .mpy format it loads.
        listing: Each name in its root, with whether it is a folder.
    """

    micropython: str
    mpy: int
    listing: tuple[tuple[str, bool], ...]

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.listing]

    @property
    def folders(self) -> list[str]:
        return [name for name, is_folder in self.listing if is_folder]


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
    with _session(backend, port, package.board) as files:
        _judge_the_board_asked(files, port, package, uid)
        on_board = _judged(files, package)
        _write_backup(files, port, package.board, on_board, backup_to)
        _install(files, package, {}, on_board.names, backup_to)
        _read_back(files, package, backup_to, calibration_held=_CALIBRATION in on_board.names)
    logger.info(f'{_LABEL} {port}: build {package.build} installed and answering')


def install_motor_build(
    backend: SerialBackend,
    port: str,
    package: FirmwarePackage,
    *,
    unit_file: bytes,
    backed_up_to: pathlib.Path | None,
) -> None:
    """Install ``package`` and the unit's file on the motor board on ``port``.

    The board is one a bring-up has just put its runtime on, so it is
    judged for its runtime and its root alone, and not backed up again.

    Args:
        backend: The serial backend the port is on.
        port: The motor board's port, by name.
        package: The motor build.
        unit_file: The unit's ``motorconfig2.json``, as `read_unit_file`
            read it.
        backed_up_to: The folder the board's files were backed up to before
            its runtime was copied on, which the failures name; None when
            there was no backup, a board that answered nothing.

    Raises:
        FirmwareUpdateFailedError: the step that failed, by its reason.
    """
    logger.info(f'{_LABEL} {port}: installing build {package.build} with the unit file')
    try:
        files = BoardFiles(backend, port, _LABEL)
    except HardwareError as ex:
        raise _not_begun(package, str(ex), backed_up_to) from ex
    with files:
        on_board = _judged_after_the_copy(files, package, backed_up_to)
        _install(files, package, {MOTOR_UNIT_FILE: unit_file}, on_board.names, backed_up_to)
        stated = _read_back(files, package, backed_up_to, calibration_held=False)
    _judge_the_motor_board(backend, port, package, stated, backed_up_to)
    logger.info(f'{_LABEL} {port}: build {package.build} installed, its motor drivers ok')


def read_unit_file(folder: pathlib.Path) -> bytes:
    """The unit's ``motorconfig2.json`` in ``folder``, which may be a
    backup's ``files`` folder: no other file of it is read. It is judged
    (`unit_file.judged`) and given as the board is to hold it.

    Raises:
        FirmwareUpdateFailedError: ``no_unit_file`` or
            ``unit_file_refused``, before any board is touched.
    """
    try:
        data = (folder / MOTOR_UNIT_FILE).read_bytes()
    except OSError as ex:
        raise FirmwareUpdateFailedError(
            'no_unit_file',
            f'{folder / MOTOR_UNIT_FILE} cannot be read ({system_words(ex)})',
            board='motor',
        ) from ex
    try:
        return unit_file_bytes(judged(data))
    except ValueError as ex:
        raise FirmwareUpdateFailedError(
            'unit_file_refused', f'{folder / MOTOR_UNIT_FILE}: {ex}', board='motor'
        ) from ex


def board_unit_file(backend: SerialBackend, port: str) -> tuple[bytes, tuple[str, ...]]:
    """The unit's ``motorconfig2.json`` from the motor board on ``port``
    itself: the one it holds, else one made from its ``motorconfig.json``
    (`unit_file.migrated`). Nothing on the board changes.

    Returns:
        The file, and what a person should know of it, a line each.

    Raises:
        FirmwareUpdateFailedError: ``backup_failed``, the board could not be
            read; ``no_unit_file``, it holds neither file;
            ``unit_file_not_made``, one could not be made from its own.
    """
    with _session(backend, port, 'motor') as files:
        held = _read(files, 'motor').names
        name = MOTOR_UNIT_FILE if MOTOR_UNIT_FILE in held else FIELD_UNIT_FILE
        if name not in held:
            raise FirmwareUpdateFailedError(
                'no_unit_file',
                f'the board holds no {MOTOR_UNIT_FILE} and no {FIELD_UNIT_FILE} to make it from',
                board='motor',
            )
        try:
            data = files.read(name)
        except HardwareError as ex:
            raise FirmwareUpdateFailedError('backup_failed', str(ex), board='motor') from ex
    if name == MOTOR_UNIT_FILE:
        return data, ()
    try:
        made = migrated(stated_in(data))
    except ValueError as ex:
        raise FirmwareUpdateFailedError(
            'unit_file_not_made', f"the board's {FIELD_UNIT_FILE}: {ex}", board='motor'
        ) from ex
    return unit_file_bytes(made.unit), made.notes


def back_up(
    files: BoardFiles,
    port: str,
    board: str,
    backup_to: pathlib.Path,
    *,
    folders_refused: bool = False,
) -> list[str]:
    """Every file the board holds read into ``backup_to``, the files in a
    folder among them, with a manifest of each; nothing on the board
    changes. An erase takes a board's folders with it, so they are read too.

    Args:
        files: The open session.
        port: The board's port, for the manifest.
        board: The board, as a build names it, for the failure's words.
        backup_to: The folder, which must not exist yet.
        folders_refused: Whether a folder in the board's root is refused
            before anything is backed up, for a board about to be installed
            on, whose install refuses one.

    Returns:
        Each file's path from the board's root.

    Raises:
        FirmwareUpdateFailedError: ``backup_failed``; with
            ``folders_refused``, ``board_holds_a_folder``.
    """
    on_board = _read(files, board)
    if folders_refused:
        _refuse_folders(on_board, board)
    return _write_backup(files, port, board, on_board, backup_to)


def back_up_board(
    backend: SerialBackend, port: str, board: str, backup_to: pathlib.Path
) -> list[str]:
    """Every file the board on ``port`` holds read into ``backup_to``, as
    `back_up` reads them, in a session of its own; the board as it was
    after.

    Raises:
        FirmwareUpdateFailedError: ``backup_failed``.
    """
    with _session(backend, port, board) as files:
        return back_up(files, port, board, backup_to)


@dataclass(frozen=True)
class Restored:
    """What a restore left answering.

    Attributes:
        answered: The lines the restarted firmware answered ``INFO`` with.
        checked: Whether they were checked against the firmware a backup
            recorded; False for a plain folder, and for a backup that
            recorded no answer, which has nothing to compare.
        micropython: The board's MicroPython version.
    """

    answered: tuple[str, ...]
    checked: bool
    micropython: str


def restore_board(
    backend: SerialBackend,
    port: str,
    board: str,
    folder: pathlib.Path,
    backup_to: pathlib.Path,
) -> Restored:
    """Put ``folder`` on the ``board`` on ``port``, in one session, the
    board backed up first.

    ``folder`` is a backup, as `back_up` writes one (``MANIFEST.json`` and
    ``files/``), or a plain folder of files. A backup leaves the board
    holding exactly its files, and the firmware that answers must be the
    one its manifest recorded. A plain folder's files are written and the
    code files and the build's markers it lacks removed; every other file
    the board holds stays.

    Args:
        backend: The serial backend the port is on.
        port: The board's port, by name.
        board: The board, as a build names it (``led``, ``motor``).
        folder: The backup, or the plain folder.
        backup_to: The folder the board's files are backed up to first,
            which must not exist yet.

    Raises:
        FirmwareUpdateFailedError: ``backup_damaged`` or
            ``folders_not_restored`` before the board is opened;
            ``backup_failed`` or ``runtime_differs`` with nothing on the
            board changed; ``install_failed``, ``firmware_did_not_start``,
            ``firmware_did_not_answer`` or ``not_the_firmware_restored``
            after it has.
    """
    manifest, wanted = _restore_source(folder, board)
    logger.info(f'{_LABEL} {port}: restoring {folder}, backup to {backup_to}')
    with _session(backend, port, board) as files:
        on_board = _read(files, board)
        _write_backup(files, port, board, on_board, backup_to)
        if manifest is not None and manifest['micropython'] != on_board.micropython:
            raise FirmwareUpdateFailedError(
                'runtime_differs',
                f'the board runs MicroPython {on_board.micropython}; the backup was taken on '
                f'{manifest["micropython"]}',
                board=board,
                backup=backup_to,
            )
        _put(
            files,
            board,
            wanted,
            on_board,
            everything_else=manifest is not None,
            backup_to=backup_to,
        )
        answered = _restarted(
            files, board, backup_to, none_recorded=manifest is not None and not manifest['answered']
        )
    checked = manifest is not None and _same_firmware(
        manifest['answered'], answered, board, backup_to
    )
    logger.info(f'{_LABEL} {port}: {folder} restored, answering {answered!r}')
    return Restored(answered=answered, checked=checked, micropython=on_board.micropython)


def _restore_source(folder: pathlib.Path, board: str) -> tuple[dict | None, dict[str, bytes]]:
    """A restore's folder read: its manifest when it is a backup, else None,
    and each file to write by its name.

    Raises:
        FirmwareUpdateFailedError: ``backup_damaged`` or
            ``folders_not_restored``; no board has been touched.
    """
    try:
        if (folder / 'MANIFEST.json').is_file():
            manifest = json.loads((folder / 'MANIFEST.json').read_text())
            source = folder / 'files'
        else:
            manifest = None
            source = folder
        entries = sorted(source.iterdir())
        folders = [entry.name for entry in entries if entry.is_dir()]
        if folders:
            raise FirmwareUpdateFailedError('folders_not_restored', ', '.join(folders), board=board)
        wanted = {entry.name: entry.read_bytes() for entry in entries}
    except (OSError, ValueError) as ex:
        raise FirmwareUpdateFailedError('backup_damaged', system_words(ex), board=board) from ex
    if manifest is not None:
        recorded = manifest['files']
        held = {
            name: {'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
            for name, data in wanted.items()
        }
        differing = sorted(
            name for name in set(recorded) | set(held) if recorded.get(name) != held.get(name)
        )
        if differing:
            raise FirmwareUpdateFailedError(
                'backup_damaged',
                f'{", ".join(differing)} not as {folder / "MANIFEST.json"} records',
                board=board,
            )
    return manifest, wanted


def _put(
    files: BoardFiles,
    board: str,
    wanted: Mapping[str, bytes],
    on_board: _OnBoard,
    *,
    everything_else: bool,
    backup_to: pathlib.Path,
) -> None:
    """The restore's writes: ``main.py`` removed first, so a start before
    the restore ends runs nothing; the files ``wanted`` lacks removed,
    every one when ``everything_else``, else the code files and the
    markers; each file written, ``main.py`` last.

    Raises:
        FirmwareUpdateFailedError: ``install_failed``.
    """
    lacking = [
        name
        for name, is_folder in on_board.listing
        if not is_folder
        and name not in wanted
        and (everything_else or name.endswith(_CODE_SUFFIXES) or name in (TRIAL, TRIED))
    ]
    try:
        files.remove(['main.py'])
        files.remove(lacking)
        for name, data in wanted.items():
            if name != 'main.py':
                files.write(name, data)
        if 'main.py' in wanted:
            files.write('main.py', wanted['main.py'])
    except HardwareError as ex:
        raise FirmwareUpdateFailedError(
            'install_failed', str(ex), board=board, backup=backup_to
        ) from ex


def _restarted(
    files: BoardFiles, board: str, backup_to: pathlib.Path, *, none_recorded: bool
) -> tuple[str, ...]:
    """The close: the lines the restarted firmware answered.

    Args:
        none_recorded: Whether the backup put back recorded that nothing
            answered: a board at its prompt or silent when it was taken,
            which the restore puts back so, and which answers none.

    Raises:
        FirmwareUpdateFailedError: ``firmware_did_not_start`` or
            ``firmware_did_not_answer``.
    """
    try:
        return files.close()
    except (BoardReportedError, BoardNoReplyError) as ex:
        if none_recorded:
            logger.info(f'{_LABEL} nothing answered after the restore, as recorded: {ex}')
            return ()
        reason = (
            'firmware_did_not_start'
            if isinstance(ex, BoardReportedError)
            else 'firmware_did_not_answer'
        )
        raise FirmwareUpdateFailedError(reason, str(ex), board=board, backup=backup_to) from ex
    except HardwareError as ex:
        raise FirmwareUpdateFailedError(
            'firmware_did_not_answer', str(ex), board=board, backup=backup_to
        ) from ex


def _same_firmware(
    recorded: list[str], answered: tuple[str, ...], board: str, backup_to: pathlib.Path
) -> bool:
    """Whether ``answered`` was checked against the firmware ``recorded``:
    a 5.0 board's ``board=`` and ``build=``, any other firmware's name;
    False when ``recorded`` states neither.

    Raises:
        FirmwareUpdateFailedError: ``not_the_firmware_restored``.
    """
    recorded = tuple(recorded)
    stated = stated_by_a_5_0_board(recorded)
    if stated is not None:
        now = stated_by_a_5_0_board(answered) or {}
        same = (now.get('board'), now.get('build')) == (stated.get('board'), stated.get('build'))
    elif firmware_stated(recorded) is not None:
        same = firmware_stated(answered) == firmware_stated(recorded)
    else:
        return False
    if not same:
        raise FirmwareUpdateFailedError(
            'not_the_firmware_restored',
            f'it answered {answered!r}; the backup recorded {recorded!r}',
            board=board,
            backup=backup_to,
        )
    return True


def _session(backend: SerialBackend, port: str, board: str) -> BoardFiles:
    """A file session on ``port``.

    Raises:
        FirmwareUpdateFailedError: ``backup_failed``: it could not be opened.
    """
    try:
        return BoardFiles(backend, port, _LABEL)
    except HardwareError as ex:
        raise FirmwareUpdateFailedError('backup_failed', str(ex), board=board) from ex


def _judge_the_board_asked(
    files: BoardFiles, port: str, package: FirmwarePackage, uid: str | None
) -> None:
    """The board answered as the board the update was asked for.

    Raises:
        FirmwareUpdateFailedError: ``not_the_board_asked``; nothing on the
            board has changed.
    """
    stated = stated_by_a_5_0_board(files.opened)
    if uid is None:
        if stated is not None:
            raise FirmwareUpdateFailedError(
                'not_the_board_asked',
                f'{port} answers as a 5.0 board, and the update was asked for a board on '
                'another firmware',
                board=package.board,
            )
    elif stated is None or stated.get('board') != package.board or stated.get('uid') != uid:
        raise FirmwareUpdateFailedError(
            'not_the_board_asked',
            f'{port} answered {files.opened!r}, not board {uid}',
            board=package.board,
        )


def _read(files: BoardFiles, board: str) -> _OnBoard:
    """The board's runtime and its root, read.

    Raises:
        FirmwareUpdateFailedError: ``backup_failed``; nothing on the board
            has changed.
    """
    try:
        return _runtime_and_root(files)
    except HardwareError as ex:
        raise FirmwareUpdateFailedError('backup_failed', str(ex), board=board) from ex


def _runtime_and_root(files: BoardFiles) -> _OnBoard:
    """The board's runtime and its root, read.

    Raises:
        HardwareError: as `BoardFiles` raises.
    """
    version, mpy = files.runtime()
    return _OnBoard(micropython=version, mpy=mpy, listing=tuple(files.listing()))


def _refuse_folders(on_board: _OnBoard, board: str) -> None:
    """Refuse a board whose root holds a folder.

    Raises:
        FirmwareUpdateFailedError: ``board_holds_a_folder``; nothing on the
            board has changed.
    """
    if on_board.folders:
        raise FirmwareUpdateFailedError(
            'board_holds_a_folder', ', '.join(on_board.folders), board=board
        )


def _judged(files: BoardFiles, package: FirmwarePackage) -> _OnBoard:
    """The board read, its runtime loading the build and its root holding
    no folder.

    Raises:
        FirmwareUpdateFailedError: ``backup_failed``,
            ``runtime_not_supported`` or ``board_holds_a_folder``; nothing
            on the board has changed.
    """
    on_board = _read(files, package.board)
    if on_board.mpy != package.mpy_version:
        raise FirmwareUpdateFailedError(
            'runtime_not_supported',
            f'MicroPython {on_board.micropython} loads .mpy format {on_board.mpy}; the '
            f'firmware is format {package.mpy_version}',
            board=package.board,
        )
    _refuse_folders(on_board, package.board)
    return on_board


def _judged_after_the_copy(
    files: BoardFiles, package: FirmwarePackage, backup_to: pathlib.Path | None
) -> _OnBoard:
    """A board a MicroPython was just copied to, read, running the one the
    build names and its root holding no folder.

    The version is compared, not the ``.mpy`` format alone: the field's
    MicroPython and the build's load the same format, so a board the copy
    never reached would pass on it.

    Raises:
        FirmwareUpdateFailedError: ``install_not_begun`` or
            ``runtime_not_changed``; no file has been written.
    """
    try:
        on_board = _runtime_and_root(files)
    except HardwareError as ex:
        raise _not_begun(package, str(ex), backup_to) from ex
    if f'v{on_board.micropython}' != package.micropython:
        raise FirmwareUpdateFailedError(
            'runtime_not_changed',
            f'it runs MicroPython {on_board.micropython}; the firmware needs {package.micropython}',
            board=package.board,
            backup=backup_to,
        )
    if on_board.folders:
        raise _not_begun(
            package, f'the board holds a folder, {", ".join(on_board.folders)}', backup_to
        )
    return on_board


def _not_begun(
    package: FirmwarePackage, detail: str, backup_to: pathlib.Path | None
) -> FirmwareUpdateFailedError:
    return FirmwareUpdateFailedError(
        'install_not_begun', detail, board=package.board, backup=backup_to
    )


def _write_backup(
    files: BoardFiles, port: str, board: str, on_board: _OnBoard, backup_to: pathlib.Path
) -> list[str]:
    """Every file the board holds read into ``backup_to`` with its manifest;
    each file's path from the root.

    Raises:
        FirmwareUpdateFailedError: ``backup_failed``; nothing on the board
            has changed.
    """
    try:
        (backup_to / 'files').mkdir(parents=True)
        backed_up = {}
        for path in _every_file(files, on_board.listing):
            data = files.read(path)
            target = backup_to / 'files' / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            backed_up[path] = {'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
        (backup_to / 'MANIFEST.json').write_text(
            json.dumps(
                {
                    'port': port,
                    'micropython': on_board.micropython,
                    'mpy': on_board.mpy,
                    'answered': list(files.opened),
                    'files': backed_up,
                },
                indent=2,
            )
        )
    except (HardwareError, OSError) as ex:
        raise FirmwareUpdateFailedError('backup_failed', system_words(ex), board=board) from ex
    logger.info(f'{_LABEL} backed up {len(backed_up)} files to {backup_to}')
    return list(backed_up)


def _every_file(files: BoardFiles, listing, folder: str = '') -> list[str]:
    """The path from the root of every file under ``folder``, whose
    ``listing`` is given.

    Raises:
        HardwareError: as `BoardFiles.listing` raises.
    """
    paths = []
    for name, is_folder in listing:
        path = f'{folder}/{name}' if folder else name
        if is_folder:
            paths += _every_file(files, files.listing(path), path)
        else:
            paths.append(path)
    return paths


def _install(
    files: BoardFiles,
    package: FirmwarePackage,
    unit_files: Mapping[str, bytes],
    held: list[str],
    backup_to: pathlib.Path | None,
) -> None:
    """Step 2: the unit's files, the build, ``trial`` and its ``main.py``
    written.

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
        for name, data in unit_files.items():
            files.write(name, data)
        for name in modules:
            files.write(name, package.files[name])
        files.write(TRIAL, b'')
        files.write('main.py', package.files['main.py'])
    except HardwareError as ex:
        raise FirmwareUpdateFailedError(
            'install_failed', str(ex), board=package.board, backup=backup_to
        ) from ex


def _read_back(
    files: BoardFiles,
    package: FirmwarePackage,
    backup_to: pathlib.Path | None,
    *,
    calibration_held: bool,
) -> dict[str, str]:
    """Step 3: the restarted firmware states the build installed, and that
    it took the calibration the board held; what its ``INFO`` states.

    Args:
        calibration_held: Whether the LED board held its calibration.

    Raises:
        FirmwareUpdateFailedError: ``firmware_did_not_start``,
            ``firmware_did_not_answer``, ``not_the_build_installed`` or
            ``calibration_not_taken``.
    """

    def failed(reason: str, detail: str) -> FirmwareUpdateFailedError:
        return FirmwareUpdateFailedError(reason, detail, board=package.board, backup=backup_to)

    try:
        answered = files.close()
    except BoardReportedError as ex:
        raise failed('firmware_did_not_start', str(ex)) from ex
    except HardwareError as ex:
        raise failed('firmware_did_not_answer', str(ex)) from ex
    stated = stated_by_a_5_0_board(answered)
    if stated is None or (stated.get('board'), stated.get('build')) != (
        package.board,
        package.build,
    ):
        raise failed(
            'not_the_build_installed',
            f'it answered {answered!r}; the build installed is {package.build}',
        )
    if calibration_held and stated.get('cal') != '1':
        raise failed(
            'calibration_not_taken',
            f'the board holds {_CALIBRATION} and its firmware states cal={stated.get("cal")}',
        )
    return stated


def _judge_the_motor_board(
    backend: SerialBackend,
    port: str,
    package: FirmwarePackage,
    stated: Mapping[str, str],
    backup_to: pathlib.Path | None,
) -> None:
    """Step 3 on a motor board, once the file session has closed the port:
    every motor driver healthy in ``stated``, what the build's ``INFO``
    stated, and the unit's axes taken from its file.

    Raises:
        FirmwareUpdateFailedError: ``drivers_not_ok``,
            ``unit_file_not_taken`` with the board's own reason, or
            ``firmware_did_not_answer``.
    """

    def failed(reason: str, detail: str) -> FirmwareUpdateFailedError:
        return FirmwareUpdateFailedError(reason, detail, board=package.board, backup=backup_to)

    if stated.get('drivers') != 'ok':
        raise failed('drivers_not_ok', f'its firmware states drivers={stated.get("drivers")}')
    try:
        link = BoardLink(backend, port, _LABEL)
        try:
            link.ask('CONFIG', timeout_s=REPLY_TIMEOUT_S)
        finally:
            link.close()
    except BoardReportedError as ex:
        raise failed(
            'unit_file_not_taken', f'{MOTOR_UNIT_FILE} was written; {ex.code}: {ex.said}'
        ) from ex
    except (HardwareError, *SERIAL_PORT_ERRORS) as ex:
        raise failed('firmware_did_not_answer', system_words(ex)) from ex
