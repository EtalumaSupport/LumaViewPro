# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A motor board taken to its bootloader, a ``.uf2`` copied onto it, and the
whole update of one to the 5.0 build (`update_motor_board`), which the tool's
bring-up calls with a person beside it (`bring_up`).

An RP2040 in its bootloader is a drive, found here by the ``Board-ID`` its
``INFO_UF2.TXT`` states, never by its label. A board reaches it one of
three ways:

- A blank RP2040, or one an erase image has just run on, comes up as its
  drive by itself.
- A board whose firmware a `BoardFiles` session enters is backed up, then
  sent ``machine.bootloader()``.
- A board no session enters, or one that lists no port, is put there by a
  person: TP_BOOT shorted to ground while the board is powered.

A ``.uf2`` is judged from the file before any board is touched
(`judge_image`): a UF2, for the RP2040, and the MicroPython the caller
needs or, for an erase image, none. It goes on by a copy to the drive, and
the copy is judged by what comes back: an erase image's ending is the
drive again, a MicroPython image's the board's port. Each failure raises
`BoardBootloaderError` with its reason.

Two drives cannot be told apart by a copy, so a second is refused, never
guessed at; so is a second board of one kind, unless the caller names the
one it means by its chip id, and a drive mounted while the motor board lists
its port, which is some other board's. A drive states no id, so a board
copied to is known again by its port's.
"""

import contextlib
import logging
import pathlib
import re
import shutil
import struct
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import psutil
from serial.tools.list_ports_common import ListPortInfo

from _lumascope.drivers.board_files import BoardFiles
from _lumascope.drivers.exceptions import (
    BoardBootloaderError,
    BoardNoReplyError,
    BoardPortFailedError,
    FirmwareUpdateFailedError,
    HardwareError,
)
from _lumascope.drivers.firmware_packages import MOTOR_BUILD, FirmwarePackage, read_package
from _lumascope.drivers.firmware_updater import (
    KeptUnit,
    OnBoard,
    back_up,
    install_in_session,
    install_motor_build,
    judged_after_the_copy,
    judged_before_the_copy,
    keep_unit,
    kept_unit,
    read_unit_file,
    session_after_the_copy,
)
from _lumascope.drivers.serial_backend import (
    EL0940_LED_USB_ID,
    EL0940_MOTOR_USB_ID,
    SerialBackend,
)
from _lumascope.lib.lumascope_error import system_words

logger = logging.getLogger('LVP.drivers.bootloader')

_LABEL = '[Bootloader]'

# What the RP2040's bootrom states as its drive's ``Board-ID``, in the
# ``INFO_UF2.TXT`` it serves (raspberrypi/pico-bootrom-rp2040,
# ``bootrom/info_uf2.txt``).
RP2040_BOARD_ID = 'RPI-RP2'

_INFO_FILE = 'INFO_UF2.TXT'

# How long a person has to put a board in its bootloader by TP_BOOT.
BY_HAND_S = 120.0

# How long a board takes to its bootloader once sent there, and how long a
# drive takes to leave once an image is copied: a bound for a board that
# never does, each ending in seconds on a board that does.
BOOTLOADER_S = 15.0
LEAVE_S = 30.0

# How long an image runs before its ending: the erase image erasing the
# flash and coming back as the drive, MicroPython starting and listing its
# port.
RETURN_S = 60.0

_POLL_S = 0.25

# What a person reads when no session can take the board there.
TP_BOOT_WORDS = (
    'No backup of its files was taken. Please put the board in its bootloader by hand: power the '
    'board off, short TP_BOOT (near U51) to ground, power the board on, then release '
    'TP_BOOT. Waiting {seconds:.0f} s for it.'
)

_BOOTLOADER_CODE = 'import machine\nmachine.bootloader()'

# A UF2 block (microsoft/uf2, README, "File format"): 512 bytes, opened by
# two magic words and closed by a third, its payload at most 476 bytes; with
# flag 0x2000 its file-size word is the family id of the chip it is for.
_UF2_BLOCK = 512
_UF2_HEADER = struct.Struct('<8I')
_UF2_MAGIC = (0x0A324655, 0x9E5D5157)
_UF2_MAGIC_END = 0x0AB16F30
_UF2_PAYLOAD_MAX = 476
_UF2_FAMILY_PRESENT = 0x2000

# The RP2040's family id (raspberrypi/picotool, ``RP2040_FAMILY_ID``). An
# erase image holds ABSOLUTE blocks beside its RP2040 ones; a Pico 2 image
# holds no RP2040 block.
RP2040_FAMILY = 0xE48BFF56

# MicroPython's banner, compiled into every runtime as one string,
# ``MicroPython <tag> on <date>``: the tag whole, a build's suffix with it
# (the field runtimes state ``v1.19.1-628-gecd4d5439-dirty``).
_MICROPYTHON_STATED = re.compile(rb'MicroPython (v\S+) on ')


@dataclass(frozen=True)
class JudgedImage:
    """A ``.uf2`` `judge_image` read and passed: the only form a copy takes.

    Attributes:
        path: The file.
        micropython: The MicroPython tag it states (``'v1.29.0'``); None
            for an image that states none, an erase image.
    """

    path: pathlib.Path
    micropython: str | None


def judge_image(path: pathlib.Path, *, runtime: str | None = None) -> JudgedImage:
    """The image at ``path``, read whole and judged before any board is touched.

    Args:
        path: The ``.uf2``.
        runtime: The MicroPython tag the image must state, a build's
            (``FirmwarePackage.micropython``); None for an erase image,
            which must state none.

    Raises:
        OSError: the file cannot be read, or is not there.
        BoardBootloaderError: ``not_a_uf2``, a block that is not a UF2
            block; ``image_for_another_chip``, no block for the RP2040;
            with ``runtime``, ``runtime_not_the_builds``, the image states
            another MicroPython or none; without it, ``not_an_erase_image``,
            the image states a MicroPython.
    """
    data = path.read_bytes()
    if not data or len(data) % _UF2_BLOCK:
        raise BoardBootloaderError('not_a_uf2', f'{path.name}: {len(data)} bytes')
    families = set()
    payloads = {}
    for start in range(0, len(data), _UF2_BLOCK):
        block = data[start : start + _UF2_BLOCK]
        magic0, magic1, flags, address, size, _, _, family = _UF2_HEADER.unpack_from(block)
        whole = (
            (magic0, magic1) == _UF2_MAGIC
            and struct.unpack_from('<I', block, _UF2_BLOCK - 4)[0] == _UF2_MAGIC_END
            and size <= _UF2_PAYLOAD_MAX
        )
        if not whole:
            raise BoardBootloaderError(
                'not_a_uf2', f'{path.name}: block {start // _UF2_BLOCK} is not a UF2 block'
            )
        if flags & _UF2_FAMILY_PRESENT:
            families.add(family)
        payloads[address] = block[_UF2_HEADER.size : _UF2_HEADER.size + size]
    if RP2040_FAMILY not in families:
        raise BoardBootloaderError('image_for_another_chip', path.name)
    # The payloads in flash order, so a banner across two blocks reads whole.
    flash = b''.join(payloads[address] for address in sorted(payloads))
    stated = ', '.join(
        sorted({tag.decode('ascii', 'replace') for tag in _MICROPYTHON_STATED.findall(flash)})
    )
    micropython = stated or None
    if runtime is not None and micropython != runtime:
        raise BoardBootloaderError(
            'runtime_not_the_builds',
            f'{path.name} states {f"MicroPython {micropython}" if micropython else "no MicroPython"}; '
            f'the build needs MicroPython {runtime}',
        )
    if runtime is None and micropython is not None:
        raise BoardBootloaderError(
            'not_an_erase_image', f'{path.name} states MicroPython {micropython}'
        )
    return JudgedImage(path, micropython)


def bootloader_drives() -> list[pathlib.Path]:
    """Every mounted drive an RP2040's bootrom serves, by the ``Board-ID``
    its ``INFO_UF2.TXT`` states.

    Raises:
        BoardBootloaderError: ``drive_not_read``.
    """
    drives = []
    for partition in psutil.disk_partitions():
        mount = pathlib.Path(partition.mountpoint)
        info_file = mount / _INFO_FILE
        try:
            if not info_file.is_file():
                continue
            lines = info_file.read_text(errors='replace').splitlines()
        except OSError as ex:
            raise BoardBootloaderError('drive_not_read', f'{mount}: {system_words(ex)}') from ex
        stated = {
            key.strip(): value.strip() for key, _, value in (line.partition(':') for line in lines)
        }
        if stated.get('Board-ID') == RP2040_BOARD_ID:
            drives.append(mount)
    return drives


# Each board's USB identity, by the board as a build names it.
BOARD_USB_ID = {'motor': EL0940_MOTOR_USB_ID, 'led': EL0940_LED_USB_ID}


def board_port(backend: SerialBackend, board: str) -> str | None:
    """The port the one ``board`` (``motor`` or ``led``) lists, by its USB
    identity; None when none is listed.

    Raises:
        BoardBootloaderError: ``two_boards``.
    """
    ports = [p.device for p in _listed(backend, board)]
    if len(ports) > 1:
        raise BoardBootloaderError('two_boards', f'{board} boards on {", ".join(ports)}')
    return ports[0] if ports else None


def _listed(backend: SerialBackend, board: str) -> list[ListPortInfo]:
    """Every port listed under the ``board``'s USB identity."""
    return [p for p in backend.comports() if (p.vid, p.pid) == BOARD_USB_ID[board]]


def motor_boards_found(backend: SerialBackend, *, drives: bool) -> list[str | None]:
    """The chip id of each motor board that lists its port, None for one
    whose listing carries none.

    With none listed, and ``drives``, each board waiting in its bootloader
    is a None: it may be the motor board, and a drive states no id. A
    simulated scope asks without ``drives``, which are this computer's own.

    Raises:
        BoardBootloaderError: ``drive_not_read``.
    """
    listed = [_uid_of(port) for port in _listed(backend, 'motor')]
    if listed or not drives:
        return listed
    return [None] * len(bootloader_drives())


def _uid_of(listed: ListPortInfo) -> str | None:
    """The chip id a board lists as its USB serial number, in the lower case
    its ``INFO`` states it in, whatever the system gives; None when the
    listing carries none."""
    return listed.serial_number.lower() if listed.serial_number else None


def _uid_at(backend: SerialBackend, port: str) -> str | None:
    """The chip id of the motor board on ``port``, as `_uid_of` reads it."""
    return next((_uid_of(p) for p in _listed(backend, 'motor') if p.device == port), None)


def _under(listed: list[ListPortInfo], uid: str | None) -> list[str]:
    """The ports of ``listed`` a board of chip id ``uid`` is on; every one
    with None."""
    return [p.device for p in listed if uid is None or _uid_of(p) == uid.lower()]


def _others(listed: list[ListPortInfo], uid: str) -> str:
    """What a failure says of the boards of ``listed``, none of them ``uid``."""
    found = ', '.join(f'board {_uid_of(p)} on {p.device}' for p in listed)
    return f'{found}; the board being updated is {uid.lower()}'


def _drive_or_port(
    backend: SerialBackend, uid: str | None = None
) -> tuple[pathlib.Path | None, str | None]:
    """Where the motor board is, the one of chip id ``uid`` when it is
    given: its drive, its port, or neither; never both, since a board in its
    bootloader lists no port.

    A drive states no id, so one found while only another motor board lists
    its port may be the board's, and is taken.

    Raises:
        BoardBootloaderError: ``two_bootloader_drives``, ``two_boards``,
            ``drive_not_read``, or ``another_board_in_its_bootloader``, a
            drive beside the motor board's port.
        FirmwareUpdateFailedError: ``not_the_board_asked``: no drive is
            there, and every motor board listed is another than ``uid``;
            none was opened.
    """
    drive = _one_drive()
    if uid is None:
        port = board_port(backend, 'motor')
    else:
        listed = _listed(backend, 'motor')
        port = next(iter(_under(listed, uid)), None)
        if port is None and drive is None and listed:
            raise FirmwareUpdateFailedError(
                'not_the_board_asked', _others(listed, uid), board='motor'
            )
    if drive is not None and port is not None:
        raise BoardBootloaderError(
            'another_board_in_its_bootloader', f'{drive}, the motor board on {port}'
        )
    return drive, port


def _opened(backend: SerialBackend, port: str) -> BoardFiles:
    """A file session on the motor board on ``port``.

    Raises:
        BoardBootloaderError: ``port_held``.
        HardwareError: as `BoardFiles` raises; `BoardNoReplyError` for a
            board that lets no session in.
    """
    try:
        return BoardFiles(backend, port, _LABEL)
    except BoardPortFailedError as ex:
        raise BoardBootloaderError('port_held', port) from ex


def _send_to_the_bootloader(files: BoardFiles) -> None:
    """Send the board ``files`` is open on to its bootloader, which ends the
    session.

    Raises:
        BoardBootloaderError: ``no_bootloader_drive``: the board did not
            take it.
    """
    try:
        files.leave_running(_BOOTLOADER_CODE)
    except HardwareError as ex:
        raise BoardBootloaderError('no_bootloader_drive', str(ex)) from ex


def to_the_bootloader(
    backend: SerialBackend, backup_to: pathlib.Path, told: Callable[[str], None]
) -> tuple[pathlib.Path, list[str] | None]:
    """The motor board in its bootloader, its files backed up first when a
    session enters it.

    Args:
        backend: The serial backend its port is on.
        backup_to: The folder its files are backed up to, which must not
            exist yet.
        told: Takes each line a person reads: what the tool does, and
            what to do by hand.

    Returns:
        Its drive, and each file's path backed up from the board's root;
        None when no backup was taken, a board already in its bootloader or
        one no session entered.

    Raises:
        BoardBootloaderError: ``two_bootloader_drives``, ``two_boards``,
            ``another_board_in_its_bootloader``, ``drive_not_read``,
            ``port_held`` or ``no_bootloader_drive``.
        FirmwareUpdateFailedError: ``backup_failed``; nothing on the board
            changed.
        HardwareError: the board answered, and its answer was damaged.
    """
    drive, port = _drive_or_port(backend)
    if drive is not None:
        told(f'The board is in its bootloader already: {drive}')
        return drive, None
    if port is None:
        told('No motor board is listed on USB.')
        return _by_hand(told), None
    try:
        files = _opened(backend, port)
    except BoardNoReplyError as ex:
        told(f'The board on {port} lets no session in: {ex}')
        return _by_hand(told), None
    with files:
        told(f'Backing up the board on {port} to {backup_to}')
        backed_up = back_up(files, port, 'motor', backup_to)
        told(f'Backed up {len(backed_up)} files; sending the board to its bootloader')
        _send_to_the_bootloader(files)
    return _wait_for_a_drive(BOOTLOADER_S), backed_up


def _by_hand(told: Callable[[str], None]) -> pathlib.Path:
    """The drive of a board a person puts in its bootloader by TP_BOOT.

    Raises:
        BoardBootloaderError: ``two_bootloader_drives`` or
            ``no_bootloader_drive``.
    """
    told(TP_BOOT_WORDS.format(seconds=BY_HAND_S))
    return _wait_for_a_drive(BY_HAND_S)


def copy_erase_image(image: JudgedImage, drive: pathlib.Path) -> pathlib.Path:
    """Copy an erase image to ``drive``; the drive it comes back as, its
    flash erased.

    Raises:
        BoardBootloaderError: ``uf2_not_taken`` or ``drive_did_not_return``.
    """
    uf2 = image.path
    _copy(uf2, drive)
    deadline = time.monotonic() + RETURN_S
    while (back := _one_drive()) is None:
        if time.monotonic() >= deadline:
            raise BoardBootloaderError(
                'drive_did_not_return', f'none in {RETURN_S:.0f} s after {uf2.name}'
            )
        time.sleep(_POLL_S)
    return back


def copy_runtime(
    image: JudgedImage, drive: pathlib.Path, backend: SerialBackend, *, uid: str | None = None
) -> str:
    """Copy a MicroPython image to ``drive``; the port the board then lists,
    the one of chip id ``uid`` when it is given.

    Raises:
        BoardBootloaderError: ``uf2_not_taken``, ``board_did_not_return``,
            with ``uid`` ``another_board_after_the_copy``, without it
            ``two_boards_after_the_copy``.
    """
    uf2 = image.path
    _copy(uf2, drive)
    deadline = time.monotonic() + RETURN_S
    while not (ports := _under(listed := _listed(backend, 'motor'), uid)):
        if time.monotonic() >= deadline:
            if listed:
                raise BoardBootloaderError('another_board_after_the_copy', _others(listed, uid))
            raise BoardBootloaderError(
                'board_did_not_return', f'no port in {RETURN_S:.0f} s after {uf2.name}'
            )
        time.sleep(_POLL_S)
    if uid is None and len(ports) > 1:
        raise BoardBootloaderError('two_boards_after_the_copy', ', '.join(ports))
    return ports[0]


def _copy(uf2: pathlib.Path, drive: pathlib.Path) -> None:
    """Copy ``uf2`` to ``drive`` and wait for the drive to leave, which is
    the bootrom taking the image.

    The bootrom leaves as the image's last block lands, so the host may
    fail the copy's close on a drive that has already gone: a failed copy
    whose drive leaves goes on, to be judged by its ending, and one whose
    drive stays is the failure. Windows lists a drive's letter for seconds
    after its device has gone, and fails any question asked of the drive
    itself, so a failed copy's drive is given the same wait to leave.

    Raises:
        BoardBootloaderError: ``uf2_not_taken``: the drive stayed, whether
            the copy failed or not.
    """
    logger.info(f'{_LABEL} copying {uf2} ({uf2.stat().st_size} bytes) to {drive}')
    failed = None
    try:
        shutil.copyfile(uf2, drive / uf2.name)
    except OSError as ex:
        failed = ex
        logger.info(f'{_LABEL} the copy did not end cleanly: {system_words(ex)}')
    deadline = time.monotonic() + LEAVE_S
    while _mounted(drive):
        if time.monotonic() >= deadline:
            stayed = f'{drive} still there {LEAVE_S:.0f} s after {uf2.name}'
            raise BoardBootloaderError(
                'uf2_not_taken',
                stayed if failed is None else f'{stayed}, its copy failed: {system_words(failed)}',
            ) from failed
        time.sleep(_POLL_S)


def _mounted(drive: pathlib.Path) -> bool:
    """Whether ``drive`` is still mounted, read from the mount table alone:
    a drive on its way out can still be listed while its files fail to
    read, so its leaving is its mount leaving."""
    return any(pathlib.Path(p.mountpoint) == drive for p in psutil.disk_partitions())


def _one_drive() -> pathlib.Path | None:
    """The one bootloader drive mounted; None when there is none.

    Raises:
        BoardBootloaderError: ``two_bootloader_drives``.
    """
    drives = bootloader_drives()
    if len(drives) > 1:
        raise BoardBootloaderError('two_bootloader_drives', ', '.join(map(str, drives)))
    return drives[0] if drives else None


def _wait_for_a_drive(bound_s: float) -> pathlib.Path:
    """The one bootloader drive, waited for up to ``bound_s``.

    Raises:
        BoardBootloaderError: ``two_bootloader_drives`` or
            ``no_bootloader_drive``.
    """
    deadline = time.monotonic() + bound_s
    while (drive := _one_drive()) is None:
        if time.monotonic() >= deadline:
            raise BoardBootloaderError('no_bootloader_drive', f'none in {bound_s:.0f} s')
        time.sleep(_POLL_S)
    return drive


def timed_step(told: Callable[[str], None], words: str) -> Callable[..., None]:
    """Tell a step's start; the returned call tells its end, with its time."""
    told(f'{words}...')
    started = time.monotonic()
    return lambda result='done': told(f'  {result} ({time.monotonic() - started:.1f} s)')


def update_motor_board(
    backend: SerialBackend,
    package: FirmwarePackage,
    image: JudgedImage,
    backup_to: pathlib.Path,
    told: Callable[[str], None],
    *,
    uid: str | None,
    prepared: bytes | None,
    kept: pathlib.Path | None,
    by_hand: Callable[[Callable[[str], None]], pathlib.Path] | None,
    changing: Callable[[str | None, pathlib.Path | None], None],
) -> None:
    """The motor board, from any state it can be reached in, to ``package``
    running on the MicroPython that build names, holding its unit's file.

    A board that lists its port is read first and its files kept, with the
    unit's file it is to hold (`keep_unit`); where it runs that MicroPython
    already the build goes on in the same session, else it is sent to its
    bootloader and ``image`` copied to it. A board waiting in its bootloader
    can be read only after the copy, which leaves its files on it, so they
    are kept then. It is never erased: its own files stay on it, and the
    install removes the code the build does not carry.

    Args:
        backend: The serial backend its port is on.
        package: The build to install.
        image: The MicroPython that build names.
        backup_to: The folder its files are kept in, which must not exist
            yet; not used with ``kept``.
        told: Takes each line of what is being done.
        uid: The board's chip id, its USB serial number, in either case, so
            that no other board is written to; None for the one motor board
            connected.
        prepared: The unit's file to install, as `read_unit_file` read it;
            None for the board's own.
        kept: The backup of an update of this board that was cut short,
            which this one finishes: its unit's file is installed and no
            other backup made. None for an update from its start.
        by_hand: Waits for a person to put the board in its bootloader and
            answers its drive, when no session reaches it; None where nobody
            is there to do it, and the update fails instead.
        changing: Called before the board is changed, with what is known of
            it by then: its chip id and the folder its files are kept in,
            each None while unknown. A board that waited in its bootloader
            is told twice: before the copy, and before the install, once it
            could be read. What it raises ends the update there.

    Raises:
        FirmwareUpdateFailedError: the step that failed, by its reason.
        BoardBootloaderError: the bootloader step that failed, by its
            reason.
    """

    def keep(files: BoardFiles, port: str, on_board: OnBoard, *, copied: bool) -> KeptUnit:
        told(f'Keeping the files of the board on {port} in {backup_to}')
        unit, notes = keep_unit(
            files, port, package, on_board, backup_to, prepared=prepared, copied=copied
        )
        for note in notes:
            told(f'  {note}')
        return unit

    unit = None if kept is None else kept_unit(kept)
    with _backup_named(kept):
        drive, port = _drive_or_port(backend, uid)
    files = None
    if port is not None:
        uid = uid or _uid_at(backend, port)
        try:
            with _backup_named(kept):
                files = _opened(backend, port)
        except HardwareError as ex:
            if by_hand is None or not isinstance(ex, BoardNoReplyError):
                raise FirmwareUpdateFailedError(
                    'backup_failed' if kept is None else 'install_not_begun',
                    str(ex),
                    board=package.board,
                    backup=kept,
                ) from ex
            told(f'The board on {port} lets no session in: {ex}')
    if files is not None:
        with files:
            on_board = judged_before_the_copy(files, package, kept)
            if unit is None:
                unit = keep(files, port, on_board, copied=False)
            changing(uid, unit.backup)
            if on_board.runs_the_runtime_of(package):
                told(f'It runs MicroPython {package.micropython} already')
                done = timed_step(told, f'Installing build {package.build}')
                install_in_session(
                    files,
                    backend,
                    port,
                    package,
                    on_board,
                    unit_file=unit.unit_file,
                    backed_up_to=unit.backup,
                )
                done(f'build {package.build} running, its motor drivers ok')
                return
            done = timed_step(told, 'To the bootloader')
            with _backup_named(unit.backup):
                _send_to_the_bootloader(files)
        with _backup_named(unit.backup):
            drive = _wait_for_a_drive(BOOTLOADER_S)
        done(f'in its bootloader at {drive}')
    else:
        if drive is not None:
            told(f'The board is in its bootloader already: {drive}')
        elif by_hand is not None:
            drive = by_hand(told)
        else:
            raise BoardBootloaderError(
                'no_bootloader_drive', 'no motor board is listed on USB either', backup=kept
            )
        changing(uid, kept)
    backup = None if unit is None else unit.backup
    done = timed_step(told, f'MicroPython from {image.path.name}')
    with _backup_named(backup):
        port = copy_runtime(image, drive, backend, uid=uid)
    done(f'answering on {port}')
    done = timed_step(told, f'Installing build {package.build}')
    if unit is not None:
        install_motor_build(
            backend, port, package, unit_file=unit.unit_file, backed_up_to=unit.backup
        )
    else:
        with session_after_the_copy(backend, port, package, None) as files:
            on_board = judged_after_the_copy(files, package, None)
            unit = keep(files, port, on_board, copied=True)
            changing(uid or _uid_at(backend, port), unit.backup)
            install_in_session(
                files,
                backend,
                port,
                package,
                on_board,
                unit_file=unit.unit_file,
                backed_up_to=unit.backup,
            )
    done(f'build {package.build} running, its motor drivers ok')


@contextlib.contextmanager
def _backup_named(backup: pathlib.Path | None) -> Iterator[None]:
    """A step on a board whose files are kept in ``backup``: its failure says
    where they are."""
    try:
        yield
    except BoardBootloaderError as ex:
        raise BoardBootloaderError(ex.reason, ex.detail, backup=backup) from ex
    except FirmwareUpdateFailedError as ex:
        raise FirmwareUpdateFailedError(ex.reason, ex.detail, board=ex.board, backup=backup) from ex


def bring_up(
    backend: SerialBackend,
    unit_folder: pathlib.Path | None,
    runtime: pathlib.Path,
    backup_to: pathlib.Path,
    told: Callable[[str], None],
) -> None:
    """The one motor board connected, from any state, to the 5.0 build this
    LumaViewPro carries (`update_motor_board`), with a person there to short
    TP_BOOT on a board no session enters.

    The unit's file is ``unit_folder``'s, or with None the board's own. That
    folder, the build and the runtime image (the MicroPython the build
    needs, for the RP2040) are read before any board is touched.

    Raises:
        FirmwareUpdateFailedError: ``no_unit_file`` or ``unit_file_refused``
            before any board is touched, or the step that failed.
        BoardBootloaderError: the runtime image refused before anything is
            touched (``judge_image``), or the bootloader step that failed,
            by its reason.
        OSError, ValueError: the build carried, or the runtime image,
            cannot be read.
    """
    prepared = None if unit_folder is None else read_unit_file(unit_folder)
    package = read_package(MOTOR_BUILD)
    image = judge_image(runtime, runtime=package.micropython)
    whose = "the board's own" if unit_folder is None else unit_folder / 'motorconfig2.json'
    told(f'Unit file: {whose}; build {package.build}')
    update_motor_board(
        backend,
        package,
        image,
        backup_to,
        told,
        uid=None,
        prepared=prepared,
        kept=None,
        by_hand=_by_hand,
        # The person at the tool reads each step; nothing outlives it.
        changing=lambda uid, backup: None,
    )
