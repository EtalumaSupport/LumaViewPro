# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A motor board taken to its bootloader, a ``.uf2`` copied onto it, and the
whole bring-up of one to the 5.0 build (`bring_up`).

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
guessed at; so is a second board of one kind, and a drive mounted while the
motor board lists its port, which is some other board's.
"""

import logging
import pathlib
import re
import shutil
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass

import psutil

from _lumascope.drivers.board_files import BoardFiles
from _lumascope.drivers.exceptions import (
    BoardBootloaderError,
    BoardNoReplyError,
    BoardPortFailedError,
    FirmwareUpdateFailedError,
)
from _lumascope.drivers.firmware_packages import MOTOR_BUILD, read_package
from _lumascope.drivers.firmware_updater import (
    back_up,
    board_unit_file,
    install_motor_build,
    read_unit_file,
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
    ports = _listed(backend, board)
    if len(ports) > 1:
        raise BoardBootloaderError('two_boards', f'{board} boards on {", ".join(ports)}')
    return ports[0] if ports else None


def _listed(backend: SerialBackend, board: str) -> list[str]:
    """Every port listed under the ``board``'s USB identity."""
    return [p.device for p in backend.comports() if (p.vid, p.pid) == BOARD_USB_ID[board]]


def _drive_or_port(backend: SerialBackend) -> tuple[pathlib.Path | None, str | None]:
    """Where the motor board is: its drive, its port, or neither; never
    both, since a board in its bootloader lists no port.

    Raises:
        BoardBootloaderError: ``two_bootloader_drives``, ``two_boards``,
            ``drive_not_read``, or ``another_board_in_its_bootloader``, a
            drive beside the motor board's port.
    """
    drive = _one_drive()
    port = board_port(backend, 'motor')
    if drive is not None and port is not None:
        raise BoardBootloaderError(
            'another_board_in_its_bootloader', f'{drive}, the motor board on {port}'
        )
    return drive, port


def to_the_bootloader(
    backend: SerialBackend,
    backup_to: pathlib.Path,
    told: Callable[[str], None],
    *,
    folders_refused: bool = False,
) -> tuple[pathlib.Path, list[str] | None]:
    """The motor board in its bootloader, its files backed up first when a
    session enters it.

    Args:
        backend: The serial backend its port is on.
        backup_to: The folder its files are backed up to, which must not
            exist yet.
        told: Takes each line a person reads: what the tool does, and
            what to do by hand.
        folders_refused: Whether a board whose root holds a folder is
            refused, before its backup, for a board about to be installed
            on.

    Returns:
        Its drive, and each file's path backed up from the board's root;
        None when no backup was taken, a board already in its bootloader or
        one no session entered.

    Raises:
        BoardBootloaderError: ``two_bootloader_drives``, ``two_boards``,
            ``another_board_in_its_bootloader``, ``drive_not_read``,
            ``port_held`` or ``no_bootloader_drive``.
        FirmwareUpdateFailedError: ``backup_failed``, or with
            ``folders_refused`` ``board_holds_a_folder``; nothing on the
            board changed.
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
        files = BoardFiles(backend, port, _LABEL)
    except BoardPortFailedError as ex:
        raise BoardBootloaderError('port_held', port) from ex
    except BoardNoReplyError as ex:
        told(f'The board on {port} lets no session in: {ex}')
        return _by_hand(told), None
    with files:
        told(f'Backing up the board on {port} to {backup_to}')
        backed_up = back_up(files, port, 'motor', backup_to, folders_refused=folders_refused)
        told(f'Backed up {len(backed_up)} files; sending the board to its bootloader')
        files.leave_running(_BOOTLOADER_CODE)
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


def copy_runtime(image: JudgedImage, drive: pathlib.Path, backend: SerialBackend) -> str:
    """Copy a MicroPython image to ``drive``; the port the board then lists.

    Raises:
        BoardBootloaderError: ``uf2_not_taken``,
            ``two_boards_after_the_copy`` or ``board_did_not_return``.
    """
    uf2 = image.path
    _copy(uf2, drive)
    deadline = time.monotonic() + RETURN_S
    while not (ports := _listed(backend, 'motor')):
        if time.monotonic() >= deadline:
            raise BoardBootloaderError(
                'board_did_not_return', f'no port in {RETURN_S:.0f} s after {uf2.name}'
            )
        time.sleep(_POLL_S)
    if len(ports) > 1:
        raise BoardBootloaderError('two_boards_after_the_copy', ', '.join(ports))
    return ports[0]


def _copy(uf2: pathlib.Path, drive: pathlib.Path) -> None:
    """Copy ``uf2`` to ``drive`` and wait for the drive to leave, which is
    the bootrom taking the image.

    The bootrom leaves as the image's last block lands, so the host may
    fail the copy's close on a drive that has already gone: a failed copy
    whose drive is gone goes on, to be judged by its ending, and one whose
    drive stayed is the failure.

    Raises:
        BoardBootloaderError: ``uf2_not_taken``: the copy failed with the
            drive still there, or the drive stayed.
    """
    logger.info(f'{_LABEL} copying {uf2} ({uf2.stat().st_size} bytes) to {drive}')
    try:
        shutil.copyfile(uf2, drive / uf2.name)
    except OSError as ex:
        if drive.exists():
            raise BoardBootloaderError(
                'uf2_not_taken', f'copying {uf2.name}: {system_words(ex)}'
            ) from ex
        logger.info(f'{_LABEL} the copy ended as the drive left: {system_words(ex)}')
    deadline = time.monotonic() + LEAVE_S
    while _mounted(drive):
        if time.monotonic() >= deadline:
            raise BoardBootloaderError(
                'uf2_not_taken', f'{drive} still there {LEAVE_S:.0f} s after {uf2.name}'
            )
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


def bring_up(
    backend: SerialBackend,
    unit_folder: pathlib.Path | None,
    runtime: pathlib.Path,
    backup_to: pathlib.Path,
    told: Callable[[str], None],
) -> None:
    """The motor board from any state to the 5.0 build this LumaViewPro
    carries, holding the unit's ``motorconfig2.json``.

    The unit's file is ``unit_folder``'s, or with None the board's own: the
    one it holds, else one made from its field firmware's
    (``board_unit_file``), which needs a board running its firmware, not one
    waiting in its bootloader. That file and the runtime image (the
    MicroPython the build needs, for the RP2040) are read before anything on
    the board changes; then the board is backed up and sent to its
    bootloader, its MicroPython copied on, and the build installed with the
    unit's file. The board is not erased: its
    own files (`motorconfig.json`, the INIs, a calibration) stay on it, and
    the install removes the code the build does not carry.

    Raises:
        FirmwareUpdateFailedError: ``no_unit_file``,
            ``unit_file_refused``, ``unit_file_not_made``, ``backup_failed`` or
            ``board_holds_a_folder`` before anything on the board changes,
            or the install's step that failed.
        BoardBootloaderError: the runtime image refused before anything is
            touched (``judge_image``), or the bootloader step that failed,
            by its reason.
        HardwareError: the board answered, and its answer was damaged.
        OSError, ValueError: the build carried, or the runtime image,
            cannot be read.
    """
    unit_file = None if unit_folder is None else read_unit_file(unit_folder)
    package = read_package(MOTOR_BUILD)
    image = judge_image(runtime, runtime=package.micropython)
    if unit_file is None:
        _, port = _drive_or_port(backend)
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
    done = timed_step(told, 'To the bootloader')
    drive, backed_up = to_the_bootloader(backend, backup_to, told, folders_refused=True)
    done(f'in its bootloader at {drive}')
    done = timed_step(told, f'MicroPython from {runtime.name}')
    port = copy_runtime(image, drive, backend)
    done(f'answering on {port}')
    done = timed_step(told, f'Installing build {package.build} with the unit file')
    install_motor_build(
        backend,
        port,
        package,
        unit_file=unit_file,
        backed_up_to=backup_to if backed_up is not None else None,
    )
    done(f'build {package.build} running, its motor drivers ok')
