# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""FirmwareAPI -- sub-API for updating a board's firmware to the build LVP carries.

An update is asked for in one session and installed at the next start: the
request is recorded in the installation's data root, and the next scope
built on that installation takes it in its constructor, right after the
scope's instance lock and before any board is opened, and installs the
build on the board the request recorded. A session cannot end itself as its
host's close does, so the install waits for the next start, where no driver
holds the port.

The LED board's record goes before its install, since a cut leaves that
board on its own MicroPython, to be asked for again. The motor board's
stays until its install ends: a cut can leave the board in its bootloader,
or its unit's file on this computer alone, so the record says that the
update was begun, whether the board was changed and where its files are. A
start that finds one begun installs nothing, so it cannot install at every
start, and it is told (``Lumascope._report_bring_up``) until the update is
asked for again or withdrawn.

Each board has its own request, so one board's never replaces another's,
and its own outcome. An outcome is reported once, through the reporter, and
held for the process until a session takes it (`take_updates_at_start`): the
scope that installed it may never become a session's, as when the GUI's
first bring-up is refused and its fallback builds another scope.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import typing
from dataclasses import dataclass
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from _lumascope.drivers import bootloader, firmware_packages
from _lumascope.drivers.board_link import PROTOCOL_VERSIONS
from _lumascope.drivers.exceptions import BoardBootloaderError, FirmwareUpdateFailedError
from _lumascope.drivers.firmware_packages import FirmwarePackage
from _lumascope.drivers.firmware_updater import install_led_build
from _lumascope.drivers.protocols import StatesBoardFacts
from _lumascope.drivers.serial_backend import EL0940_LED_USB_ID
from _lumascope.lvp_logger import logger
from _lumascope.modules import wall_time
from _lumascope.modules.api_surface import api_fields
from _lumascope.modules.channel_record import LedBoardFamily, MotorBoardFamily
from _lumascope.modules.exceptions import (
    FirmwareUpdatedNotice,
    FirmwareUpdateRecordError,
    FirmwareUpdateRefusedError,
    FirmwareUpdateUnfinishedError,
    FirmwareUpdateWithdrawnNotice,
    InstallationFileError,
)
from _lumascope.lib.lumascope_error import system_words
from _lumascope.modules.notification_center import notifications
from _lumascope.modules.path_utils import write_whole
from _lumascope.modules.scope_parts import Board

if TYPE_CHECKING:
    from _lumascope.drivers.protocols import MotorBoardProtocol
    from _lumascope.drivers.serial_backend import SerialBackend
    from _lumascope.modules.lumascope_api._lumascope import Lumascope


@dataclass(frozen=True)
class _BoardUpdate:
    """What an update of one board is made of.

    Attributes:
        package: The build it installs, by its folder's name.
        needs_lvp: The first LumaViewPro version that drives the board once
            it runs that build, by the language the build speaks.
        request_files: The record of the request waiting for the next
            start, by whether the scope is simulated: one file for each kind
            of scope, so a simulated scope never takes a real request nor a
            real one a simulated request, and a scope reads which is its own
            by name alone.
    """

    package: str
    needs_lvp: str
    request_files: Mapping[bool, str]


# Every board an update is installed on.
_UPDATES: Final[Mapping[Board, _BoardUpdate]] = MappingProxyType(
    {
        # The build for the boards in the field.
        Board.LED: _BoardUpdate(
            package=firmware_packages.FIELD_LED_BUILD,
            needs_lvp=PROTOCOL_VERSIONS['2'],
            request_files=MappingProxyType(
                {
                    False: 'firmware_update_request.json',
                    True: 'firmware_update_request_simulated.json',
                }
            ),
        ),
        Board.MOTOR: _BoardUpdate(
            package=firmware_packages.MOTOR_BUILD,
            needs_lvp=PROTOCOL_VERSIONS['2'],
            request_files=MappingProxyType(
                {
                    False: 'motor_firmware_update_request.json',
                    True: 'motor_firmware_update_request_simulated.json',
                }
            ),
        ),
    }
)

# Where a board's files as they were are kept: a folder for each board, and
# in it a folder an update.
_BACKUPS: Final = pathlib.Path('firmware_backups')

_CATEGORY = 'Firmware'

# The boards an update can be asked for.
type UpdatableBoard = typing.Literal[Board.LED, Board.MOTOR]

# What the install at a session's start ended in.
type UpdateAtStart = (
    FirmwareUpdatedNotice
    | FirmwareUpdateFailedError
    | BoardBootloaderError
    | FirmwareUpdateRefusedError
    | FirmwareUpdateRecordError
    | InstallationFileError
)


@api_fields('port', 'uid', 'build', 'begun', 'changed', 'backup')
@dataclass(frozen=True)
class FirmwareUpdateRequest:
    """An update asked for, as recorded for the next start, and how far a motor board's has come.

    Attributes:
        port: The serial port the LED board was on when it was asked for;
            None for the motor board, which is known by its ``uid``.
        uid: The board's ``uid`` as a 5.0 board states it; None for an LED
            board on the field or 3.0 firmware, which states none, and for
            a motor board not yet known by one.
        build: The build the update installs, as the package states it.
        begun: Whether a start has begun the motor board's update. One begun
            and still recorded did not finish, and no start installs it
            until it is asked for again.
        changed: Whether the motor board was changed, or was about to be, so
            it may not work until its update finishes.
        backup: The folder holding the motor board's files as they were;
            None until an update has kept them.
    """

    port: str | None
    uid: str | None
    build: str
    begun: bool = False
    changed: bool = False
    backup: pathlib.Path | None = None


@api_fields(
    'board', 'installed', 'package_build', 'needs_lvp', 'waiting', 'update_at_start', 'refusal'
)
@dataclass(frozen=True)
class FirmwareOffer:
    """What an update of a board would install, and whether it may be asked for now.

    Attributes:
        board: The board offered.
        installed: The firmware the board stated when it came up: a 5.0
            board's build, else the 3.0 firmware's version, else the field
            firmware's date, or ``'original'`` where it states no date
            either; None when no firmware answered.
        package_build: The build the update installs, the one this
            LumaViewPro carries.
        needs_lvp: The first LumaViewPro version that drives the board once
            it runs that build; a request names it as confirmed.
        waiting: The update asked for and waiting for the next start, or a
            motor board's that a start began and that did not finish
            (``begun``), which no start installs until it is asked for
            again; None when there is neither.
        update_at_start: What the install at this session's start ended in;
            None when none ran.
        refusal: Why a request would be refused now, when it would be for
            the update itself (``'not_released'``) or for its board: the
            board is gone, the motor board connected is not the one of the
            update in ``waiting``, or which motor board is meant cannot be
            told. None otherwise.
            Who holds the scope or the control session is not judged here.
    """

    board: Board
    installed: str | None
    package_build: str
    needs_lvp: str
    waiting: FirmwareUpdateRequest | None
    update_at_start: UpdateAtStart | None
    refusal: FirmwareUpdateRefusedError | BoardBootloaderError | None


# The outcome of each board's install at this process's start, until a
# session takes them: the notice, the failure or the refusal. A board no
# install ran for has none.
_updates_at_start: dict[Board, UpdateAtStart] = {}


def take_updates_at_start() -> Mapping[Board, UpdateAtStart]:
    """The outcomes of the installs at this process's start, handed over once.

    Returns:
        Mapping[Board, UpdateAtStart]: By board, the notice, the failure or
            the refusal; a board no install ran for, or whose outcome a
            session has taken, is not in it.
    """
    taken = MappingProxyType(dict(_updates_at_start))
    _updates_at_start.clear()
    return taken


def needs_lvp(board: UpdatableBoard) -> str:
    """The first LumaViewPro version that drives ``board`` once it is updated."""
    return _UPDATES[board].needs_lvp


def read_update_package(board: Board) -> FirmwarePackage:
    """The package an update of ``board`` installs, as this LumaViewPro carries it.

    Raises:
        InstallationFileError: the package's folder, its manifest or one of
            its files cannot be read, or is not what the manifest states.
    """
    package = _UPDATES[board].package
    try:
        return firmware_packages.read_package(package)
    except OSError as ex:
        raise InstallationFileError(ex.filename, f'cannot be read ({system_words(ex)})') from ex
    except ValueError as ex:
        raise InstallationFileError(firmware_packages.BUILDS / package, str(ex)) from ex


def _request_of(board: Board, path: pathlib.Path, recorded: str) -> FirmwareUpdateRequest:
    """The request for ``board`` that ``recorded`` holds, as read from the record at ``path``.

    Raises:
        FirmwareUpdateRecordError: it is not a request as this LumaViewPro
            records one.
    """
    try:
        request = FirmwareUpdateRequest(**json.loads(recorded))
        if request.backup is None:
            return request
        return dataclasses.replace(request, backup=pathlib.Path(request.backup))
    except (ValueError, TypeError) as ex:
        raise FirmwareUpdateRecordError(
            board, path, 'read', 'not a request as LumaViewPro records one'
        ) from ex


class FirmwareAPI:
    """A scope's firmware updates: the request recorded, and its install at the next start."""

    def __init__(self, scope: Lumascope):
        self._scope = scope
        # Why this start could not read the motor board's record, kept until
        # bring-up reports it (``unfinished_motor_update``).
        self._motor_record_unread: FirmwareUpdateRecordError | None = None

    def _request_file(self, board: Board) -> pathlib.Path:
        return self._scope.installation_path / _UPDATES[board].request_files[self._scope._simulated]

    def request_now(self, board: UpdatableBoard) -> FirmwareUpdateRequest:
        """The request that asking for ``board``'s update now records; nothing is recorded here.

        The offer and the request both ask it, so an offer states the
        refusal a request would meet.

        Raises:
            FirmwareUpdateRefusedError: ``no_package``, ``board_absent``,
                ``another_board_unfinished``.
            BoardBootloaderError: ``two_boards``, ``drive_not_read``: which
                motor board is meant cannot be told.
            InstallationFileError: the package cannot be read.
            FirmwareUpdateRecordError: the motor board's record, which says
                whether an update of it is unfinished, cannot be read.
        """
        return self._led_request() if board == Board.LED else self._motor_request()

    def _led_request(self) -> FirmwareUpdateRequest:
        """The LED board's, for the serial board the scope came up with."""
        identity = self._scope.illumination.board_identity()
        if identity is None:
            absent = not self._scope.led_connected and self._has_an_el0940(Board.LED)
            raise FirmwareUpdateRefusedError(
                'board_absent' if absent else 'no_package', board=Board.LED
            )
        return FirmwareUpdateRequest(
            port=identity.port, uid=identity.uid, build=read_update_package(Board.LED).build
        )

    def _motor_request(self) -> FirmwareUpdateRequest:
        """The motor board's, found on USB whatever its firmware does.

        An update that changed its board is finished with what it kept, on
        the board it was of; a recorded request that changed nothing is
        replaced.
        """
        waiting = self.waiting_request(Board.MOTOR)
        backend = self._scope._motor_backend
        # A record outranks the model: a board cut off part way names none,
        # and the stored model may not be its scope's.
        if backend is None or (waiting is None and not self._has_an_el0940(Board.MOTOR)):
            raise FirmwareUpdateRefusedError('no_package', board=Board.MOTOR)
        found = bootloader.motor_boards_found(backend, drives=not self._scope._simulated)
        if not found:
            raise FirmwareUpdateRefusedError('board_absent', board=Board.MOTOR)
        unfinished = waiting if waiting is not None and waiting.changed else None
        if unfinished is not None and unfinished.uid is not None:
            # A board that states no id may be the one, and is judged as the
            # update runs.
            found = [uid for uid in found if uid in (None, unfinished.uid.lower())]
            if not found:
                raise FirmwareUpdateRefusedError('another_board_unfinished', board=Board.MOTOR)
        if len(found) > 1:
            raise BoardBootloaderError(
                'two_boards', ', '.join(uid or 'one that states no id' for uid in found)
            )
        build = read_update_package(Board.MOTOR).build
        if unfinished is not None:
            return dataclasses.replace(unfinished, begun=False, build=build)
        return FirmwareUpdateRequest(port=None, uid=found[0], build=build)

    def _has_an_el0940(self, board: UpdatableBoard) -> bool:
        """Whether this scope's ``board`` is the one the update is for, by its
        model: an LED board that was not found cannot say which kind it is,
        and a person's own Pico lists the motor board's USB identity.

        A model the catalog does not list has one, as an OEM unit's does,
        whose board names a model of its own.
        """
        entry = self._scope.scope_models.get(self._scope.channel_identity.model)
        if entry is None:
            return True
        if board == Board.LED:
            return entry.led_board == LedBoardFamily.EL_0940
        return entry.motor_board == MotorBoardFamily.EL_0940

    def record_request(self, board: Board, request: FirmwareUpdateRequest) -> None:
        """Record ``request`` for the next start of a scope of this kind, replacing any for ``board``.

        Raises:
            FirmwareUpdateRecordError: the record could not be written.
        """
        self._write(board, request)
        logger.info(f'[Update   ] Recorded for the next start, {board} board: {request}')

    def _write(self, board: Board, request: FirmwareUpdateRequest) -> None:
        """Make ``request`` ``board``'s record, on this computer's drive once this returns.

        Raises:
            FirmwareUpdateRecordError: the record could not be written; the
                one there before is untouched.
        """
        path = self._request_file(board)
        backup = None if request.backup is None else str(request.backup)
        try:
            write_whole(path, {**dataclasses.asdict(request), 'backup': backup}, indent=2)
        except OSError as ex:
            raise FirmwareUpdateRecordError(board, path, 'recorded', system_words(ex)) from ex

    def waiting_request(self, board: Board) -> FirmwareUpdateRequest | None:
        """``board``'s request recorded for the next start of a scope of this kind; None when none waits.

        Raises:
            FirmwareUpdateRecordError: the record could not be read, or is
                not a request as this LumaViewPro records one.
        """
        path = self._request_file(board)
        try:
            if not path.exists():
                return None
            recorded = path.read_text()
        except OSError as ex:
            raise FirmwareUpdateRecordError(board, path, 'read', system_words(ex)) from ex
        return _request_of(board, path, recorded)

    def withdraw_request(self, board: Board) -> FirmwareUpdateWithdrawnNotice | None:
        """Remove ``board``'s request recorded for the next start of a scope of this kind, if one is.

        One that cannot be read is removed all the same: withdrawing is how
        a person is rid of it.

        Returns:
            FirmwareUpdateWithdrawnNotice | None: What the person withdrawing
                it is to be told: the update had changed the board, or its
                record could not be read, so it may have. None otherwise.

        Raises:
            FirmwareUpdateRecordError: the record could not be removed.
        """
        to_tell = None
        try:
            waiting = self.waiting_request(board)
        except FirmwareUpdateRecordError as unread:
            logger.warning(f'[Update   ] Withdrawing a record that cannot be read: {unread}')
            kept = self._backups_of(board)
            to_tell = FirmwareUpdateWithdrawnNotice(
                'firmware_update_withdrawn_unread',
                board=board,
                backup=kept if kept.is_dir() else None,
            )
        else:
            if waiting is not None and waiting.changed:
                to_tell = FirmwareUpdateWithdrawnNotice(
                    'firmware_update_withdrawn', board=board, backup=waiting.backup
                )
        self._remove(board)
        logger.info(f'[Update   ] Withdrawn: no update of the {board} board at the next start')
        return to_tell

    def _remove(self, board: Board) -> None:
        """Remove ``board``'s record, if there is one.

        Raises:
            FirmwareUpdateRecordError: the record could not be removed.
        """
        path = self._request_file(board)
        try:
            path.unlink(missing_ok=True)
        except OSError as ex:
            raise FirmwareUpdateRecordError(board, path, 'withdrawn', system_words(ex)) from ex

    def unfinished_motor_update(
        self, driver: MotorBoardProtocol
    ) -> FirmwareUpdateUnfinishedError | FirmwareUpdateRecordError | None:
        """What this start has to tell of the motor board's update, as an outcome to report.

        The update was begun and has not finished; or its record cannot be
        read, so whether one has is not known; or None. A record whose board
        answers as the recorded ``uid`` and build is removed here: that
        update had finished, cut between its last check and its record's
        removal, or its board answering too late.

        Args:
            driver: The motor board's driver as it came up, the null one
                included.
        """
        if self._motor_record_unread is not None:
            return self._motor_record_unread
        try:
            request = self.waiting_request(Board.MOTOR)
        except FirmwareUpdateRecordError as unread:
            return unread
        if request is None or not (request.begun or request.changed):
            return None
        if (
            isinstance(driver, StatesBoardFacts)
            and None not in (request.uid, driver.chip_uid)
            and driver.chip_uid.lower() == request.uid.lower()
            and driver.firmware_build == request.build
        ):
            logger.info(
                f'[Update   ] The motor board {request.uid} answers as build {request.build}: '
                'its update had finished'
            )
            notifications.reported(lambda: self._remove(Board.MOTOR), category=_CATEGORY)
            return None
        return FirmwareUpdateUnfinishedError(board=Board.MOTOR, backup=request.backup)

    def _install_at_start(
        self, backends: Mapping[Board, SerialBackend | None], announce: Callable[[Board], None]
    ) -> None:
        """Take this kind of scope's requests, one for each board, and install each that waits.

        The constructor's step, run with the scope's lock held and no board
        open. Each outcome is reported and held for the session that comes
        up; none stops the constructor, or another board's install.

        Args:
            backends: The serial ports each board is found on: the
                machine's, or a simulated scope's LED board's; None for a
                simulated board on none.
            announce: Reports a board's install as bring-up's progress;
                called only when a request for it is taken.
        """
        self._install_led_waiting(backends[Board.LED], announce)
        self._install_motor_waiting(backends[Board.MOTOR], announce)

    def _install_led_waiting(
        self, backend: SerialBackend | None, announce: Callable[[Board], None]
    ) -> None:
        """Take the LED board's request, if one waits, and install it.

        Its record is removed before its install, so a process that dies in
        the install does not install again at every start.
        """
        # A record that cannot be read, removed or parsed is reported where
        # it is met, and the scope comes up all the same.
        taken: list[str] = []
        if (
            not notifications.reported(
                lambda: taken.extend(self._take_record(Board.LED)), category=_CATEGORY
            )
            or not taken
        ):
            return
        announce(Board.LED)

        def install() -> None:
            request = _request_of(Board.LED, self._request_file(Board.LED), taken[0])
            self._ended(Board.LED, request, lambda: self._installed_led(request, backend))

        notifications.reported(install, category=_CATEGORY)

    def _install_motor_waiting(
        self, backend: SerialBackend | None, announce: Callable[[Board], None]
    ) -> None:
        """Install the motor board's request, if one waits that no start has begun.

        Its record stays when the update did not finish and the board was
        changed. An install that ends in what it does not expect leaves the
        record as it was then, begun, so it is told and not begun again.
        """
        try:
            request = self.waiting_request(Board.MOTOR)
        except FirmwareUpdateRecordError as unread:
            # Left in place: it may name an unfinished update, which only a
            # person can say to forget. Told with what else did not come up,
            # since a motor board missing then may be one cut off part way.
            self._motor_record_unread = unread
            return
        if request is None:
            return
        if request.begun:
            logger.info(f'[Update   ] Begun in an earlier start, not installed: {request}')
            return
        announce(Board.MOTOR)

        def install() -> None:
            outcome = self._ended(
                Board.MOTOR, request, lambda: self._installed_motor(request, backend)
            )
            record = self.waiting_request(Board.MOTOR)
            updated = isinstance(outcome, FirmwareUpdatedNotice)
            if updated or record is None or not record.changed:
                self._remove(Board.MOTOR)

        notifications.reported(install, category=_CATEGORY)

    def _take_record(self, board: Board) -> list[str]:
        """``board``'s record for this kind of scope as written, removed; empty when none waits."""
        path = self._request_file(board)
        if not path.exists():
            return []
        recorded = path.read_text()
        path.unlink()
        return [recorded]

    def _ended(
        self,
        board: Board,
        request: FirmwareUpdateRequest,
        install: Callable[[], FirmwareUpdatedNotice],
    ) -> UpdateAtStart:
        """What ``install`` of ``request`` on ``board`` ended in, reported and held for the session."""
        logger.info(f'[Update   ] Installing at start, {board} board: {request}')
        try:
            outcome = install()
        except (
            FirmwareUpdateFailedError,
            BoardBootloaderError,
            FirmwareUpdateRefusedError,
            FirmwareUpdateRecordError,
            InstallationFileError,
        ) as failed:
            outcome = failed
        _updates_at_start[board] = outcome
        notifications.report_outcome(outcome, solicited=True, category=_CATEGORY)
        return outcome

    def _package_asked(self, board: Board, request: FirmwareUpdateRequest) -> FirmwarePackage:
        """The package ``request`` asked for on ``board``.

        Raises:
            FirmwareUpdateRefusedError: ``package_changed``: this
                LumaViewPro carries another build.
            InstallationFileError: the package cannot be read.
        """
        package = read_update_package(board)
        if package.build != request.build:
            raise FirmwareUpdateRefusedError('package_changed', board=board)
        return package

    def _backups_of(self, board: Board) -> pathlib.Path:
        """The folder every update of ``board`` keeps its files in, each in its own."""
        return self._scope.installation_path / _BACKUPS / board

    def _backup_folder(self, board: Board) -> pathlib.Path:
        """The folder an update of ``board`` begun now keeps its files in."""
        return self._backups_of(board) / wall_time.now().strftime('%Y-%m-%d_%H%M%S')

    def _installed_led(
        self, request: FirmwareUpdateRequest, backend: SerialBackend | None
    ) -> FirmwareUpdatedNotice:
        """The LED board's install, its refusals and failures raised.

        Raises:
            FirmwareUpdateRefusedError: ``package_changed``, ``board_absent``;
                nothing on the board touched.
            FirmwareUpdateFailedError: the install's stage that failed.
            InstallationFileError: the package cannot be read.
        """
        package = self._package_asked(Board.LED, request)
        listed = () if backend is None else backend.comports()
        if not any(
            p.device == request.port and (p.vid, p.pid) == EL0940_LED_USB_ID for p in listed
        ):
            raise FirmwareUpdateRefusedError('board_absent', board=Board.LED)
        backup = self._backup_folder(Board.LED)
        install_led_build(backend, request.port, package, uid=request.uid, backup_to=backup)
        return FirmwareUpdatedNotice(board=Board.LED, build=package.build, backup=backup)

    def _installed_motor(
        self, request: FirmwareUpdateRequest, backend: SerialBackend | None
    ) -> FirmwareUpdatedNotice:
        """The motor board's whole update, its record kept up with it, its refusals and failures raised.

        The record says the update was begun before the board is looked for,
        and that the board was changed before anything on it is, so a start
        after a power cut at any point knows how far it came. An update that
        was changed and is asked for again is finished with the unit's file
        and the backup its first try kept.

        Raises:
            FirmwareUpdateRefusedError: ``package_changed``, ``board_absent``;
                nothing on the board touched.
            FirmwareUpdateRecordError: the record could not be written; the
                board is as it was before the step it stopped at.
            FirmwareUpdateFailedError: the update's stage that failed.
            BoardBootloaderError: the bootloader's step that failed.
            InstallationFileError: the package cannot be read.
        """
        record = dataclasses.replace(request, begun=True)
        self._write(Board.MOTOR, record)

        def changing(uid: str | None, backup: pathlib.Path | None) -> None:
            nonlocal record
            record = dataclasses.replace(record, changed=True, uid=uid, backup=backup)
            self._write(Board.MOTOR, record)

        package = self._package_asked(Board.MOTOR, request)
        # A simulated scope has no backend here, so this computer's own ports
        # and drives are never searched for its board.
        if backend is None or not bootloader.motor_boards_found(backend, drives=True):
            raise FirmwareUpdateRefusedError('board_absent', board=Board.MOTOR)
        bootloader.update_motor_board(
            backend,
            package,
            bootloader.judge_image(package.image, runtime=package.micropython),
            self._backup_folder(Board.MOTOR),
            lambda line: logger.info(f'[Update   ] {line}'),
            uid=request.uid,
            prepared=None,
            kept=request.backup,
            by_hand=None,
            changing=changing,
        )
        return FirmwareUpdatedNotice(board=Board.MOTOR, build=package.build, backup=record.backup)
