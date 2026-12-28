# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""FirmwareAPI -- sub-API for updating a board's firmware to the build LVP carries.

An update is asked for in one session and installed at the next start: the
request is recorded in the installation's data root, and the next scope
built on that installation takes it in its constructor, right after the
scope's instance lock and before any board is opened, and installs the
build on the port the request recorded. A session cannot end itself as its
host's close does, so the install waits for the next start, where no driver
holds the port.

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

from _lumascope.drivers import firmware_packages
from _lumascope.drivers.board_link import PROTOCOL_VERSIONS
from _lumascope.drivers.exceptions import FirmwareUpdateFailedError
from _lumascope.drivers.firmware_packages import FirmwarePackage
from _lumascope.drivers.firmware_updater import install_led_build
from _lumascope.drivers.serial_backend import EL0940_LED_USB_ID
from _lumascope.lvp_logger import logger
from _lumascope.modules import wall_time
from _lumascope.modules.api_surface import api_fields
from _lumascope.modules.exceptions import (
    FirmwareUpdatedNotice,
    FirmwareUpdateRecordError,
    FirmwareUpdateRefusedError,
    InstallationFileError,
)
from _lumascope.lib.lumascope_error import system_words
from _lumascope.modules.notification_center import notifications
from _lumascope.modules.scope_parts import Board

if TYPE_CHECKING:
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


# Every board an update is offered for, in the order the installs run.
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
    }
)

# Where a board's files as they were are kept: a folder for each board, and
# in it a folder an update.
_BACKUPS: Final = pathlib.Path('firmware_backups')

_CATEGORY = 'Firmware'

# The boards an update is offered for: the LED board's files alone, the
# motor board's update needing its unit file migrated first.
type UpdatableBoard = typing.Literal[Board.LED]

# What the install at a session's start ended in.
type UpdateAtStart = (
    FirmwareUpdatedNotice
    | FirmwareUpdateFailedError
    | FirmwareUpdateRefusedError
    | InstallationFileError
)


@api_fields('port', 'uid', 'build')
@dataclass(frozen=True)
class FirmwareUpdateRequest:
    """An update asked for, as recorded for the next start.

    Attributes:
        port: The serial port the board was on when it was asked for.
        uid: The board's ``uid`` as a 5.0 board states it; None for a board
            on the field or 3.0 firmware, which states none.
        build: The build the update installs, as the package states it.
    """

    port: str
    uid: str | None
    build: str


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
        waiting: The update asked for and waiting for the next start, if one is.
        update_at_start: What the install at this session's start ended in;
            None when none ran.
        refusal: Why a request would be refused now, when it would be for
            the update itself (``'not_released'``); None otherwise. Who
            holds the scope or the control session is not judged here.
    """

    board: Board
    installed: str | None
    package_build: str
    needs_lvp: str
    waiting: FirmwareUpdateRequest | None
    update_at_start: UpdateAtStart | None
    refusal: FirmwareUpdateRefusedError | None


# The outcome of each board's install at this process's start, until a
# session takes them: the notice, the failure or the refusal. A board no
# install ran for has none.
_updates_at_start: dict[Board, UpdateAtStart] = {}


def take_updates_at_start() -> Mapping[Board, UpdateAtStart]:
    """The outcomes of the installs at this process's start, handed over once.

    Returns:
        Mapping[Board, Exception]: By board, ``FirmwareUpdatedNotice``,
            ``FirmwareUpdateFailedError``, ``FirmwareUpdateRefusedError``
            or ``InstallationFileError``; a board no install ran for, or
            whose outcome a session has taken, is not in it.
    """
    taken = MappingProxyType(dict(_updates_at_start))
    _updates_at_start.clear()
    return taken


def needs_lvp(board: UpdatableBoard) -> str:
    """The first LumaViewPro version that drives ``board`` once it is updated."""
    return _UPDATES[board].needs_lvp


def read_update_package(board: UpdatableBoard) -> FirmwarePackage:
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
        return FirmwareUpdateRequest(**json.loads(recorded))
    except (ValueError, TypeError) as ex:
        raise FirmwareUpdateRecordError(
            board, path, 'read', 'not a request as LumaViewPro records one'
        ) from ex


class FirmwareAPI:
    """A scope's firmware updates: the request recorded, and its install at the next start."""

    def __init__(self, scope: Lumascope):
        self._scope = scope

    def _request_file(self, board: Board) -> pathlib.Path:
        return self._scope.installation_path / _UPDATES[board].request_files[self._scope._simulated]

    def record_request(self, board: UpdatableBoard, request: FirmwareUpdateRequest) -> None:
        """Record ``request`` for the next start of a scope of this kind, replacing any for ``board``.

        Raises:
            FirmwareUpdateRecordError: the record could not be written.
        """
        path = self._request_file(board)
        try:
            path.write_text(json.dumps(dataclasses.asdict(request)))
        except OSError as ex:
            raise FirmwareUpdateRecordError(board, path, 'recorded', system_words(ex)) from ex
        logger.info(f'[Update   ] Recorded for the next start, {board} board: {request}')

    def waiting_request(self, board: UpdatableBoard) -> FirmwareUpdateRequest | None:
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

    def withdraw_request(self, board: UpdatableBoard) -> None:
        """Remove ``board``'s request recorded for the next start of a scope of this kind, if one is.

        Raises:
            FirmwareUpdateRecordError: the record could not be removed.
        """
        path = self._request_file(board)
        try:
            path.unlink(missing_ok=True)
        except OSError as ex:
            raise FirmwareUpdateRecordError(board, path, 'withdrawn', system_words(ex)) from ex
        logger.info(f'[Update   ] Withdrawn: no update of the {board} board at the next start')

    def _install_at_start(
        self, backend: SerialBackend | None, announce: Callable[[Board], None]
    ) -> None:
        """Take this kind of scope's requests, one for each board, and install each that waits.

        The constructor's step, run with the scope's lock held and no board
        open. A record is removed before its install, so a process that
        dies in the install does not install again at every start. Each
        outcome is reported and held for the session that comes up; none
        stops the constructor, or another board's install.

        Args:
            backend: The serial ports the scope's LED board is found on: the
                machine's, or a simulated scope's LED board's; None for a
                simulated scope with none.
            announce: Reports a board's install as bring-up's progress;
                called only when a request for it is taken.
        """
        for board in _UPDATES:
            self._install_waiting(board, backend, announce)

    def _install_waiting(
        self, board: Board, backend: SerialBackend | None, announce: Callable[[Board], None]
    ) -> None:
        """Take ``board``'s request, if one waits, and install it."""
        # A record that cannot be read, removed or parsed is reported where
        # it is met, and the scope comes up all the same.
        taken: list[str] = []
        if (
            not notifications.reported(
                lambda: taken.extend(self._take_record(board)), category=_CATEGORY
            )
            or not taken
        ):
            return
        announce(board)
        notifications.reported(
            lambda: self._install(
                board, _request_of(board, self._request_file(board), taken[0]), backend
            ),
            category=_CATEGORY,
        )

    def _take_record(self, board: Board) -> list[str]:
        """``board``'s record for this kind of scope as written, removed; empty when none waits."""
        path = self._request_file(board)
        if not path.exists():
            return []
        recorded = path.read_text()
        path.unlink()
        return [recorded]

    def _install(
        self, board: Board, request: FirmwareUpdateRequest, backend: SerialBackend | None
    ) -> None:
        """Install ``request`` on ``board``, report its outcome, and hold it for the session."""
        logger.info(f'[Update   ] Installing at start, {board} board: {request}')
        try:
            outcome = self._installed_led(request, backend)
        except (
            FirmwareUpdateRefusedError,
            FirmwareUpdateFailedError,
            InstallationFileError,
        ) as failed:
            outcome = failed
        _updates_at_start[board] = outcome
        notifications.report_outcome(outcome, solicited=True, category=_CATEGORY)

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
        package = read_update_package(Board.LED)
        if package.build != request.build:
            raise FirmwareUpdateRefusedError('package_changed', board=Board.LED)
        listed = () if backend is None else backend.comports()
        if not any(
            p.device == request.port and (p.vid, p.pid) == EL0940_LED_USB_ID for p in listed
        ):
            raise FirmwareUpdateRefusedError('board_absent', board=Board.LED)
        backup = (
            self._scope.installation_path
            / _BACKUPS
            / Board.LED
            / wall_time.now().strftime('%Y-%m-%d_%H%M%S')
        )
        install_led_build(backend, request.port, package, uid=request.uid, backup_to=backup)
        return FirmwareUpdatedNotice(board=Board.LED, build=package.build, backup=backup)
