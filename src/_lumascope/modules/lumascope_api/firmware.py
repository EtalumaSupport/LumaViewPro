# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""FirmwareAPI -- sub-API for updating a board's firmware to the build LVP carries.

An update is asked for in one session and installed at the next start: the
request is recorded in the installation's data root, and the next scope
built on that installation takes it in its constructor, right after the
scope's instance lock and before any board is opened, and installs the
build on the port the request recorded. A session cannot end itself as its
host's close does, so the install waits for the next start, where no driver
holds the port.

The outcome is reported once, through the reporter, and held for the
process until a session takes it (`take_update_at_start`): the scope that
installed it may never become a session's, as when the GUI's first bring-up
is refused and its fallback builds another scope.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from dataclasses import dataclass
from collections.abc import Callable
from typing import TYPE_CHECKING, Final

from _lumascope.drivers import firmware_packages
from _lumascope.drivers.exceptions import FirmwareUpdateFailedError
from _lumascope.drivers.firmware_packages import FirmwarePackage
from _lumascope.drivers.firmware_updater import install_led_build
from _lumascope.drivers.serial_backend import EL0940_LED_USB_ID
from _lumascope.lvp_logger import logger
from _lumascope.modules import wall_time
from _lumascope.modules.exceptions import (
    FirmwareUpdatedNotice,
    FirmwareUpdateRefusedError,
    InstallationFileError,
)
from _lumascope.modules.notification_center import notifications

if TYPE_CHECKING:
    from _lumascope.drivers.serial_backend import SerialBackend
    from _lumascope.modules.lumascope_api._lumascope import Lumascope

# The first LumaViewPro version every build of which drives a 5.0 LED board:
# the first moniker version.txt was set to after the 5.0 LED driver was added.
NEEDS_LVP: Final = '4.0.0-beta50'

# The LED board's package: the build for the boards in the field.
LED_PACKAGE: Final = firmware_packages.FIELD_LED_BUILD

# The request waiting for the next start, one file for each kind of scope,
# so a simulated scope never takes a real request nor a real one a
# simulated request, and a scope reads which is its own by name alone.
_REQUEST_FILES: Final = {
    False: 'firmware_update_request.json',
    True: 'firmware_update_request_simulated.json',
}

# Where the board's files as they were are kept, a folder an update.
_BACKUPS: Final = pathlib.Path('firmware_backups', 'led')

_CATEGORY = 'Firmware'


@dataclass(frozen=True)
class FirmwareUpdateRequest:
    """An update asked for, as recorded for the next start.

    Attributes:
        port: The serial port the LED board was on when it was asked for.
        uid: The board's ``uid`` as a 5.0 board states it; None for a board
            on the field or 3.0 firmware, which states none.
        build: The build the update installs, as the package states it.
    """

    port: str
    uid: str | None
    build: str


# The outcome of the install at this process's start, until a session takes
# it: the notice, the failure or the refusal; None when none ran.
_update_at_start: list[Exception] = []


def take_update_at_start() -> Exception | None:
    """The outcome of the install at this process's start, handed over once.

    Returns:
        Exception | None: ``FirmwareUpdatedNotice``,
            ``FirmwareUpdateFailedError``, ``FirmwareUpdateRefusedError``
            or ``InstallationFileError``; None when no install ran, or a
            session has taken it.
    """
    taken = _update_at_start[0] if _update_at_start else None
    _update_at_start.clear()
    return taken


def read_led_package() -> FirmwarePackage:
    """The LED board's package, as this LumaViewPro carries it.

    Raises:
        InstallationFileError: the package's folder, its manifest or one of
            its files cannot be read, or is not what the manifest states.
    """
    try:
        return firmware_packages.read_package(LED_PACKAGE)
    except (OSError, ValueError) as ex:
        raise InstallationFileError(firmware_packages.BUILDS / LED_PACKAGE, str(ex)) from ex


class FirmwareAPI:
    """A scope's firmware updates: the request recorded, and its install at the next start."""

    def __init__(self, scope: Lumascope):
        self._scope = scope

    def _request_file(self) -> pathlib.Path:
        return self._scope.installation_path / _REQUEST_FILES[self._scope._simulated]

    def record_request(self, request: FirmwareUpdateRequest) -> None:
        """Record ``request`` for the next start of a scope of this kind, replacing any.

        Raises:
            OSError: the record could not be written.
        """
        self._request_file().write_text(json.dumps(dataclasses.asdict(request)))
        logger.info(f'[Update   ] Recorded for the next start: {request}')

    def _install_at_start(
        self, backend: SerialBackend | None, announce: Callable[[], None]
    ) -> None:
        """Take this kind of scope's request, if one waits, and install it.

        The constructor's step, run with the scope's lock held and no board
        open. The record is removed before anything else, so a process that
        dies in the install does not install again at every start. The
        outcome is reported and held for the session that comes up; none
        stops the constructor.

        Args:
            backend: The serial ports the scope's LED board is found on: the
                machine's, or a simulated scope's LED board's; None for a
                simulated scope with none.
            announce: Reports the install as bring-up's progress; called
                only when a request is taken.
        """
        # A record that cannot be read, removed or parsed is reported where
        # it is met, and the scope comes up all the same.
        taken: list[str] = []
        if (
            not notifications.reported(
                lambda: taken.extend(self._take_record()), category=_CATEGORY
            )
            or not taken
        ):
            return
        announce()
        notifications.reported(
            lambda: self._install(FirmwareUpdateRequest(**json.loads(taken[0])), backend),
            category=_CATEGORY,
        )

    def _take_record(self) -> list[str]:
        """This kind of scope's record as written, removed; empty when none waits."""
        path = self._request_file()
        if not path.exists():
            return []
        recorded = path.read_text()
        path.unlink()
        return [recorded]

    def _install(self, request: FirmwareUpdateRequest, backend: SerialBackend | None) -> None:
        """Install ``request``, report its outcome, and hold it for the session."""
        logger.info(f'[Update   ] Installing at start: {request}')
        try:
            outcome = self._installed(request, backend)
        except (
            FirmwareUpdateRefusedError,
            FirmwareUpdateFailedError,
            InstallationFileError,
        ) as failed:
            outcome = failed
        _update_at_start[:] = [outcome]
        notifications.report_outcome(outcome, solicited=True, category=_CATEGORY)

    def _installed(
        self, request: FirmwareUpdateRequest, backend: SerialBackend | None
    ) -> FirmwareUpdatedNotice:
        """The install, its refusals and failures raised.

        Raises:
            FirmwareUpdateRefusedError: ``package_changed``, ``board_absent``;
                nothing on the board touched.
            FirmwareUpdateFailedError: the install's stage that failed.
            InstallationFileError: the package cannot be read.
        """
        package = read_led_package()
        if package.build != request.build:
            raise FirmwareUpdateRefusedError('package_changed')
        listed = () if backend is None else backend.comports()
        if not any(
            p.device == request.port and (p.vid, p.pid) == EL0940_LED_USB_ID for p in listed
        ):
            raise FirmwareUpdateRefusedError('board_absent')
        backup = (
            self._scope.installation_path / _BACKUPS / wall_time.now().strftime('%Y-%m-%d_%H%M%S')
        )
        install_led_build(backend, request.port, package, uid=request.uid, backup_to=backup)
        return FirmwareUpdatedNotice(build=package.build, backup=backup)
