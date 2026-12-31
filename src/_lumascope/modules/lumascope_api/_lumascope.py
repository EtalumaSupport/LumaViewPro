#!/usr/bin/python3
# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

import copy
import dataclasses
import functools
import logging
import pathlib
import sys
import threading

from _lumascope.lvp_logger import logger

# Import Lumascope Hardware files
from _lumascope.modules.lumascope_api._constants import SimulatorFirmware, SimulatorTier
import _lumascope.modules.common_utils as common_utils
import _lumascope.modules.image_mode as image_mode

# FX2 (Lumaview Classic LS460/LS560/LS620/LS720) -- the import side-effect is
# the entire point: it fires the @camera_registry.register('fx2') and
# @led_registry.register('fx2') decorators inside the module. The registry
# instantiates FX2Camera + FX2LEDController via 'auto' fallthrough when
# Pylon/IDS aren't found; this file reads the module itself only for the
# gate's banner lines and the real scope's release of the connection.
# Wrapped in try/except so dev machines without pyusb / libusb1 don't
# crash LVP at startup (matches the IDS pattern below).
# An import failure is a (level, line) list for the environment banner
# (driver_availability_lines), decided here, where nothing has started
# logging; the FX2 gate is read when the banner is written, since it is
# decided at the first reach for a Classic, never at this import.
try:
    import _lumascope.drivers.fx2driver as _fx2driver
except ImportError as _fx2_exc:
    # Same silent-degradation shape as the IDS guard below: without this
    # line a Classic scope's missing camera has no named cause anywhere.
    _FX2_IMPORT_LINES = [
        (logging.WARNING, f'[SCOPE API ] FX2 (Classic) drivers unavailable: {_fx2_exc}')
    ]
    _fx2driver = None
else:
    _FX2_IMPORT_LINES = []
from _lumascope.drivers import camera_profiles, firmware_packages, host_clock
from _lumascope.drivers.camera import Camera, Frame
from _lumascope.drivers.exceptions import (
    CameraFirmwareMissingError,
    CameraReadFailedError,
    CameraSetupFailedError,
    CameraRunningLumaViewFirmwareError,
    CameraUsbDriverUnusableError,
    HardwareError,
)
from _lumascope.lib.lumascope_error import Fault

# Registration-only imports: loading each driver module fires its
# @*_registry.register(...) decorator so the registry can instantiate it
# by kind ('pylon', 'sim') via create(). No name below is referenced
# directly here; dropping these empties the registry -- simulate mode then
# finds no 'sim' drivers and startup aborts.
from _lumascope.drivers.ledboard import LEDBoard  # noqa: F401
from _lumascope.drivers.motorboard import MotorBoard  # noqa: F401
from _lumascope.drivers.el0940_motorboard import El0940MotorBoard  # noqa: F401
from _lumascope.drivers.el0940_ledboard import El0940LedBoard  # noqa: F401
from _lumascope.drivers.serial_backend import PYSERIAL
from _lumascope.drivers.tmcm6110 import Tmcm6110Board
from _lumascope.drivers.pyloncamera import PylonCamera  # noqa: F401
from _lumascope.drivers.simulated_camera import SimulatedCamera  # noqa: F401
from _lumascope.drivers.simulated_motorboard import SimulatedMotorBoard  # noqa: F401
from _lumascope.drivers.simulated_ledboard import SimulatedLEDBoard  # noqa: F401
from _lumascope.drivers.simulated_specimen import (
    UNNAMED_LIGHT,
    ImageSlide,
    Lit,
    RonchiRuling,
    Slide,
    the_slide,
)
from _lumascope.drivers.null_motorboard import NullMotionBoard
from _lumascope.drivers.null_ledboard import NullLEDBoard
from _lumascope.drivers.protocols import LEDBoardProtocol, MotorBoardProtocol, ReadsAUnitFile
from _lumascope.drivers.registry import (
    DeclinedDriver,
    DriverFallback,
    DriverNotLiveError,
    DriverRegistry,
    _NoLiveDriverError,
    camera_registry,
    led_registry,
    motor_registry,
)
import _lumascope.modules.binning as binning
from _lumascope.modules.exceptions import (
    AlreadyStartedError,
    ArgumentRefusedError,
    BinningSubstitutedNotice,
    CameraConfigNotAppliedNotice,
    CameraFeatureAbsentNotice,
    CameraNotAvailableError,
    CameraSettingFailedError,
    CatalogNameRefusedError,
    ConfigurationDefectError,
    DisconnectStep,
    FrameRefittedNotice,
    HardwareCommandRefusedError,
    InstallationFileError,
    LaneCallStillRunningError,
    LedBoardUnavailableError,
    LedSafetyOffNotTakenError,
    MissingPart,
    MotorBoardUnavailableError,
    MotorStopFailedError,
    MotorUnitFileUnusableError,
    NoHardwareDetectedNotice,
    ScopeDisconnectFailedError,
)
from _lumascope.modules.lumascope_api.bring_up import (
    BringUpRecord,
    PartReason,
    PartStatus,
    SettingsSetAside,
    Substitution,
    connecting,
    UPDATING_FIRMWARE,
    report_step,
)
from _lumascope.modules.scope_parts import Board, Part
from _lumascope.modules.composition import refuse_unless_composed
from _lumascope.modules.frame_validity import Counter, FrameValidity, FrameValiditySource
from _lumascope.modules.fx2_driver_step import repair_refusal
from _lumascope.modules.channel_record import LedBoardFamily, MotorBoardFamily
from _lumascope.modules.lvp_lock import take_scope_lock
from _lumascope.modules.motor_defaults import read_motor_defaults
from _lumascope.modules.path_utils import get_source_root, read_installation_file, resolve_data_file
from _lumascope.modules.scope_capabilities import ScopeCapabilities
from _lumascope.modules.activity_claim import ActivityClaim
from _lumascope.modules.sequential_io_executor import IOTask, SequentialIOExecutor
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    import os

    from _lumascope.drivers.sim_wire.backend import SimWireBackend
    from _lumascope.drivers.simulated_camera import SimulatedStall
    from _lumascope.drivers.usb_census import UsbCensus
    from _lumascope.modules.labware import Labware
    from _lumascope.modules.labware_loader import WellPlateLoader
    from _lumascope.modules.channel_record import ChannelIdentity, ScopeModel
    from _lumascope.modules.lumascope_api.camera import CameraAPI
    from _lumascope.modules.lumascope_api.diagnostics import DiagnosticsAPI
    from _lumascope.modules.lumascope_api.illumination import IlluminationAPI
    from _lumascope.modules.lumascope_api.imaging import ImagingAPI
    from _lumascope.modules.lumascope_api.motion import MotionAPI
    from _lumascope.modules.lumascope_api.protocols import ProtocolsAPI
    from _lumascope.modules.lumascope_api.runtime_state import RuntimeState
    from _lumascope.modules.lumascope_api.simulation import SimulatedUsbBinding, SimulationAPI
    from _lumascope.modules.objectives_loader import Objective, ObjectiveLoader
    from _lumascope.modules.scope_init_config import ScopeInitConfig

# Import additional libraries
from _lumascope.modules.notification_center import notifications
from _lumascope.modules.api_surface import ProgressCallback, api, api_fields
from _lumascope.modules.axes import AxisState

_api_log = logging.getLogger('LVP.api')


def scope_lane_closed(member: str) -> HardwareCommandRefusedError:
    """What a call the scope's IO, MOTION and CAMERA lanes will not run is told once they have closed.

    They close only as the scope disconnects, so the scope takes no command
    until the application restarts.
    """
    return HardwareCommandRefusedError('scope_disconnected', member)


def _register_ids_camera(platform: str, lines: list[tuple[int, str]]):
    """Import the IDS driver, which registers it; None when it cannot load.

    IDS peak ships Windows and Linux builds only, so on macOS no IDS camera
    can ever run and the driver is not attempted: its absence there is a
    fact of the host, stated once at INFO. Elsewhere a failed import is a
    WARNING with its reason, because the driver then silently never
    registers and an IDS scope just "has no camera" -- a bundling gap in a
    frozen build cost a full client misdiagnosis.

    Args:
        platform: The host, as ``sys.platform`` names it.
        lines: Where the outcome's ``(level, line)`` goes, for the
            environment banner: this runs at import, where nothing has
            started logging.
    """
    if platform == 'darwin':
        lines.append(
            (
                logging.INFO,
                '[SCOPE API ] IDS cameras are not supported on macOS (IDS peak has no macOS build)',
            )
        )
        return None
    try:
        from _lumascope.drivers.idscamera import IDSCamera
    except ImportError as exc:
        lines.append((logging.WARNING, f'[SCOPE API ] IDS camera driver unavailable: {exc}'))
        return None
    return IDSCamera


_IDS_IMPORT_LINES: list[tuple[int, str]] = []
IDSCamera = _register_ids_camera(sys.platform, _IDS_IMPORT_LINES)


def driver_availability_lines() -> list[tuple[int, str]]:
    """What the driver imports found, as ``(level, line)`` pairs for the environment banner.

    The FX2 gate as it stands when the banner is written (or the FX2
    import's failure), the IDS registration's
    outcome, and each registry's registered and declined drivers (at DEBUG).
    A failure is a WARNING.
    """
    return [
        *(_FX2_IMPORT_LINES if _fx2driver is None else _fx2driver.fx2_gate_lines()),
        *_IDS_IMPORT_LINES,
        *(
            (logging.DEBUG, registry.availability_line())
            for registry in (motor_registry, led_registry, camera_registry)
        ),
    ]


def _camera_timing(sim_tier: str) -> str:
    """How the simulated camera delivers on a tier: with a real camera's
    transfer time on the realistic tier, the tier the shipped settings
    choose, so the app and REST simulate a camera's timing; at once on the
    others, which tests run."""
    return 'realistic' if sim_tier == 'realistic' else 'fast'


# The registered name of the production driver of each firmware a simulated
# EL-0940 board runs, by board.
_SIMULATED_FIRMWARE_DRIVER: Final[dict[tuple[Board, SimulatorFirmware], str]] = {
    (Board.MOTOR, SimulatorFirmware.FIELD): 'rp2040',
    (Board.MOTOR, SimulatorFirmware.V5_0): 'el0940',
    (Board.LED, SimulatorFirmware.FIELD): 'rp2040',
    (Board.LED, SimulatorFirmware.V5_0): 'el0940',
}


def _firmware_tier_board(
    registry: DriverRegistry,
    board: Board,
    firmware: SimulatorFirmware,
    runs_firmware: bool,
    backend: 'SimWireBackend',
    **kwargs,
) -> tuple[object, DriverFallback | None]:
    """A simulated EL-0940 board's driver on a firmware tier, and the
    fallback it is the null one by.

    A board running its firmware gets that firmware's production driver, by
    name, so an emulator that does not come up raises instead of becoming a
    stand-in. A board running no firmware is found as a real scope's is: the
    registry tries the drivers a simulated EL-0940 board is reached by, on
    its emulated port, and falls back ``no_firmware`` with the port.

    Raises:
        DriverNotLiveError: the board running its firmware did not come up,
            or the board running none was found any other way, a dead
            emulator among them, which would otherwise come up as a scope
            missing the board.
    """
    if runs_firmware:
        driver = registry.create(
            _SIMULATED_FIRMWARE_DRIVER[board, firmware], backend=backend, **kwargs
        )
        return driver, None
    among = tuple(name for (of, _), name in _SIMULATED_FIRMWARE_DRIVER.items() if of == board)
    driver, fallback = registry.create_with_fallback('auto', among=among, backend=backend, **kwargs)
    if fallback is not None and fallback.cause == 'no_firmware':
        return driver, fallback
    if fallback is None:
        driver.disconnect()
    found = f'{type(driver).__name__} took it' if fallback is None else fallback.cause
    raise DriverNotLiveError(
        f'the simulated {board} board running no firmware was not found so: {found}'
    )


def _wire_timing(sim_tier: str) -> str:
    """How the firmware emulator's motors move on a firmware-backed tier: at
    the bench-fitted ramp on the realistic tier, at once on the firmware tier."""
    return 'realistic' if sim_tier == 'realistic' else 'instant'


def _on_the_fast_tier(board: str) -> str:
    """The words for ``board`` on the fast tier, which runs no MicroPython:
    the session runs it where this machine has no runtime for the firmware
    tiers, so the words say so when it has none."""
    from _lumascope.drivers.sim_wire.backend import DEFAULT_DIALECT, runtime_missing

    missing = runtime_missing(DEFAULT_DIALECT)
    if missing is None:
        return board
    return f'{board}; this machine has no MicroPython runtime for the others ({missing})'


def _refuse_empty_led_channels(
    channels: tuple[int, ...], sim_tier: str, led_board: LedBoardFamily, runs_firmware: bool
) -> None:
    """Refuse LED channels named to have no LED where no LED firmware runs to
    read them, before anything is started.

    Raises:
        ArgumentRefusedError: ``'needs_simulated_firmware'``.
    """
    if led_board != LedBoardFamily.EL_0940:
        board = f'the simulated {led_board}'
    elif sim_tier == 'fast':
        board = _on_the_fast_tier('the fast simulated LED board')
    elif not runs_firmware:
        board = 'the simulated LED board running no firmware'
    else:
        return
    raise ArgumentRefusedError(
        'needs_simulated_firmware', argument='sim_empty_led_channels', value=channels, board=board
    )


def _refuse_boards_without_firmware(
    boards: frozenset[Board],
    sim_tier: str,
    led_board: LedBoardFamily,
    motor_board: MotorBoardFamily | None,
    unit_config: object,
    motor_fan: object,
) -> None:
    """Refuse boards named to run no firmware where none would run, or
    beside what only a firmware reads, before anything is started.

    A board's MicroPython runs only on the firmware tiers, on an EL-0940;
    a unit config and a motor fan are read only by a motor firmware.

    Raises:
        ArgumentRefusedError: ``'needs_simulated_firmware'``, naming
            ``sim_boards_without_firmware``, or ``sim_unit_config`` or
            ``sim_motor_fan`` beside a motor board running none.
    """
    argument = 'sim_boards_without_firmware'
    if sim_tier == 'fast':
        raise ArgumentRefusedError(
            'needs_simulated_firmware',
            argument=argument,
            value=boards,
            board=_on_the_fast_tier('the fast simulated boards'),
        )
    families = {
        Board.LED: (led_board, LedBoardFamily.EL_0940),
        Board.MOTOR: (motor_board, MotorBoardFamily.EL_0940),
    }
    for board in sorted(boards):
        family, el0940 = families[board]
        if family != el0940:
            raise ArgumentRefusedError(
                'needs_simulated_firmware',
                argument=argument,
                value=boards,
                board=f'a simulated scope with no {board} board'
                if family is None
                else f'the simulated {family}',
            )
    if Board.MOTOR in boards:
        for read, value in (('sim_unit_config', unit_config), ('sim_motor_fan', motor_fan)):
            if value is not None:
                raise ArgumentRefusedError(
                    'needs_simulated_firmware',
                    argument=read,
                    value=value,
                    board='the simulated motor board running no firmware',
                )


def _refuse_an_unbootable_unit_config(
    unit_config: object, sim_tier: str, sim_firmware: str, motor_board: MotorBoardFamily | None
) -> None:
    """Refuse a unit's motorconfig.json the simulated motor firmware cannot
    boot, before anything is started.

    The field firmware runs one as it stands, and the 5.0 firmware the unit
    file made from it (``unit_file.migrated``); the fast tier's board answers
    a fixed config, and a model with no EL-0940 motor board has no firmware
    of Etaluma's to boot it. The keys checked are the ones the simulator
    itself boots the board by, and on the 5.0 firmware whatever the unit file
    cannot be made without; the rest of the file is the firmware's and
    bring-up's to read, as on a bench.

    Raises:
        ArgumentRefusedError: ``'needs_simulated_firmware'``,
            ``'missing_key'``, ``'wrong_kind'`` or ``'not_offered'``.
    """
    from _lumascope.drivers.sim_wire.backend import AXES, DEFAULT_DIALECT, register_tables
    from _lumascope.drivers.unit_file import migrated

    argument = 'sim_unit_config'
    if motor_board != MotorBoardFamily.EL_0940:
        board = (
            'a simulated scope with no motor board'
            if motor_board is None
            else f'the simulated {motor_board}'
        )
        raise ArgumentRefusedError(
            'needs_simulated_firmware', argument=argument, value=unit_config, board=board
        )
    if sim_tier == 'fast':
        raise ArgumentRefusedError(
            'needs_simulated_firmware',
            argument=argument,
            value=unit_config,
            board=_on_the_fast_tier('the fast simulated motor board'),
        )
    # A mapping: the SimulatedScope record it comes from refused any other type.
    on_the_field_firmware = sim_firmware == SimulatorFirmware.FIELD
    keys = [
        ('Microscope', str, 'the model name the board reports'),
        ('Axis Present', Mapping, 'a mapping of axis to whether it is present'),
    ]
    if on_the_field_firmware:
        # The 5.0 firmware holds its register tables itself.
        keys.append(('IniFiles', Mapping, 'a mapping of axis pair to register table file'))
    for key, kind, takes in keys:
        if key not in unit_config:
            raise ArgumentRefusedError('missing_key', argument=f'{argument}[{key!r}]', value=None)
        if not isinstance(unit_config[key], kind):
            raise ArgumentRefusedError(
                'wrong_kind', argument=f'{argument}[{key!r}]', value=unit_config[key], takes=takes
            )
    present = {axis for axis, flag in unit_config['Axis Present'].items() if flag}
    # A 5.0 board waiting for its unit's file states no axis.
    at_least_one = 'at least one of ' if on_the_field_firmware else 'any of '
    if (on_the_field_firmware and not present) or not present <= set(AXES):
        raise ArgumentRefusedError(
            'wrong_kind',
            argument=f'{argument}[{"Axis Present"!r}]',
            value=unit_config['Axis Present'],
            takes=f'a mapping marking {at_least_one}{", ".join(AXES)} present, and no other',
        )
    if not on_the_field_firmware:
        try:
            migrated(unit_config)
        except ValueError as unusable:
            raise ArgumentRefusedError(
                'wrong_kind',
                argument=argument,
                value=unit_config,
                takes=f'a motorconfig.json a 5.0 unit file can be made from ({unusable})',
            ) from unusable
        return
    tables = register_tables(DEFAULT_DIALECT)
    for table in unit_config['IniFiles'].values():
        if table not in tables:
            raise ArgumentRefusedError(
                'not_offered',
                argument=f'{argument}[{"IniFiles"!r}]',
                value=table,
                offered=tuple(sorted(tables)),
            )


# ---------------------------------------------------------------------------
# What a part's failure to come up means, for the bring-up record
# ---------------------------------------------------------------------------


def _torn_down_if_it_raises(construct: Callable) -> Callable:
    """``construct``, a scope's constructor, undone when it raises.

    A real scope takes the installation's instance lock in ``_init_minimal``,
    which also starts the scope's lanes; its drivers open and its motion
    monitor starts after. A raise after that would leave a scope no caller
    holds alive under its monitor thread, its ports open and the lock taken,
    so every later real scope in the process would be refused. The raise
    goes on to the caller once ``_abandon_construction`` has run.
    """

    @functools.wraps(construct)
    def guarded(self: 'Lumascope', *args, **kwargs) -> None:
        try:
            construct(self, *args, **kwargs)
        except BaseException:
            self._abandon_construction()
            raise

    return guarded


def _camera_failure_cause(exc: BaseException, fx2_could_be_this_scope: bool) -> str:
    """The record's cause for a camera that raised while connecting.

    The camera registry raises the fault a driver raised for a camera it
    found and could not bring up: ``CameraUsbOpenFailedError`` for one that
    would not open, a camera another application holds included, or the
    driver's own typed fault; ``CameraSetupFailedError`` for one that opened
    and whose set-up failed, which is never told as the cable's. When no
    driver raised, the registry raises the cause it found: no camera, or a
    port held. A camera not found is told beside the FX2
    driver that did not load only when this scope may be an FX2 scope
    (``_the_declined_fx2_that_could_be_this_scope``). Anything outside the
    hardware's family is LumaViewPro's own failure, never the cable's.
    """
    if isinstance(exc, _NoLiveDriverError):
        fallback = exc.fallback
        if fallback.cause == 'port_in_use':
            return 'port_in_use'
        if fallback.cause in ('not_detected', 'no_driver') and fx2_could_be_this_scope:
            return 'camera_driver_unavailable'
        if fallback.cause == 'not_detected':
            return 'not_detected'
        return 'camera_not_initialized'
    if isinstance(exc, CameraFirmwareMissingError):
        return 'camera_firmware_missing'
    if isinstance(exc, CameraUsbDriverUnusableError):
        return 'camera_driver_unusable'
    if isinstance(exc, CameraRunningLumaViewFirmwareError):
        return 'camera_running_lumaview_firmware'
    if isinstance(exc, CameraSetupFailedError):
        return 'camera_setup_failed'
    if isinstance(exc, PermissionError):
        return 'port_in_use'
    if isinstance(exc, HardwareError):
        return 'camera_not_initialized'
    return 'camera_bring_up_failed'


def _camera_detail(cause: str, failure: BaseException, declined_words: str | None) -> str | None:
    """What the camera's cause found, for the words of the causes that carry it; else None."""
    if cause == 'camera_driver_unavailable':
        return declined_words
    if cause == 'camera_driver_unusable':
        return failure.refused_words
    return None


def _no_camera_found(exc: BaseException | None) -> bool:
    """Whether the camera's failure says no camera was found.

    The registry raises ``_NoLiveDriverError`` when no driver raised; its
    cause says whether a port was found held. Any other failure is a fault a
    driver raised for a camera it found.
    """
    return isinstance(exc, _NoLiveDriverError) and exc.fallback.cause != 'port_in_use'


# The problems each part that came up can meet coming up, the one a person
# acts on first last: on the camera, a camera that has gone outranks a stream
# that did not start, which outranks a setting it did not take; on the motor
# controller, a unit file it can take no axis from outranks stages moving at an
# acceleration limit nobody chose, which outrank fans it would not state,
# which outrank a saved fan setting it refused.
_PROBLEM_ORDER: dict[Board, tuple[PartReason, ...]] = {
    Board.CAMERA: (
        PartReason.SETTINGS_NOT_APPLIED,
        PartReason.STREAM_NOT_STARTED,
        PartReason.CAMERA_LEFT,
    ),
    Board.LED: (PartReason.SAFETY_OFF_FAILED,),
    Board.MOTOR: (
        PartReason.FAN_NOT_SET,
        PartReason.FANS_UNREAD,
        PartReason.ACCELERATION_NOT_SET,
        PartReason.UNIT_FILE_UNUSABLE,
    ),
}


def _with_a_problem(part: PartStatus, cause: PartReason, fault: BaseException) -> PartStatus:
    """``part`` with a problem it met coming up added to its record.

    The part keeps one cause, the one a person acts on first
    (``_PROBLEM_ORDER``), and every problem's words in its detail, so a
    second problem never erases the first.
    """
    order = _PROBLEM_ORDER[part.board]
    held = part.reason
    if held is not None and order.index(held) > order.index(cause):
        cause = held
    words = f'{type(fault).__name__}: {fault}'
    return dataclasses.replace(
        part,
        reason=cause,
        detail=f'{part.detail}; {words}' if part.detail else words,
    )


def _probe_failed_at_bring_up(feature: str) -> CameraReadFailedError:
    """The record of a toggle bring-up did not apply because its probe failed."""
    return CameraReadFailedError(
        f"The camera's {feature} probe failed when it came up; "
        'the saved setting is kept and was not applied'
    )


def _the_declined_fx2_that_could_be_this_scope(
    camera_up: bool, led_fallback: DriverFallback | None
) -> DeclinedDriver | None:
    """The FX2 driver that did not load here, when it may be this scope's board; else None.

    The FX2 is the one board that carries a camera and LEDs, and one gate
    declines both its halves together. With them declined, the only LED
    board that can come up, or be found at all, is the EL-0940's; and the
    only cameras that can come up are ones no FX2 scope has. So a camera
    that came up, or an LED board found on USB (up, held, silent or failing
    to connect), says this is not an FX2 scope. Only an LED board not found
    with the FX2 declined, and no camera, leaves it possible.
    """
    from _lumascope.drivers.fx2driver import REGISTRY_NAME  # local-import: loaded where it is read

    if camera_up or led_fallback is None or led_fallback.cause != 'not_detected':
        return None
    return next((d for d in led_fallback.declined if d.name == REGISTRY_NAME), None)


def _host_fx2_bindings(identity: str) -> list | None:
    from _lumascope.drivers.fx2driver import host_bindings  # local-import: loaded where it is read

    return host_bindings(identity)


def _no_fx2_bindings(identity: str) -> None:
    return None


def _host_usb_census() -> 'UsbCensus':
    from _lumascope.drivers.usb_census import read_census  # local-import: loaded where it is read

    return read_census()


def _board_status(part: Board, fallback) -> 'PartStatus':
    """The record of a board the registry built, real or null by its ``fallback``."""
    if fallback is not None:
        return PartStatus(part, up=False, reason=fallback.cause, detail=fallback.detail)
    return PartStatus(part, up=True)


@api_fields(
    'camera',
    'capabilities',
    'channel_identity',
    'diagnostics',
    'illumination',
    'imaging',
    'motion',
    'runtime_state',
)
class Lumascope:
    """The microscope: its boards and camera, reached through its sub-APIs.

    Attributes:
        camera: The camera's settings, reads and holds (``CameraAPI``).
        capabilities: What this scope has (``ScopeCapabilities``), read
            once when the scope is built and fixed for its life.
        channel_identity: Which model this scope is and the channels it
            has (``ChannelIdentity``).
        diagnostics: The boards' and camera's diagnostic reads and probes
            (``DiagnosticsAPI``).
        illumination: The LEDs: which channel is lit, and lighting and
            darkening them (``IlluminationAPI``).
        imaging: Live frames: frame listeners, streaming, the delivered rate
            and whether a frame counts after a change; a still is
            ``ScopeSession.capture_still`` (``ImagingAPI``).
        motion: The stage, focus and turret: moves, homes and positions
            (``MotionAPI``).
        runtime_state: The user configuration the scope acts on -- labware,
            objective, turret and stage -- read from the session's settings
            (``RuntimeState``).
    """

    # --- Input validation constants ---
    # There is no LED current cap on this class: the connected LED driver
    # publishes its own through `scope.capabilities.max_led_ma`, and a
    # constant here would be a second copy that drifts.
    # Nor a channel set: the LED driver's available_channels() answers it, and
    # it varies by board.

    # How long the exit hook waits for a disconnect already in flight -- the
    # session's close, on its own thread -- before the process exits without
    # it. Past the 11 s a Basler StopGrabbing has taken on the bench, short
    # of hanging an exit that has no window to show why.
    _EXIT_WAIT_S = 15.0

    # What the scope holds, set during construction.
    camera: 'CameraAPI'
    capabilities: 'ScopeCapabilities'
    channel_identity: 'ChannelIdentity'
    diagnostics: 'DiagnosticsAPI'
    illumination: 'IlluminationAPI'
    imaging: 'ImagingAPI'
    motion: 'MotionAPI'
    runtime_state: 'RuntimeState'
    # The catalogues' readers: the scope's own, not published. A caller reads
    # the records, ``labware`` and ``objectives``.
    objective_helper: 'ObjectiveLoader'
    wellplate_loader: 'WellPlateLoader'
    # The protocol engine's seams, not published: a caller reads and edits
    # a protocol through the Session.
    protocols: 'ProtocolsAPI'

    def _read_camera_timing(self) -> dict | None:
        """The camera's measured timing record, read once at bring-up and checked.

        The record is the one its profile names (``timing_model``); a camera
        with none, or no camera, has none. Which rule each frame-validity
        source runs comes from it (``capabilities.frame_rules``), so a record
        written wrong is refused where the installation is read
        (``FrameValidity.check_timing_record``), not where a frame is judged.

        Raises:
            InstallationFileError: the profile names a record that is
                missing, unreadable, of another schema, or holds a value
                that is not a measurement.
        """
        camera = self._camera_driver
        if camera is None or not camera.active or not camera.profile.timing_model:
            return None
        path = camera_profiles.timing_record_path(camera.profile)
        record = read_installation_file(path)
        try:
            FrameValidity.check_timing_record(record)
        except ValueError as e:
            raise InstallationFileError(path, f'is not a timing record ({e})') from e
        logger.info(f'[SCOPE API ] Camera timing record {path} checked')
        return record

    def _read_catalogs(self, installation_path: 'str | os.PathLike') -> dict:
        """Read the installation's files once, from ``installation_path``; return the motor defaults.

        The scope is the one owner of the labware, objective, model and
        tiling catalogs. Its runtime state, protocol construction, the session,
        the run and the GUI all read these objects, so no two parts of one
        session can disagree about which plates, objectives or models
        exist. All are read-only after construction, so every thread may
        share them. The motor defaults are returned rather than kept: the
        motor driver takes them, and nothing else reads them.

        Raises:
            InstallationFileError: a file is missing, unreadable, or not the
                shape its reader needs, naming the file; or the release's
                channel vocabulary is unusable.
        """
        from _lumascope.modules import labware_loader, channel_record, objectives_loader

        self.installation_path = pathlib.Path(installation_path)
        self.wellplate_loader = labware_loader.WellPlateLoader(installation_path=installation_path)
        self.objective_helper = objectives_loader.ObjectiveLoader(
            installation_path=installation_path
        )
        # Kept so a refusal of one of its rows names the file it came from.
        self._scope_models_path = resolve_data_file(
            'scopes.json', installation_path=installation_path
        )
        self._scope_models = channel_record.load_scope_models(self._scope_models_path)
        # The release's channel vocabulary is process-wide, not this folder's,
        # but the identity resolved after the lanes start needs it: asked
        # here, a broken one refuses before anything is started.
        channel_record.release_catalog()
        motorconfig_defaults = read_motor_defaults(
            resolve_data_file('motorconfig_defaults.json', installation_path=installation_path)
        )
        # What every setting is: the shipped template, which the Session's
        # settings writer checks a path and a value's kind against. Read
        # through the template's one reader, so this copy is the one every
        # host prepares settings against.
        from _lumascope.modules.settings_init import load_template

        self._settings_template = load_template(
            logger, str(resolve_data_file('settings.json', installation_path=installation_path))
        )
        # The grids ProtocolsAPI.tiling_config answers and every protocol lays
        # its tiles out against. A tiling.json edited while the program runs
        # is seen at the next start, as every catalogue is: one session never
        # offers two sets of grids.
        from _lumascope.modules.tiling_config import TilingGrids

        self._tiling_grids = TilingGrids(
            tiling_configs_file_loc=resolve_data_file(
                'tiling.json', installation_path=installation_path
            )
        )
        return motorconfig_defaults

    def _init_minimal(self, simulated: bool) -> None:
        """The state slots every scope carries, set before its drivers connect.

        Sets the non-driver state that every Lumascope instance must
        carry: transformers, locks, camera cache, objective state slots,
        the scope's two lanes. __init__ calls this first, then does its
        driver-connection-specific work.

        A real scope takes its installation's instance lock first, before
        a lane starts or a driver opens a port, so a scope refused here has
        opened nothing, and no real scope is built without it; a simulated
        scope takes none.

        Raises:
            ScopeInUseError: another process, or another real scope in this
                one, holds the lock.
        """
        self._instance_lock = None if simulated else take_scope_lock(self.installation_path)
        # One disconnect() at a time. Re-entrant: the exit hook holds it
        # while it calls disconnect().
        self._disconnect_lock = threading.RLock()
        self._simulated = simulated

        # Driver slot defaults -- __init__ overrides _camera_driver with
        # the driver bring-up connects.
        self._camera_driver = None
        self._settings_reader: Callable[[str], Any] | None = None
        self._settings_writer: Callable[[dict[str, Any]], None] | None = None
        self._settings_set_aside: Callable[[], SettingsSetAside | None] | None = None
        # Where the FX2's USB bindings are read, whether or not an FX2 came
        # up: the host's, unless bring-up simulates the scope.
        self._read_fx2_bindings: Callable[[str], list | None] = _host_fx2_bindings
        # Where the USB census is read: the host's bus, unless bring-up
        # simulates the scope, whose census is its own parts.
        self._read_usb_census: Callable[[], UsbCensus] = _host_usb_census

        # The labware, stage offset, turret map, selected objective and
        # whether the scale bar is drawn are the session's settings, held
        # nowhere here: runtime_state and imaging read them through the
        # reader a session binds (bind_settings), so there is no second copy
        # to fall out of step. None until bound.
        #
        # The camera's state, its locks and its caches live on self.camera,
        # the capture's on self.imaging. _last_turret_position lives on
        # self.motion. engineering_mode lives on the session.

        # Frame validity -- ground-truth for "is this frame ready to score /
        # save?" One instance for the scope: the camera, the LEDs and motion
        # invalidate it, and the capture drains it. Built before any sub-API,
        # so each is handed it or reaches it here. The frame count is read
        # late, through the method: the driver slot is assigned after this.
        self._frame_validity = FrameValidity(self._frames_delivered)

        # The scope's three lanes, one per board, built and started here and
        # shut by disconnect(). Every LED, motion and camera command goes
        # through its board's lane (``_lane_for``), so commands from any
        # caller -- a session's GUI or REST, or a script's bare scope -- run
        # one at a time per board, in order, and a run holding the scope can
        # refuse what is not its own. Motion has its own lane because its
        # long commands wait on the stage (a turret change waits out its
        # park, turn and restore): on the LED board's worker they would hold
        # every LED write behind them. A session composed over this scope
        # asks the lanes its activity claim.
        self._io_executor = SequentialIOExecutor(name='IO', closed_answer=scope_lane_closed)
        self._motion_executor = SequentialIOExecutor(name='MOTION', closed_answer=scope_lane_closed)
        self._camera_executor = SequentialIOExecutor(name='CAMERA', closed_answer=scope_lane_closed)
        self._io_executor.start()
        self._motion_executor.start()
        self._camera_executor.start()
        # The key the camera lane's claim returned to the session, which
        # hands it here: the camera temperature read carries it, so the
        # temperature log keeps running while a run, a diagnostic or a home holds
        # the scope. None until a session asks the claim.
        self._camera_override_key = None
        # The session's activity claim, which a home takes so the scope is the
        # home's until it ends. None on a scope no session composes: nothing
        # else there can hold the scope, so its homes take no claim.
        self._activity_claim: ActivityClaim | None = None
        # Set by the session once its bring-up's last camera write is made
        # (``end_bring_up``): from then on a bring-up write or a second
        # configuration is refused, never recorded as bring-up's.
        self._bring_up_ended = False

    def _frames_delivered(self) -> int:
        """Frames the camera's driver has handed over so far, for frame validity.

        Zero with no driver attached: no frame has arrived, which is what
        the number says. A write recorded against 0 is then satisfied by the
        first frame that ever arrives, which is the correct reading of "the
        camera had delivered nothing when this was written".
        """
        driver = self._camera_driver
        return driver.frames_delivered if driver else 0

    def _count_delivered_frame(self, frame: Frame) -> None:
        """Count a frame toward frame validity as the camera's driver stores it, on its delivery thread."""
        self._frame_validity.count_frame(frame, by=Counter.DELIVERY)

    @staticmethod
    def _build_simulated_motor_board(
        model: str,
        axes: frozenset[str],
        motor_board: MotorBoardFamily | None,
        sim_tier: str,
        sim_firmware: str,
        motorconfig_defaults: dict,
        backend: 'SimWireBackend | None',
        runs_firmware: bool,
    ) -> tuple[MotorBoardProtocol, object | None, DriverFallback | None]:
        """The simulated scope's motor board, on the tier asked for, the
        simulated board behind it that presents its faults, and the fallback
        the driver is the null one by: the driver itself on the fast tier,
        the board under the production driver otherwise, None for the null
        driver.

        A board not ``runs_firmware`` is found as a real scope's is
        (``_firmware_tier_board``): the null driver, its fallback
        ``no_firmware``.

        ``axes`` and ``motor_board`` are the ones the catalog gives the
        model: a model that names no motor board has none, so it gets the
        null driver on either tier. A TMCM-6110 is the production driver
        over the simulated board at the serial seam on either tier: it has
        no firmware of Etaluma's to run, so the board's model is the one
        simulation, as the FX2's is. The fast tier goes through the
        registry's simulator selection with those axes. The firmware tier
        builds the production driver of the firmware ``sim_firmware`` names,
        by name, against the emulator (``_simulated_motor_backend``): a model
        with axes whose emulator does not come up raises, because the
        registry's auto path would fall back to the null driver and a dead
        emulator would then look exactly like a manual scope.
        """
        if motor_board is None:
            logger.info(f'[SCOPE API ] Model {model} has no motor axes: no motor board')
            return NullMotionBoard(), None, DriverFallback('not_detected', ())
        if motor_board == MotorBoardFamily.TMCM_6110:
            from _lumascope.drivers.simulated_tmcm6110 import (
                SCOPE_SPEEDUP,
                SimulatedTmcm6110,
                SimulatedTmcm6110Backend,
                sped_up_clock,
            )

            simulated = SimulatedTmcm6110(
                motorconfig_defaults=motorconfig_defaults,
                clock=sped_up_clock(SCOPE_SPEEDUP),
            )
            board = Tmcm6110Board(
                motorconfig_defaults=motorconfig_defaults,
                backend=SimulatedTmcm6110Backend(simulated),
            )
            if not board.found:
                raise DriverNotLiveError(f'the simulated TMCM-6110 for {model} did not answer')
            logger.info(
                f'[SCOPE API ] Using the TMCM-6110 driver on a SIMULATED board (model={model})'
            )
            return board, simulated, None
        if sim_tier == 'fast':
            board = motor_registry.create(
                'auto',
                simulate=True,
                model=model,
                axes=axes,
                motorconfig_defaults=motorconfig_defaults,
            )
            logger.info(f'[SCOPE API ] Using SIMULATED Motor Board (model={model})')
            return board, board, None
        board, fallback = _firmware_tier_board(
            motor_registry,
            Board.MOTOR,
            SimulatorFirmware(sim_firmware),
            runs_firmware,
            backend,
            motorconfig_defaults=motorconfig_defaults,
        )
        if fallback is not None:
            logger.info('[SCOPE API ] The motor board runs NO FIRMWARE in simulation')
            return board, None, fallback
        logger.info(f'[SCOPE API ] Using the {sim_firmware} motor FIRMWARE in simulation')
        return board, backend.motor_board, None

    def _simulated_boards(
        self, model: str, axes: frozenset[str]
    ) -> tuple[LedBoardFamily, MotorBoardFamily | None]:
        """The LED and motor boards a simulated ``model`` has, as its catalog row names them.

        The row names an ``LEDBoard`` always and a ``MotorBoard`` exactly
        when it has motor axes; the catalog's reader has refused a board
        outside each family, and the simulator stands in for every member.
        Production never reads either -- the bring-up finds the boards it
        has -- so this is the one place the pairing is checked: a row that
        breaks it would build a scope unlike the one the row describes.
        ``axes`` are the row's, from ``model_axes``.

        Raises:
            InstallationFileError: the row names a motor board without motor
                axes or motor axes without one, naming the catalog.
        """
        entry = self._scope_models[model]
        led_board = entry.led_board
        motor_board = entry.motor_board
        if axes and motor_board is None:
            problem = 'gives motor axes but names no MotorBoard'
        elif not axes and motor_board is not None:
            problem = f'gives no motor axes but names MotorBoard {motor_board!r}'
        else:
            return led_board, motor_board
        raise InstallationFileError(
            self._scope_models_path, f'has a model {model!r} that {problem}'
        )

    @staticmethod
    def _simulated_motor_backend(
        model: str,
        axes: frozenset[str],
        motor_board: MotorBoardFamily | None,
        sim_tier: str,
        sim_firmware: str,
        unit_config: Mapping[str, object] | None,
        fan: Mapping[str, object] | None,
        runs_firmware: bool,
    ) -> 'SimWireBackend | None':
        """The simulated EL-0940 motor board behind its serial port, powered
        on; None on the fast tier, whose board is its driver, and for a model
        whose motor board, if it has one, is no EL-0940.

        The board runs the firmware ``sim_firmware`` names, emulated, or when
        not ``runs_firmware`` (refused before this with a ``unit_config`` or
        a ``fan``) the field runtime with no firmware.

        A ``unit_config`` is booted, as the unit file made from it on the
        5.0 firmware, in place of the model's own board, so the board's name
        and axes are the unit's. A ``fan`` (refused before this but on the
        5.0 firmware) is the unit file's ``Fan``.
        """
        if sim_tier == 'fast' or motor_board != MotorBoardFamily.EL_0940:
            return None
        from _lumascope.drivers.sim_wire.backend import (
            DEFAULT_DIALECT,
            MotorBoardSpec,
            SimWireBackend,
        )

        timing = _wire_timing(sim_tier)
        stated_fan = {} if fan is None else {'fan': tuple(fan.items())}
        spec = (
            MotorBoardSpec(
                model,
                axes,
                # A board with no firmware runs the field runtime, whatever
                # firmware the setting names.
                dialect=str(sim_firmware) if runs_firmware else DEFAULT_DIALECT,
                timing=timing,
                runs_firmware=runs_firmware,
                **stated_fan,
            )
            if unit_config is None
            else MotorBoardSpec.for_unit(
                unit_config, dialect=str(sim_firmware), timing=timing, **stated_fan
            )
        )
        logger.info(
            f'[SCOPE API ] The SIMULATED motor board: model={spec.model}, '
            f'axes={"".join(sorted(spec.axes))}{", a unit config" if unit_config is not None else ""}'
        )
        return SimWireBackend(spec)

    @staticmethod
    def _simulated_led_backend(
        model: str,
        sim_tier: str,
        sim_led_firmware: str,
        runs_firmware: bool,
        empty_channels: tuple[int, ...],
    ) -> 'SimWireBackend | None':
        """The simulated EL-0940 scope's LED board behind its serial port,
        powered on: the firmware ``sim_led_firmware`` names, emulated, or
        the field runtime with no firmware when not ``runs_firmware``; None
        on the fast tier, whose board is its driver. ``empty_channels`` have
        no LED on them.

        Built before the scope's firmware step, which finds the board's
        port through it, as a real scope's finds the machine's.
        """
        if sim_tier == 'fast':
            return None
        from _lumascope.drivers.sim_wire.backend import LedBoardSpec, SimWireBackend

        firmware = SimulatorFirmware(sim_led_firmware)
        if not runs_firmware:
            spec = LedBoardSpec(model, timing=_wire_timing(sim_tier), runs_firmware=False)
        else:
            spec = LedBoardSpec(
                model,
                timing=_wire_timing(sim_tier),
                firmware=str(firmware),
                # The build for the boards in the field, on the MicroPython they carry.
                build=(
                    firmware_packages.FIELD_LED_BUILD
                    if firmware == SimulatorFirmware.V5_0
                    else None
                ),
                empty_channels=empty_channels,
            )
        return SimWireBackend(None, led=spec)

    @staticmethod
    def _build_simulated_led_board(
        model: str, sim_led_firmware: str, backend: 'SimWireBackend | None', runs_firmware: bool
    ) -> tuple[LEDBoardProtocol, object | None, DriverFallback | None]:
        """The simulated EL-0940 scope's LED board, the simulated board
        behind it that presents its faults, and the fallback the driver is
        the null one by: the driver itself on the fast tier (``backend``
        None), the emulated board otherwise, None for the null driver.

        The firmware tiers build the production driver of the firmware
        ``sim_led_firmware`` names, by name, against the emulator, so an
        emulator that does not come up raises instead of becoming a
        stand-in; a board not ``runs_firmware`` is found as a real scope's
        is (``_firmware_tier_board``): the null driver, its fallback
        ``no_firmware`` with the board's port.
        """
        if backend is None:
            board = led_registry.create('auto', simulate=True)
            logger.info(f'[SCOPE API ] Using SIMULATED LED Board (model={model})')
            return board, board, None
        firmware = SimulatorFirmware(sim_led_firmware)
        board, fallback = _firmware_tier_board(
            led_registry, Board.LED, firmware, runs_firmware, backend
        )
        if fallback is not None:
            logger.info(
                f'[SCOPE API ] The LED board runs NO FIRMWARE in simulation (model={model})'
            )
            return board, None, fallback
        logger.info(f'[SCOPE API ] Using the {firmware} LED FIRMWARE in simulation (model={model})')
        return board, backend.led_board, None

    @_torn_down_if_it_raises
    def __init__(
        self,
        simulate: bool = False,
        register_atexit: bool = True,
        sim_model: str | None = None,
        configured_model: str | None = None,
        sim_tier: str = 'fast',
        *,
        installation_path: 'str | os.PathLike | None' = None,
        sim_camera_stall: 'SimulatedStall | None' = None,
        sim_focal_spread_um: float = 0.0,
        sim_camera_present: bool = True,
        sim_slide: Slide | RonchiRuling | ImageSlide = Slide.CELLS,
        sim_drift: bool = False,
        sim_camera_supports_high_conversion_gain: bool = False,
        sim_unit_config: Mapping[str, object] | None = None,
        sim_motor_fan: Mapping[str, object] | None = None,
        sim_firmware: str = SimulatorFirmware.FIELD,
        sim_led_firmware: str = SimulatorFirmware.FIELD,
        sim_camera_usb_bindings: 'tuple[SimulatedUsbBinding, ...]' = (),
        sim_classic_running_lumaview_firmware: bool = False,
        sim_classic_held_by_another_program: bool = False,
        sim_unidentified_usb_devices: int = 0,
        sim_boards_without_firmware: frozenset[Board] = frozenset(),
        sim_empty_led_channels: tuple[int, ...] = (),
        on_progress: ProgressCallback | None = None,
        _composition: object = None,
    ):
        """Initialize Microscope.

        Args:
            _composition: ``COMPOSED_BY_CREATE``, which only
                ``ScopeSession.create`` holds; a scope is made nowhere else.
            installation_path: The installation folder this scope is started
                on -- the folder holding ``data/``. The scope reads the labware and
                objective catalogs from it once, here, and everything
                that asks about plates or objectives reads those copies.
                None (default) is the installation's own folder.
            simulate: If True, use simulated hardware (no USB devices
                needed). No caller names the camera's driver: a real scope
                takes the registry's real cameras in priority order
                (Pylon, then IDS); a simulated scope takes the simulated
                camera, or on an FX2 model the FX2 driver over the
                simulated FX2.
            register_atexit: If True (default), register a Python atexit
                hook that turns off all LEDs and disconnects on
                interpreter shutdown. Tests that construct Lumascope
                outside the application should leave this enabled -- the LED
                stays on if a test crashes mid-LED-on otherwise. Set to
                False only when the caller has its own equivalent
                shutdown path that supersedes the atexit hook.
            sim_model: When simulating, the scope model the simulated
                motor board reports (e.g. 'LS850', 'LS850T'). Selects
                which axes the simulated scope presents -- an LS850 has
                no turret, an LS850T does -- so capabilities.axes reflect
                the chosen model end to end. Ignored when simulate is
                False; defaults to ``configured_model``, then the
                shipped template's 'microscope'.
            configured_model: The scope model selected in settings, for
                units whose hardware cannot report one (the Classic/FX2
                line has no motor board to ask). Optional: a
                motor-reported model always wins over it (hardware truth
                outranks a user selection), so callers on self-reporting
                hardware construct unchanged. A SIMULATED scope reports
                this as its model (a declared 'LS850' has no turret
                axis), so the driver and the selection agree from
                construction. Left None on
                a unit that also reports no model, channel identity
                resolves empty and LED use fails loudly by name rather
                than silently guessing.
            sim_tier: Which simulated motor board a simulated scope gets.
                ``'fast'`` (default) is ``SimulatedMotorBoard``, a Python
                stand-in with no timing, for routine tests. ``'firmware'``
                is the production ``MotorBoard`` driver connected to the
                real motor firmware running in a MicroPython process
                behind an emulated serial port, so every line of the
                driver runs; it costs the driver's real connect (about a
                second) and needs a runtime built for this platform.
                ``'realistic'`` is the firmware tier with its motors moving
                at the ramp fitted to bench moves, so a move or a home takes
                seconds rather than none; a home starts mid-travel, so it is
                shorter than a stage's, and the simulated camera takes a
                real camera's transfer time to deliver each frame.
                Ignored when simulate is False.
            sim_camera_stall: A stall for the simulated camera's stream:
                frames stop for a while, the camera staying connected and
                grabbing, so a simulated scope shows a stalled stream without
                hardware. Only the simulated camera has one, so it is refused
                on real hardware and on a model simulated with an FX2.
            sim_focal_spread_um: How far the simulated sample's focus may
                lie from where bring-up places the stage, drawn once: with a
                spread, every session needs a real autofocus. 0 puts the
                sample in focus there, so a test's frames are the same every
                run. Refused like ``sim_camera_stall``.
            sim_camera_present: Whether the simulated camera is on the bus at
                bring-up. False builds it off the bus, so the camera search
                finds none, as it finds none on a real scope whose camera is
                unplugged. On a model simulated with an FX2 the camera is the
                FX2, so its LED board is off the bus with it. Refused on real
                hardware.
            sim_slide: The slide on the simulated stage, which every simulated
                camera images for the scope's life: the cell specimen, a
                Ronchi ruling at its pitch, or a set of pictures, one per
                channel (``ImageSlide``). Both simulated cameras take it; it lies on the
                stage whether or not a camera is there, so with
                ``sim_camera_present`` False it is accepted and nothing images
                it. Refused on real hardware.
            sim_drift: Whether the simulated slide drifts a pixel a frame,
                so a running stream looks alive. Both simulated cameras take
                it. False (the default) is a still slide. Refused on real
                hardware.
            sim_camera_supports_high_conversion_gain: Whether the simulated camera has a
                switchable conversion gain, as an IDS on firmware 3.95 does.
                False (the default) is the standard Basler dart camera,
                which has none.
                Refused like ``sim_camera_stall``.
            sim_unit_config: A unit's own motorconfig.json, which the
                simulated motor firmware boots in place of the model's own
                board, so the scope comes up under the unit's name, on its
                axes, with its optics and scale; the model still picks the
                LED board and the camera. Only the simulated motor firmware
                runs it, so it is refused on real hardware, on the
                ``'fast'`` tier and on a model with no EL-0940 motor board.
            sim_motor_fan: The ``Fan`` the simulated 5.0 motor board's unit
                file states, in place of both fans fitted. Only the
                simulated 5.0 motor firmware reads it, so it is refused on
                real hardware, on the ``'fast'`` tier, on the field
                firmware and on a model with no EL-0940 motor board.
            sim_firmware: Which firmware the simulated EL-0940 motor board
                runs on the ``'firmware'`` and ``'realistic'`` tiers:
                ``'field'`` (default) is the firmware in the field, behind
                the ``MotorBoard`` driver; ``'5.0'`` is the 5.0 firmware's
                motor build, behind ``El0940MotorBoard``. The ``'fast'``
                tier and a model with another motor board run no firmware
                and do not read it. Refused on real hardware.
            sim_led_firmware: Which firmware the simulated EL-0940 LED board
                runs on the ``'firmware'`` and ``'realistic'`` tiers:
                ``'field'`` (default) is the firmware in the field, behind
                the ``LEDBoard`` driver; ``'5.0'`` is the 5.0 firmware's LED
                build for the boards in the field, behind
                ``El0940LedBoard``. Chosen apart from ``sim_firmware``, so
                a scope can have one board on each. The ``'fast'`` tier and
                a model with another LED board run no firmware and do not
                read it. Refused on real hardware.
            sim_camera_usb_bindings: The drivers Windows has the simulated
                FX2's USB identities on when it connects, so bring-up meets
                a Classic on no driver, on another package, or on
                LumaViewPro's and not started. Refused on real hardware and
                on a model not simulated with an FX2.
            sim_classic_running_lumaview_firmware: Whether the simulated FX2
                is found still running LumaView's firmware
                (``SimulatedScope.classic_running_lumaview_firmware``).
                Refused on real hardware and on a model not simulated with
                an FX2.
            sim_classic_held_by_another_program: Whether another program
                holds the simulated FX2, so its open is refused
                (``SimulatedScope.classic_held_by_another_program``).
                Refused on real hardware and on a model not simulated with
                an FX2.
            sim_unidentified_usb_devices: How many devices whose descriptor
                Windows could not read are on the simulated bus, so the USB
                census meets them (``SimulatedScope.unidentified_usb_devices``).
                Refused on real hardware.
            sim_boards_without_firmware: The EL-0940 boards that run their
                MicroPython and no firmware at bring-up
                (``SimulatedScope.boards_without_firmware``). Refused on
                real hardware, on the fast tier, on a model whose board is
                not an EL-0940, and with a unit config or a motor fan
                beside the motor board.
            sim_empty_led_channels: The LED board's channels with no LED on
                them (``SimulatedScope.empty_led_channels``). Refused on real
                hardware, on the fast tier, on a model whose LED board is not
                an EL-0940, and with that board running no firmware.
            on_progress: Called before each part is connected, with the
                share of bring-up's steps already done and the step's words
                (``bring_up.STEPS``), and before a firmware update waiting
                for this start is installed (``UPDATING_FIRMWARE``), on
                this thread; a raise from it is a raise from here. None (the
                default) reports to the log only.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``, a simulator
                argument given for a real scope; ``'needs_simulated_camera'``,
                ``sim_camera_stall``, a ``sim_focal_spread_um`` or
                ``sim_camera_supports_high_conversion_gain`` given for a scope whose camera
                is not the simulated camera, or with ``sim_camera_present``
                False, a camera that is not there;
                ``'needs_simulated_firmware'``, ``sim_unit_config`` for a
                scope whose motor board runs no simulated firmware;
                ``'needs_simulated_firmware'``, ``sim_motor_fan`` for a scope
                whose motor board is not the simulated 5.0 motor firmware;
                ``'missing_key'`` or ``'wrong_kind'``, a ``sim_unit_config``
                without the ``Microscope``, ``Axis Present`` or ``IniFiles``
                the simulator boots it by, or on the field firmware marking no
                axis present;
                ``'not_offered'``, a ``sim_tier`` that is not a
                ``SimulatorTier``, a ``sim_firmware`` or ``sim_led_firmware``
                that is not a ``SimulatorFirmware``, or a register table its
                ``IniFiles`` names that the simulated firmware does not carry;
                ``'not_injectable_on_board'``, ``sim_camera_usb_bindings``,
                ``sim_classic_running_lumaview_firmware`` or
                ``sim_classic_held_by_another_program`` for a model not
                simulated with an FX2.
            ScopeInUseError: ``'scope_in_use'``, a real scope asked for while
                another LumaViewPro, REST server or script drives the
                microscope, or while another real scope in this process is
                open. Nothing was opened.
            TypeError: not called by ``ScopeSession.create``.
        """
        refuse_unless_composed(_composition, 'A Lumascope')
        for argument, value, given in (
            ('sim_camera_stall', sim_camera_stall, sim_camera_stall is not None),
            ('sim_focal_spread_um', sim_focal_spread_um, sim_focal_spread_um != 0.0),
            ('sim_camera_present', sim_camera_present, not sim_camera_present),
            ('sim_slide', sim_slide, sim_slide != Slide.CELLS),
            ('sim_drift', sim_drift, sim_drift),
            (
                'sim_camera_supports_high_conversion_gain',
                sim_camera_supports_high_conversion_gain,
                sim_camera_supports_high_conversion_gain,
            ),
            ('sim_unit_config', sim_unit_config, sim_unit_config is not None),
            ('sim_motor_fan', sim_motor_fan, sim_motor_fan is not None),
            ('sim_firmware', sim_firmware, sim_firmware != SimulatorFirmware.FIELD),
            (
                'sim_led_firmware',
                sim_led_firmware,
                sim_led_firmware != SimulatorFirmware.FIELD,
            ),
            ('sim_camera_usb_bindings', sim_camera_usb_bindings, bool(sim_camera_usb_bindings)),
            (
                'sim_classic_running_lumaview_firmware',
                sim_classic_running_lumaview_firmware,
                sim_classic_running_lumaview_firmware,
            ),
            (
                'sim_classic_held_by_another_program',
                sim_classic_held_by_another_program,
                sim_classic_held_by_another_program,
            ),
            (
                'sim_unidentified_usb_devices',
                sim_unidentified_usb_devices,
                sim_unidentified_usb_devices != 0,
            ),
            (
                'sim_boards_without_firmware',
                sim_boards_without_firmware,
                bool(sim_boards_without_firmware),
            ),
            ('sim_empty_led_channels', sim_empty_led_channels, bool(sim_empty_led_channels)),
        ):
            if given and not simulate:
                raise ArgumentRefusedError('needs_simulated_scope', argument=argument, value=value)
        # Read before anything is started, so a missing or unusable
        # installation file stops the bring-up with nothing to tear down.
        # The motor defaults are read on every model: the motor probe below
        # runs on every model, and a board it finds takes them.
        motorconfig_defaults = self._read_catalogs(get_source_root(installation_path))
        from _lumascope.modules.channel_record import entry_expects_motion, model_axes

        # Decided here, before anything is started, for the same reason: a
        # model the catalogue does not list refuses before a lane exists.
        if simulate:
            if sim_tier not in SimulatorTier:
                raise ArgumentRefusedError(
                    'not_offered', argument='sim_tier', value=sim_tier, offered=tuple(SimulatorTier)
                )
            for argument, value in (
                ('sim_firmware', sim_firmware),
                ('sim_led_firmware', sim_led_firmware),
            ):
                if value not in SimulatorFirmware:
                    raise ArgumentRefusedError(
                        'not_offered',
                        argument=argument,
                        value=value,
                        offered=tuple(SimulatorFirmware),
                    )
            default_model = self._settings_template['microscope']
            model = sim_model or configured_model or default_model
            # A simulated board built as the selection only echoes it back:
            # the name it gives is the selection's, never one of its own, so
            # the scope's model is the selection's to decide.
            board_names_its_model = sim_model is not None or sim_unit_config is not None
            selected_model = configured_model if board_names_its_model else model
            # The refusal names where the model came from: the simulated
            # scope asked for, else the stored setting (or the template's).
            source = 'simulated_scope' if sim_model else 'microscope'
            sim_axes = model_axes(self._scope_models, model, argument=source)
            sim_led_board, sim_motor_board = self._simulated_boards(model, sim_axes)
            if sim_led_board == LedBoardFamily.FX2 or not sim_camera_present:
                for argument, value, given in (
                    ('sim_camera_stall', sim_camera_stall, sim_camera_stall is not None),
                    ('sim_focal_spread_um', sim_focal_spread_um, sim_focal_spread_um != 0.0),
                    (
                        'sim_camera_supports_high_conversion_gain',
                        sim_camera_supports_high_conversion_gain,
                        sim_camera_supports_high_conversion_gain,
                    ),
                ):
                    if given:
                        raise ArgumentRefusedError(
                            'needs_simulated_camera', argument=argument, value=value
                        )
            if sim_boards_without_firmware:
                _refuse_boards_without_firmware(
                    sim_boards_without_firmware,
                    sim_tier,
                    sim_led_board,
                    sim_motor_board,
                    sim_unit_config,
                    sim_motor_fan,
                )
            if sim_empty_led_channels:
                _refuse_empty_led_channels(
                    sim_empty_led_channels,
                    sim_tier,
                    sim_led_board,
                    Board.LED not in sim_boards_without_firmware,
                )
            if sim_unit_config is not None:
                _refuse_an_unbootable_unit_config(
                    sim_unit_config, sim_tier, sim_firmware, sim_motor_board
                )
            if sim_motor_fan is not None and (
                sim_motor_board != MotorBoardFamily.EL_0940
                or sim_tier == 'fast'
                or sim_firmware != SimulatorFirmware.V5_0
            ):
                raise ArgumentRefusedError(
                    'needs_simulated_firmware',
                    argument='sim_motor_fan',
                    value=sim_motor_fan,
                    board='a simulated scope not on the 5.0 motor firmware',
                )
            for argument, given in (
                ('sim_camera_usb_bindings', bool(sim_camera_usb_bindings)),
                ('sim_classic_running_lumaview_firmware', sim_classic_running_lumaview_firmware),
                ('sim_classic_held_by_another_program', sim_classic_held_by_another_program),
            ):
                if given and sim_led_board != LedBoardFamily.FX2:
                    raise ArgumentRefusedError(
                        'not_injectable_on_board',
                        argument=argument,
                        value=None,
                        board='the simulated camera',
                    )
        else:
            board_names_its_model = True
            selected_model = configured_model
            # Whether the selected model is a manual scope, so a probe that
            # finds no motor board says so as expected rather than warning
            # on every start. The probe still runs: a board it finds corrects
            # a wrongly selected model.
            motor_absence_expected = not entry_expects_motion(
                self._scope_models.get(configured_model)
            )

        # Shared state-slot init (audit #35) -- transformers, locks,
        # camera cache, objective/turret state, the scope's lanes.
        # Driver construction + sub-API wiring happen below.
        self._init_minimal(simulated=simulate)
        # A firmware update asked for in an earlier session is installed
        # here, with the lock held and no board open, so no driver holds the
        # port it writes. A simulated scope's LED board is built first, so
        # the step finds its port as a real scope's finds the machine's; its
        # motor board has no bootloader to be updated through, so it is on
        # no port here.
        sim_led_backend = (
            self._simulated_led_backend(
                model,
                sim_tier,
                sim_led_firmware,
                Board.LED not in sim_boards_without_firmware,
                sim_empty_led_channels,
            )
            if simulate and sim_led_board != LedBoardFamily.FX2
            else None
        )
        from _lumascope.modules.lumascope_api.firmware import FirmwareAPI

        self.firmware = FirmwareAPI(self)
        self.firmware._install_at_start(
            {
                Board.LED: sim_led_backend if simulate else PYSERIAL,
                Board.MOTOR: None if simulate else PYSERIAL,
            },
            lambda board: report_step(
                on_progress, connecting(Board.MOTOR), words=UPDATING_FIRMWARE[board]
            ),
        )
        # What each part did while connecting, written as the drivers are
        # built below and read back as the bring-up record. A simulated part
        # comes up unless the simulated scope was built without it.
        parts: dict[str, PartStatus] = {}

        # LED state slots (_led_listeners, _led_state, _lit_by,
        # _led_state_lock, _led_listeners_lock, _led_lock) live on
        # IlluminationAPI.

        # Camera state slots (_camera_cache + lock) live on CameraAPI;
        # the capture's (_focusing_event, _camera_temp_event,
        # _camera_temp_unschedule_fn) on ImagingAPI; frame_validity here.

        report_step(on_progress, connecting(Board.MOTOR))

        # ----- Motion Control Board -----
        # Constructed BEFORE MotionAPI so MotionAPI._driver resolves on
        # the first call. Driver selection goes through the motor registry
        # -- 'auto' tries real drivers in descending priority order and
        # falls back to NullMotionBoard if all fail, so no manual
        # try/except needed.
        # The simulated boards that present faults, kept for the simulation
        # sub-API: the drivers on the fast tier, the boards behind them
        # otherwise.
        simulated_motor = simulated_led = simulated_camera = None
        # The ports a motor board is looked for on, to ask for its firmware
        # update: this computer's, or the simulated board's; None for a
        # simulated scope whose motor board is on none.
        self._motor_backend = PYSERIAL
        if simulate:
            motor_runs_firmware = Board.MOTOR not in sim_boards_without_firmware
            self._motor_backend = self._simulated_motor_backend(
                model,
                sim_axes,
                sim_motor_board,
                sim_tier,
                sim_firmware,
                sim_unit_config,
                sim_motor_fan,
                motor_runs_firmware,
            )
            self._motion_driver: MotorBoardProtocol
            self._motion_driver, simulated_motor, motor_fallback = (
                self._build_simulated_motor_board(
                    model,
                    sim_axes,
                    sim_motor_board,
                    sim_tier,
                    sim_firmware,
                    motorconfig_defaults,
                    self._motor_backend,
                    motor_runs_firmware,
                )
            )
            # A simulated manual scope gets the null board and its record, as
            # the bench finds none: not detected, and not missing once the
            # model says so. Under settings declaring a model with a motor
            # board it is missing, told as a real one plugged in there is. A
            # board running no firmware is told as a real one is.
            parts[Board.MOTOR] = _board_status(Board.MOTOR, motor_fallback)
        else:
            self._motion_driver, fallback = motor_registry.create_with_fallback(
                'auto',
                absence_expected=motor_absence_expected,
                motorconfig_defaults=motorconfig_defaults,
            )
            parts[Board.MOTOR] = _board_status(Board.MOTOR, fallback)

        if isinstance(self._motion_driver, ReadsAUnitFile) and self._motion_driver.unit_fault:
            parts[Board.MOTOR] = _with_a_problem(
                parts[Board.MOTOR], PartReason.UNIT_FILE_UNUSABLE, self._motion_driver.unit_fault
            )

        # ----- MotionAPI -----
        # Constructed AFTER the motion driver so _driver resolves correctly.
        # _init_axes() sizes per-axis dicts to detect_present_axes(), reads
        # each axis's position, and seeds known only a homed axis it read; then
        # _start_monitor() spawns the background poll thread. NullMotionBoard
        # returns [] from detect_present_axes(), so a system with no motor
        # hardware ends up with empty dicts throughout.
        from _lumascope.modules.lumascope_api.motion import MotionAPI  # local-import: avoid cycle

        self.motion = MotionAPI(self, self._motion_driver)
        present_axes = self._motion_driver.detect_present_axes()
        self.motion._init_axes(present_axes, self._motion_driver.detect_homed_axes())
        self.motion._start_monitor()

        # ----- Channel identity -----
        # What the channels on this unit ARE (names, LED addresses,
        # excitations, filterset) -- resolved from the unit's motorconfig
        # Channels block or the model's scopes.json rows, here at construction
        # so every caller (GUI, headless session, script) holds identity
        # without any separate initialize step. Distinct from the live
        # LED state the illumination API keeps: identity says what a
        # channel IS, state says what is lit now. Resolved before the LED
        # board, from the motion driver and the model alone: the LED safety
        # off below names each address it darkens through it.
        self._configured_model = selected_model
        self._board_names_its_model = board_names_its_model
        self.channel_identity = self._resolve_channel_identity()

        report_step(on_progress, connecting(Board.LED))

        # ----- LED Control Board -----
        # Same selection as motion: the simulated board on the session's tier.
        # A simulated FX2 scope runs the production FX2 drivers on both tiers
        # over one simulated device: the FX2 has no firmware to emulate, so
        # its device model is the one simulation. Built by name, since the
        # registry lists no FX2 on a host without libusb.
        sim_fx2 = None
        # The simulated FX2's open connection; None while it is off the bus.
        fx2_connection = None
        # Why a null LED board stands in, from the registry or for a simulated
        # FX2 off the bus; None when a board came up.
        led_fallback: DriverFallback | None = None
        # Why the one attempt to connect the FX2 failed, the simulated one's
        # or the real one's (``fx2driver.connection_failure``); None when it
        # came up or none was made.
        fx2_failure: Exception | None = None

        # The slide's transmittance, read once: an image slide's pictures are
        # read with it, and a frame is made many times a second.
        sim_scene = the_slide(sim_slide)
        sim_transmittance = sim_scene.transmittance
        if sim_scene.per_channel:
            # A walk's author sees at once why a channel's shot came out dark.
            logger.info(
                f'[SimScope  ] The image slide {sim_slide.folder} shows the channels '
                f'{", ".join(sim_scene.channels)}; every other channel shows black'
            )

        def _sim_light_of(address: int) -> tuple[Lit, float]:
            """The channel ``address`` lights, by its name and whether its
            field is bright, as its release record states, and the light per
            mA-second it renders in the simulators through the slide and the
            current objective: the catalog's, times the slide's transmittance,
            falling with the objective's magnification by the channel's power;
            the catalog's own when no objective is known, as
            ``_sim_pixel_size`` draws at no scale then. The light is 0 for an
            address no channel names (``UNNAMED_LIGHT``) or a channel with no
            LED. Read while a frame is made, after the illumination API, the
            identity and runtime_state exist."""
            from _lumascope.modules.channel_record import (
                SIM_LIGHT_MAGNIFICATION,
                Background,
                release_channel,
            )

            name = self.channel_identity.key_at(address)
            if name is None:
                return UNNAMED_LIGHT, 0.0
            channel = release_channel(name)
            lit = Lit(name, channel.background == Background.BRIGHT)
            if channel.sim_light_per_ma_s is None:
                return lit, 0.0
            through_slide = channel.sim_light_per_ma_s * sim_transmittance
            objective = self.runtime_state.get_current_objective()
            if objective is None:
                return lit, through_slide
            return lit, (
                through_slide
                * (SIM_LIGHT_MAGNIFICATION / objective.magnification)
                ** channel.sim_light_magnification_power
            )

        def _sim_stage_xy() -> tuple[float | None, float | None]:
            """Where the stage stands, so the simulated sample follows it; an
            axis the scope lacks answers None and holds still."""
            return (
                self.motion.get_current_position('X'),
                self.motion.get_current_position('Y'),
            )

        def _sim_sensor_inputs() -> dict[str, tuple[object, int | None]]:
            """Z, the stage's (X, Y) and the light on the simulated sample, each
            with when this scope recorded it changing, as frame validity holds
            it: a move when its axis came to rest, the LED when it was written.
            None for a time it cannot say (a move still under way). Read as
            each exposure starts, so a change recorded on a loaded host after a
            delay is still timed by its record.

            Light reaches the simulated sensor this way, not from the board:
            the composition root is the only object holding both halves and no
            driver may reach into a peer, and the illumination API is where
            which channel is lit is decided; the board holds no state.

            Ordering: this reads the sub-APIs built further down, and is safe
            because it runs only while a frame is being made and nothing starts
            the camera grabbing during construction."""
            # Imported here like the other illumination references in this
            # file: at module scope it closes an import cycle.
            from _lumascope.modules.lumascope_api.illumination import live_lit_pairs

            changes = self._frame_validity.changes()

            def settled_at(source: FrameValiditySource) -> int | None:
                change = changes.get(source)
                return None if change is None else change.in_force_ns

            led = changes.get(FrameValiditySource.LED)
            lit = live_lit_pairs(self.illumination)
            light_by_channel: dict[Lit, float] = {}
            for address, ma in lit:
                channel, light = _sim_light_of(address)
                light_by_channel[channel] = light_by_channel.get(channel, 0.0) + ma * light
            return {
                'z_um': (
                    self.motion.get_current_position('Z'),
                    settled_at(FrameValiditySource.Z_MOVE),
                ),
                'stage_xy': (_sim_stage_xy(), settled_at(FrameValiditySource.XY_MOVE)),
                'illumination': (
                    (
                        sum(ma for _, ma in lit),
                        light_by_channel,
                    ),
                    None if led is None else led.written_ns,
                ),
            }

        def _sim_pixel_size() -> float | None:
            """The image scale the simulators draw the sample at: the one every
            saved image carries, for the current objective at binning 1 (a
            simulated camera bins what it draws, as a sensor does). None when
            no objective is known or the scope cannot report its optics.
            Read while a frame is made, after runtime_state and the
            capabilities exist."""
            objective_id = self.runtime_state.get_current_objective_id()
            if objective_id is None:
                return None
            return common_utils.get_pixel_size(
                self.objectives[objective_id].focal_length_mm, 1, capabilities=self.capabilities
            )

        if simulate and sim_led_board == LedBoardFamily.FX2:
            from _lumascope.drivers.simulated_fx2 import SimulatedFX2

            sim_fx2 = SimulatedFX2(
                light_of=_sim_light_of,
                stage_xy=_sim_stage_xy,
                pixel_size=_sim_pixel_size,
                on_bus=sim_camera_present,
                running_lumaview_firmware=sim_classic_running_lumaview_firmware,
                held_by_another_program=sim_classic_held_by_another_program,
                slide=sim_slide,
                drift=sim_drift,
            )
            self._read_fx2_bindings = sim_fx2.transport.bindings
            for binding in sim_camera_usb_bindings:
                sim_fx2.transport.bind(binding.hardware_id, binding.service, binding.problem_code)
        if simulate:
            from _lumascope.drivers.simulated_usb_bus import SimulatedUsbBus

            self._read_usb_census = SimulatedUsbBus(
                fx2=None if sim_fx2 is None else sim_fx2.transport,
                led_board=sim_led_board == LedBoardFamily.EL_0940,
                motor_board=sim_motor_board is not None,
                unidentified_devices=int(sim_unidentified_usb_devices),
            ).census
        # Read once, before the LED board's connect touches a Classic's FX2
        # (its firmware upload re-enumerates it), so the log holds the bus as
        # bring-up found it.
        self._log_usb_census()

        if sim_fx2 is not None:
            from _lumascope.drivers.fx2driver import FX2LEDController, _FX2AbsentError

            try:
                fx2_connection = sim_fx2.connect()
            except _FX2AbsentError as absent:
                # What the registries make of an FX2 not on the bus: the LED
                # board's null stand-in, and a camera search that found none
                # (raised below). The FX2 drivers are the ones tried.
                logger.info(f'[SCOPE API ] {absent}')
                self._led_driver: LEDBoardProtocol = NullLEDBoard()
                led_fallback = DriverFallback('not_detected', ('FX2LEDController',))
                parts[Board.LED] = _board_status(Board.LED, led_fallback)
            except Exception as failure:
                # What the registries make of an FX2 present and failing: the
                # LED board's null stand-in, its cause the driver's raise, and
                # the camera raising the same failure (below).
                logger.info(f'[SCOPE API ] the simulated FX2 failed to connect: {failure}')
                fx2_failure = failure
                self._led_driver = NullLEDBoard()
                led_fallback = DriverFallback(
                    'connect_failed', ('FX2LEDController',), f'{type(failure).__name__}: {failure}'
                )
                parts[Board.LED] = _board_status(Board.LED, led_fallback)
                # Still on the bus, so its faults can still be injected.
                simulated_camera = sim_fx2
            else:
                self._led_driver = FX2LEDController(connection=fx2_connection)
                logger.info(
                    f'[SCOPE API ] Using the FX2 LED driver on a SIMULATED FX2 (model={model})'
                )
                parts[Board.LED] = PartStatus(Board.LED, up=True)
                simulated_led = simulated_camera = sim_fx2
        elif simulate:
            self._led_driver, simulated_led, led_fallback = self._build_simulated_led_board(
                model,
                sim_led_firmware,
                sim_led_backend,
                Board.LED not in sim_boards_without_firmware,
            )
            parts[Board.LED] = _board_status(Board.LED, led_fallback)
            # A simulated scope never reads the host's bus.
            self._read_fx2_bindings = _no_fx2_bindings
        else:
            self._led_driver, led_fallback = led_registry.create_with_fallback('auto')
            parts[Board.LED] = _board_status(Board.LED, led_fallback)
        # The port of an LED board found with no firmware running, which the
        # null stand-in cannot state: an update of its firmware is installed
        # there (``IlluminationAPI.board_identity``). None otherwise.
        self._led_port_without_firmware = None if led_fallback is None else led_fallback.port

        # ----- IlluminationAPI, and the LED safety off -----
        # The LEDs are turned off as soon as the board is up, before the
        # camera, whose connect can take seconds: LED firmware before v3.0.4
        # can leave every channel stuck on at full current after a crash or
        # an interrupted session (about 3 A, 62 degC measured on the board),
        # photobleaching whatever is on the stage. The off is the scope's own
        # write, not a caller's command, so it takes no lane and asks no
        # claim, and with no board connected it writes nothing. An off that
        # does not complete, whichever way the write failed, leaves every
        # address unknown (``IlluminationAPI._safety_off``) and the scope
        # comes up: the failure is the LED part's record, which bring-up
        # reports once.
        from _lumascope.modules.lumascope_api.illumination import IlluminationAPI

        self.illumination = IlluminationAPI(self, self._led_driver)
        try:
            self.illumination._safety_off()
        except Fault as fault:
            parts[Board.LED] = _with_a_problem(
                parts[Board.LED], PartReason.SAFETY_OFF_FAILED, fault
            )

        report_step(on_progress, connecting(Board.CAMERA))

        # ----- Camera -----
        # The registry picks the camera for the scope's mode, in priority
        # order; a driver named by the caller could be a real camera on a
        # simulated scope. _frame_buffer slot lives on ImagingAPI.
        # _camera_driver slot defaulted to None in _init_minimal; the
        # registry call below overrides it on a successful connect.
        camera_kwargs: dict = {}
        if simulate and sim_fx2 is None:
            camera_kwargs['timing'] = _camera_timing(sim_tier)
            # The sample follows the stage and the light, at the objective's
            # image scale.
            camera_kwargs['scope_inputs'] = _sim_sensor_inputs
            camera_kwargs['pixel_size_func'] = _sim_pixel_size

            # Focus falls off as the objective's numerical aperture says,
            # asked the same way and under the same ordering: runtime_state
            # is built further down, and this runs only while a frame is made.
            def _numerical_aperture() -> float | None:
                objective_id = self.runtime_state.get_current_objective_id()
                if objective_id is None:
                    return None
                return float(self.objectives[objective_id].numerical_aperture)

            camera_kwargs['numerical_aperture_func'] = _numerical_aperture
            camera_kwargs['focal_spread_um'] = sim_focal_spread_um
            camera_kwargs['on_bus'] = sim_camera_present
            camera_kwargs['slide'] = sim_slide
            camera_kwargs['drift'] = sim_drift
            camera_kwargs['conversion_gain_mode'] = sim_camera_supports_high_conversion_gain
        # The exception a camera raised while connecting, kept until bring-up
        # reports it so the report carries the backend's own traceback.
        self._camera_failure: BaseException | None = None
        try:
            if sim_fx2 is not None:
                from _lumascope.drivers.fx2driver import FX2Camera

                if fx2_failure is not None:
                    raise fx2_failure
                if fx2_connection is None:
                    raise _NoLiveDriverError(
                        'camera', DriverFallback('not_detected', ('FX2Camera',))
                    )
                self._camera_driver: Camera = FX2Camera(connection=fx2_connection)
                logger.info(
                    f'[SCOPE API ] Using the FX2 camera driver on a SIMULATED FX2 (model={model})'
                )
            else:
                self._camera_driver = camera_registry.create(
                    'auto', simulate=simulate, **camera_kwargs
                )
                if simulate:
                    simulated_camera = self._camera_driver
                    logger.info('[SCOPE API ] Using SIMULATED Camera')
            # Every frame the camera hands over is counted toward the changes
            # it postdates as it is stored, so a capture's readiness is the
            # same for every host: the window, a headless server, a script.
            self._camera_driver.register_frame_callback(self._count_delivered_frame)
            parts[Board.CAMERA] = PartStatus(Board.CAMERA, up=True)
        except Exception as _cam_exc:
            self._camera_failure = _cam_exc
        camera_up = self._camera_failure is None
        if not simulate:
            from _lumascope.drivers.fx2driver import (
                connection_failure,
            )  # local-import: loaded where it is read

            fx2_failure = connection_failure()
        # The FX2 is the camera and the LED board: a camera that failed with
        # the FX2's own failure took the LED board with it, and the camera's
        # notice tells both.
        if not camera_up and fx2_failure is not None and self._camera_failure is fx2_failure:
            parts[Board.LED] = dataclasses.replace(parts[Board.LED], reason='fx2_failed')
        # Decided once, from the camera and the LED board; the camera's cause,
        # the LED board's and the no-hardware notice each read it.
        self._declined_fx2 = _the_declined_fx2_that_could_be_this_scope(camera_up, led_fallback)
        if not camera_up:
            cause = _camera_failure_cause(self._camera_failure, self._declined_fx2 is not None)
            parts[Board.CAMERA] = PartStatus(
                Board.CAMERA,
                up=False,
                reason=cause,
                detail=f'{type(self._camera_failure).__name__}: {self._camera_failure}',
                remedy=(
                    CameraNotAvailableError.repair()
                    if cause == 'camera_driver_unusable' and repair_refusal() is None
                    else None
                ),
            )
        if self._declined_fx2 is not None:
            parts[Board.LED] = dataclasses.replace(
                parts[Board.LED], reason='led_driver_unavailable'
            )
        self._bring_up_parts = parts
        self._bring_up_substitutions: list[Substitution] = []

        # ----- ScopeCapabilities -----
        # Single source of truth for "what does this scope have" -- built
        # once from the three drivers, frozen thereafter. Callers should
        # prefer `scope.capabilities.*` over the wrapper methods below.
        # Runtime connection state (`motor_connected`, `led_connected`)
        # stays as live properties on Lumascope -- those must reflect
        # disconnects and can't be snapshotted.
        self.capabilities = ScopeCapabilities.from_drivers(
            motion=self._motion_driver,
            led=self._led_driver,
            camera=self._camera_driver,
            channel_identity=self.channel_identity,
            scope_models=self._scope_models,
            timing_record=self._read_camera_timing(),
        )
        self._frame_validity.use_rules(self.capabilities.frame_rules)

        # ----- Sub-API wiring -----
        # motion and illumination were constructed above (motion so
        # _init_axes / _start_monitor can run before the LED/camera drivers
        # are set up, illumination for the LED safety off). Remaining
        # sub-APIs:
        from _lumascope.modules.lumascope_api.camera import CameraAPI
        from _lumascope.modules.lumascope_api.imaging import ImagingAPI
        from _lumascope.modules.lumascope_api.diagnostics import DiagnosticsAPI
        from _lumascope.modules.lumascope_api.protocols import ProtocolsAPI
        from _lumascope.modules.lumascope_api.runtime_state import RuntimeState
        from _lumascope.modules.lumascope_api.simulation import SimulationAPI

        self.camera = CameraAPI(self, self._frame_validity)
        self.imaging = ImagingAPI(self, self.camera, self._frame_validity)
        self.diagnostics = DiagnosticsAPI(self)
        self.protocols = ProtocolsAPI(self)
        self.runtime_state = RuntimeState(self)
        self._simulation = SimulationAPI(
            self, motor=simulated_motor, led=simulated_led, camera=simulated_camera
        )
        # A camera that did not come up has no stream to stall; bring-up
        # reports its failure.
        if sim_camera_stall is not None and simulated_camera is not None:
            self.simulation.stall_stream(sim_camera_stall.after_s, sim_camera_stall.for_s)

        # What came up is reported by initialize(config): it takes the
        # model's expectations, which say whether a missing motor board on an
        # LS620 is the manual scope it is or an LS820 whose board failed.

        # Whether any hardware was found: read from the record, the one
        # account of what came up, so this and the report cannot disagree.
        self._no_hardware = not any(status.up for status in parts.values())
        # Whether nothing was found at all, which alone is told as "no
        # hardware": a camera a driver found and could not bring up, or whose
        # port another program holds, is told as itself.
        self._nothing_found = self._no_hardware and _no_camera_found(self._camera_failure)

        # Most per-instance state lives on the sub-APIs: camera owns the
        # camera's state + locks, imaging the capture's and the stream's,
        # motion owns per-axis state +
        # _last_turret_position, illumination owns LED state,
        # runtime_state owns settings-host state (labware / objective /
        # turret_config / stage_offset). Lumascope holds driver slots,
        # its two lanes, its data folder and the catalogues read from it.

        # camera_cache and the camera listeners init live on
        # CameraAPI.__init__, which populates the cache;
        # _focusing_event and _camera_temp_event on ImagingAPI.__init__.
        # Lumascope wires up the motion-settle check against the
        # frame_validity instance below.
        def _motion_settle_check(source: FrameValiditySource) -> bool:
            # No motion change settles while a several-move command is open:
            # between two of its moves every axis can be at rest, and a frame
            # taken there is of neither where the command began nor where it
            # ends.
            if source in FrameValidity.MOTION_SOURCES and self.motion._command_open():
                return False
            # For absent axes (e.g., LS820 has no X/Y), treat UNKNOWN as settled.
            # Axes that were never homed or moved stay UNKNOWN -- they shouldn't
            # block frame validity for sources that don't apply.
            idle_or_absent = (AxisState.IDLE, AxisState.UNKNOWN)
            if source == FrameValiditySource.Z_MOVE:
                return self.motion.get_axis_state('Z') in idle_or_absent
            elif source == FrameValiditySource.XY_MOVE:
                return (
                    self.motion.get_axis_state('X') in idle_or_absent
                    and self.motion.get_axis_state('Y') in idle_or_absent
                )
            elif source == FrameValiditySource.TURRET:
                return self.motion.get_axis_state('T') in idle_or_absent
            return True

        self._frame_validity.set_settle_check(_motion_settle_check)

        # Register the emergency-shutdown atexit hook here, so EVERY
        # Lumascope user (the window, REST server, headless tests, CLI
        # tools) gets the LED-off-and-disconnect safety net: registered by a
        # host, it leaves every other entry point silently unprotected (LED
        # stays on, sample overheats).
        if register_atexit:
            try:
                import atexit

                atexit.register(self._emergency_shutdown)
            except Exception as _e:
                logger.warning(f'[SCOPE API ] atexit registration failed: {_e}')

    def _resolve_channel_identity(self):
        """Run the identity resolver against the current drivers and config."""
        from _lumascope.modules.channel_record import release_channels, resolve_channel_identity

        motorconfig = getattr(self._motion_driver, 'motorconfig', None)
        board_block = motorconfig.led_block() if motorconfig is not None else None
        read_ok = motorconfig.board_config_read_ok if motorconfig is not None else True
        # The board's cached record, read with no exchange; only a name the
        # board gives as its own outranks the selection.
        motor_model = (
            self._motion_driver.get_microscope_model() if self._board_names_its_model else None
        )
        return resolve_channel_identity(
            board_block=board_block,
            board_config_read_ok=read_ok,
            motor_model=motor_model,
            configured_model=self._configured_model,
            models=self._scope_models,
            catalog=release_channels(),
            report=lambda notice: notifications.report_outcome(
                notice, solicited=False, category='Illumination'
            ),
        )

    def _log_camera_uptime(self) -> None:
        """Say once, at bring-up, how long the camera had been powered.

        For whoever reads the log of a camera fault that survives a
        reconnect, which only a power cycle or a reset clears: the uptime
        says whether the camera had one. A camera LumaViewPro reset at
        connect (every Basler USB camera) restarted its clock there, so its
        uptime is the clock its driver read before the reset
        (``clock_ticks_before_reset``), told with the reset; never turned
        into seconds without the camera's tick rate. Bring-up is where a
        failed read's flight stops, as for its camera writes: the latch is
        the one every capture's clock mapping takes, so a camera that fails
        it, before its reset or here, is reported once and bring-up goes on.
        The read's body runs here and now, as every bring-up write's does,
        not on the camera lane.
        """
        before_reset = self._camera_driver.clock_ticks_before_reset
        if isinstance(before_reset, CameraReadFailedError):
            notifications.report_outcome(before_reset, solicited=False, category='Camera')
            return
        if before_reset is not None:
            tick_hz = self.capabilities.camera_timestamp_tick_hz
            if tick_hz is None:
                logger.info(
                    f'[SCOPE API ] camera uptime at connect: read as {before_reset} ticks, '
                    'then reset by LumaViewPro; its tick rate is unknown, so not in seconds'
                )
                return
            logger.info(
                f'[SCOPE API ] camera uptime at connect: {before_reset / tick_hz:.1f} s '
                '(since its last power-up or reset), then reset by LumaViewPro'
            )
            return
        try:
            uptime_s = self.diagnostics._read_camera_uptime_impl()
        except CameraReadFailedError as fault:
            notifications.report_outcome(fault, solicited=False, category='Camera')
            return
        if uptime_s is None:
            logger.info(
                '[SCOPE API ] camera uptime at bring-up: not read (the camera has no '
                'clock latch, or its probe failed as the camera came up)'
            )
            return
        logger.info(
            f'[SCOPE API ] camera uptime at bring-up: {uptime_s:.1f} s '
            '(since its last power-up or reset)'
        )

    def initialize(self, config: 'ScopeInitConfig') -> None:
        """Configure scope from connected to ready-to-use.

        Call once after construction.  Sets all scope-level hardware
        configuration.  Does NOT set per-channel camera settings (gain,
        exposure, auto-gain) -- those are the caller's responsibility
        for the active channel.

        Ends by releasing the camera start gate, so the live feed starts
        once the capture pixel format is on the camera. A start that fails
        is recorded on the camera's part (cause ``'stream_not_started'``)
        and reported once; the scope is initialized all the same, its camera
        connected and not streaming. A geometry or feature setting the
        camera does not take is recorded and reported the same way (cause
        ``'settings_not_applied'``), and so is a camera that leaves during
        those writes (``'camera_left'``). A motor controller that does not take
        the stored acceleration limit is recorded the same way, on its part
        (cause ``'acceleration_not_set'``), and moves at the limit it holds;
        so are fans it would not state (``'fans_unread'``) and a stored fan
        choice it refused (``'fan_not_set'``), each fan then running as the
        board started it (``MotionAPI._apply_fan_choices``).

        Args:
            config: ScopeInitConfig instance with all scope-level settings.

        Raises:
            AlreadyStartedError: ``'bring_up_ended'``, the session that
                composed this scope has ended its bring-up; refused before
                anything is written.
        """
        self._refuse_after_bring_up('initialize')
        self._report_bring_up(config)
        if self.camera_connected:
            self._log_camera_uptime()
        if self.capabilities.has_turret:
            # The objective is the one assigned to the slot in the light
            # path, derived on every read. An assignment the catalogue does
            # not hold reads as unknown whenever its slot is in the light
            # path; said once here, not raised per read.
            for slot, objective_id in self.runtime_state.turret_config().items():
                if objective_id is not None and objective_id not in self.objectives:
                    logger.warning(
                        f'[SCOPE API ] turret slot {slot} is assigned {objective_id!r}, '
                        'which is not in the objective catalog; its objective reads '
                        'as unknown until it is reassigned'
                    )
        else:
            # Refused here, before anything is commanded: a stored id that
            # names no catalogue objective would otherwise be stamped as the
            # scale of every capture.
            self.objective_helper.get_objective_info(objective_id=self.read_setting('objective_id'))
        # Startup applies push PERSISTED settings at the connect boundary, so
        # each value is reconciled to the capabilities the connected hardware
        # actually reports BEFORE the apply -- a settings file written against
        # a different camera (the swap case) must not send an unsupportable
        # value. Reconciliation only makes sense against a real camera: with
        # none connected the applies are quiet no-ops and the absent-fallback
        # capability values must not masquerade as a camera's answer.
        frame_width, frame_height = config.frame_width, config.frame_height
        binning_size = config.binning_size
        if self.camera_connected and self._camera_driver.config_not_applied:
            notifications.report_outcome(
                CameraConfigNotAppliedNotice(self._camera_driver.config_not_applied),
                solicited=False,
                category='Camera',
            )
        if self.camera_connected:
            # The saved frame is a DISPLAYED size at the saved factor; the
            # region it frames is that size unbinned, capped at what the scope
            # delivers (a frame saved on another model; the LS560's lens
            # images 1700 of the sensor's 1900). With no maximum known the
            # region is not capped, as set_frame_size caps nothing.
            maximum = self.camera._max_frame_unbinned()
            if maximum is None:
                region = {
                    'width': frame_width * binning_size,
                    'height': frame_height * binning_size,
                }
            else:
                region = binning.displayed_to_native(
                    {'width': frame_width, 'height': frame_height}, binning_size, maximum
                )
            asked = (frame_width, frame_height)
            available_binning = self.capabilities.camera_binning_sizes
            if binning_size not in available_binning:
                # The camera's binning, read through bring-up's write rule: a
                # read that fails is kept on the camera's part of the record
                # and told once, and bring-up goes on with the saved binning,
                # whose write meets the camera's own answer.
                read: list[int] = []
                self.write_camera_at_bring_up(
                    lambda: read.append(
                        self.camera._read_a_write_needs(
                            'set_binning',
                            'binning',
                            binning_size,
                            lambda: self.camera._held_or_read('binning'),
                        )
                    )
                )
                if read:
                    camera_binning = read[0]
                    # At a different factor the saved displayed size would frame
                    # a fraction of the region, so the frame asked for is the
                    # region's at the factor applied; the binning's notice tells
                    # the change of scale, and the frame's below only a refit.
                    rescaled = self.camera._target_frame(region, camera_binning)
                    asked = (rescaled['width'], rescaled['height'])
                    logger.info(
                        f'[SCOPE API ] initialize: the frame {frame_width}x{frame_height} saved '
                        f'at binning {binning_size} is rescaled to {asked[0]}x{asked[1]} at the '
                        f'camera-reported {camera_binning} (available: {available_binning})'
                    )
                    self._bring_up_substitutions.append(
                        Substitution('binning', saved=binning_size, used=camera_binning)
                    )
                    notifications.report_outcome(
                        BinningSubstitutedNotice(binning_size, camera_binning),
                        solicited=False,
                        category='Camera',
                    )
                    binning_size = camera_binning
            # The frame runs as the API gives one from a region, the arithmetic
            # a binning change uses: aligned, raised to the camera's minimum,
            # within the maximum. A frame the camera cannot run (0, below the
            # minimum, odd sides) would otherwise stop bring-up or run outside
            # what the API accepts. A refit is on the record, beside the frame
            # saved, and reported once; the frame that ran is saved below.
            target = self.camera._target_frame(region, binning_size)
            fitted = (target['width'], target['height'])
            if fitted != asked:
                self._bring_up_substitutions.append(
                    Substitution('frame', saved=(frame_width, frame_height), used=fitted)
                )
                notifications.report_outcome(
                    FrameRefittedNotice(asked, fitted, binning_size),
                    solicited=False,
                    category='Camera',
                )
            frame_width, frame_height = fitted
        # Apply the capture pixel format HERE, synchronously, while the start
        # gate is still closed (this runs before the start gate is released, below).
        # Resolving + setting it now -- instead of via the async camera-executor
        # push that the image-mode spinner enqueues -- removes the race where
        # the format lands after streaming begins and forces a redundant
        # grab-loop restart. The spinner handler returns early during init.
        # The saved mode runs as saved on every camera: a mode is a save
        # policy (reduce to 8 bits, or keep the depth the frame has), and the
        # format is chosen from the ones this camera reports -- its 12-bit
        # format where it has one, else its own 8-bit format, which a
        # full-depth mode keeps at the depth delivered. Nothing is
        # substituted. None means the camera reported no formats: there is
        # nothing to apply.
        pixel_format = image_mode.select_capture_pixel_format(
            image_mode.resolve_image_mode(config.image_mode)['capture_depth'],
            self.capabilities.camera_pixel_formats,
        )
        # A rejection surviving reconciliation is a live hardware fault
        # mid-apply. Each apply is contained individually so one faulted
        # setting cannot skip the rest of bring-up: the caller of
        # initialize is the session's bring-up, where a propagated raise
        # aborts startup entirely (no live view, no
        # motion config, no session) over a single transient -- the
        # rejection is reported here, where its flight ends, and
        # every downstream consumer reads delivered geometry, never these
        # requests, so nothing is left believing a rejected value.
        # Bring-up binds the impls: these writes are the scope's own
        # composition, not external commands, so they stay direct on the
        # calling thread by design and nothing in this method dispatches.
        # With no camera connected there is nothing to apply them to, and
        # the camera's absence was reported when it did not come up.
        if self.camera_connected:
            # In this order: the frame limits depend on the binning, and the
            # format follows the geometry it is applied at.
            applies = [
                lambda: self.camera._set_binning_impl(binning_size),
                lambda: self.camera._set_frame_size_impl(frame_width, frame_height),
            ]
            if pixel_format is not None:
                applies.append(lambda: self.camera._set_pixel_format_impl(pixel_format))
            # A camera without a toggle is at its standard setting, which is
            # applied as its state (nothing is written, and the camera holds
            # it): the impl refuses the other setting on such a camera with
            # CameraSettingUnsupportedError, which is not a
            # CameraSettingFailedError and would abort bring-up.
            # A toggle whose probe failed as the camera came up is not
            # applied: whether the camera has it is not known, so its saved
            # setting is kept, the held setting stays unknown, and the
            # record says so. The probe's failure was logged where it was
            # caught, with its words; bring-up reports nothing more.
            caps = self.capabilities
            if caps.camera_supports_high_conversion_gain is None:
                self._record_part_problem(
                    Board.CAMERA,
                    PartReason.SETTINGS_NOT_APPLIED,
                    _probe_failed_at_bring_up('conversion gain'),
                )
            else:
                high = bool(
                    config.high_conversion_gain and caps.camera_supports_high_conversion_gain
                )
                applies.append(lambda: self.camera._set_high_conversion_gain_impl(high))
            if caps.camera_supports_line_noise_reduction is None:
                self._record_part_problem(
                    Board.CAMERA,
                    PartReason.SETTINGS_NOT_APPLIED,
                    _probe_failed_at_bring_up('line noise reduction'),
                )
            else:
                filtered = config.line_noise_reduction and caps.camera_supports_line_noise_reduction
                applies.append(lambda: self.camera._set_line_noise_reduction_impl(filtered))
            # Bring-up continues at the value the camera holds. A refused
            # conversion gain or line-noise value stays saved: no driver
            # reads either back, so what the camera holds instead is not
            # known. A camera that left has nothing to apply the rest to,
            # and each would be refused again.
            for apply_fn in applies:
                if not self.write_camera_at_bring_up(apply_fn):
                    break
            # What the camera took is saved, through the session's writer: the
            # binning and frame it delivers, and the standard setting of a
            # feature it does not have.
            self.camera._store_delivered_geometry()
            self._store_absent_camera_features(config)
        # Asked first: a scope with no motor controller has no limit to set.
        # A board that did not take it is what bring-up found about the motor
        # controller, kept on its part as a camera stream that did not start
        # is, and told once; it moves at the limit it holds.
        if self.motor_connected:
            try:
                self.motion._set_acceleration_limit_impl(limit_pct=config.acceleration_pct)
            except HardwareError as fault:
                self._record_part_problem(Board.MOTOR, PartReason.ACCELERATION_NOT_SET, fault)
                notifications.report_outcome(fault, solicited=False, category='Motion')
            self.motion._apply_fan_choices()
        # Last: the one-time release of the camera start gate, once the
        # capture pixel format above has been applied with the gate closed.
        # A start that fails is what bring-up found about the camera, kept
        # on its part as a connect failure is.
        try:
            self.imaging._enable_streaming_impl()
        except HardwareError as fault:
            self._camera_failure = fault
            self._record_part_problem(Board.CAMERA, PartReason.STREAM_NOT_STARTED, fault)
        self._report_camera()
        logger.info('[SCOPE API ] Scope initialized')

    def write_camera_at_bring_up(self, write: Callable[[], object]) -> bool:
        """Make one of bring-up's camera writes; a problem the camera meets does not stop bring-up.

        Composition wiring, not part of the L2 API surface: ``initialize``'s
        geometry and feature writes and the session's BF hold each come
        through here, so bring-up's camera writes have one rule. Bring-up is
        where their flight stops -- nobody waits on one, and a raise would
        tear the whole session down over a camera with a flaky link -- so a
        setting the camera refuses or does not answer, a write that
        outlasts the camera lane's bound (it may still finish), and a
        camera that leaves are each kept on the camera's part of the
        bring-up record and told once. Anything else is raised.

        Args:
            write: The write, run on the calling thread.

        Returns:
            False when the camera left, so nothing more can be written to
            it; else True.

        Raises:
            AlreadyStartedError: ``'bring_up_ended'``, the session that
                composed this scope has ended its bring-up, so a write here
                would be kept on its record and told as bring-up's.
        """
        self._refuse_after_bring_up('write_camera_at_bring_up')
        try:
            write()
        except (CameraSettingFailedError, LaneCallStillRunningError) as fault:
            self._record_part_problem(Board.CAMERA, PartReason.SETTINGS_NOT_APPLIED, fault)
            notifications.report_outcome(fault, solicited=False, category='Camera')
        except HardwareCommandRefusedError as refusal:
            if refusal.missing != MissingPart(Part.CAMERA):
                raise
            self._record_part_problem(Board.CAMERA, PartReason.CAMERA_LEFT, refusal)
            notifications.report_outcome(refusal, solicited=False, category='Camera')
            return False
        return True

    def end_bring_up(self) -> None:
        """Mark this scope's bring-up ended: its last camera write is made.

        Composition wiring for the session, not part of the L2 API surface:
        the session calls it once its bring-up's last camera write (the BF
        hold) is made. From then on ``initialize`` and
        ``write_camera_at_bring_up`` are refused, and each change of
        ``runtime_state.optics_status`` is told.

        Raises:
            RuntimeError: bring-up was already ended, so the optics are
                already told.
        """
        self._bring_up_ended = True
        self.runtime_state.start_telling_optics()

    def _refuse_after_bring_up(self, member: str) -> None:
        """Refuse ``member`` once the session has ended this scope's bring-up."""
        if self._bring_up_ended:
            raise AlreadyStartedError(
                'bring_up_ended',
                f'{member}: this scope is brought up; its bring-up is not made again',
            )

    def _record_part_problem(self, board: Board, cause: PartReason, fault: BaseException) -> None:
        """Keep a problem a part met coming up on its part of the bring-up record.

        Kept before it is told, so a client reading the record when it
        hears it reads it there; kept as ``_with_a_problem`` keeps it.
        Nothing is reported here: whoever caught the fault tells it.

        Args:
            board: The part, one that came up.
            cause: One of the part's problems in ``_PROBLEM_ORDER``.
            fault: What the part's write or start raised.
        """
        self._bring_up_parts[board] = _with_a_problem(self._bring_up_parts[board], cause, fault)

    def _store_absent_camera_features(self, config: 'ScopeInitConfig') -> None:
        """Save off a conversion gain or line-noise filter saved on that this camera does not have.

        Such a camera is at its standard setting, which is known, so the
        saved value is replaced by it, recorded and reported once, as a
        substituted binning is.
        """
        caps = self.capabilities
        absent = []
        # Absent is False; None is a probe that failed, which says nothing
        # about whether the camera has the feature.
        if config.high_conversion_gain and caps.camera_supports_high_conversion_gain is False:
            absent.append(('camera.high_conversion_gain', 'high conversion gain'))
        if config.line_noise_reduction and caps.camera_supports_line_noise_reduction is False:
            absent.append(('camera.line_noise_reduction', 'line noise reduction'))
        if not absent:
            return
        self._store_settings({path: False for path, _feature in absent})
        for path, feature in absent:
            self._bring_up_substitutions.append(Substitution(path, saved=True, used=False))
            notifications.report_outcome(
                CameraFeatureAbsentNotice(feature), solicited=False, category='Camera'
            )

    def bind_settings(
        self,
        reader: 'Callable[[str], Any]',
        writer: 'Callable[[dict[str, Any]], None]',
        set_aside: 'Callable[[], SettingsSetAside | None]',
    ) -> None:
        """Read and save the configuration this scope acts on in a session's settings.

        Composition wiring, not part of the L2 API surface: a session binds
        every scope it composes, once, before bring-up, after its lanes have
        refused a second session over the same scope. ``reader`` answers a
        copy of the setting at a dotted path, as the session stores it;
        ``writer`` saves a batch of dotted paths to values at once, as the
        session's own members save them; ``set_aside`` answers the user's
        settings file the session set aside, or None, when asked, since a
        person's choice to start over clears it while the scope runs.

        Raises:
            AlreadyStartedError: ``'scope_composed'``, this scope is already
                bound: a second binding would split the configuration it
                acts on from the session's.
        """
        if self._settings_reader is not None:
            raise AlreadyStartedError(
                'scope_composed', 'bind_settings: this scope is already bound to its settings'
            )
        self._settings_reader = reader
        self._settings_writer = writer
        self._settings_set_aside = set_aside

    def _store_settings(self, updates: dict[str, Any]) -> None:
        """Save ``updates``, dotted paths to values, to the session this scope is bound to.

        A consult seam for the sub-APIs, not part of the L2 API surface: the
        camera saves the settings it changes through it, so the saved
        settings and the camera never disagree.

        Raises:
            ConfigError: No session has bound this scope, so it has no
                settings to save to.
        """
        if self._settings_writer is None:
            raise ConfigurationDefectError(
                'scope_not_composed',
                f'this scope has no settings to save {sorted(updates)} to: compose it into a '
                'ScopeSession (ScopeSession.create) before using it',
            )
        self._settings_writer(updates)

    def read_setting(self, path: str) -> Any:
        """A copy of the setting at ``path``, from the session this scope is bound to.

        A consult seam for the sub-APIs, not part of the L2 API surface: an
        L2 caller reads settings through its session.

        Raises:
            ArgumentRefusedError: ``'not_a_setting'``, ``path`` names no
                setting.
            ConfigurationDefectError: ``'scope_not_composed'``, no session has
                bound this scope, so it has no settings to act on: a bare
                scope that would capture, convert a plate position or draw a
                scale bar is composed into a ``ScopeSession`` first.
        """
        if self._settings_reader is None:
            raise ConfigurationDefectError(
                'scope_not_composed',
                f'this scope has no settings to read {path!r} from: compose it into a '
                'ScopeSession (ScopeSession.create) before using it',
            )
        return self._settings_reader(path)

    @property
    def bring_up_record(self) -> BringUpRecord:
        """What this scope's bring-up found, substituted and set aside.

        The record ``ScopeSession.bring_up_record`` offers: the parts and
        substitutions are this scope's, the settings file set aside is read
        from its session's settings as it stands now (``bind_settings``).
        Before ``initialize`` every part is expected, as an unconfigured
        scope is held to every board.

        Raises:
            ConfigurationDefectError: ``'scope_not_composed'``, no session
                has bound this scope's settings, so whether a settings file
                was set aside is unknown.
        """
        if self._settings_set_aside is None:
            raise ConfigurationDefectError(
                'scope_not_composed',
                'this scope has no settings to say whether a settings file was set aside: '
                'compose it into a ScopeSession (ScopeSession.create) before reading its '
                'bring-up record',
            )
        return BringUpRecord(
            parts=tuple(self._bring_up_parts.values()),
            substitutions=tuple(self._bring_up_substitutions),
            settings_set_aside=self._settings_set_aside(),
        )

    def _report_bring_up(self, config) -> None:
        """Report, once, what did not come up, from the record's facts.

        The model's expectations arrive with the config: an LS620 with no
        motor board is the manual scope it is, not a failure, so only a part
        the model has is missing. A camera that failed is reported whatever
        the model (``_report_camera``). Each missing board is told once, by
        its own notice with the advice its cause needs, but an LED board
        that failed with the FX2 camera it is part of, which the camera's
        notice tells; a client wanting the whole list reads the record's
        ``missing``. When nothing was found the person is told once, not
        once per part. A simulated scope is told as the scope it stands in
        for. A motor board's update that has not finished, or whose record
        cannot say, is told whatever came up, and in place of that board's
        absence, whose advice is for a board nobody was updating.
        """
        unfinished = self.firmware.unfinished_motor_update(self._motion_driver)
        if unfinished is not None:
            notifications.report_outcome(unfinished, solicited=False, category='Firmware')
        parts = self._bring_up_parts
        parts[Board.MOTOR] = dataclasses.replace(parts[Board.MOTOR], expected=config.expects_motion)
        parts[Board.LED] = dataclasses.replace(parts[Board.LED], expected=config.expects_led)
        if self._nothing_found:
            # The one notice says the camera too.
            self._camera_failure = None
            notifications.report_outcome(
                NoHardwareDetectedNotice(declined_words=self._declined_words()),
                solicited=False,
                category='Hardware',
            )
            return
        self._report_camera()
        led = parts[Board.LED]
        if led.missing and led.reason != 'fx2_failed':
            notifications.report_outcome(
                LedBoardUnavailableError(
                    led.reason,
                    declined_words=(
                        self._declined_words() if led.reason == 'led_driver_unavailable' else None
                    ),
                ),
                solicited=False,
                category='Illumination',
            )
        elif led.reason == 'safety_off_failed':
            notifications.report_outcome(
                LedSafetyOffNotTakenError(led.detail), solicited=False, category='Illumination'
            )
        motor = parts[Board.MOTOR]
        if motor.missing and unfinished is None:
            notifications.report_outcome(
                MotorBoardUnavailableError(motor.reason), solicited=False, category='Motion'
            )
        elif motor.reason == PartReason.UNIT_FILE_UNUSABLE:
            notifications.report_outcome(
                MotorUnitFileUnusableError(self._motion_driver.unit_fault.said),
                solicited=False,
                category='Motion',
            )

    def _log_usb_census(self) -> None:
        """Log the USB census once at bring-up: one line per device, or why the bus could not be read.

        The log's record of what was on the bus as bring-up found it; it
        decides nothing, so a census of a bus that cannot be read is logged
        as that and bring-up goes on as it would without one.
        """
        census = self._read_usb_census()
        if census.unreadable is not None:
            logger.warning(f'[USB census] unreadable through {census.source}: {census.unreadable}')
            return
        logger.info(f'[USB census] {len(census.devices)} device(s), read through {census.source}')
        for device in census.devices:
            logger.info(f'[USB census] {device.describe()}')

    def _declined_words(self) -> str | None:
        """Why the FX2 driver that could be this scope's did not load, as a person reads it."""
        return None if self._declined_fx2 is None else self._declined_fx2.person_words

    def _report_camera(self) -> None:
        """Report, once, the camera failure bring-up kept beside its part.

        A camera that did not come up is reported as unavailable, with the
        backend's own error behind it; one that came up and whose stream did
        not start is reported as the start's own fault. The kept failure is
        cleared as it is reported, so each is told once: bring-up asks at
        its start, for the connect, and after the gate release, for the
        stream.
        """
        failure = self._camera_failure
        if failure is None:
            return
        self._camera_failure = None
        camera = self._bring_up_parts[Board.CAMERA]
        if camera.up:
            reported = failure
        else:
            reported = CameraNotAvailableError(
                camera.reason,
                repairable=camera.remedy is not None,
                detail=_camera_detail(camera.reason, failure, self._declined_words()),
            )
            reported.__cause__ = failure
        notifications.report_outcome(reported, solicited=False, category='Camera')

    # --- The scope's lanes, for the session that composes around it ---

    def io_lane(self) -> SequentialIOExecutor:
        """The lane this scope runs its LED commands on.

        Composition wiring for the session that holds this scope -- it asks
        the lane its activity claim and builds its run engine around it --
        and not part of the L2 API surface.
        """
        return self._io_executor

    def motion_lane(self) -> SequentialIOExecutor:
        """The lane this scope runs its motion commands on.

        Composition wiring for the session that holds this scope -- it asks
        the lane its activity claim and builds its run engine around it --
        and not part of the L2 API surface.
        """
        return self._motion_executor

    def camera_lane(self) -> SequentialIOExecutor:
        """The lane this scope runs its camera commands on.

        Composition wiring for the session that holds this scope -- it asks
        the lane its activity claim and builds its run engine around it --
        and not part of the L2 API surface.
        """
        return self._camera_executor

    def _queue_on_the_camera_lane(
        self, action: Callable[[], None], member: str, *, category: str
    ) -> None:
        """Queue ``action`` on the camera lane, after whatever runs there now, its raise reported.

        Queued whatever holds the scope, so a run holding the lane delays it
        and blocks nothing. A closed lane drops it: the scope has
        disconnected, and nothing is left to tell.
        """
        try:
            self.camera_lane().submit(
                IOTask(action=functools.partial(notifications.reported, action, category=category)),
                member,
                override=self._camera_override_key,
            )
        except HardwareCommandRefusedError as refusal:
            if refusal.reason != 'scope_disconnected':
                raise

    def _lane_for(self, board: Board) -> SequentialIOExecutor:
        """The lane every command for ``board`` runs on, whichever sub-API sends it."""
        return {
            Board.MOTOR: self._motion_executor,
            Board.LED: self._io_executor,
            Board.CAMERA: self._camera_executor,
        }[board]

    def _call_on_board(
        self,
        board: Board,
        impl: Callable[..., Any],
        name: str,
        args: tuple = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        timeout_s: float,
        slow_task_threshold_sec: float | None = None,
        falsifies_recording: bool = False,
    ) -> Any:
        """Run one command for ``board`` on its lane, for an external caller, and wait for it.

        Serialized against every other command on that lane. A lane that
        will not accept work tells the caller so, because the alternative is
        `put` returning None and the command disappearing with nothing
        raised and nothing logged.

        The lane's ``call`` decides a refusal and raises it to the caller:
        the lane is closed, or a run, a diagnostic or a home holds the scope
        and this call is not made under its taking, or
        ``falsifies_recording`` is set and a recording holds the scope.

        slow_task_threshold_sec declares how long this command may take
        before the elapsed-time WARNING means anything. Left None the task
        inherits IOTask's default, which describes a SINGLE motion -- a
        command that physically performs several will trip it every time it
        succeeds. Distinct from timeout_s, which is the hung bound: this one
        is "unusually slow, look at it", that one is "definitively stuck".
        """
        return self._lane_for(board).call(
            IOTask(
                action=impl,
                args=args,
                kwargs=dict(kwargs or {}),
                slow_task_threshold_sec=slow_task_threshold_sec,
                falsifies_recording=falsifies_recording,
            ),
            name,
            timeout_s,
        )

    def set_camera_override_key(self, key: object) -> None:
        """Take the key the camera lane's claim returned to the session.

        The camera temperature read carries it, so the temperature log keeps
        running while a run, a diagnostic or a home holds the scope. Composition
        wiring for the session, not part of the L2 API surface.
        """
        self._camera_override_key = key

    def set_activity_claim(self, claim: ActivityClaim) -> None:
        """Take the session's activity claim, which every home takes.

        Composition wiring for the session, given after its lanes asked the
        same claim, so a second session over this scope is refused there
        before it could point the homes at its own. Not part of the L2 API
        surface.

        Raises:
            AlreadyStartedError: ``'scope_composed'``, this scope already
                has its claim: a second would point its homes, its camera's
                and LEDs' guarded writes and its fences at a claim the
                lanes and the session do not ask.
        """
        if self._activity_claim is not None:
            raise AlreadyStartedError(
                'scope_composed', 'set_activity_claim: this scope already has its activity claim'
            )
        self._activity_claim = claim

    # --- LED command API ---
    # All LED methods + change-listener registry live on IlluminationAPI;
    # forwarders have been retired. Callers use scope.illumination.

    # --- Camera command API ---
    # The camera's settings, reads and state live on CameraAPI, the capture
    # on ImagingAPI; forwarders have been retired. Callers use scope.camera
    # and scope.imaging.

    @api
    @property
    def simulation(self) -> 'SimulationAPI':
        """The faults a simulated scope presents, switched on by name.

        Every published member is on the wire as it is in-process. Every
        member refuses on a real scope.

        Raises:
            Nothing.
        """
        return self._simulation

    def host_steady_ns(self) -> int:
        """The host's steady time now, in nanoseconds, on the clock of every steady stamp the scope takes.

        A frame's ``arrived_ns``, a change's ``written_ns``, ``earliest_ns``
        and ``in_force_ns``, and a clock mapping's ``host_ns`` are read from
        this clock (``_lumascope.drivers.host_clock.steady_ns``); a caller setting its
        own "now" against them reads it here, never from a clock of its own.
        In-process only: a steady time means nothing in another process.

        Raises:
            Nothing.
        """
        return host_clock.steady_ns()

    @property
    def objectives(self) -> 'Mapping[str, Objective]':
        """The installation's objectives, by id, read once at bring-up.

        Read-only, as each record is: no caller can change what another
        reads. Which one is in the light path is
        ``runtime_state.resolve_current_objective``'s answer. Not published:
        a caller looks an objective up with ``objective`` and lists them with
        ``all_objectives``.

        Raises:
            Nothing.
        """
        return self.objective_helper.objectives

    @api(reads=True)
    def objective(self, objective_id: str) -> 'Objective':
        """The installation's objective ``objective_id`` names, by its catalog key.

        The key alone names an objective: a short name or a magnification
        that fits two objectives is refused, never matched to one.

        Args:
            objective_id: The objective's catalog key.

        Raises:
            CatalogNameRefusedError: ``'objective_not_in_catalog'``, the
                catalog holds no objective keyed ``objective_id``;
                ``offered`` carries the keys it holds.
        """
        return self.objective_helper.get_objective_info(objective_id)

    @api(reads=True)
    def labware(self, labware_id: str) -> 'Labware':
        """The installation's plate ``labware_id`` names, by its catalog key or a retired one.

        A protocol or settings file written before a plate was renamed
        carries the old name; the plate it now lives under is answered.

        Args:
            labware_id: The plate's key in the labware catalog, or a
                name it has retired.

        Raises:
            CatalogNameRefusedError: ``'labware_unknown'``, the catalog
                holds no plate under ``labware_id`` or a retired name of
                it; ``offered`` carries the plates it holds.
        """
        return self.wellplate_loader.get_plate(labware_id)

    @api
    @property
    def all_objectives(self) -> 'tuple[Objective, ...]':
        """Every objective of the installation, read once at bring-up, in the order they are offered.

        Each maker's objectives are listed together, the makers in the order
        each first appears in the catalog; within a maker they rise by
        magnification. Each record is read-only and carries its ``id``, the
        key ``objective`` takes.

        Raises:
            Nothing.
        """
        return tuple(self.objective_helper.objectives.values())

    @api
    @property
    def all_labware(self) -> 'tuple[Labware, ...]':
        """Every plate of the installation, read once at bring-up, in the catalog's order.

        Each record is read-only and carries its ``id``, the key
        ``labware`` takes. Slides and Petri dishes are not offered yet.

        Raises:
            Nothing.
        """
        return tuple(self.wellplate_loader.plates.values())

    @property
    def scope_models(self) -> 'Mapping[str, ScopeModel]':
        """The model catalog (scopes.json's ``Models``): a read-only mapping of model name to its ``ScopeModel``.

        Read-only, as each record is: no caller can change what another
        reads. Not published: a caller lists the models with
        ``all_scope_models``.

        Raises:
            Nothing.
        """
        return self._scope_models

    def scope_model(self, model: str) -> 'ScopeModel':
        """The installation's scope model ``model`` names, by its catalog name.

        Args:
            model: The model's name in the scope catalog.

        Raises:
            CatalogNameRefusedError: ``'model_unknown'``, the catalog
                does not list ``model``; ``offered`` carries the models it
                lists, in its order.
        """
        entry = self._scope_models.get(model)
        if entry is None:
            raise CatalogNameRefusedError(
                'model_unknown',
                argument='model',
                value=model,
                offered=tuple(self._scope_models),
            )
        return entry

    @api
    @property
    def all_scope_models(self) -> 'tuple[ScopeModel, ...]':
        """Every scope model of the installation, read once at bring-up, in the catalog's order.

        Each record is read-only and carries its ``id``, its name in the
        catalog, the name ``ScopeSession.select_model`` takes.

        Raises:
            Nothing.
        """
        return tuple(self._scope_models.values())

    @property
    def settings_template(self) -> dict:
        """The shipped settings template: which settings exist, and their shipped values.

        The caller's own copy: a caller that changed what it was given
        would otherwise change every later reader's template.

        Raises:
            Nothing.
        """
        return copy.deepcopy(self._settings_template)

    @property
    def motor_connected(self) -> bool:
        """Whether the motor controller is connected.

        Returns:
            bool: True if a real (non-Null) motor board is connected.

        Raises:
            Nothing.
        """
        return (
            not isinstance(self._motion_driver, NullMotionBoard)
            and self._motion_driver.is_connected()
        )

    @property
    def has_motor_board(self) -> bool:
        """Whether this scope's model has a motor board at all.

        False for a manual scope (an LS620, LS560 or LS460): it is complete
        without one, so its absence is not a disconnection. The bring-up
        record's motor part's ``expected``, set from the model's catalog
        entry when the scope is brought up; True before that, so a missing
        board counts as disconnected until the model is known: holding an
        unconfigured scope to every board is the answer that cannot admit a
        run on a board that fell off.
        """
        return self._bring_up_parts[Board.MOTOR].expected

    @property
    def led_connected(self) -> bool:
        """Whether the LED controller is connected.

        Returns:
            bool: True if a real (non-Null) LED board is connected.

        Raises:
            Nothing.
        """
        return not isinstance(self._led_driver, NullLEDBoard) and self._led_driver.is_connected()

    @property
    def camera_connected(self) -> bool:
        """Whether the camera is connected and active.

        The camera half of every connection question, ``unconnected_parts``
        and the display paths alike: two copies once drifted, the run gate's
        testing is_connected() alone while the display's tested active as
        well, and no camera in the tree told them apart, so the drift was
        invisible rather than harmless. The driver reads its own flags,
        with no SDK call (``Camera.is_connected``).

        Returns:
            bool: True if a real camera driver is connected and active; a
                real bool, not the falsy operand that ended the chain: a
                Pylon camera holds None in ``active`` once it is gone, and
                the display paths log this value.

        Raises:
            Nothing.
        """
        driver = getattr(self, '_camera_driver', None)
        if driver is None or not getattr(driver, 'active', False):
            return False
        return driver.is_connected()

    def disconnect(self) -> None:
        """Disconnect from all hardware (LED, motion, camera) and stop the scope's lanes.

        Every step runs even if an earlier one fails. State is always reset
        to the Null variants and `_invalidate_camera_cache` always runs, so
        a partial failure cannot leave the API holding a stale connected
        driver. Repeatable: a second call finds nothing left to tear down.
        One runs at a time: a call on another thread while one runs waits
        for it, then finds nothing left.

        A motor controller already gone has nothing to stop, whether it was
        found gone before the STOP or by the STOP's own write: that STOP is
        logged as a warning, not raised.

        Raises:
            ScopeDisconnectFailedError: after every step has run, naming each
                step that did not complete on its board (the LEDs' off, the
                motor STOP, each board's disconnect), chained from the first
                one's error. Each step is logged here, the first without the
                traceback its chain carries; nothing is shown, and the
                caller reports it where it stops.
        """
        with self._disconnect_lock:
            try:
                self._disconnect()
            finally:
                # After the teardown, whatever it raised: it has swapped
                # every driver for its Null variant, so no part of this
                # scope still drives the microscope. A host recomposing
                # after a failed teardown is not refused by this scope.
                self._give_back_the_hardware()

    def _give_back_the_hardware(self) -> None:
        """Give back what only a real scope holds, once its drivers are torn down.

        The Classic's USB connection is the process's, made by the first real
        bring-up that reached an FX2 driver and held with its outcome (a
        failure, or no Classic found) until released: released here, so the
        next real bring-up in the process makes its own attempt and no
        program beside this one finds the Classic claimed. Then the
        installation's instance lock, which lets that next bring-up start:
        a process drives one real scope, so every later attempt comes after
        this. A simulated scope holds neither: its FX2 is its own. A host
        whose FX2 driver did not import made no connection to release.
        """
        if self._instance_lock is None:
            return
        try:
            if _fx2driver is not None:
                # A stop the camera refused is logged inside and the device
                # closed whatever the stop did; a defect of ours in the stop
                # leaves as itself, and the lock is given back whatever it
                # raises.
                _fx2driver.release_connection()
        finally:
            self._instance_lock.close()

    def _abandon_construction(self) -> None:
        """Undo a constructor that raised: stop what it started, close what it opened, give back the lock.

        ``disconnect`` turns the scope off through its sub-APIs, which a
        constructor that raised may not have built yet; nothing was lit or
        moved while it ran, so this stops the lanes and the motion monitor
        and closes each driver it opened. A raise before ``_init_minimal``
        took the lock has nothing to undo. A step whose teardown fails is
        logged and the rest still run: the constructor's own raise is the
        one the caller handles.
        """
        built = vars(self)
        if '_instance_lock' not in built:
            return
        # The lanes are waited for, unlike disconnect's: nothing is lit to
        # turn off first, and the constructor ran on the caller's thread, so
        # they are idle and their threads end within the bounded join.
        steps = [
            lane.shutdown
            for lane in (
                built.get('_io_executor'),
                built.get('_motion_executor'),
                built.get('_camera_executor'),
            )
            if lane is not None
        ]
        if 'motion' in built:
            steps.append(self.motion._disconnect)
        steps += [
            driver.disconnect
            for driver in (
                built.get('_led_driver'),
                built.get('_motion_driver'),
                built.get('_camera_driver'),
            )
            if not isinstance(driver, (NullLEDBoard, NullMotionBoard))
            and hasattr(driver, 'disconnect')
        ]
        try:
            for step in steps:
                try:
                    step()
                except Exception:
                    logger.exception(
                        f'[SCOPE API ] {step.__qualname__} failed after the scope was not built'
                    )
        finally:
            self._give_back_the_hardware()

    def _disconnect(self) -> None:
        """disconnect()'s teardown, run under its lock."""
        logger.info('[SCOPE API ] Disconnecting from microscope...')

        # Stop watching the stream first: the teardown below stops it on
        # purpose, and a stall check still running would report that as a
        # camera fault. Best-effort: a failure is logged and the teardown
        # carries on.
        try:
            self.imaging.stop_stream_check()
        except Exception as ex:
            logger.exception(f'[SCOPE API ] stopping the stream check failed: {ex}')

        # Shut the lanes before anything is turned off, without waiting for
        # the work in flight: shutting a lane drops what is queued on it, so
        # an LED on or a move still waiting behind the current task cannot
        # run after the off and the stop below and leave the scope lit or
        # moving once it reads as disconnected. The task in flight is not
        # waited for; an LED write in flight holds the LED lock, which the
        # bounded off below waits on. A command sent afterwards is refused
        # at once rather than queued where no worker will run it.
        self._io_executor.shutdown(wait=False)
        self._motion_executor.shutdown(wait=False)
        self._camera_executor.shutdown(wait=False)

        # Darken the LEDs before any board is torn down. Closing the
        # serial port does not turn a board off -- the channels hold their
        # commanded current until something sends an off or power drops --
        # so a teardown without this leaves the sample illuminated until the
        # next connect's safety off, or indefinitely if there is no next
        # connect. Same defense-in-depth argument as the motor stop below:
        # every teardown path benefits without the caller having to
        # remember, and it means no LED-specific member has to be public for
        # a client to shut a scope down safely.
        #
        # Bounded acquire (the emergency variant) because an in-flight LED
        # write holding the lock must not be able to wedge teardown; it runs
        # first so the ordering the atexit hook relies on is unchanged.
        # A failure is recorded as the motor stop's is, since the sample may
        # be left lit, and the port teardown still proceeds.
        failures: dict[tuple[Board, DisconnectStep], BaseException] = {}
        try:
            self.illumination._leds_off_emergency()
        except Exception as ex:
            failures[Board.LED, DisconnectStep.LEDS_OFF] = ex

        # LVP-A-1: stop motors before tearing down the serial port so we
        # don't leave a stage/turret moving against an end-stop after
        # the host stops responding to status polls. Defense in depth --
        # every disconnect path benefits without relying on the caller
        # to remember. A STOP that failed is recorded and the teardown
        # carries on whatever it raised: the ports still have to close.
        # Asked first, as the scope's own write: with no motor controller
        # connected -- a manual scope, a pulled cable, a second disconnect --
        # there is nothing to stop. Asked again after a STOP that failed:
        # nothing writes to an idle controller, so the STOP's own write can
        # be what finds the cable pulled, and a controller gone is nothing
        # to stop whichever exchange found it. A move the loss ended was
        # told by the motion monitor, which polls a moving axis.
        if self.motor_connected:
            try:
                self.motion._stop()
            except MotorStopFailedError as e:
                if self.motor_connected:
                    failures[Board.MOTOR, DisconnectStep.MOTOR_STOP] = e
                else:
                    logger.warning(
                        '[SCOPE API ] the motor controller was already gone at shutdown; '
                        f'its STOP did not reach it: {e.__cause__!r}'
                    )
            except Exception as e:
                failures[Board.MOTOR, DisconnectStep.MOTOR_STOP] = e

        # Stop the motion monitor and reset axis states -- MotionAPI._disconnect()
        # handles both: signals the monitor thread, waits for it, then resets
        # all axes to UNKNOWN and sets arrival events so waiters unblock.
        self.motion._disconnect()

        # Each sub-system: only attempt disconnect on a driver that
        # has one. Skips both the canonical no-op states (NullLEDBoard,
        # NullMotionBoard, self._camera_driver is None) and edge-case test
        # fixtures that bend the type system (e.g. `scope.led = object()`
        # for partial-hardware-warning tests). A skipped sub-system is
        # not a failure: "nothing to tear down" is success. The catches
        # are broad because a driver's teardown runs SDK code (pypylon,
        # ids_peak, pyusb) whose failure types are not ours, and the
        # teardown goes on whatever it raises.
        if not isinstance(self._led_driver, NullLEDBoard) and hasattr(
            self._led_driver, 'disconnect'
        ):
            try:
                self._led_driver.disconnect()
            except Exception as ex:
                failures[Board.LED, DisconnectStep.DISCONNECT] = ex
        self._led_driver = NullLEDBoard()
        # The emergency off above leaves the state store as it was; with the
        # board gone nothing is lit, and the listeners hear it here (a
        # listener's fault is reported by the listener bus, not raised).
        self.illumination._forget_led_state()

        if not isinstance(self._motion_driver, NullMotionBoard) and hasattr(
            self._motion_driver, 'disconnect'
        ):
            try:
                self._motion_driver.disconnect()
            except Exception as ex:
                failures[Board.MOTOR, DisconnectStep.DISCONNECT] = ex
        self._motion_driver = NullMotionBoard()

        if self._camera_driver is not None and hasattr(self._camera_driver, 'disconnect'):
            # A camera driver's False is not a failure here: it answers
            # False both for a camera already gone (nothing to tear down)
            # and for a teardown error it caught and logged itself, and the
            # two cannot be told apart from here. Only a raise is a part
            # that did not shut down.
            try:
                self._camera_driver.disconnect()
            except Exception as ex:
                failures[Board.CAMERA, DisconnectStep.DISCONNECT] = ex
            self._camera_driver = None
        elif self._camera_driver is not None:
            # Camera lacked a `disconnect` method (test-fixture artifact);
            # clear the slot but don't claim success on a real teardown.
            self._camera_driver = None
        self.camera._invalidate_camera_cache()
        # This scope's periodic camera-temp schedule dies WITH the scope:
        # the tick deliberately never self-cancels (a transient
        # connectivity False must not end logging), so the lifecycle edge
        # here is the owner that keeps a scope swap (reconnect) from
        # leaving an orphaned schedule sampling a discarded scope -- and
        # pinning its whole object graph -- for the rest of the session.
        self.imaging.stop_camera_temp_logging()

        if not failures:
            logger.info('[SCOPE API ] Microscope disconnected')

        # Symmetric to atexit.register in __init__: each instance removes its
        # own hook on disconnect so test fixtures that construct + disconnect
        # many Lumascope instances do not leak atexit registrations.
        # atexit.unregister silently no-ops if the hook was never registered.
        try:
            import atexit

            atexit.unregister(self._emergency_shutdown)
        except Exception as _e:
            logger.warning(f'[SCOPE API ] atexit unregister failed: {_e}')

        if failures:
            cause = next(iter(failures.values()))
            for (board, step), error in failures.items():
                # The cause's traceback rides the raise's chain to whoever
                # reports the raise; the other steps' have no carrier but
                # this line.
                logger.error(
                    f'[SCOPE API ] {board.noun} {step} did not complete: {error!r}',
                    exc_info=None if error is cause else error,
                )
            raise ScopeDisconnectFailedError(failures) from cause

    def _emergency_shutdown(self):
        """LVP-A-7: best-effort safety shutdown for atexit / abnormal exit.

        Guards LEDs and motor against the interpreter terminating mid-
        operation: turns off all LEDs, then disconnects (which now also
        stops motion via the LVP-A-1 chain). Swallows every exception so
        atexit completes cleanly even when the logging stack or hardware
        access is already torn down.

        The LED shutoff is not repeated here: `disconnect()` performs it as
        its first step, using the same bounded acquire, so there is one
        place that darkens the channels on the way down rather than two
        that have to be kept in agreement.

        A disconnect already in flight -- the session's close, on its own
        thread when the process ended -- is waited for up to `_EXIT_WAIT_S`,
        and then nothing is left to tear down; past the bound the process
        exits without it.
        """
        if not self._disconnect_lock.acquire(timeout=self._EXIT_WAIT_S):
            try:
                logger.warning(
                    f'[SCOPE API ] _emergency_shutdown: a disconnect still in flight after '
                    f'{self._EXIT_WAIT_S:.0f} s; exiting without it'
                )
            except Exception:
                pass
            return
        try:
            self.disconnect()
        except Exception:
            # No reporter runs at exit: this line is the raise's one record.
            try:
                logger.exception(
                    '[SCOPE API ] _emergency_shutdown: the disconnect did not complete'
                )
            except Exception:
                pass
        finally:
            self._disconnect_lock.release()
        try:
            logger.info('[SCOPE API ] _emergency_shutdown complete (LEDs off, disconnected)')
        except Exception:
            pass

    @property
    def no_hardware(self) -> bool:
        """True if no part came up at bring-up (LED, motor, and camera all missing).

        Returns:
            bool: True when none of the three came up.

        Raises:
            Nothing.
        """
        return self._no_hardware

    def move_to_simulated_sample_plane(self) -> None:
        """Place the stage where the simulated sample is (not part of the L2 API surface).

        Bring-up's own step, called by the startup motion (``ScopeSession.start_startup_motion``).
        An L2 caller has no reason to reach it: on real hardware it does
        nothing, and on a simulator bring-up has already run it.

        Homing leaves Z where the board's home ends it, on a real instrument
        and on the simulator alike, and nowhere near a sample but by chance.
        On a real scope the operator then focuses; in the simulator nobody
        does, so every session began away from the specimen, where an
        autofocus sweep finds nothing worth focusing on.

        The height is not chosen here. The simulated camera declares where
        its sample nominally sits, and reading it is what keeps the two
        halves of one simulated scene agreeing about where the sample is
        rather than each holding a number. The sample's true focus is within
        a few tens of microns of it and differs each session, as an operator
        focusing by eye lands near a sample and an autofocus finds the rest.

        Placed only on a scope that has a Z axis to place, and only once Z
        has a reference position. A convenience may not be able to break
        bring-up: an absolute move on an axis that was never homed refuses
        rather than guessing, so this asks first instead of provoking that
        refusal and catching it -- catching would hide a real one.
        """
        if not self._simulated:
            return
        if not self.capabilities.has_focus:
            return
        if 'Z' in self.motion.axes_without_position:
            logger.info(
                '[SCOPE API ] Simulated sample plane not applied: Z has no reference position'
            )
            return
        # A camera that failed to construct leaves a driver that is not the
        # simulator, so the sample's height is asked for rather than assumed.
        # The nominal height, not the true focus: an operator focusing by eye
        # lands near the sample, and an autofocus finds the rest.
        focal_plane = getattr(self._camera_driver, 'get_nominal_focal_z', None)
        if focal_plane is None:
            return
        # Waited, like the home before it: move_z returns only once Z
        # has arrived, and raises if it did not. Bring-up reports the stage
        # ready, and a caller that starts a sweep against a Z still in flight
        # reads a position that is not where the sample is.
        self.motion.move_z(focal_plane())

    def are_all_connected(self) -> bool:
        """Check if LED, motion, and camera boards are all connected.

        See ``unconnected_parts``, which this asks.

        Returns:
            bool: True if all three components are connected.
        """
        return not self.unconnected_parts

    @api
    @property
    def unconnected_parts(self) -> tuple[Board, ...]:
        """The parts this scope needs that are not connected.

        No hardware is asked: each part's answer is the connection its
        driver last recorded, so it is cheap to poll.

        A scope whose model has no motor board is not asked for one: a
        manual scope is complete without it.

        Returns:
            Each of ``LED``, ``MOTOR`` and ``CAMERA`` that is not
            connected, in that order; empty when all are.

        Raises:
            Nothing.
        """
        # A read logs nothing: it is polled, and each caller that acts on a
        # missing part names it in its own refusal or ending.
        led = self.led_connected
        motion = self.motor_connected or not self.has_motor_board
        camera = self.camera_connected
        return tuple(
            part
            for part, connected in ((Board.LED, led), (Board.MOTOR, motion), (Board.CAMERA, camera))
            if not connected
        )

    ########################################################################
    # INTEGRATED SCOPE FUNCTIONS
    ########################################################################

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ILLUMINATE AND CAPTURE
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # AUTOFOCUS Functionality
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    # Legacy autofocus methods (autofocus, autofocus_iterate, focus_best) removed
    # 2026-03-31 -- superseded by AutofocusRunner. No callers remained.
