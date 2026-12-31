# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""SimulationAPI -- the faults a simulated scope presents, switched on by name.

A real board or camera fails in ways the API reads through its drivers: a
reply that does not come, a home the firmware fails, a cable pulled, a
camera that leaves the bus or refuses a write. A simulated scope presents
the same faults through the members here, so a test, the contract harness
or an integrator developing without hardware drives the production
driver path and asserts what the API answers; nothing reaches a simulated
board privately.

Each member is answered by the simulated board the scope built -- the
capability probe is the board itself -- and refused by name on a board
that cannot produce the fault, never a silent no-op. Which board answers
which member: the fault table of ``docs/guide/simulator.md``. Every published
member is on the wire too, so a REST client injects a fault as a Python
caller does; the engineering members are the tests' and the bench's,
in-process. Each injection
and take-back is a guarded write: a held control session refuses another
caller's fault.

A fault is armed for the next command, not the one in flight.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import enum
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from _lumascope.drivers.protocols import ChecksItsDrivers, DrivesFans
from _lumascope.drivers.sim_wire.port import EmulatedBoard
from _lumascope.drivers.camera import Frame
from _lumascope.drivers.sim_wire.mp.dac80508 import CHANNELS as LED_CHANNELS
from _lumascope.drivers.sim_wire.mp.fans import HILO, PWM, STOPPED
from _lumascope.drivers.simulated_camera import SensorExposure, SimulatedCamera, SimulatedStall
from _lumascope.drivers.simulated_fx2 import SimulatedFX2
from _lumascope.drivers.simulated_ledboard import SimulatedLEDBoard
from _lumascope.drivers.simulated_motorboard import SimulatedMotorBoard
from _lumascope.drivers.simulated_specimen import ImageSlide, RonchiRuling, Slide, read_pictures
from _lumascope.drivers.simulated_tmcm6110 import SimulatedTmcm6110
from _lumascope.lib.fans import Fan
from _lumascope.lib.motor_drivers import MotorDriverFault
from _lumascope.modules.activity_claim import guarded_write
from _lumascope.modules.api_surface import Admission, api, api_fields
from _lumascope.modules.channel_record import refuse_unknown_channel
from _lumascope.modules.closed_sets import refuse_unless_offered
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    HoldEndedError,
    MoveSupersededError,
)
from _lumascope.modules.finite_number import WAIT_S, refuse_unless_finite_number
from _lumascope.modules.axes import Axis
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.operation import Operation

if TYPE_CHECKING:
    from _lumascope.modules.lumascope_api._lumascope import Lumascope


# Each axis's motor driver in the simulated hardware: its chip, and the
# chip's fault that shuts down that axis's motor alone.
_DRIVER_OF_AXIS = {
    'X': ('XY', 'drv_err1'),
    'Y': ('XY', 'drv_err2'),
    'T': ('ZT', 'drv_err1'),
    'Z': ('ZT', 'drv_err2'),
}


# Each fan's name in the simulated hardware.
_FAN_IN_HARDWARE = {Fan.ON_OFF: HILO, Fan.PWM: PWM}


class HomeFault(enum.StrEnum):
    """How a home fails, as the EL-0940 firmware's simulated hardware takes it."""

    SWITCH_NEVER_TRIPS = 'switch_never_trips'
    STALL = 'stall'
    ABSENT = 'absent'


# Built from the simulated camera's own tables, which the driver acts on
# and so live below src/_lumascope/modules/: the API names the driver's words by these
# sets. Which answers a node gives stays the driver's (``answers_for``,
# ``FAILED_READS``).
CameraWriteNode = enum.StrEnum(
    'CameraWriteNode',
    [(node.upper(), node) for node in SimulatedCamera.WRITABLE_NODES],
    module=__name__,
)
CameraWriteNode.__doc__ = """A camera setting whose write a simulated fault can refuse."""
CameraWriteAnswer = enum.StrEnum(
    'CameraWriteAnswer',
    [(answer.upper(), answer) for answer in SimulatedCamera.REFUSED_WRITE_ANSWERS],
    module=__name__,
)
CameraWriteAnswer.__doc__ = """What a camera write a simulated fault refuses answers.

Attributes:
    RAISE: The write fails and nothing changes: ``'camera_rejected'`` to
        the caller.
    REMOVED: The write fails with the camera gone from the bus:
        ``'not_connected'`` to the caller; it stays removed for the session.
    NO_ANSWER: The write times out and nothing changes. It is sent once
        more, and ``'camera_no_answer'`` is the caller's when that is not
        answered either. The camera stays on the bus.
    UNREPORTED: The write is made, and what it set is not reported.
"""
CameraReadNode = enum.StrEnum(
    'CameraReadNode',
    [(node.upper(), node) for node in SimulatedCamera.FAILED_READS],
    module=__name__,
)
CameraReadNode.__doc__ = """A camera setting whose read a simulated fault can fail."""
FrameChunk = enum.StrEnum(
    'FrameChunk',
    [(chunk.upper(), chunk) for chunk in SimulatedCamera.CHUNKS],
    module=__name__,
)
FrameChunk.__doc__ = """A chunk the simulated camera's frames carry, which a fault can withhold."""
CameraReadAnswer = enum.StrEnum(
    'CameraReadAnswer',
    [(answer.upper(), answer) for answer in SimulatedCamera.FAILED_READ_ANSWERS],
    module=__name__,
)
CameraReadAnswer.__doc__ = """How a failed camera read fails."""
CameraStopAnswer = enum.StrEnum(
    'CameraStopAnswer',
    [(answer.upper(), answer) for answer in SimulatedCamera.FAILED_STOP_ANSWERS],
    module=__name__,
)
CameraStopAnswer.__doc__ = """How a refused camera stream stop fails."""


# The simulated camera defines the records it hands out and cannot import
# the marker, so the API publishes their fields here.
api_fields('after_s', 'for_s')(SimulatedStall)
api_fields(
    'frame_id',
    'started_ticks',
    'exposure_ms',
    'gain_db',
    'black_level',
    'illumination_ma',
    'light',
    'outside_light_ma',
    'x_um',
    'y_um',
    'z_um',
    'z_end_um',
    'numerical_aperture',
    'pixel_size_um',
)(SensorExposure)


@api_fields('member', 'arguments')
@dataclasses.dataclass(frozen=True)
class InjectedFault:
    """One fault injected on a simulated scope, as it was asked for.

    Attributes:
        member: The ``scope.simulation`` member that injected it.
        arguments: The arguments it was called with, by name.
    """

    member: str
    arguments: dict[str, str | int | float | bool | None]


@api_fields('model')
@dataclasses.dataclass(frozen=True)
class SimulatedModelAnswer:
    """The model a simulated motor board names as its own (``answer_model``).

    A record rather than the bare model, so that naming no model -- None --
    is an answer a caller can ask for.

    Attributes:
        model: The model the board names, or None for none.
    """

    model: str | None


@api_fields('hardware_id', 'service', 'problem_code')
@dataclasses.dataclass(frozen=True)
class SimulatedUsbBinding:
    """The driver Windows binds a USB identity of the simulated FX2 to (``bind_camera_usb_driver``).

    Attributes:
        hardware_id: ``USB\\VID_04B4&PID_8613`` (the bootloader) or
            ``USB\\VID_04B4&PID_EA17`` (the running firmware); any other is
            refused ``ArgumentRefusedError`` ``'fault_unknown'`` as the
            record is built.
        service: The driver's service, as Windows names it (``'libusbK'``);
            None for no driver. ``'WinUSB'`` stands for LumaViewPro's
            package, any other for another package's.
        problem_code: Device Manager's problem code on the device, as
            Windows gives it: 28 on no driver, 31 for a driver it could not
            load; None for a driver it started.
    """

    hardware_id: str
    service: str | None
    problem_code: int | None

    def __post_init__(self) -> None:
        from _lumascope.drivers.usb_driver_binding import DEVICE_NAMES

        if self.hardware_id not in DEVICE_NAMES:
            raise ArgumentRefusedError(
                'fault_unknown',
                argument='hardware_id',
                value=self.hardware_id,
                offered=tuple(DEVICE_NAMES),
            )


@api_fields('node', 'answer', 'count')
@dataclasses.dataclass(frozen=True)
class SimulatedCameraWriteRefusal:
    """Camera writes of one setting that a simulated camera refuses (``refuse_camera_write``).

    Attributes:
        node: The setting written.
        answer: What each refused write answers.
        count: How many writes in a row meet it, 1 or more.
    """

    node: CameraWriteNode
    answer: CameraWriteAnswer
    count: int = 1


@api_fields('node', 'answer', 'count')
@dataclasses.dataclass(frozen=True)
class SimulatedCameraReadRefusal:
    """Camera reads of one setting that a simulated camera fails (``refuse_camera_read``).

    Attributes:
        node: The setting read.
        answer: How each failed read fails.
        count: How many reads in a row meet it, 1 or more.
    """

    node: CameraReadNode
    answer: CameraReadAnswer
    count: int = 1


# A value in a unit's motorconfig.json, as its board's CONFIG answers it.
type BoardConfigValue = str | int | float | bool | list | dict | None


@api_fields(
    'model',
    'refused_camera_writes',
    'focal_spread_um',
    'file_stall',
    'camera_present',
    'slide',
    'ronchi_lines_per_mm',
    'slide_images',
    'drift',
    'camera_supports_high_conversion_gain',
    'unit_config',
    'motor_fan',
    'classic_running_lumaview_firmware',
    'unidentified_usb_devices',
    'boards_without_firmware',
)
@dataclasses.dataclass(frozen=True)
class SimulatedScope:
    """The scope a simulated session is built as, and what it shows from bring-up on.

    Handed to ``ScopeSession.create(simulate=True, simulated_scope=...)``, which
    builds the scope from it and arms each fault before bring-up, so what
    bring-up does with a fault is what a caller sees. Each part's default
    is the declared scope with no fault. A fault is refused where the
    ``scope.simulation`` member that injects it later refuses it. A field
    given a value of another type than it declares -- a string where a
    bool or a record goes -- is not built: ``ArgumentTypeRefusedError``
    ``'wrong_argument_type'``, naming the field, in the words a member's
    argument of another type is refused in.

    Attributes:
        model: The model the simulated scope is, when it is not the one the
            settings declare: a stored file that disagrees with the scope
            attached, which bring-up settles by the scope's answer. A model
            with no motor board (LS460, LS560, LS620) has nothing that
            answers, so it runs as the declared model and its motor
            controller is told not found, as on the bench; declare it in the
            settings to run it as itself. None is
            the declared model. With a ``unit_config`` it picks the LED
            board and the camera only; the motor board is the unit's.
        refused_camera_writes: Camera writes the simulated camera refuses
            from bring-up on (``refuse_camera_write``, each in turn), so
            bring-up's own writes meet them; not on the FX2. Empty refuses
            none.
        focal_spread_um: How far the simulated sample's focus may lie from
            where bring-up places the stage, drawn once per session, so
            every session needs a real autofocus; the simulated camera's
            alone. 0 puts the sample in focus there. Not a finite number of
            0 or more, the record is not built: ``ArgumentRefusedError``
            ``'not_a_number'`` or ``'fault_bound'``, naming
            ``focal_spread_um``.
        file_stall: A stall for the session's file lane, so the scope shows
            a save drive that stops answering: ``after_s`` seconds after
            bring-up the lane's worker is held for ``for_s`` seconds. None
            stalls nothing.
        camera_present: Whether the camera is on the bus at bring-up. False
            is a camera unplugged for the session: bring-up finds none, as
            it finds none on a real scope, and every camera command is
            refused ``not_connected``. On a model simulated with an FX2
            the camera is the FX2, so its LED board is missing with it.
            True is the camera there.
        slide: The slide on the stage, which the scope's camera images for
            the session: the cell specimen; a Ronchi ruling, the target the
            bench measures a camera's move count on; or a set of pictures,
            one per channel, shown in the live view as the user manual's
            figures show them.
            Either simulated camera takes it. The cell specimen is the
            default.
        ronchi_lines_per_mm: The Ronchi ruling's pitch, in lines per mm,
            given only with ``slide`` ``Slide.RONCHI``. None is the bench's
            40. A pitch the objective cannot resolve is drawn, not refused:
            its bars blur together, as on the bench. Given with the cells,
            or not a positive finite number, the record is not built:
            ``ArgumentRefusedError`` ``'fault_bound'`` or ``'not_a_number'``,
            naming ``ronchi_lines_per_mm``.
        slide_images: The folder of pictures, given only with ``slide``
            ``Slide.IMAGES``, and required with it: every file in it a
            picture (a JPG) named for its channel's key (``BF.jpg``,
            ``Ex488.jpg``); a hidden file is passed over. A lit channel
            shows its own picture filling the frame, wherever the stage
            stands and whatever the objective, at its own levels at the
            channel's shipped settings on the 20x on the simulated camera
            (the simulated FX2 shows it brighter, as it shows the cells
            brighter at the same settings); a lit channel with no
            picture shows black. The pictures are read as the record is
            built, and it is not built when the folder is not one, holds no
            picture, or holds a file that does not decode
            (``ArgumentRefusedError`` ``'fault_bound'``, naming
            ``slide_images``), or one named for no channel of the release
            (``'channel_unknown'``, naming the file).
        drift: Whether the slide drifts a pixel around a circle, a step a
            frame, so a running stream looks alive on a display. Both
            simulated cameras take it. False is a still slide, as a bench
            holds one: two frames made under the same settings at the same
            stage position are the same picture, which a measurement of
            what a change does to the frames needs. The GUI simulator asks
            for it; nothing else does.
        camera_supports_high_conversion_gain: Whether the scope's camera has a switchable
            conversion gain, as an IDS on firmware 3.95 does, so the
            window's high conversion gain control and a run in each mode
            can be tried without one; the simulated camera's alone. False
            is the standard Basler dart camera, which has none.
        unit_config: A unit's own motorconfig.json, as its board's CONFIG
            answers it, which the simulated motor firmware boots: the scope
            comes up as that unit does, under the name its board reports,
            on the axes the config marks present, with its optics, scale
            and turret positions, and the channels bring-up resolves for
            it (an OEM unit's own name has the standard optics module's,
            unless the config carries a channel list, its ``Channels``
            block). Only a
            simulated motor firmware runs it: the ``firmware`` and
            ``realistic`` simulator tiers, on a model with an EL-0940 motor
            board. With the ``simulator_firmware`` setting ``5.0`` the board
            holds the unit file made from it, as a unit moved to that
            firmware does, and its parts' figures are the board's own. None
            boots the model's own board.
        motor_fan: The ``Fan`` the simulated 5.0 motor board's unit file
            states (``{'HiLo': 'fitted' | 'none', 'PWM': 'none' | <percent>}``),
            so a unit with one fan, none, or a ``Fan`` the board cannot use
            comes up as it would on a bench: the board answers ``FAN`` from
            it and refuses it when it is not usable. Only the simulated 5.0
            motor firmware reads it: the ``firmware`` and ``realistic``
            tiers, on a model with an EL-0940 motor board, with the
            ``simulator_firmware`` setting ``5.0``. None is both of the
            board's fans fitted, the PWM fan at 100 %.
        classic_running_lumaview_firmware: Whether the simulated FX2 is
            found still running LumaView's firmware (USB ``04B4:1004``, on
            LumaView's libusbK driver), as a Classic LumaView ran last is
            until it is power-cycled; a model simulated with an FX2 alone.
            False is the FX2 at its bootloader.
        unidentified_usb_devices: How many devices whose descriptor Windows
            could not read are on the simulated bus (Device Manager's
            "Unknown USB Device", problem code 43), so the USB census meets
            them. A whole number, 0 or more; a negative one is refused
            ``ArgumentRefusedError`` ``'fault_bound'`` as the record is
            built. 0 is none.
        boards_without_firmware: The EL-0940 boards, ``LED``, ``MOTOR`` or
            both, that run their MicroPython and no firmware at bring-up,
            as a new board, a cut install or a lost ``main.py`` does: the
            scope comes up without each, its part ``no_firmware`` as on a
            bench, the LED board still offered its update; a fault aimed at
            one is refused as at a board the scope lacks. Only the
            ``firmware`` and ``realistic`` simulator tiers run a board's
            MicroPython, on a model whose board is an EL-0940, and the
            board's firmware setting is not read for it; a unit config and
            a motor fan, which only a firmware reads, are refused beside
            the motor board. Another part is refused
            ``ArgumentRefusedError`` ``'fault_bound'`` as the record is
            built. Empty is every board running its firmware.
    """

    model: str | None = None
    # Engineering, not published, as the members that inject each later
    # are: the tests' and the launch flags'.
    # The model the simulated motor board names as its own at bring-up,
    # whatever it was built as (``answer_model``), until the scope's faults
    # are cleared; the fast motor board's alone. None arms no answer.
    model_answer: SimulatedModelAnswer | None = None
    # How many of the camera's stream starts it refuses from bring-up on
    # (``refuse_stream_start``), so bring-up's own start is refused. 0
    # refuses none.
    refused_stream_starts: int = 0
    refused_camera_writes: tuple[SimulatedCameraWriteRefusal, ...] = ()
    # Camera reads the simulated camera fails from bring-up on
    # (``refuse_camera_read``, each in turn), so bring-up's own reads meet
    # them; not on the FX2. Empty fails none.
    refused_camera_reads: tuple[SimulatedCameraReadRefusal, ...] = ()
    # A stall for the simulated camera's stream, so the scope shows a
    # stream that stops delivering: the camera stays connected and
    # grabbing and no frame arrives, what a real camera's link or grab loop
    # can fall into without the device being removed. The simulated
    # camera's alone. None stalls nothing.
    camera_stall: SimulatedStall | None = None
    focal_spread_um: float = 0.0
    file_stall: SimulatedStall | None = None
    camera_present: bool = True
    slide: Slide = Slide.CELLS
    camera_supports_high_conversion_gain: bool = False
    unit_config: Mapping[str, BoardConfigValue] | None = None
    motor_fan: Mapping[str, BoardConfigValue] | None = None
    ronchi_lines_per_mm: float | None = None
    slide_images: str | None = None
    drift: bool = False
    # Engineering, not published: the drivers Windows has the simulated
    # FX2's USB identities on at bring-up (``bind_camera_usb_driver``), so
    # bring-up meets a Classic on no driver, on another package, or on
    # LumaViewPro's and not started; a model simulated with an FX2 alone.
    # Empty is LumaViewPro's driver, started, on both.
    camera_usb_bindings: tuple[SimulatedUsbBinding, ...] = ()
    classic_running_lumaview_firmware: bool = False
    # Engineering, not published: whether another program holds the simulated
    # FX2, found running its firmware, so its open is refused as macOS
    # refuses it; a model simulated with an FX2 alone. False is an FX2
    # nothing holds.
    classic_held_by_another_program: bool = False
    unidentified_usb_devices: int = 0
    boards_without_firmware: frozenset[Board] = frozenset()
    # Engineering, not published: the LED board's channels, 0 to 7, with no
    # LED on them, as a test stand wired to a few has. The board drives such a
    # channel and its ADC reads no current from it. An EL-0940 LED board's on
    # the ``firmware`` and ``realistic`` tiers alone. Empty is an LED on each.
    empty_led_channels: tuple[int, ...] = ()

    @property
    def slide_on_stage(self) -> Slide | RonchiRuling | ImageSlide:
        """The one value the simulated cameras image: the cells, the ruling at its pitch, or the pictures."""
        if self.slide == Slide.RONCHI and self.ronchi_lines_per_mm is not None:
            return RonchiRuling(self.ronchi_lines_per_mm)
        if self.slide == Slide.IMAGES:
            return ImageSlide(self.slide_images)
        return self.slide

    def __post_init__(self) -> None:
        # Imported here: the door's checks resolve annotations over every
        # module, which are not all loaded while this one is.
        from _lumascope.modules.api_arguments import refuse_fields_of_another_type

        # Every field first, so each check below compares a value of its type.
        refuse_fields_of_another_type(self)
        # An infinite spread draws a NaN focus, and a NaN spread is one; judged
        # a number first, so the comparison below is one.
        refuse_unless_finite_number(self.focal_spread_um, 'focal_spread_um')
        SimulationAPI._bound(
            'focal_spread_um',
            self.focal_spread_um,
            'a distance, 0 or more',
            self.focal_spread_um >= 0,
        )
        SimulationAPI._bound(
            'unidentified_usb_devices',
            self.unidentified_usb_devices,
            'a whole number of devices, 0 or more',
            self.unidentified_usb_devices >= 0,
        )
        if not self.boards_without_firmware <= {Board.LED, Board.MOTOR}:
            raise ArgumentRefusedError(
                'fault_bound',
                argument='boards_without_firmware',
                value=self.boards_without_firmware,
                takes='the LED board, the motor board or both',
            )
        if not set(self.empty_led_channels) <= set(range(LED_CHANNELS)):
            raise ArgumentRefusedError(
                'fault_bound',
                argument='empty_led_channels',
                value=self.empty_led_channels,
                takes=f'channels from 0 to {LED_CHANNELS - 1}',
            )
        if self.ronchi_lines_per_mm is not None:
            # No member's argument check stands before a record's build, so
            # a pitch that is not a number is refused before it is compared.
            refuse_unless_finite_number(self.ronchi_lines_per_mm, 'ronchi_lines_per_mm')
            SimulationAPI._bound(
                'ronchi_lines_per_mm',
                self.ronchi_lines_per_mm,
                'a pitch above 0, given with slide Slide.RONCHI',
                self.slide == Slide.RONCHI and self.ronchi_lines_per_mm > 0,
            )
        if self.slide == Slide.IMAGES or self.slide_images is not None:
            self._judge_pictures()

    def _judge_pictures(self) -> None:
        """Refuse an image slide whose folder the cameras could not show, as the record is built."""

        def refuse(value: object, words: str) -> ArgumentRefusedError:
            return ArgumentRefusedError(
                'fault_bound', argument='slide_images', value=value, takes=words
            )

        if self.slide != Slide.IMAGES:
            raise refuse(self.slide_images, 'given only with slide Slide.IMAGES')
        if not isinstance(self.slide_images, str):
            raise refuse(self.slide_images, 'a folder of pictures, one per channel')
        found = read_pictures(self.slide_images)
        if found is None:
            raise refuse(self.slide_images, 'a folder that exists')
        if not found:
            raise refuse(self.slide_images, 'a folder holding a picture for at least one channel')
        for name, picture in found.items():
            refuse_unknown_channel(name, argument=f'slide_images picture {name!r}')
            if picture is None:
                raise refuse(f'{self.slide_images}/{name}', 'a picture that decodes')


# A real scope's member refuses ``needs_simulated_scope`` before any claim is
# asked, so a held session never answers for a fault the scope cannot have.
_guarded_write = guarded_write(
    lambda simulation: simulation._scope._activity_claim if simulation._scope._simulated else None
)


def _family(board: object) -> str:
    """The simulated board ``board`` is, in words, for a refusal."""
    if isinstance(board, SimulatedMotorBoard):
        return 'the fast simulated motor board'
    if isinstance(board, SimulatedLEDBoard):
        return 'the fast simulated LED board'
    if isinstance(board, EmulatedBoard):
        return f'the simulated EL-0940 board {board.label}'
    if isinstance(board, SimulatedTmcm6110):
        return 'the simulated TMCM-6110'
    if isinstance(board, SimulatedFX2):
        return 'the simulated FX2'
    return 'the simulated camera'


class SimulationAPI:
    """Fault injection on a simulated scope; every member refuses on a real one.

    Holds the simulated boards the scope built, which are the drivers
    themselves on the fast tier, the boards behind the production drivers
    on the firmware tiers, and the devices behind them on a Classic model.

    The simulator's own surface, outside the freeze: its members may
    change in any 4.x release, and it carries no version of its own, since
    it ships with the release.
    """

    def __init__(
        self,
        scope: Lumascope,
        *,
        motor: object | None = None,
        led: object | None = None,
        camera: SimulatedCamera | SimulatedFX2 | None = None,
    ) -> None:
        self._scope = scope
        self._boards = {
            name: board
            for name, board in ((Board.MOTOR, motor), (Board.LED, led))
            if board is not None
        }
        self._camera = camera
        # What is injected, oldest first, each beside what takes it back.
        self._injected: list[tuple[InjectedFault, Callable[[], None]]] = []

    # --- refusals ---

    def _refuse_unless_simulated(self, member: str) -> None:
        if not self._scope._simulated:
            raise ArgumentRefusedError('needs_simulated_scope', argument=member, value=None)

    def _board(self, member: str, board: Board) -> object:
        """The simulated board named ``board``, on a simulated scope.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'`` on a real
                scope; ``'fault_unknown'`` for a name that is not one of
                the boards this scope has.
        """
        self._refuse_unless_simulated(member)
        if board not in self._boards:
            raise self._absent(board)
        return self._boards[board]

    def _camera_board(self, member: str) -> SimulatedCamera | SimulatedFX2:
        """The simulated camera, on a simulated scope whose camera came up.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'`` on a real
                scope; ``'fault_unknown'`` when its camera did not come
                up, refused as a board it lacks.
        """
        self._refuse_unless_simulated(member)
        if self._camera is None:
            raise self._absent(Board.CAMERA)
        return self._camera

    def _absent(self, board: Board) -> ArgumentRefusedError:
        """The refusal of a fault on ``board``, a board this scope lacks: the boards it has are offered."""
        return ArgumentRefusedError(
            'fault_unknown', argument='board', value=board, offered=tuple(self._boards)
        )

    @staticmethod
    def _not_injectable(member: str, board: object) -> ArgumentRefusedError:
        return ArgumentRefusedError(
            'not_injectable_on_board', argument=member, value=None, board=_family(board)
        )

    @staticmethod
    def _bound(argument: str, value: object, words: str, holds: bool) -> None:
        refuse_unless_finite_number(value, argument)
        if not holds:
            raise ArgumentRefusedError('fault_bound', argument=argument, value=value, takes=words)

    def _record(self, member: str, undo: Callable[[], None], **arguments: object) -> None:
        self._injected.append((InjectedFault(member, arguments), undo))

    # --- the boards' replies and links ---

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def drop_replies(self, board: Board, count: int | None = 1, command: str | None = None) -> None:
        """Each of the board's next ``count`` commands loses its first reply line.

        The motor board answers a command in one line, so the command gets
        no reply. The firmware LED board echoes a command before it answers,
        so the line lost is the echo: the answer still arrives and the
        command succeeds.

        Args:
            board: ``MOTOR`` or ``LED``, a board this scope has.
            count: How many replies go missing, 1 or more; None for every
                one until ``clear``, as a register the board stops reporting
                is missing from every poll. Taken by the fast motor board
                only: a firmware board's link drops a counted few.
            command: Only commands with this first word, such as
                ``'ACTUAL_RZ'`` or ``'STOP'``; any command when None. Taken
                by the fast motor board only: a firmware board's link loses
                whichever reply comes next.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'not_offered'``, ``board`` is not a ``Board``;
                ``'fault_unknown'`` for a board this scope lacks;
                ``'fault_bound'`` for a count below 1;
                ``'argument_not_on_board'`` for a count of None on a
                firmware board;
                ``'not_injectable_on_board'`` on the fast LED board, which
                has no link to drop a reply on, and on a Classic model's
                boards; ``'argument_not_on_board'``
                for a command on a firmware board.
        """
        target = self._board('drop_replies', board)
        if count is not None:
            self._bound('count', count, 'a number of replies, 1 or more', count >= 1)
        if isinstance(target, SimulatedMotorBoard):
            target.drop_replies(command, count)
            self._record(
                'drop_replies',
                lambda: target.stop_dropping(command),
                board=board,
                count=count,
                command=command,
            )
            return
        if isinstance(target, EmulatedBoard):
            if command is not None:
                raise ArgumentRefusedError(
                    'argument_not_on_board',
                    argument='command',
                    value=command,
                    board=_family(target),
                    takes='no command: its link drops the next reply, whatever its command',
                )
            if count is None:
                raise ArgumentRefusedError(
                    'argument_not_on_board',
                    argument='count',
                    value=count,
                    board=_family(target),
                    takes='a count of 1 or more: its link drops a counted few replies; '
                    'a board that answers nothing is unplug',
                )
            target.drop_next_reply(count)
            self._record(
                'drop_replies', target.disarm_reply, board=board, count=count, command=None
            )
            return
        raise self._not_injectable('drop_replies', target)

    @api(in_process=True, engineering=True, admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def delay_reply(self, board: Board, delay_s: float) -> None:
        """The board's next reply comes ``delay_s`` seconds late.

        A reply later than the driver waits for is no reply to it: the
        board did what it was told, and the host was not told so.

        Args:
            board: ``MOTOR`` or ``LED``, a board this scope has.
            delay_s: How late the reply comes, in seconds, above 0.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'not_offered'``, ``board`` is not a ``Board``;
                ``'fault_unknown'`` for a board this scope lacks;
                ``'not_a_number'`` or ``'fault_bound'`` for a delay not
                above 0 or past 30 days, the longest wait every host can
                hold; ``'not_injectable_on_board'`` on every board but
                a firmware board, the only one with a link to delay.
        """
        target = self._board('delay_reply', board)
        self._bound(
            'delay_s', delay_s, 'a delay above 0 s, at most 30 days', 0 < delay_s <= WAIT_S[1]
        )
        if not isinstance(target, EmulatedBoard):
            raise self._not_injectable('delay_reply', target)
        target.delay_next_reply(float(delay_s))
        self._record('delay_reply', target.disarm_reply, board=board, delay_s=delay_s)

    @api(in_process=True, engineering=True, admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def silence(self, board: Board) -> None:
        """The board answers no command from now on, until ``unsilence``.

        Args:
            board: ``MOTOR`` or ``LED``, a board this scope has.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'not_offered'``, ``board`` is not a ``Board``;
                ``'fault_unknown'``; ``'not_injectable_on_board'`` on the
                fast LED board and a firmware board, whose silence is
                ``unplug``.
        """
        target = self._board('silence', board)
        if isinstance(target, SimulatedMotorBoard):
            target.drop_replies(None, None)
            undo = lambda: target.stop_dropping(None)
        elif isinstance(target, SimulatedTmcm6110):
            target.silent = True
            undo = lambda: setattr(target, 'silent', False)
        elif isinstance(target, SimulatedFX2):
            target.transport.go_silent()
            undo = _does_not_resume
        else:
            raise self._not_injectable('silence', target)
        self._record('silence', undo, board=board)

    @api(in_process=True, engineering=True, admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def unsilence(self, board: Board) -> None:
        """The board answers again after ``silence``.

        Args:
            board: ``MOTOR`` or ``LED``, a board this scope has.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'not_offered'``, ``board`` is not a ``Board``;
                ``'fault_unknown'``; ``'not_injectable_on_board'`` where
                ``silence`` is, and on the FX2, whose stream does not
                resume.
        """
        target = self._board('unsilence', board)
        if isinstance(target, SimulatedMotorBoard):
            target.stop_dropping(None)
        elif isinstance(target, SimulatedTmcm6110):
            target.silent = False
        else:
            raise self._not_injectable('unsilence', target)

    @api(in_process=True, engineering=True, admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def unplug(self, board: Board) -> None:
        """The board's cable is pulled: its port fails from the next command.

        Args:
            board: ``MOTOR`` or ``LED``, a board this scope has.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'not_offered'``, ``board`` is not a ``Board``;
                ``'fault_unknown'``; ``'not_injectable_on_board'`` on the
                fast LED board, which has no link to lose.
        """
        target = self._board('unplug', board)
        if isinstance(target, (SimulatedMotorBoard, EmulatedBoard)):
            target.unplug()
            undo = target.replug
        elif isinstance(target, SimulatedTmcm6110):
            target.plugged = False
            undo = lambda: setattr(target, 'plugged', True)
        elif isinstance(target, SimulatedFX2):
            target.transport.unplug()
            undo = _does_not_resume
        else:
            raise self._not_injectable('unplug', target)
        self._record('unplug', undo, board=board)

    @api(in_process=True, engineering=True, admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def replug(self, board: Board) -> None:
        """The board's cable goes back in.

        A board that found its cable pulled stays disconnected for the rest
        of the session, as a real one does: nothing reconnects a part during
        a session. A running scope's board finds it at once: a move after an
        ``unplug`` is ``'board_lost'`` with or without a ``replug`` between,
        and every command after that ``'not_connected'``.

        Args:
            board: ``MOTOR`` or ``LED``, a board this scope has.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'not_offered'``, ``board`` is not a ``Board``;
                ``'fault_unknown'``; ``'not_injectable_on_board'`` where
                ``unplug`` is, and on the FX2, which re-enumerates on its
                own.
        """
        target = self._board('replug', board)
        if isinstance(target, (SimulatedMotorBoard, EmulatedBoard)):
            target.replug()
        elif isinstance(target, SimulatedTmcm6110):
            target.plugged = True
        else:
            raise self._not_injectable('replug', target)

    @api(in_process=True, engineering=True, admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def reboot(self, board: Board, booting_for_s: float = 0.0) -> None:
        """The board's firmware restarts and forgets everything it knew.

        Its port fails at once, as USB re-enumerates, and the board is found
        again once it has booted.

        Args:
            board: ``MOTOR`` or ``LED``, a board this scope has.
            booting_for_s: How long the board takes to boot before it is
                found again, in seconds, from 0 to 30 days.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'not_offered'``, ``board`` is not a ``Board``;
                ``'fault_unknown'``; ``'not_a_number'`` or ``'fault_bound'``
                for a negative boot or one past 30 days;
                ``'not_injectable_on_board'`` on every
                board but a firmware board, the only one with firmware to
                restart.
        """
        target = self._board('reboot', board)
        self._bound(
            'booting_for_s',
            booting_for_s,
            '0 s to 30 days',
            WAIT_S[0] <= booting_for_s <= WAIT_S[1],
        )
        if not isinstance(target, EmulatedBoard):
            raise self._not_injectable('reboot', target)
        target.reboot(booting_for_s)
        self._record('reboot', _over, board=board, booting_for_s=booting_for_s)

    # --- the stage ---

    @api(in_process=True, engineering=True, admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def fail_home(self, axis: Axis, how: HomeFault) -> None:
        """``axis``'s home fails in the simulated hardware, until ``clear``.

        Args:
            axis: The axis whose home fails.
            how: ``'switch_never_trips'`` (its home switch never closes),
                ``'stall'`` (the motor stalls) or ``'absent'`` (no motor).

        Raises:
            ArgumentRefusedError: ``'not_offered'`` for ``axis`` or ``how``;
                ``'needs_simulated_scope'``; ``'fault_unknown'`` for a
                scope with no motor board; ``'not_injectable_on_board'`` on
                the fast motor board, which runs no firmware to fail a home;
                ``'argument_not_on_board'`` for a ``how`` the TMCM-6110
                cannot show (it has ``how='switch_never_trips'``).
        """
        self._refuse_unless_simulated('fail_home')
        target = self._board('fail_home', Board.MOTOR)
        if isinstance(target, EmulatedBoard):
            target.inject(axis, how)
            undo = lambda: target.clear(axis, how)
        elif isinstance(target, SimulatedTmcm6110):
            if how != HomeFault.SWITCH_NEVER_TRIPS:
                raise ArgumentRefusedError(
                    'argument_not_on_board',
                    argument='how',
                    value=how,
                    board=_family(target),
                    takes=f"'{HomeFault.SWITCH_NEVER_TRIPS}' only: its home fails by its switch",
                )
            target.break_right_switch(axis)
            undo = lambda: target.break_right_switch(axis, broken=False)
        else:
            raise self._not_injectable('fail_home', target)
        self._record('fail_home', undo, axis=axis, how=how)

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def fail_motor_driver(self, axis: Axis, fault: MotorDriverFault) -> None:
        """``axis``'s motor driver fails in the simulated hardware, until ``clear``.

        The board finds it when it next checks its motor drivers. The fault
        shows in what the driver chip states, and the motor still turns.

        Args:
            axis: The axis whose driver fails.
            fault: What fails. ``'no_answer'`` and ``'uv_cp'`` are the whole
                chip's, so the other axis it drives fails too: X with Y, Z
                with T.

        Raises:
            ArgumentRefusedError: ``'not_offered'`` for ``axis`` or
                ``fault``; ``'needs_simulated_scope'``; ``'fault_unknown'``
                for a scope with no motor board;
                ``'not_injectable_on_board'`` on every board but one on the
                5.0 firmware, the only one that checks its motor drivers.
        """
        self._refuse_unless_simulated('fail_motor_driver')
        target = self._board('fail_motor_driver', Board.MOTOR)
        if not (
            isinstance(target, EmulatedBoard)
            and isinstance(self._scope._motion_driver, ChecksItsDrivers)
        ):
            raise self._not_injectable('fail_motor_driver', target)
        chip, shut_down = _DRIVER_OF_AXIS[axis]
        chip_fault = shut_down if fault == MotorDriverFault.DRV_ERR else fault.value
        target.inject(chip, chip_fault)
        self._record(
            'fail_motor_driver', lambda: target.clear(chip, chip_fault), axis=axis, fault=fault
        )

    @api(in_process=True, engineering=True, admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def stop_fan(self, fan: Fan) -> None:
        """``fan`` no longer turns in the simulated hardware, until ``clear``.

        The board goes on driving it, and its tachometer counts nothing from
        it: a fan unplugged, jammed or dead.

        Args:
            fan: The fan that stops.

        Raises:
            ArgumentRefusedError: ``'not_offered'`` for ``fan``;
                ``'needs_simulated_scope'``; ``'fault_unknown'`` for a scope
                with no motor board; ``'not_injectable_on_board'`` on every
                board but one on the 5.0 firmware, the only one that states
                its fans.
        """
        self._refuse_unless_simulated('stop_fan')
        target = self._board('stop_fan', Board.MOTOR)
        if not (
            isinstance(target, EmulatedBoard) and isinstance(self._scope._motion_driver, DrivesFans)
        ):
            raise self._not_injectable('stop_fan', target)
        in_hardware = _FAN_IN_HARDWARE[fan]
        target.inject(in_hardware, STOPPED)
        self._record('stop_fan', lambda: target.clear(in_hardware, STOPPED), fan=fan)

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def start_hold_axis(self, axis: Axis, at_fraction: float = 0.5) -> Operation[None]:
        """Start a fault on ``axis``: its next move halts part of the way and never arrives, until ``clear``; returns at once with its ``Operation``, whose ``result()`` waits for the halt.

        A stop, a home or a new target on the axis ends the move it holds,
        and with it the hold, as on a real stage.

        Args:
            axis: The axis whose next move is held.
            at_fraction: How far along the move, from where it starts to
                its target, it halts; above 0 and below 1.

        Returns:
            An operation done once the move has halted at the hold, for a
            caller acting on a move while it travels: waited on, it says
            the move is held part way, where a wait timed by the clock
            would guess; over REST it is a job. Its ``result()`` raises ``HoldEndedError``
            when the hold ended before the move reached it, or
            ``MoveSupersededError`` when a new target ended the held move. It has no stop:
            ``clear`` releases the move, which then travels the rest.

        Raises:
            ArgumentRefusedError: ``'not_offered'`` for ``axis``;
                ``'needs_simulated_scope'``; ``'not_a_number'`` or ``'fault_bound'``
                for a fraction outside 0 to 1; ``'fault_unknown'`` for a
                scope with no motor board; ``'not_injectable_on_board'``
                on every board but the fast motor board: the firmware's
                axis reaches its target whatever is injected, and the
                TMCM-6110's arrives too.
            HoldEndedError: ``'stopped'``, ``'homed'`` or ``'released'``,
                the hold ended before the move reached it; the operation
                raises it, never the call.
            MoveSupersededError: ``'superseded'``, a new target on the axis
                ended the held move; the operation raises it, never the call.
        """
        self._refuse_unless_simulated('start_hold_axis')
        self._bound('at_fraction', at_fraction, 'above 0 and below 1', 0 < at_fraction < 1)
        target = self._board('start_hold_axis', Board.MOTOR)
        if not isinstance(target, SimulatedMotorBoard):
            raise self._not_injectable('start_hold_axis', target)
        halted: Operation[None] = Operation()

        def ended(how: str | None) -> None:
            if how is None:
                concurrent.futures.Future.set_result(halted, None)
            elif how == 'superseded':
                # A new target ended the held move: the same fact as any
                # move a later command ended, and as quiet.
                concurrent.futures.Future.set_exception(halted, MoveSupersededError(axis, how))
            else:
                concurrent.futures.Future.set_exception(halted, HoldEndedError(axis, how))

        hold = target.hold_travel(axis, at_fraction, on_end=ended)
        self._record('start_hold_axis', hold.release, axis=axis, at_fraction=at_fraction)
        return halted

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def interlock(self, lid_open: bool | None = None, powered: bool | None = None) -> None:
        """The stage's interlock inputs read as given, until ``clear``.

        ``clear`` reads the lid closed and the stage powered again.

        Args:
            lid_open: Whether the lid input reads open; None leaves it as it
                is.
            powered: Whether the stage's power input reads powered; None
                leaves it as it is.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'fault_unknown'`` for a scope with no motor board;
                ``'not_injectable_on_board'`` on every board but the
                TMCM-6110, the only one with interlock inputs.
        """
        target = self._board('interlock', Board.MOTOR)
        if not isinstance(target, SimulatedTmcm6110):
            raise self._not_injectable('interlock', target)
        if lid_open is not None:
            target.lid_open = lid_open
        if powered is not None:
            target.powered = powered

        def undo() -> None:
            target.lid_open = False
            target.powered = True

        self._record('interlock', undo, lid_open=lid_open, powered=powered)

    @api(in_process=True, engineering=True, admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def answer_model(self, model: str | None) -> None:
        """The motor board names ``model`` as its own, until ``clear``.

        Its axes stay the ones it was built with, as a board whose firmware
        names a model its motors are not: ``diagnostics.motor_info``
        reports the answer, and bring-up reads it to decide the scope's
        model.

        Args:
            model: The model name the board's info answers with; None
                names none.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'fault_unknown'`` for a scope with no motor board;
                ``'not_injectable_on_board'`` on every board but the fast
                motor board: the firmware boards and the TMCM-6110 answer
                with the model they were built as.
        """
        target = self._board('answer_model', Board.MOTOR)
        if not isinstance(target, SimulatedMotorBoard):
            raise self._not_injectable('answer_model', target)
        self._record('answer_model', target.report_model(model), model=model)

    # --- the camera ---

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def remove_camera(self) -> None:
        """The camera leaves the bus, as a real one does when removed.

        It stays removed for the session: ``clear`` does not bring it back,
        as nothing brings back a removed real camera but a new session.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'fault_unknown'`` on a scope whose camera did not come up.
        """
        target = self._camera_board('remove_camera')
        if isinstance(target, SimulatedFX2):
            target.transport.unplug()
        else:
            target.leave_bus()
        self._record('remove_camera', _does_not_resume)

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def refuse_camera_write(
        self, node: CameraWriteNode, answer: CameraWriteAnswer, count: int = 1
    ) -> None:
        """The camera's next ``count`` writes of ``node`` answer ``answer``.

        Args:
            node: The setting written: ``'gain'``, ``'exposure'``,
                ``'auto_exposure'``, ``'frame_size'``, ``'binning'``,
                ``'pixel_format'``, ``'black_level'``, ``'auto_gain'``,
                or ``'auto_gain_once'``.
            answer: What the node write answers: ``'raise'`` (the
                driver's failed node write, ``CameraSettingFailedError``
                ``'camera_rejected'`` to the caller); ``'removed'`` (the
                camera gone from the bus during the write,
                ``'not_connected'`` to the caller; it stays removed for the
                session, as after ``remove_camera``); ``'no_answer'`` (the
                write timed out, and the camera stays on the bus;
                ``'camera_no_answer'`` once the write sent again is not
                answered either). Each moves nothing. Or
                ``'unreported'``: the write is made and answers nothing, as
                a driver's whose read-back failed after the write took (not
                for ``'frame_size'``, whose write answers the window it
                delivers).
            count: How many writes in a row meet it, 1 or more: the API
                sends a write the camera did not answer once more, so a
                second unanswered write takes 2.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'not_offered'`` for a node, or an answer that node's
                write does not give, offering those it gives;
                ``'fault_bound'`` for a count below 1;
                ``'not_injectable_on_board'`` on the FX2 camera.
        """
        target = self._camera_board('refuse_camera_write')
        if not isinstance(target, SimulatedCamera):
            raise self._not_injectable('refuse_camera_write', target)
        refuse_unless_offered(
            CameraWriteAnswer,
            answer,
            'answer',
            within=[CameraWriteAnswer(a) for a in SimulatedCamera.answers_for(node)],
        )
        self._bound('count', count, 'a number of writes, 1 or more', count >= 1)
        target.refuse_write(node, answer, count)
        self._record(
            'refuse_camera_write',
            lambda: target.allow_write(node),
            node=node,
            answer=answer,
            count=count,
        )

    @api(in_process=True, engineering=True, admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def refuse_camera_read(
        self, node: CameraReadNode, answer: CameraReadAnswer, count: int = 1
    ) -> None:
        """The camera's next ``count`` reads of ``node`` fail as the real
        driver that reads the node fails (``SimulatedCamera.FAILED_READS``):
        each raises ``CameraReadFailedError``.

        The minimum exposure's is the range read the camera API makes after
        each readout change (``camera.setting_limits``), offered so a failed
        range read is proven without a body. A real driver fails the pixel-format read only before its
        first good read after a connect, since it keeps the format it read.

        Args:
            node: The setting read: ``'gain'``, ``'exposure'``,
                ``'frame_size'`` (the window the camera acquires),
                ``'frame_grid'`` (the windows it can acquire, which a frame
                size write reads first), ``'binning'``, ``'pixel_format'``,
                ``'pixel_formats'`` (the formats offered, which a pixel
                format write reads first), ``'black_level'``,
                ``'black_level_range'`` (the range ``set_black_level``
                accepts), ``'frame_rate'``, ``'minimum_exposure'``
                (the exposure floor, read into ``camera.setting_limits``),
                ``'auto_gain'``,
                ``'auto_exposure'`` or ``'grabbing'`` (whether the camera is
                acquiring, which every write's config guard reads first).
            answer: ``'failed'``, the read raises; or ``'removed'``, the
                same raise with the camera gone from the bus during the
                read (it stays removed for the session, as after
                ``remove_camera``).
            count: How many reads in a row meet it, 1 or more.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'not_offered'`` for a node or an answer;
                ``'fault_bound'`` for a count below 1;
                ``'not_injectable_on_board'`` on the FX2 camera.
        """
        target = self._camera_board('refuse_camera_read')
        if not isinstance(target, SimulatedCamera):
            raise self._not_injectable('refuse_camera_read', target)
        self._bound('count', count, 'a number of reads, 1 or more', count >= 1)
        target.refuse_read(node, answer, count)
        self._record(
            'refuse_camera_read',
            lambda: target.allow_read(node),
            node=node,
            answer=answer,
            count=count,
        )

    @api(in_process=True, engineering=True, admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def stall_stream(self, after_s: float, for_s: float) -> None:
        """The camera's stream delivers no frame for a while, staying connected and grabbing.

        Args:
            after_s: How long from now the stall starts, in seconds, 0 or
                more.
            for_s: How long the stall lasts, in seconds, more than 0.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'not_a_number'`` or ``'fault_bound'`` for a negative start
                or a stall of no length; ``'not_injectable_on_board'`` on
                the FX2, whose stream does not resume (``silence('led')``
                stops it).
        """
        target = self._camera_board('stall_stream')
        self._bound('after_s', after_s, '0 s or more', after_s >= 0)
        self._bound('for_s', for_s, 'more than 0 s', for_s > 0)
        if not isinstance(target, SimulatedCamera):
            raise self._not_injectable('stall_stream', target)
        target.hold_frames(SimulatedStall(after_s, for_s))
        self._record('stall_stream', target.release_frames, after_s=after_s, for_s=for_s)

    @api(in_process=True, engineering=True, admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def delay_delivery(self, frames: int) -> None:
        """The camera's frames are stored ``frames`` behind their hand-over
        from now on, as through a driver queue that has fallen behind.

        Each frame is numbered and timed when the driver has it, and stored
        once ``frames`` more have been handed over after it, so a frame
        handed over before a change can be stored well after it and is still
        placed before it. The backlog builds over the next ``frames``
        frames, in which none is stored; the first frame stored after this
        call says it stands. ``clear`` takes it back and the held frames
        are stored at once.

        Args:
            frames: How many frames behind its hand-over each frame is
                stored, 1 or more.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'not_a_number'`` or ``'fault_bound'`` for fewer than 1
                frame; ``'not_injectable_on_board'`` on the FX2, whose
                frames come over its own link.
        """
        target = self._camera_board('delay_delivery')
        self._bound('frames', frames, 'a number of frames, 1 or more', frames >= 1)
        if not isinstance(target, SimulatedCamera):
            raise self._not_injectable('delay_delivery', target)
        target.delay_delivery(int(frames))
        self._record('delay_delivery', lambda: target.delay_delivery(0), frames=frames)

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def light_outside(self, illumination_ma: float) -> None:
        """The sample is lit from outside the scope from now on, and the
        scope records no change.

        As an illuminator LVP does not drive, such as another program's
        shutter: exposures starting from now are lit by it as well as by
        the LEDs, as the simulated camera's reference LED lit at
        ``illumination_ma`` would light them, while the LED state and frame
        validity record nothing. ``clear`` puts it out.

        Args:
            illumination_ma: The light, as the reference LED's current that
                makes it, more than 0 mA.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'fault_unknown'`` on a scope whose camera did not come up;
                ``'not_a_number'`` or ``'fault_bound'`` for 0 mA or less;
                ``'not_injectable_on_board'`` on the FX2, whose sample is
                lit by its own LED board alone.
        """
        target = self._camera_board('light_outside')
        self._bound('illumination_ma', illumination_ma, 'more than 0 mA', illumination_ma > 0)
        if not isinstance(target, SimulatedCamera):
            raise self._not_injectable('light_outside', target)
        target.set_outside_light(float(illumination_ma))
        self._record(
            'light_outside', lambda: target.set_outside_light(0.0), illumination_ma=illumination_ma
        )

    @api(in_process=True, engineering=True, admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def withhold_chunk(self, chunk: FrameChunk, frames: int) -> None:
        """The camera's next ``frames`` frames arrive without their ``chunk``.

        As a Basler frame arrives whose chunk the driver could not read:
        the frame is delivered, and only that one fact of it is missing.
        ``clear`` takes back what no frame has met yet.

        Args:
            chunk: The chunk withheld.
            frames: How many frames lose it, 1 or more.

        Raises:
            ArgumentRefusedError: ``'not_offered'`` for ``chunk``;
                ``'needs_simulated_scope'``; ``'not_a_number'`` or
                ``'fault_bound'`` for fewer than 1 frame;
                ``'not_injectable_on_board'`` on the FX2, whose frames
                carry no chunks.
        """
        target = self._camera_board('withhold_chunk')
        self._bound('frames', frames, 'a number of frames, 1 or more', frames >= 1)
        if not isinstance(target, SimulatedCamera):
            raise self._not_injectable('withhold_chunk', target)
        target.withhold_chunk(chunk, int(frames))
        self._record(
            'withhold_chunk', lambda: target.withhold_chunk(chunk, 0), chunk=chunk, frames=frames
        )

    @api(in_process=True, engineering=True, admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def refuse_stream_start(self, count: int = 1) -> None:
        """The camera refuses its next ``count`` stream starts and stays on the bus.

        A start the camera refuses raises ``CameraStreamStartFailedError`` to
        whoever started the stream, and the camera is left connected and not
        streaming; the restart after a configuration write that is refused
        is told once by the stream check, the write itself unrefused.

        Args:
            count: How many stream starts in a row are refused, 1 or more.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'not_a_number'`` or ``'fault_bound'`` for fewer than 1
                start.
        """
        target = self._camera_board('refuse_stream_start')
        self._bound('count', count, 'a number of starts, 1 or more', count >= 1)
        if isinstance(target, SimulatedFX2):
            target.transport.refuse_start(int(count))
            self._record('refuse_stream_start', target.transport.allow_start, count=count)
            return
        target.refuse_start(int(count))
        self._record('refuse_stream_start', target.allow_start, count=count)

    @api(in_process=True, engineering=True, admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def refuse_stream_stop(self, count: int = 1, answer: CameraStopAnswer = 'failed') -> None:
        """The camera refuses its next ``count`` stream stops.

        A stop the camera refuses raises ``CameraStreamStopFailedError`` to
        whoever stopped the stream, a caller's or a frame-size, binning or
        pixel-format change's, after the frames have stopped reaching
        LumaViewPro; the grab is not wanted, as after any stop, so the
        stream check does not tell the same failure again as a stall.

        Args:
            count: How many stream stops in a row are refused, 1 or more.
            answer: ``'failed'``, the camera staying on the bus; or
                ``'removed'``, the camera gone from the bus during the stop
                (it stays removed for the session, as after
                ``remove_camera``). On the FX2 a stop that finds its camera
                gone is satisfied and told as the removal, as on a Classic.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'fault_unknown'`` with no camera; ``'not_offered'`` for
                an answer; ``'not_a_number'`` or ``'fault_bound'`` for
                fewer than 1 stop.
        """
        target = self._camera_board('refuse_stream_stop')
        self._bound('count', count, 'a number of stops, 1 or more', count >= 1)
        if isinstance(target, SimulatedFX2):
            target.transport.refuse_stop(int(count), answer)
            self._record(
                'refuse_stream_stop', target.transport.allow_stop, count=count, answer=answer
            )
            return
        target.refuse_stop(int(count), answer)
        self._record('refuse_stream_stop', target.allow_stop, count=count, answer=answer)

    @api(in_process=True, engineering=True, admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def slow_next_stop(self, stop_s: float) -> None:
        """The camera's next stream stop takes ``stop_s`` to return, as a stalled 1.1.0 daA3840's does.

        The stop is a caller's, or a frame-size, binning or pixel-format
        change's; whatever asked for it waits it out, and the camera then
        stops and is restarted as it would be. ``clear`` takes back a slow
        stop that no stop has met yet.

        Args:
            stop_s: How long the stop takes, above 0 s, at most 30 days.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'not_a_number'`` or ``'fault_bound'`` for a time outside
                its range; ``'not_injectable_on_board'`` on the FX2, whose
                stops are not timed.
        """
        target = self._camera_board('slow_next_stop')
        self._bound('stop_s', stop_s, 'a time above 0 s, at most 30 days', 0 < stop_s <= WAIT_S[1])
        if not isinstance(target, SimulatedCamera):
            raise self._not_injectable('slow_next_stop', target)
        target.slow_next_stop(float(stop_s))
        self._record('slow_next_stop', lambda: target.slow_next_stop(0.0), stop_s=stop_s)

    @api(in_process=True, engineering=True, admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def bind_camera_usb_driver(
        self, hardware_id: str, service: str | None, *, problem_code: int | None
    ) -> None:
        """Windows binds a USB identity of the simulated FX2 to ``service``, with ``problem_code``.

        The simulated FX2 comes up on WinUSB, as Windows binds it with
        LumaViewPro's package installed, and WinUSB stands for that package;
        any other driver stands for another package, as LumaView's libusbK
        package binds both identities. The camera already up
        keeps running: the binding is read by the support report and by
        the camera driver's repair (``ScopeSession.apply_remedy``), and
        checked at the next connect.

        Args:
            hardware_id: ``USB\\VID_04B4&PID_8613`` (the bootloader) or
                ``USB\\VID_04B4&PID_EA17`` (the running firmware).
            service: The driver's service, as Windows names it
                (``'libusbK'``); None for no driver.
            problem_code: Device Manager's problem code on the device, as
                Windows gives it: 28 on no driver, 31 for a driver it
                could not load; None for a driver it started.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'fault_unknown'`` for any other hardware ID;
                ``'not_injectable_on_board'`` on any camera but the FX2.
        """
        target = self._camera_board('bind_camera_usb_driver')
        if not isinstance(target, SimulatedFX2):
            raise self._not_injectable('bind_camera_usb_driver', target)
        binding = SimulatedUsbBinding(hardware_id, service, problem_code)
        was = target.transport.services[hardware_id], target.transport.problem_codes[hardware_id]
        target.transport.bind(binding.hardware_id, binding.service, binding.problem_code)
        self._record(
            'bind_camera_usb_driver',
            lambda: target.transport.bind(hardware_id, *was),
            hardware_id=hardware_id,
            service=service,
            problem_code=problem_code,
        )

    @api(in_process=True, engineering=True, admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def refuse_led_write(self, count: int = 1) -> None:
        """The LED board refuses its next ``count`` writes and stays on the bus.

        An LED command whose write is refused raises the LED board's
        ``BoardPortFailedError`` to its caller, and the LED stays connected
        for the next command.

        Args:
            count: How many writes in a row are refused, 1 or more; on the
                FX2 each LED command is three writes.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'fault_unknown'`` on a scope with no LED board;
                ``'not_a_number'`` or ``'fault_bound'`` for fewer than 1
                write; ``'not_injectable_on_board'`` on any LED board but
                the FX2.
        """
        target = self._board('refuse_led_write', Board.LED)
        self._bound('count', count, 'a number of writes, 1 or more', count >= 1)
        if not isinstance(target, SimulatedFX2):
            raise self._not_injectable('refuse_led_write', target)
        target.transport.refuse_led_write(int(count))
        self._record('refuse_led_write', target.transport.allow_led_write, count=count)

    @api(in_process=True, reads=True, engineering=True)
    def exposed_under(self, frame: Frame) -> SensorExposure:
        """What a frame the simulated camera delivered was exposed under:
        the settings its sensor applied when its exposure started, and Z
        when it ended.

        A frame's chunks name the register when it was tagged, which a
        change reaches before the frames already started show it; this is
        what the pixels show, so a test can judge a frame by what it was
        made under, never by its pixels or by the gate's own answer.

        Args:
            frame: A frame the simulated camera delivered, among the most
                recent it keeps records of.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``;
                ``'not_injectable_on_board'`` on the FX2, which keeps no
                record; ``'exposure_not_recorded'`` for a frame this camera
                did not deliver, or one older than the records it keeps
                (``SimulatedCamera.EXPOSURE_RECORDS_KEPT``).
        """
        target = self._camera_board('exposed_under')
        if not isinstance(target, SimulatedCamera):
            raise self._not_injectable('exposed_under', target)
        frame_id = (frame.chunks or {}).get('FrameID')
        exposure = None if frame_id is None else target.exposed_under(frame_id)
        if exposure is None:
            raise ArgumentRefusedError(
                'exposure_not_recorded',
                argument='frame',
                value=frame.seq,
            )
        return exposure

    # --- what is injected ---

    @api
    @property
    def injected(self) -> tuple[InjectedFault, ...]:
        """The faults injected since the last ``clear``, oldest first, as asked.

        A one-shot fault stays listed after it has taken its command.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``.
        """
        self._refuse_unless_simulated('injected')
        return tuple(fault for fault, _ in self._injected)

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def clear(self) -> None:
        """Every injected fault taken back, newest first.

        Dropped replies, a held move, refused camera writes, the interlock
        inputs and outside light each end, and so do the engineering
        plugin's faults, but that a Classic's silenced camera stays silent.
        A part that found itself disconnected stays
        disconnected for the rest of the session, as a real one does:
        nothing reconnects a part during a session. So a removed camera
        stays removed (``remove_camera``, or ``refuse_camera_write``'s
        ``'removed'``), and a reboot under way runs on, as on a real scope.

        Raises:
            ArgumentRefusedError: ``'needs_simulated_scope'``.
        """
        self._refuse_unless_simulated('clear')
        injected, self._injected = self._injected, []
        for _, undo in reversed(injected):
            undo()


def _over() -> None:
    """A fault that is over once injected: a reboot."""


def _does_not_resume() -> None:
    """A fault the simulated device does not come back from in a session."""
