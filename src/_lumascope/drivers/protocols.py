# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""The contracts the motor and LED drivers are held to.

``MotorBoardProtocol`` is what the layers above the drivers call and read on
a motor driver, whichever board it drives: every member is one a caller
uses, and a member that goes with a capability is on that capability's own
protocol (``TakesTextCommands``, ``ReportsDriverStatus``,
``ReadsMotorRegisters``, ``ReportsPositionsNow``, ``StatesBoardFacts``,
``DrivesFans``, ``PlacesItsXyIndex``). A board homes in one of two shapes, and its driver meets
exactly one of their protocols: ``HomesWhole`` or ``HomesAxes``.
``tests/guards/test_every_motor_driver_meets_the_protocol.py`` holds every
motor driver to it and every read above the drivers to its members, so a
member the API calls and some driver lacks fails the suite.

``LEDBoardProtocol`` is the same for an LED driver.
``tests/guards/test_every_led_driver_meets_the_protocol.py`` holds every
LED driver the registry has to them.

The drivers satisfy these by duck typing; none inherits from them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from _lumascope.drivers.exceptions import BoardReportedError, HardwareError
from _lumascope.lib.fans import FanSpeed
from _lumascope.lib.led_selftest import LedSelftestFinding
from _lumascope.lib.motor_drivers import MotorDriverFault


@runtime_checkable
class MotorBoardProtocol(Protocol):
    """What every motor driver answers, a board or the stand-in for none."""

    # --- The board ---
    def disconnect(self) -> None: ...
    # Whether the port is open, read from the driver's own reference with no
    # exchange: the status bar asks it during a home, which holds the lock.
    def is_connected(self) -> bool: ...

    # What the firmware said of itself at connect. ``firmware_responding``
    # is whether it answered at all; a board that answered with no version
    # string has ``firmware_version`` None.
    firmware_version: str | None
    firmware_date: str | None
    firmware_responding: bool

    # The unit's configuration as the board holds it; None for no board.
    motorconfig: object | None

    def get_microscope_model(self) -> str | None: ...
    def get_serial_number(self) -> str | None: ...

    # --- Axes ---
    # The axes the board drives, and of those the ones already homed.
    def detect_present_axes(self) -> list: ...
    def detect_homed_axes(self) -> list: ...
    def axis_limits(self, axis: str) -> Mapping[str, float] | None: ...
    def floor_focus_z_um(self) -> float: ...
    def backlash_um(self) -> float: ...
    # Where a full home leaves the axis, in um; None for an axis left where
    # its own home ends.
    def position_after_home_um(self, axis: str) -> float | None: ...

    # --- Movement ---
    def move_abs_pos(self, axis: str, pos: float) -> None: ...
    def set_precision_mode(self, axis: str, enabled: bool) -> None: ...
    def set_acceleration_limits(self, val_pct: int) -> None: ...

    # --- Position queries ---
    # Each raises HardwareError when the board does not report it.
    def target_pos(self, axis: str) -> float: ...
    def current_pos(self, axis: str) -> float: ...
    def current_pos_steps(self, axis: str) -> int: ...
    # The position ``current_pos`` answers, from the microsteps
    # ``current_pos_steps`` answers: no exchange.
    def steps_to_position(self, axis: str, steps: int) -> float | int: ...
    # Its inverse, the microsteps a move to ``position`` targets.
    def position_to_steps(self, axis: str, position: float) -> int: ...

    # --- Status ---
    def target_status(self, axis: str) -> bool: ...
    def limit_switch_status(self, axis: str) -> tuple[int, int]: ...

    # --- Homing ---
    # A home returns once homed and raises when it cannot: there is no
    # answer to read, so none can be mistaken for success.
    # A full home is ``HomesWhole``'s or ``HomesAxes``'s.
    def zhome(self) -> None: ...
    def thome(self) -> None: ...
    # Whether a STOP sent while the board homes ends the home. A board
    # that cannot take one mid-home has its Stop refused for the home.
    def supports_stopping_a_home(self) -> bool: ...

    # --- Stop ---
    # Emergency stop. Returns True if firmware accepted STOP, False if
    # firmware doesn't implement it (cached on first attempt so
    # subsequent calls skip the wire). Drivers without motors always
    # return False.
    def motor_stop(self) -> bool: ...

    # --- Interlocks ---
    # The hardware interlocks open now that keep this board's motors from
    # moving ('lid_open', 'stage_unpowered'), read from the board without
    # starting anything. A board with no interlock inputs answers none. A
    # motion command an open interlock refuses raises MotionInterlockError.
    def interlocks(self) -> frozenset[str]: ...

    # --- What goes with a capability ---
    # Whether the board takes text commands; one that does is a
    # ``TakesTextCommands``.
    takes_text_commands: bool


@runtime_checkable
class HomesWhole(Protocol):
    """A motor driver whose board homes every axis it has as one command, in an order of its own."""

    # Returns once every axis is homed; raises HardwareError when any is not,
    # with nothing said of which.
    def home(self) -> None: ...


@runtime_checkable
class HomesAxes(Protocol):
    """A motor driver whose board homes the axes it is given and decides nothing else.

    Which axes home first, and where each goes afterwards, are the API's.
    """

    # Home these axes together, each left at its zero. Raises
    # AxesNotHomedError naming those the board says did not home; any other
    # HardwareError says nothing of which did.
    def home_axes(self, axes: tuple[str, ...]) -> None: ...


@runtime_checkable
class StopsForAnInterlock(Protocol):
    """A motor driver that stops every axis when it refuses a command for an open interlock."""

    # Call ``told`` with the interlock's reason at each such stop, before any
    # read of the board can see the stopped axes. ``told`` must not wait for
    # anything a thread calling the driver holds.
    def tell_interlock_stops(self, told: Callable[[str], None]) -> None: ...


@runtime_checkable
class TakesTextCommands(Protocol):
    """A board, motor or LED, whose ``takes_text_commands`` is true."""

    def exchange_command(
        self, command: str, response_numlines: int = 1, timeout: float | None = None
    ) -> str | list[str]: ...
    def exchange_multiline(
        self,
        command: str,
        timeout: float = 60,
        end_markers: list[str] | None = None,
    ) -> str: ...


@runtime_checkable
class ReportsDriverStatus(Protocol):
    """A motor driver whose board reports an axis's driver status word."""

    def read_drv_status(self, axis: str) -> int | None: ...


@runtime_checkable
class ReadsMotorRegisters(Protocol):
    """A motor driver whose board reads one register of a TMC5072 by its address."""

    # The 32-bit word unsigned, of chip 'XY' or 'ZT', at an address of the
    # chip's register map (0 to 127). A read the chip clears on reading
    # (GSTAT, RAMP_STAT's event bits) clears it.
    def read_register(self, chip: str, address: int) -> int: ...


@dataclass(frozen=True)
class AxisPositionNow:
    """One axis as its board states it at the read.

    Attributes:
        count: Where the axis is, in microsteps.
        target: Where it is going, in microsteps.
        left_switch: Whether its left limit switch is made.
        right_switch: Whether its right limit switch is made.
    """

    count: int
    target: int
    left_switch: bool
    right_switch: bool


@dataclass(frozen=True)
class HomeShiftNow:
    """How far an axis's last home put its zero from the zero before it.

    Attributes:
        usteps: The shift in microsteps, signed, as the board states it.
        um: The same in microns, by the axis's own scale.
    """

    usteps: int
    um: float


@runtime_checkable
class ReportsHomeShifts(Protocol):
    """A motor driver whose board states how far each home moved an axis's zero."""

    # X, Y and Z by letter, each only while its board states a shift: none
    # until a home that ended well follows one that did.
    def home_shifts_now(self) -> dict[str, HomeShiftNow]: ...


@dataclass(frozen=True)
class MotorDriverNow:
    """One axis's motor driver as its board's last check found it.

    Attributes:
        faults: What failed, empty for a driver that is healthy.
        chip_version: The version byte of the axis's driver chip, None when
            the answer that stated the check did not carry it.
    """

    faults: tuple[MotorDriverFault, ...]
    chip_version: int | None


@runtime_checkable
class ChecksItsDrivers(Protocol):
    """A motor driver whose board checks each axis's motor driver, at its
    start and when asked, and refuses to drive an axis whose driver failed."""

    # Every axis by its letter, one the unit lacks among them, as the last
    # check the board stated found it: no exchange.
    drivers: dict[str, MotorDriverNow]

    # Run the check again; ``drivers`` is its answer from then on.
    def check_drivers(self) -> dict[str, MotorDriverNow]: ...


@runtime_checkable
class ReportsPositionsNow(Protocol):
    """A motor driver whose board states every axis's count, target and
    limit switches when asked, never a value the driver keeps."""

    # Each axis the board states, by its letter.
    def positions_now(self) -> dict[str, AxisPositionNow]: ...


@runtime_checkable
class StatesBoardFacts(Protocol):
    """A driver whose board's ``INFO`` stated its build, its chip and
    why it last started, read at connect with no exchange.

    Each word is the board's, None when its ``INFO`` stated none.
    """

    # The commit the board's files were compiled from.
    firmware_build: str | None
    # The unique id of the board's microcontroller, in hex.
    chip_uid: str | None
    # Why the chip last started: 'power', 'commanded', or the runtime's
    # number for another cause.
    reset_cause: str | None


@dataclass(frozen=True)
class FansNow:
    """The board's fans as it states them at the read.

    Attributes:
        on_off: What the on/off fan is set to; None when it is not fitted.
        pwm_pct: The PWM fan's percent; None when it is not fitted.
        tachometer_rpm: The speed the shared tachometer line counted over the board's
            last second; None when no fan is fitted. With both fans turning
            their pulses merge, and the count is neither fan's speed
            (``ScopeCapabilities.tachometer_shared``).
    """

    on_off: FanSpeed | None
    pwm_pct: int | None
    tachometer_rpm: int | None


@runtime_checkable
class DrivesFans(Protocol):
    """A motor driver whose board drives the unit's fans and states them."""

    # The fans as the board stated them at connect, or the board's refusal
    # to state them (no usable fans in its unit file), which leaves the axes
    # up. Read once: which fans are fitted cannot change while the board runs.
    fans_at_connect: FansNow | HardwareError

    # The fans as the board states them now.
    def read_fans(self) -> FansNow: ...
    # A speed sets the on/off fan, a whole percent (0 to 100) the PWM fan.
    def set_fan(self, setting: FanSpeed | int) -> None: ...


@runtime_checkable
class PlacesItsXyIndex(Protocol):
    """A motor driver whose X and Y index positions the unit's owner calibrates.

    An index position is where the API places the axis's index pulse, in um.
    """

    def xy_index_um(self) -> tuple[float, float]: ...
    def shipped_xy_index_um(self) -> tuple[float, float]: ...
    # Place X and Y's index, their travel limits following. Called with both
    # axes at rest; what the caller holds in the old frame is its own to drop.
    def place_xy_index(self, x_um: float, y_um: float) -> None: ...


@runtime_checkable
class ReadsAUnitFile(Protocol):
    """A motor driver whose board reads the unit's axes from a file it holds."""

    # The board's refusal to state its axes at connect, its ``said`` naming
    # what is wrong with the file; None when it stated them. The board is
    # then connected with no axis, and everything that is not one works.
    unit_fault: BoardReportedError | None


@runtime_checkable
class SetsRunCurrent(Protocol):
    """A motor driver whose board sets an axis's run current and states its normal."""

    # The axis's normal run current, the level (0 to 31) the board states.
    def run_current_normal(self, axis: str) -> int: ...
    # Write the axis's run current as a level, 0 to 31; it lasts on the
    # board until another is written or the board boots.
    def set_run_current(self, axis: str, level: int) -> None: ...


@dataclass(frozen=True)
class SerialIdentity:
    """The serial board a driver is connected to, as it was found.

    Attributes:
        port: The serial port's name, as the driver opened it.
        build: The build a 5.0 board's ``INFO`` stated; None for a firmware
            that states none.
        uid: The unique id of the chip a 5.0 board's ``INFO`` stated; None
            for a firmware that states none.
    """

    port: str
    build: str | None
    uid: str | None


@dataclass(frozen=True)
class LedSenseNow:
    """What an LED board's ADC read of one channel.

    Attributes:
        ma: The current measured, in mA; None when it is past what the board
            can measure.
        cathode_v: The LED's cathode, in volts to ground.
    """

    ma: float | None
    cathode_v: float


@dataclass(frozen=True)
class LedStateNow:
    """An LED board's own count of its lights, and its ADC, at the read.

    Attributes:
        commanded_ma: The current each channel was last told, in mA, channel
            0 first; 0 for a dark one.
        wrong_adc_id: The ID the board's ADC gave at its start when it is not
            the fitted chip's; None when it is.
        misread_channels: The channels the ADC gave no trustworthy reading
            of at the board's start, nothing being lit, so the board refuses
            to read them; every channel when the ADC itself is bad.
        off_nominal_channels: The channels whose calibration the board judges
            wrong, their drive or their sense being off: driven by the
            default figures, and refused a read.
        job: The job the board is running, by its own word (``test``, the
            self test); None when none is.
    """

    commanded_ma: tuple[float, ...]
    wrong_adc_id: int | None
    misread_channels: tuple[int, ...]
    off_nominal_channels: tuple[int, ...]
    job: str | None


@runtime_checkable
class StatesItsLeds(Protocol):
    """An LED driver whose board states what it counts as lit when asked."""

    def led_state_now(self) -> LedStateNow: ...


@dataclass(frozen=True)
class LedSelftestChannelNow:
    """What an LED board's self test found of one channel.

    Attributes:
        found: What it found.
        levels: A fitted channel's (current it was driven at, current read),
            in mA, lowest first; the read is None when it is past what the
            board can measure. Empty for any other channel.
    """

    found: LedSelftestFinding
    levels: tuple[tuple[float, float | None], ...]


@dataclass(frozen=True)
class LedSelftestNow:
    """An LED board's self test, once it has ended.

    Attributes:
        channels: What it found of each channel, channel 0 first.
        ended_short: Why it ended before its end; None when it reached it.
    """

    channels: tuple[LedSelftestChannelNow, ...]
    ended_short: str | None


@runtime_checkable
class RunsItsSelftest(Protocol):
    """An LED driver whose board tests its own channels when asked."""

    # Run it to its end; every channel is dark then, however it ended.
    def run_selftest(self) -> LedSelftestNow: ...


@runtime_checkable
class ScansItsI2c(Protocol):
    """An LED driver whose board looks for the devices on its I2C bus when asked."""

    # The address of each device that answered, lowest first.
    def scan_i2c(self) -> tuple[int, ...]: ...


@runtime_checkable
class LEDBoardProtocol(Protocol):
    """What the layers above the drivers call and read on every LED driver."""

    # --- Connection ---
    def disconnect(self) -> None: ...
    # Whether the port is open, read from the driver's own reference with no
    # exchange, as the motor board's is.
    def is_connected(self) -> bool: ...

    # --- Core LED control ---
    def led_on(
        self, channel: int, mA: int, block: bool = False, timeout_s: float = 5.0
    ) -> None: ...
    def led_off(self, channel: int) -> None: ...
    def leds_off(self) -> None: ...

    # State queries (get_led_ma / is_led_on / get_led_state /
    # led_states) have been retired. LED state is API-primary
    # (SoT lives on IlluminationAPI). Callers read via
    # scope.illumination.<query>; the driver no longer exposes
    # state via the protocol surface.

    # --- Channel discovery ---
    # The LED addresses the board drives: FX2 / Lumaview Classic 4, the
    # EL-0940 board 8. A driver names no address; which layer an address
    # lights is the unit's channel identity's (ChannelIdentity.key_at).
    def available_channels(self) -> tuple[int, ...]: ...

    # --- Bounds ---
    # The largest per-channel current this board can be asked for, in mA.
    # Boards differ (the Classic peripheral's full scale is not the
    # EL-0940 firmware's), and only the driver knows its own; the API's
    # range guard and every UI bound read it from capabilities.
    def max_ma(self) -> int: ...

    # The most current the board drives across all its channels at once, in
    # mA; None for a board with no such limit. The API refuses a light that
    # would pass it before anything is written.
    def max_total_ma(self) -> int | None: ...

    # The current the board would command for a request, in mA: the request
    # on the board's own step (the Classic peripheral's byte, the EL-0940
    # field firmware's whole mA, its 5.0 firmware's tenth), a non-zero
    # request below one step at one step,
    # 0 at 0. Stateless. The API asks it once per request, then skips,
    # sends, stores and reports this value, so what is recorded is what the
    # board was told, not what was asked.
    def commanded_ma(self, mA: float) -> float: ...

    # --- Diagnostics ---
    # What the board's ADC reads of a channel now; None for a board that
    # measures no current.
    def read_led_current(self, channel: int) -> LedSenseNow | None: ...

    # Whether the board's firmware runs a pulse train itself, asked on the
    # board and kept.
    def supports_firmware_stim(self) -> bool: ...

    # --- The firmware, as read at connect ---
    # Its version and date, each None when the board states none, and
    # whether a firmware answered at all: a board that answered and states
    # no version is the original firmware.
    firmware_version: str | None
    firmware_date: str | None
    firmware_responding: bool

    # --- Serial ---
    # Whether the board takes text commands; one that does is a
    # ``TakesTextCommands``.
    takes_text_commands: bool

    # The serial board the driver connected to, read while it is connected;
    # None for a board on no serial port (the Classic's FX2 and the
    # simulator's stand-in). Read with no exchange.
    def serial_identity(self) -> SerialIdentity | None: ...
