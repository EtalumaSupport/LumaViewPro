# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""Structural typing protocols for motor and LED drivers.

These Protocol classes define the public interface that all motor and LED
driver implementations must satisfy.  They are used for static type checking
only -- there is zero runtime overhead.

Usage:
    from _lumascope.drivers.protocols import MotorBoardProtocol, LEDBoardProtocol

    def do_something(motor: MotorBoardProtocol) -> None:
        motor.move_abs_pos('Z', 5000)

All implementations (MotorBoard, SimulatedMotorBoard, NullMotionBoard,
LEDBoard, SimulatedLEDBoard, NullLEDBoard) satisfy these protocols by
duck typing -- no inheritance required.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable


@runtime_checkable
class MotorBoardProtocol(Protocol):
    """Protocol defining the motor driver interface.

    All motor driver implementations (MotorBoard, SimulatedMotorBoard,
    NullMotionBoard) must satisfy this interface.
    """

    # --- Connection ---
    def connect(self) -> None: ...
    def disconnect(self) -> None: ...
    # Whether the port is open, read from the driver's own reference with no
    # exchange: the status bar asks it during a home, which holds the lock.
    def is_connected(self) -> bool: ...

    # --- Movement ---
    def move(self, axis: str, steps: int) -> None: ...
    def move_abs_pos(self, axis: str, pos: float) -> None: ...
    def backlash_um(self) -> float: ...

    # --- Position queries ---
    # Each raises HardwareError when the board does not report it.
    def target_pos(self, axis: str) -> float: ...
    def current_pos(self, axis: str) -> float: ...
    def target_pos_steps(self, axis: str) -> int: ...
    def current_pos_steps(self, axis: str) -> int: ...
    # The position ``current_pos`` answers, from the microsteps
    # ``current_pos_steps`` answers: no exchange.
    def steps_to_position(self, axis: str, steps: int) -> float | int: ...
    # Its inverse, the microsteps a move to ``position`` targets.
    def position_to_steps(self, axis: str, position: float) -> int: ...

    # --- Status ---
    def target_status(self, axis: str) -> bool: ...
    def reference_status(self, axis: str) -> str | int: ...
    def limit_switch_status(self, axis: str) -> tuple[int, int]: ...

    # --- Homing ---
    # A home returns once homed and raises when it cannot: there is no
    # answer to read, so none can be mistaken for success.
    def zhome(self) -> None: ...
    def home(self) -> None: ...
    def thome(self) -> None: ...
    def has_turret(self) -> bool: ...
    def has_homed(self) -> bool: ...
    def has_thomed(self) -> bool: ...

    # --- Motion control ---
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

    # --- Capability probes ---
    # Probe-and-cache whether the connected firmware implements a
    # command family, so callers gate on the probe answer instead of
    # firmware version strings or per-call ERROR handling.
    def supports_motor_stop(self) -> bool: ...
    # Whether a STOP sent while the board homes ends the home. A board
    # that cannot take one mid-home has its Stop refused for the home.
    def supports_stopping_a_home(self) -> bool: ...
    def supports_fan(self) -> bool: ...
    def supports_diagnostics(self) -> bool: ...

    # --- Info ---
    def fullinfo(self) -> dict: ...
    def get_microscope_model(self) -> str | None: ...
    def get_serial_number(self) -> str | None: ...
    def get_axes_config(self) -> Mapping: ...
    def axis_limits(self, axis: str) -> Mapping[str, float] | None: ...
    def floor_focus_z_um(self) -> float: ...
    def get_current_firmware(self) -> str | None: ...

    # --- Acceleration ---
    def acceleration_limit(self, axis: str, parameter: str) -> int: ...
    def acceleration_limits(self) -> dict: ...
    def set_acceleration_limit_pct(self, axis: str, parameter: str, val_pct: int) -> None: ...
    def set_acceleration_limits(self, val_pct: int) -> None: ...

    # --- Precision mode ---
    def set_precision_mode(self, axis: str, enabled: bool) -> None: ...

    # --- SPI ---
    def spi_read(self, axis: str, addr: int) -> str | None: ...
    def spi_write(self, axis: str, addr: int, payload: int | str) -> str: ...

    # --- Serial ---
    # Whether the board takes text commands; only one that does has
    # ``exchange_command`` and ``exchange_multiline``.
    takes_text_commands: bool


@runtime_checkable
class LEDBoardProtocol(Protocol):
    """Protocol defining the LED driver interface.

    All LED driver implementations (LEDBoard, SimulatedLEDBoard,
    NullLEDBoard) must satisfy this interface.
    """

    # --- Connection ---
    def connect(self) -> None: ...
    def disconnect(self) -> None: ...
    # Whether the port is open, read from the driver's own reference with no
    # exchange, as the motor board's is.
    def is_connected(self) -> bool: ...

    # --- Core LED control ---
    def led_on(self, channel: int, mA: int, block: bool = False, timeout: float = 5.0) -> None: ...
    def led_off(self, channel: int) -> None: ...
    def leds_off(self) -> None: ...
    def leds_enable(self) -> None: ...
    def leds_disable(self) -> None: ...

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

    # The current the board would command for a request, in mA: the request
    # on the board's own step (the Classic peripheral's byte, the EL-0940
    # firmware's whole mA), a non-zero request below one step at one step,
    # 0 at 0. Stateless. The API asks it once per request, then skips,
    # sends, stores and reports this value, so what is recorded is what the
    # board was told, not what was asked.
    def commanded_ma(self, mA: float) -> float: ...

    # --- Diagnostics ---
    def read_led_current(self, channel: int) -> float | None: ...

    # --- Serial ---
    # Whether the board takes text commands; only one that does has
    # ``exchange_command`` and ``exchange_multiline``.
    takes_text_commands: bool
