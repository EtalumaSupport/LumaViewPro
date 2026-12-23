# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""Null-object motor board -- no-op implementation of the MotorBoard interface.

Used when no motor hardware is present (e.g., LS620 Lumascope Classic, or
MotorBoard connection failure). It has no motor configuration and no
axes; the rest return safe defaults: positions return 0.0, moves
complete immediately, homing reports done.

This eliminates the need for ``if not self.motion`` guards throughout the
codebase (the API handles missing hardware gracefully).

The Lumascope API assigns ``self.motion = NullMotionBoard()`` instead of
``self.motion = None``, so callers never need to check for None.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from typing import ClassVar

from _lumascope.drivers.exceptions import _PartAbsentError
from _lumascope.drivers.registry import motor_registry
from _lumascope.drivers.motorconfig import read_only_axes_config

logger = logging.getLogger('LVP.drivers.null_motorboard')


@motor_registry.register('null', priority=0)
class NullMotionBoard:
    """No-op motor board that satisfies the motor board protocol with no board."""

    # No board, so no text wire: the diagnostic door sends it nothing.
    takes_text_commands: ClassVar[bool] = False

    def __init__(self):
        self._lock = threading.RLock()
        self._state_lock = threading.Lock()
        self.port = None
        self.found = False
        self._fullinfo = None
        self.firmware_version = None
        self.firmware_date = None
        self.firmware_responding = False

        # No board, so no motor configuration and no axes. A default
        # configuration here answered the optics and the axis limits of a
        # motorised scope, and the pixel-size resolver takes the motor
        # configuration's answer first -- so a scope with no motor board
        # recorded that scope's scale instead of its own.
        self.motorconfig = None

        self.axes_config = read_only_axes_config({})

        logger.debug('[NULL Motor] NullMotionBoard initialized (no motor hardware)')

    # ------------------------------------------------------------------
    # Connection (no-ops)
    # ------------------------------------------------------------------
    def connect(self) -> None:
        """Null implementation: no-op."""
        pass

    def disconnect(self) -> None:
        """Null implementation: no-op."""
        pass

    def is_connected(self) -> bool:
        """Null implementation: never connected.

        Returns:
            bool: Always False.
        """
        return False

    # ------------------------------------------------------------------
    # Movement (no-ops)
    # ------------------------------------------------------------------
    def move(self, axis, steps) -> None:
        """Null implementation: no-op."""
        pass

    def backlash_um(self) -> float:
        """Z antibacklash, um: how far below its target a downward Z move
        approaches from (the motion API's backlash leg)."""
        return 0.0

    def move_abs_pos(self, axis: str, pos: float) -> None:
        """Null implementation: no-op."""
        pass

    # ------------------------------------------------------------------
    # Position queries: there is no board to read
    # ------------------------------------------------------------------
    def target_pos(self, axis: str) -> float:
        """Null implementation: raises, as a board that cannot be read does.

        Raises:
            HardwareError: there is no motor board.
        """
        raise _PartAbsentError(f'target_pos({axis}): no motor board')

    def current_pos(self, axis: str) -> float:
        """Null implementation: raises, as a board that cannot be read does.

        Raises:
            HardwareError: there is no motor board.
        """
        raise _PartAbsentError(f'current_pos({axis}): no motor board')

    def current_pos_steps(self, axis: str) -> int:
        """Null implementation: raises, as a board that cannot be read does.

        Raises:
            HardwareError: there is no motor board.
        """
        raise _PartAbsentError(f'current_pos_steps({axis}): no motor board')

    def steps_to_position(self, axis: str, steps: int) -> float:
        """Null implementation: raises, as its position reads do.

        Raises:
            HardwareError: there is no motor board.
        """
        raise _PartAbsentError(f'steps_to_position({axis}): no motor board')

    def position_to_steps(self, axis: str, position: float) -> int:
        """Null implementation: raises, as its position reads do.

        Raises:
            HardwareError: there is no motor board.
        """
        raise _PartAbsentError(f'position_to_steps({axis}): no motor board')

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------
    def target_status(self, axis) -> bool:
        """Null implementation: always reports arrived.

        Returns:
            bool: Always True.
        """
        return True

    def limit_switch_status(self, axis) -> tuple:
        """Null implementation: no limits engaged.

        Returns:
            tuple: ``(0, 0)`` -- both switches clear.
        """
        return (0, 0)

    # ------------------------------------------------------------------
    # Homing (no-ops, report complete)
    # ------------------------------------------------------------------
    def zhome(self) -> None:
        """Null implementation: trivially homed."""

    def home(self) -> None:
        """Null implementation: trivially homed."""

    def thome(self) -> None:
        """Null implementation: trivially homed."""

    def detect_present_axes(self) -> list:
        """Null board has no physically present axes.

        Returns:
            list: Always empty.
        """
        return []

    def detect_homed_axes(self) -> list:
        """Null board has no axes, so none can be homed.

        Returns:
            list: Always empty.
        """
        return []

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------
    def get_microscope_model(self) -> str | None:
        """Null implementation: returns sentinel value.

        Returns:
            str | None: Always None.
        """
        return None

    def get_serial_number(self) -> str | None:
        """Null implementation: returns sentinel value.

        Returns:
            str | None: Always None.
        """
        return None

    def axis_limits(self, axis: str) -> Mapping[str, float] | None:
        """Return travel limits for an axis, or None if no limits defined.

        Args:
            axis: Axis letter ('X', 'Y', 'Z', 'T').

        Returns:
            dict | None: ``{'min': float, 'max': float}`` or None.
        """
        cfg = self.axes_config.get(axis, {})
        return cfg.get('limits')

    def position_after_home_um(self, axis: str) -> None:
        """None: no board, so no axis a home leaves anywhere."""
        return None

    def floor_focus_z_um(self) -> float:
        """No board, so no Z and no stage floor.

        Raises:
            HardwareError: always.
        """
        raise _PartAbsentError('No motor board: no stage floor')

    # ------------------------------------------------------------------
    # Acceleration (no-ops)
    # ------------------------------------------------------------------
    def set_acceleration_limit_pct(self, axis: str, parameter: str, val_pct: int) -> None:
        """Null implementation: no-op."""
        pass

    def set_acceleration_limits(self, val_pct) -> None:
        """Null implementation: no-op."""
        pass

    # ------------------------------------------------------------------
    # Precision mode (no-op)
    # ------------------------------------------------------------------
    def set_precision_mode(self, axis, enabled) -> None:
        """Null implementation: no-op."""
        pass

    # ------------------------------------------------------------------
    # Stop
    # ------------------------------------------------------------------
    def motor_stop(self) -> bool:
        """No motor, so nothing is left moving.

        Returns:
            bool: Always True.
        """
        return True

    def interlocks(self) -> frozenset[str]:
        """No motor, no interlock."""
        return frozenset()

    def supports_stopping_a_home(self) -> bool:
        """No motor hardware: nothing homes, so nothing is stopped."""
        return False

    # ------------------------------------------------------------------
    # Disconnect hook (no-op)
    # ------------------------------------------------------------------
    def _on_disconnect(self) -> None:
        """Null implementation: no-op."""
        pass
