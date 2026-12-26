# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Driver registry -- retires the hardcoded if/elif chains in Lumascope.__init__.

Pre-B2, `Lumascope.__init__` hardcoded driver selection:

    if simulate:
        self.motion = SimulatedMotorBoard(model=sim_model)
    else:
        self.motion = MotorBoard()
    # ... same pattern for LED and camera ...

Adding a new hardware variant (e.g., the FX2 driver for Lumaview Classic,
or a TMC5240-based RP2350 motor board) meant editing this constructor
and coupling it to every driver class. New hardware should mean a new
driver with zero changes above this layer.

B2 replaces the chains with three registries (motor / LED / camera).
Each driver self-registers via decorator:

    # src/_lumascope/drivers/motorboard.py
    from _lumascope.drivers.registry import motor_registry

    @motor_registry.register('rp2040', priority=100)
    class MotorBoard(SerialBoard): ...

    # src/_lumascope/drivers/null_motorboard.py
    @motor_registry.register('null', priority=0)
    class NullMotionBoard: ...

    # src/_lumascope/drivers/simulated_motorboard.py
    @motor_registry.register('sim', priority=100, is_simulator=True)
    class SimulatedMotorBoard: ...

Lumascope asks the registry for a driver:

    self.motion = motor_registry.create(motor_kind, simulate=simulate, **kw)

where `motor_kind` is 'auto' (default) or a specific name like 'rp2040'.

**Auto mode:** tries registered drivers in descending priority order,
returns the first one whose constructor succeeds. If all real drivers
fail, falls back to the registered 'null' driver (or raises if no null
is registered). In simulate mode, only `is_simulator=True` drivers are
considered.

**Composite hardware -- FX2 / Lumaview Classic pattern:** The FX2 chip
exposes both a camera and an LED controller over a single shared USB
connection. `FX2Camera` (camera registry) and `FX2LEDController` (LED
registry) register as two independent drivers -- conditionally, gated on
the pyusb / libusb prerequisites being importable -- that internally share
a module-level `_FX2Connection` singleton. From the registry's point of
view they're separate entries; the shared connection is an implementation
detail inside the fx2driver module. Note: this pattern applies to
camera+LED only -- LS720 motion uses a standalone USB-to-serial motor
controller, not the FX2, and registers as its own independent motor driver.

See `tests/test_driver_registry.py::TestRegistryAccommodatesCompositeHardware`
for the composite-hardware registry pattern and `tests/test_fx2_driver.py`
for the FX2 driver's own coverage.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, ClassVar
from collections.abc import Callable

from _lumascope.drivers.exceptions import CameraFirmwareMissingError, HardwareError
from _lumascope.drivers.serialboard import Unanswered
from _lumascope.lib.lumascope_error import Fault, RefusalCause

logger = logging.getLogger('LVP.drivers.registry')


class DriverNotLiveError(Fault, RuntimeError):
    """A driver selected by name constructed, but its hardware is not live."""

    causes: ClassVar[dict[str, RefusalCause | None]] = {'driver_not_live': None}
    title = 'Hardware Not Live'
    person_words = (
        'A part of the microscope was found and is not answering. Please check the '
        "microscope's USB cable and power, then restart LumaViewPro."
    )


class _NoLiveDriverError(Fault, RuntimeError):
    """'auto' found no live driver, and the kind has no null driver to hand back.

    The camera's kind has none: bring-up records the cause this carries, as
    a board's ``DriverFallback`` is recorded beside its null driver.

    Attributes:
        fallback: The cause, the drivers tried, and the drivers declined.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'no_live_driver': None}
    title = 'Hardware Not Found'
    person_words = (
        "A part of the microscope was not found. Please check the microscope's USB cable and "
        'power, then restart LumaViewPro.'
    )

    def __init__(self, kind: str, fallback: DriverFallback):
        declined = (
            f'; not loaded: {"; ".join(map(str, fallback.declined))}' if fallback.declined else ''
        )
        tried = ', '.join(fallback.tried) or 'none registered'
        super().__init__(f'no live {kind} driver ({fallback.cause}); tried: {tried}{declined}')
        self.fallback = fallback


def _disconnect_quietly(instance: Any) -> None:
    """Release a rejected driver's port and threads; the hardware's failure
    here is secondary to the rejection already decided, and a defect of ours
    leaves as itself."""
    try:
        if hasattr(instance, 'disconnect'):
            instance.disconnect()
    except HardwareError as e:
        logger.debug(
            f'[registry] {type(instance).__name__} disconnect() after rejection raised '
            f'({type(e).__name__}: {e})'
        )


@dataclass
class _RegistryEntry:
    cls: type[Any]
    priority: int
    is_simulator: bool


@dataclass(frozen=True)
class DeclinedDriver:
    """A driver this installation could not load: declined at import, or at its try.

    Attributes:
        name: Its registry name, the one it would have registered under.
        reason: Why it did not load, for the log.
        person_words: Why it did not load and what to do, as a person reads it.
    """

    name: str
    reason: str
    person_words: str

    def __str__(self) -> str:
        return f'{self.name}: {self.reason}'


class DriverDeclinedError(Fault, RuntimeError):
    """A driver found, when tried, that this installation cannot run it.

    Raised by the driver's constructor when what it runs on is decided at
    its first use, not at import (the FX2's bundled USB library, loaded at
    the first reach for a Classic). The auto path records it as it records
    a driver declined at import, and neither counts the driver as tried nor
    its refusal as the last error, so a fallback reads the same whenever the
    decline was found.

    Attributes:
        declined: The driver, why it did not load, and the words for a person.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'driver_declined': None}
    title = 'Driver Not Loaded'
    person_words = (
        'A driver for a part of the microscope did not load on this computer. '
        'Please reinstall LumaViewPro, then restart it.'
    )

    def __init__(self, declined: DeclinedDriver):
        super().__init__(f'{declined.name} driver declined: {declined.reason}')
        self.declined = declined


@dataclass(frozen=True)
class DriverFallback:
    """Why 'auto' handed back the null driver instead of a real one.

    Returned beside the null driver so the caller can record the cause: a
    null driver says only that nothing is connected, and the operator needs
    to know whether the board was absent, held by another program, or
    powered but mute (the registry's log lines said so; a record of the
    bring-up has to carry it too).

    Attributes:
        cause: ``'not_detected'`` (every driver reported found=False),
            ``'port_in_use'`` (a port was found but could not be opened),
            ``'not_responding'`` (the port opened and the board answered
            nothing), ``'no_firmware'`` (the port opened and the board's
            MicroPython answered, no firmware: its firmware has to be
            installed), ``'connect_failed'`` (a driver raised),
            ``'firmware_mismatch'`` (every driver that met a working board
            passed it on as another driver's: no driver here speaks its
            firmware), or ``'no_driver'`` (no real driver is registered for
            this kind).
        tried: The driver classes that were tried, by name.
        detail: The last error's type and message when a driver raised;
            each driver and the board it passed on when none took it;
            empty otherwise.
        declined: Each driver that did not load on this installation, at
            import or when it was tried.
        port: The port of the board no firmware runs on, for
            ``'no_firmware'``; None for every other cause.
    """

    cause: str
    tried: tuple[str, ...]
    detail: str = ''
    declined: tuple[DeclinedDriver, ...] = ()
    # The port of the board no firmware runs on, for ``'no_firmware'`` and
    # only for it: an update of its firmware is installed there.
    port: str | None = None

    def __post_init__(self) -> None:
        if (self.port is not None) != (self.cause == 'no_firmware'):
            raise TypeError(f'a port goes with no_firmware, not {self.cause!r}')


class DriverRegistry:
    """Name-keyed driver registry with auto-detect support.

    One instance per driver kind (motor / LED / camera). Populated at
    import time via the `@register` decorator; queried at runtime via
    `create()`. The registry is not thread-safe for registration -- all
    `@register` calls happen once at module import, before any thread
    has a chance to call `create()`.
    """

    def __init__(self, kind: str):
        self._kind = kind  # 'motor' | 'led' | 'camera' -- for error messages
        self._entries: dict[str, _RegistryEntry] = {}
        self._declined: dict[str, DeclinedDriver] = {}

    def register(self, name: str, *, priority: int = 50, is_simulator: bool = False) -> Callable:
        """Decorator. Registers a driver class under `name`.

        Args:
            name: Short registry key (e.g. 'rp2040', 'pylon', 'fx2', 'null').
                Must be unique per registry.
            priority: Auto-detect ordering. Higher = tried first. Real
                drivers for current production hardware typically use
                100. Fallback / legacy drivers use lower values (50, 80).
                Null drivers MUST be 0 so they sort last.
            is_simulator: True if this driver is for simulate=True mode.
                Simulators and real drivers live in separate priority
                orders -- `create(simulate=True)` only considers simulators
                and `create(simulate=False)` only considers real drivers.
        """

        def decorator(cls):
            if name in self._entries:
                existing = self._entries[name].cls.__name__
                raise ValueError(
                    f'{self._kind} driver name {name!r} already registered '
                    f'to {existing}; cannot also register {cls.__name__}'
                )
            self._entries[name] = _RegistryEntry(
                cls=cls,
                priority=priority,
                is_simulator=is_simulator,
            )
            return cls

        return decorator

    def decline(self, name: str, reason: str, *, person_words: str) -> Callable:
        """Decorator. Leaves a driver this installation cannot load unregistered, with why.

        The registry never tries it; a fallback or ``_NoLiveDriverError``
        names it and the reason, so an absent part on a scope that needs
        that driver is not read as an unplugged cable alone.
        """
        self._declined[name] = DeclinedDriver(name, reason, person_words)
        return lambda cls: cls

    @staticmethod
    def _liveness_failure(instance: Any) -> tuple[str, str] | None:
        """Why a constructed driver is not a live one, or None when it is.

        Five ways a constructor returns without a board of its own, each a
        (verdict, reason) pair:

        - ``another_drivers``: the driver met a working board that is not
          its own and released it (``another_drivers_board`` says what it
          is). No failure of the driver or of the board. Asked first: such
          a driver has closed its port, or found no board of its own.
        - ``found``: the driver reports ``found=False`` instead of raising
          (the serial-board pattern: no port matched its VID/PID).
        - ``connected``: the port was discovered but ``open()`` failed
          (another program holds it), and the driver swallowed that and
          left itself half-built; handed on, it crashes later on its
          first command rather than here.
        - ``no_firmware``: the port opened and the board's MicroPython
          answered the connect, but no firmware did (``unanswered`` is
          ``Unanswered.NO_FIRMWARE``); a power cycle starts the same nothing
          again, so it is told apart from ``responsive``.
        - ``responsive``: the port opened, but the board answered zero
          bytes to the whole connect-time reset sequence, or only bytes
          with none of MicroPython's marks, or did not answer
          the connect's own commands, and will reject every command until a
          power cycle; selected anyway, the operator gets one failure per
          command for the session. Both are asked before ``connected``: a
          connect the board did not answer closes the port, and that board
          is not a port another program holds.

        A check the driver does not implement passes. Each check reads the
        driver's own flags, so one that raises is a defect in the driver,
        not a verdict on the hardware: it propagates, and the caller files
        the candidate as one that raised.
        """
        anothers = getattr(instance, 'another_drivers_board', None)
        if anothers is not None:
            return 'another_drivers', f"met {anothers}, which is another driver's"
        if getattr(instance, 'found', True) is False:
            return 'found', 'found=False'
        if hasattr(instance, 'is_responsive') and not instance.is_responsive():
            if getattr(instance, 'unanswered', None) is Unanswered.NO_FIRMWARE:
                return (
                    'no_firmware',
                    'no firmware running (its MicroPython answered the connect, no firmware did)',
                )
            return (
                'responsive',
                'not responding (no answer to the connect sequence)',
            )
        if hasattr(instance, 'is_connected') and not instance.is_connected():
            return 'connected', 'constructed but is_connected()=False (port held / open failed)'
        return None

    def get(self, name: str) -> type[Any]:
        """Return the class registered under `name`, or raise ValueError."""
        entry = self._entries.get(name)
        if entry is None:
            available = sorted(self._entries.keys())
            raise ValueError(
                f'No {self._kind} driver registered as {name!r}. Available: {available}'
            )
        return entry.cls

    def create(
        self,
        name: str = 'auto',
        *,
        simulate: bool = False,
        absence_expected: bool = False,
        **kwargs,
    ) -> Any:
        """Construct a driver instance; ``create_with_fallback`` with the verdict dropped."""
        instance, _fallback = self.create_with_fallback(
            name, simulate=simulate, absence_expected=absence_expected, **kwargs
        )
        return instance

    def create_with_fallback(
        self,
        name: str = 'auto',
        *,
        simulate: bool = False,
        absence_expected: bool = False,
        among: tuple[str, ...] | None = None,
        **kwargs,
    ) -> tuple[Any, DriverFallback | None]:
        """Construct a driver instance, and say why it is the null one when it is.

        Returns:
            ``(instance, fallback)``: ``fallback`` is None for a real driver,
            and a ``DriverFallback`` naming the cause when every real driver
            was tried and the null one was handed back.

        Args:
            name: Registry key or 'auto'. With 'auto', tries drivers in
                descending priority order, returning the first whose
                constructor succeeds. Falls back to the registered 'null'
                driver if all real drivers fail.
            simulate: If True, only considers drivers with
                `is_simulator=True`. If False, only considers real
                drivers (`is_simulator=False`).
            absence_expected: The caller knows this scope has no such
                hardware (a manual scope has no motor board). When 'auto'
                detects none, the fallback is then logged at INFO, not
                WARNING. A driver that found hardware and could not use it
                still warns: on such a scope that hardware is a surprise.
                Not forwarded to the driver.
            among: With 'auto', the registered names of the only drivers
                to try, still in priority order, the null fallback kept:
                a simulated board's port is handed only to the drivers
                that take one. None tries every driver. Not forwarded to
                the driver.
            **kwargs: Forwarded to the driver constructor. Callers can
                pass driver-specific args like `model='LS850T'` for
                SimulatedMotorBoard or `pixel_size_func=...` for
                SimulatedCamera.

        Returns:
            A driver instance. Never returns None -- always raises or
            returns a concrete driver (possibly the null fallback).

        Raises:
            ValueError: If `name` is not 'auto' and isn't registered,
                if ``among`` names a driver that isn't, or if 'auto' finds
                no candidates and declined none.
            _NoLiveDriverError: 'auto' found no live driver and the kind has
                no null driver, and no driver raised (a driver that raised
                is raised itself).
        """
        if name != 'auto':
            # Selecting by NAME has no fallback: the caller asked for this
            # driver and nothing else, so a board that constructed but never
            # came up is a failure to raise, not a null driver to hand back.
            # The liveness verdict is the auto path's, so a dead board is
            # refused the same way on both branches instead of reaching the
            # API layer indistinguishable from a live one.
            cls = self.get(name)
            instance = cls(**kwargs)
            try:
                failure = self._liveness_failure(instance)
            except Exception:
                # A check that raised is the driver's own fault and goes up
                # as itself; the board it opened is released first.
                _disconnect_quietly(instance)
                raise
            if failure is not None:
                _, why = failure
                _disconnect_quietly(instance)
                raise DriverNotLiveError(f'{self._kind} driver {cls.__name__} ({name!r}) {why}')
            return instance, None

        # Auto mode -- pick by priority, filtered by simulate flag and, when
        # named, to the drivers ``among`` lists; the null fallback stays.
        if among is not None and not set(among) <= set(self._entries):
            raise ValueError(
                f'{self._kind} registry has no driver {sorted(set(among) - set(self._entries))}'
            )
        candidates = sorted(
            (
                e
                for registered, e in self._entries.items()
                if e.is_simulator == simulate
                and (among is None or registered in among or e.priority == 0)
            ),
            key=lambda e: -e.priority,
        )

        # A real driver declined on this installation is a cause to name,
        # not an empty registry.
        if not candidates and (simulate or not self._declined):
            raise ValueError(
                f'{self._kind} registry has no '
                f'{"simulator" if simulate else "real"} drivers. '
                f'Auto-create cannot proceed.'
            )

        # Try each candidate in priority order. Skip the null driver
        # until all real drivers have been attempted -- null is the
        # explicit fallback, not a candidate.
        real_candidates = [e for e in candidates if e.priority > 0]
        null_candidates = [e for e in candidates if e.priority == 0]

        last_error: Exception | None = None
        found_false_names: list[str] = []
        not_connected_names: list[str] = []
        not_responsive_names: list[str] = []
        # Each driver that met a board no firmware runs on, with its port.
        no_firmware_met: list[tuple[str, str]] = []
        passed_on: list[str] = []
        declined_here: list[str] = []
        for entry in real_candidates:
            # Per candidate: an instance left from an earlier one would be
            # released twice below, or released when found=False said not to.
            instance = None
            try:
                instance = entry.cls(**kwargs)
                failure = self._liveness_failure(instance)
                if failure is not None:
                    verdict, why = failure
                    if verdict == 'another_drivers':
                        # A working board, and the next candidate may be the
                        # one it belongs to: no failure is counted.
                        passed_on.append(f'{entry.cls.__name__} {why}')
                        logger.info(
                            f'[registry] {self._kind}: {entry.cls.__name__} {why}; '
                            f'trying next candidate'
                        )
                        _disconnect_quietly(instance)
                        continue
                    if verdict == 'no_firmware':
                        no_firmware_met.append((entry.cls.__name__, instance.port))
                        logger.warning(
                            f'[registry] {self._kind}: {entry.cls.__name__} {why}; '
                            f'refusing it. Its firmware has to be installed.'
                        )
                        _disconnect_quietly(instance)
                        continue
                    {
                        'found': found_false_names,
                        'connected': not_connected_names,
                        'responsive': not_responsive_names,
                    }[verdict].append(entry.cls.__name__)
                    if verdict == 'responsive':
                        logger.warning(
                            f'[registry] {self._kind}: {entry.cls.__name__} {why}; '
                            f'refusing it. The board needs a power cycle.'
                        )
                    else:
                        logger.debug(
                            f'[registry] {self._kind}: {entry.cls.__name__} {why}, '
                            f'trying next candidate'
                        )
                    if verdict != 'found':
                        _disconnect_quietly(instance)
                    continue
                # Every rejection above is logged; without this the
                # SUCCESS path was the only silent one, so which driver
                # actually won could only be inferred from the ABSENCE
                # of a fallback warning -- and the Null* drivers
                # announce themselves at debug, so on a default-level
                # field log it could not be inferred at all.
                logger.info(f'[registry] {self._kind}: using {entry.cls.__name__}')
                return instance, None
            except DriverDeclinedError as e:
                # Decided at the try, as a decline at import would have been:
                # recorded with its words, never ranked as a driver that failed.
                self._declined[e.declined.name] = e.declined
                declined_here.append(entry.cls.__name__)
                logger.debug(f'[registry] {self._kind}: {entry.cls.__name__} declined ({e})')
            except (HardwareError, CameraFirmwareMissingError) as e:
                # The candidate's hardware failed, or its installation lacks
                # the firmware file; a defect of ours leaves as itself. Set
                # when the constructor returned and a liveness check
                # raised: the candidate holds a port and threads to release.
                if instance is not None:
                    _disconnect_quietly(instance)
                last_error = e
                logger.debug(
                    f'[registry] {self._kind}: {entry.cls.__name__} failed '
                    f'({type(e).__name__}: {e}), trying next candidate'
                )
            except Exception:
                # Our own defect goes up as itself, as on the by-name path;
                # the board the candidate opened is released first.
                if instance is not None:
                    _disconnect_quietly(instance)
                raise

        # All real drivers exhausted -- fall back to null if one is registered.
        # The cause is the most specific verdict any driver reached, not the
        # last one to fail: a kind can hold drivers for boards this scope
        # does not have (the FX2 LED driver is registered wherever pyusb is,
        # and raises when an FX2 is attached and fails), and that raise must not hide
        # what the board this scope does have said about itself -- a port
        # held by another program, or a board that answers nothing. A board
        # that was found outranks one that raised, which outranks none found.
        # The last error's type and message travel as the detail, never its
        # traceback: a missing board at startup is an expected fallback, and
        # the stack is always the same driver connect() chain. The empty
        # registry is told apart from "every driver said found=False", which
        # once read as "no real drivers registered" and cost a day chasing
        # why the FX2 was not in the picture.
        tried = tuple(
            e.cls.__name__ for e in real_candidates if e.cls.__name__ not in declined_here
        )
        detail = '' if last_error is None else f'{type(last_error).__name__}: {last_error}'
        declined = tuple(self._declined.values())
        port = None
        if no_firmware_met:
            # Its board is there, alive, and needs its firmware, which says
            # more than any other driver's verdict on the same board.
            cause = 'no_firmware'
            port = no_firmware_met[0][1]
        elif not_responsive_names:
            cause = 'not_responding'
        elif not_connected_names:
            cause = 'port_in_use'
        elif last_error is not None:
            cause = 'connect_failed'
        elif passed_on:
            # A working board every driver that met it passed on: it is
            # there, so it outranks "none found", and no driver here took it.
            # A driver that raised outranks it: a 5.0 board whose answer was
            # damaged is passed on by the field driver and raises in its own,
            # and that board's firmware may well match.
            cause = 'firmware_mismatch'
            detail = f'a working board no driver here takes: {"; ".join(passed_on)}'
        elif found_false_names:
            cause = 'not_detected'
        else:
            cause = 'no_driver'
        fallback = DriverFallback(cause, tried, detail, declined, port)
        for entry in null_candidates:
            last_error_note = f' Last error: {detail}' if detail else ''
            declined_note = f' Not loaded: {"; ".join(map(str, declined))}.' if declined else ''
            if cause == 'no_firmware':
                logger.warning(
                    f'[registry] {self._kind}: the board on {port} runs no firmware: '
                    f'its MicroPython answered the connect and no firmware did, '
                    f'and a power cycle will not change that. Tried: '
                    f'{", ".join(name for name, _ in no_firmware_met)}. '
                    f'Falling back to {entry.cls.__name__}.{last_error_note}'
                )
            elif cause == 'not_responding':
                logger.warning(
                    f'[registry] {self._kind}: all real drivers connected but '
                    f'the board answered nothing to the connect sequence -- it '
                    f'is powered and enumerated, and a board that answers '
                    f'nothing needs a power cycle. Tried: '
                    f'{", ".join(not_responsive_names)}. '
                    f'Falling back to {entry.cls.__name__}.{last_error_note}'
                )
            elif cause == 'port_in_use':
                logger.warning(
                    f'[registry] {self._kind}: all real drivers constructed '
                    f'but reported is_connected()=False (port held by another '
                    f'process, or open() failed). Tried: '
                    f'{", ".join(not_connected_names)}. '
                    f'Falling back to {entry.cls.__name__}.{last_error_note}'
                )
            elif cause == 'connect_failed':
                logger.warning(
                    f'[registry] {self._kind}: all real drivers failed, '
                    f'falling back to {entry.cls.__name__}.{last_error_note}'
                )
            elif cause == 'firmware_mismatch':
                logger.warning(
                    f'[registry] {self._kind}: a board answered whose firmware '
                    f'and this LumaViewPro do not match, falling back to '
                    f'{entry.cls.__name__}: {detail}.'
                )
            elif cause == 'not_detected':
                logger.log(
                    logging.INFO if absence_expected else logging.WARNING,
                    f'[registry] {self._kind}: all real drivers reported '
                    f'found=False (no hardware detected'
                    f'{"; none expected on this scope" if absence_expected else ""}). '
                    f'Tried: {", ".join(found_false_names)}. '
                    f'Falling back to {entry.cls.__name__}.{declined_note}',
                )
            else:
                logger.info(
                    f'[registry] {self._kind}: registry is empty for this '
                    f'kind (no real drivers registered -- check that the '
                    f'driver module is imported somewhere). Falling back '
                    f'to {entry.cls.__name__}.{declined_note}'
                )
            return entry.cls(), fallback

        # No null driver to hand back (the camera): a driver that raised is
        # raised itself, carrying the backend's own type and traceback;
        # otherwise the cause the null path would have recorded, typed.
        if cause == 'connect_failed':
            raise last_error
        raise _NoLiveDriverError(self._kind, fallback) from last_error

    def registered_names(self) -> list[str]:
        """For tests and diagnostics."""
        return sorted(self._entries.keys())

    def availability_line(self) -> str:
        """One line for the environment banner: every driver registered, and every one declined with why.

        Registration runs as each driver module is imported, where nothing
        has started logging, so the banner states what it left.
        """
        registered = ', '.join(
            f'{name!r} -> {entry.cls.__name__} (priority={entry.priority}, '
            f'sim={entry.is_simulator})'
            for name, entry in sorted(self._entries.items())
        )
        declined = ', '.join(
            f'{name!r} ({reason})' for name, reason in sorted(self._declined.items())
        )
        return (
            f'[registry] {self._kind}: registered {registered or "nothing"}; '
            f'declined {declined or "nothing"}'
        )


# Three global registries -- one per driver kind.
motor_registry = DriverRegistry('motor')
led_registry = DriverRegistry('led')
camera_registry = DriverRegistry('camera')
