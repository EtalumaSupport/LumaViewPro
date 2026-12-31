# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""MotionAPI -- sub-API for stage / focus / turret motion.

MotionAPI owns the motion state slots (_pos_cache, _axis_state,
_arrival_events, _position_listeners, _motion_wake,
_motion_monitor_stop, _motion_monitor_thread, _commands_open) and
the bodies of all stage / focus / turret methods. Lumascope keeps a
small set of one-line method-name forwarders (home, etc.)
for production callers; those retire as production migrates.

Constructor signature:
    MotionAPI(scope, driver) -- scope is the Lumascope back-ref;
    driver is the MotorBoardProtocol instance (also accessible as
    scope._motion_driver).

Within a relocated body:
    * driver calls use ``self._driver.X`` (the bound MotorBoardProtocol
      handle re-resolved through scope on every access).
    * cross-method calls to a sibling on this surface call directly.
    * cross-method calls to non-motion helpers on Lumascope route via
      ``self._scope.X``.

Its members are listed in the API reference, docs/api-reference.md.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import enum
import functools
import logging as _logging
import threading
import time
from typing import TYPE_CHECKING, ClassVar, NamedTuple, NoReturn
from collections.abc import Callable, Iterable, Iterator, Mapping

from _lumascope.drivers import host_clock
from _lumascope.drivers.exceptions import (
    AxesNotHomedError,
    BoardReportedError,
    HardwareError,
    MotionInterlockError,
)
from _lumascope.drivers.null_motorboard import NullMotionBoard
from _lumascope.drivers.protocols import (
    DrivesFans,
    HomesWhole,
    PlacesItsXyIndex,
    SetsRunCurrent,
    StopsForAnInterlock,
)
from _lumascope.lib.fans import Fan, FanSpeed
from _lumascope.lib import profile_trace
from _lumascope.lvp_logger import logger
from _lumascope.lib.log_helpers import VERBOSE
from _lumascope.modules.finite_number import refuse_unless_finite_number, refuse_unless_wait_s
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    AxisMovingError,
    AxisStateUnknownError,
    ClampedToTravel,
    ControlSessionRefusedError,
    FanAbsentNotice,
    FanOffNotice,
    HardwareCommandRefusedError,
    HomingFailedError,
    HomingFaultError,
    HomingStoppedError,
    MissingPart,
    MotorStopFailedError,
    MoveBehindAFailureError,
    MoveFaultError,
    MoveNotCompletedError,
    MoveStoppedError,
    MoveSupersededError,
    MoveWaitExpiredError,
    PositionOutOfRangeError,
    TRY_AGAIN,
    XyCalibrationRefusedError,
)
from _lumascope.modules.scope_parts import Board, Part
from _lumascope.modules.lumascope_api.bring_up import PartReason, Substitution
from _lumascope.modules.notification_center import notifications
from _lumascope.modules.activity_claim import (
    Taking,
    acting,
    activity_taking,
    acts_for_the_holder,
    current_taking,
    guarded_write,
)
from _lumascope.modules.caller import Caller, current_caller
from _lumascope.modules.operation import (
    Operation,
    refuse_waiting_on_this_thread,
    this_thread_is_the_motion_monitor,
)
from _lumascope.modules.sequential_io_executor import (
    IOTask,
    ask_now,
    asked_as_made,
    asked_before,
    slow_task_budget,
)
from _lumascope.modules.video_cadence import StallWatch

# Declared costs, module-level because the @slow_task_budget decorators run at
# class-body time and cannot reach a class attribute defined further down.
#
# Homing legitimately takes 10-60+ seconds depending on travel distance and
# starting position: how long the homing command may run before the
# elapsed-time warning means anything. It bounds nothing.
_HOMING_SLOW_TASK_S = 120.0

# A turret move is three physically-waited motions (Z park, turret, Z restore),
# so it runs past a threshold written for one and warned on every successful
# move. Measured 5.2s on an LS850T between adjacent positions; this is ~3x
# that, the "unusual" bound rather than the hung bound. Budget row:
# Firmware docs/PERFORMANCE_BUDGETS.md, turret move.
_TURRET_MOVE_SLOW_TASK_S = 15.0

# What a move's progress watch is started on when the monitor first sees the
# move armed: equal to no reading, so the first good read counts as progress
# and a move never read is given up at the window.
_NOT_YET_READ = object()

# The stop generation of a move asked before the last press of stop_motion:
# below every generation the counter takes, so it reads as stopped against
# any of them.
_ASKED_BEFORE_A_STOP = -1


class _StopCounts(NamedTuple):
    """The two stop counts as a turret change or a home read them when it began.

    ``_ASKED_BEFORE_A_STOP`` in both for one stopped before it began, so
    every comparison with a count reads as stopped.
    """

    generation: int
    stops_asked: int


_STOPPED_BEFORE_IT_BEGAN = _StopCounts(_ASKED_BEFORE_A_STOP, _ASKED_BEFORE_A_STOP)

# How far below the stage floor an objective's top stays at its safe maximum
# Z. A safety rule, one for every scope, so no unit's config can loosen it;
# the floor's own height is each unit's calibration, in its motor config.
_SAFE_MAX_Z_CLEARANCE_UM = 1000.0

# What a person does after homing, when a calibration was refused for a
# position not known: ends that refusal's sentence.
_THEN_CALIBRATE = 'calibrate the XY stage'


# The order a full home takes on a board that homes the axes it is given:
# each row's axes together. Z first, so the objective is down before the
# turret or the stage moves.
_HOME_ORDER = (('Z',), ('T',), ('X', 'Y'))


def _under_one_stop_count(body):
    """Every move of a turret change or a home drives under the stop counts read as it began.

    So a stop between two of its moves withholds the next one, with nothing
    written that other work reads. A body run inside another's (a home's
    restore of the turret) is part of it, and drives under its counts.
    """

    @functools.wraps(body)
    def run(self, *args, **kwargs):
        with self._stop_lock:
            counts = self._stop_counts_now()
        with self._driving_under(counts):
            return body(self, *args, **kwargs)

    return run


def _home_runs_its_own_moves(body):
    """A home body's own moves are asked as the home makes them.

    A STOP the board cannot take while it homes is refused and the home
    runs to its end, its Z park and restore included, so nothing a press
    withholds is the home's own; what was asked after the home began, and
    waits behind it, is.
    """

    @functools.wraps(body)
    def run(*args, **kwargs):
        with asked_as_made():
            return body(*args, **kwargs)

    return run


# The axes a plate coordinate is defined for: the plate lies in X and Y.
_PLATE_AXES = ('X', 'Y')

# Match _lumascope.py's module-level _api_log channel so relocated
# bodies log to the same handler chain.
_api_log = _logging.getLogger('LVP.api')

# A motion member that stores what it sets, admitted and counted by the
# session's claim (``guarded_write``); a scope no session composes has none.
_guarded_write = guarded_write(lambda motion: motion._scope._activity_claim)

from _lumascope.lib.stage_interlock import (
    INTERLOCK_OF_REFUSAL,
    INTERLOCK_TITLES,
    REFUSED_BEFORE_MOTION,
    STOPPED_MID_MOVE,
)
from _lumascope.modules.axes import Axis, AxisState, HomeTarget, PlateAxis, StageAxis
from _lumascope.modules.lumascope_api.runtime_state import refuse_unless_frame_point
from _lumascope.modules.lumascope_api._constants import (
    refuse_pwm_fan_pct,
    AxisPosition,
    MOTOR_POSITION_LIMIT,
    TurretStatus,
    refuse_acceleration_pct,
    refuse_run_current_level,
    refuse_unless_turret_slot,
)
from _lumascope.modules.api_surface import Admission, api, api_fields
from _lumascope.modules.closed_sets import refuse_unless_offered
from _lumascope.modules.frame_validity import FrameValiditySource
from _lumascope.modules.coord_transformations import (
    AxisLimits,
    PlateLocation,
    PlateReach,
    StageOffset,
    StagePosition,
)
from _lumascope.modules.live_work import WorkKind
from _lumascope.modules import xy_calibration
from _lumascope.modules.xy_calibration import CALIBRATION_PLATE, XyCalibrationWells

# The reason of a home whose axes all homed and whose move to a position
# after home did not end there, by how that move ended: a home's fault says
# each fact in a failed move's word, or the interlock's.
_PARK_FAULTS = {
    **{reason: reason for reason in MoveFaultError.titles},
    **INTERLOCK_OF_REFUSAL,
    **{stopped: interlock for interlock, stopped in STOPPED_MID_MOVE.items()},
    'monitor_ended': 'monitor_ended_mid_move',
    'position_unread': 'position_unread_after_move',
    'not_connected': 'board_lost',
}

if TYPE_CHECKING:
    from _lumascope.modules.lumascope_api._lumascope import Lumascope
    from _lumascope.drivers.protocols import MotorBoardProtocol


def _plate_axes_given(at: PlateLocation) -> tuple[tuple[StageAxis, float], ...]:
    """The X and Y ``at`` gives, as ``(axis, mm)``, each refused unless it is a finite number; a Z is refused.

    The one check of a plate move's argument, for every plate move.

    Raises:
        ArgumentRefusedError: ``'plate_frame_axis'``, a Z given: a plate
            position has no Z; ``'not_a_number'``, an axis given is not a
            finite number.
    """
    if at.z_um is not None:
        raise ArgumentRefusedError(
            'plate_frame_axis', argument='axis', value='Z', offered=_PLATE_AXES
        )
    given = tuple(
        (axis, mm)
        for axis, mm in ((StageAxis.X, at.x_mm), (StageAxis.Y, at.y_mm))
        if mm is not None
    )
    for axis, mm in given:
        refuse_unless_finite_number(mm, f'at.{axis.lower()}_mm')
    return given


# Built from the interlocks' one list, which a driver reads too and so
# lives below src/_lumascope/modules/: the API names the driver's words by this set.
Interlock = enum.StrEnum(
    'Interlock', [(reason.upper(), reason) for reason in INTERLOCK_TITLES], module=__name__
)
Interlock.__doc__ = """A stage hardware interlock. Either one, open, refuses a home; the
    lid also refuses a move and stops one under way.

    Its value is also the reason the driver's fault carries when the
    interlock stops a command, which stays a string, as every reason does;
    a command it stopped before anything moved is refused
    (``HardwareCommandRefusedError``) with a reason of its own,
    ``'lid_open_before_motion'`` or ``'stage_unpowered_before_motion'``.
    """


class _Move:
    """One move's outcome, fixed when the move ends.

    Created in the hold that sets its axis MOVING, and settled in the hold
    that ends it -- the monitor's IDLE, an UNKNOWN, or another move or a
    home taking the axis -- so what later happens to the axis is never
    read as this move's outcome. Settled once: the first ending wins.

    Attributes:
        axis: The axis it drives.
        stop_generation: ``MotionAPI._stop_generation`` as the move's body
            read it before driving; a different one at the move's IDLE
            means a STOP the board took ended it.
        armed: Whether the move's first target is known written, so the
            board's reached bit is this move's -- its backlash leg's while
            ``pending`` is set, else its final target's: set by
            ``_publish_drive``. Until then a reached bit is the previous
            target's, so the monitor does not read the axis, and the arming
            wakes it.
        pending: The final target still to write after the move's backlash
            leg, which the monitor writes once the leg arrives
            (``_finish_leg``); None for a move with no leg. Set only while
            the leg is live: cleared by the final write, by a STOP
            (``_send_stop``), and by the move's settling, so a reader never
            asks anything else of it. A move with one is never judged
            arrived: the reached bit is the leg's.
        outcome: ``'arrived'``, ``'stopped'``, ``'lid_open_mid_move'``,
            ``'superseded'`` or ``'faulted'``; None until settled.
        fault: The error an UNKNOWN ending carried, or None.
        target: The final target the move wrote to the board, set by
            ``_publish_drive``, or by ``_finish_leg`` after a leg; None until
            written, and for good when a stop withheld it.
        standing: Where the axis was going when this move took it: the
            commanded target of the move it replaced, read in the hold that
            set it MOVING (``_set_axis_state``). The board still drives
            there until this move's first write lands, so it is the move's
            target until the move is armed. None when nothing stood -- the
            axis's first move, after a home or a fault, or a replaced move
            begun before a STOP the board has since taken -- and cleared by
            a STOP (``_send_stop``): the stage is where the STOP left it.
        operation: The move as its caller holds it: done by ``publish``,
            once the hold that settled the move has been released and the
            axis's listeners told.
        caller: Who asked for the move, read where it began, on the lane.
        lost_at: For a move settled ``'faulted'``, a mark in the one ask
            order taken in the hold that settled it: a request asked before
            it was queued while the axis's position was still known. None
            for every other move. A faulted move stays its axis's current
            move while the axis is UNKNOWN, so the pre-drive gate reads the
            loss from it.
    """

    __slots__ = (
        'armed',
        'axis',
        'caller',
        'fault',
        'lost_at',
        'operation',
        'outcome',
        'pending',
        'standing',
        'stop_generation',
        'target',
    )

    def __init__(self, axis: str, stop_generation: int, stop: Callable[[], None]) -> None:
        self.axis = axis
        self.stop_generation = stop_generation
        self.armed = False
        self.pending: float | None = None
        self.outcome: str | None = None
        self.fault: MoveFaultError | None = None
        self.target: float | None = None
        self.standing: float | None = None
        self.operation = Operation(stop=stop)
        self.caller = current_caller()
        self.lost_at: int | None = None

    def settle(self, outcome: str, fault: MoveFaultError | None = None) -> bool:
        """Fix the outcome, unless the move is already settled; whether this call fixed it.

        A settled move's leg is over, so its final target is no longer pending.
        Called only in ``_set_axis_state``'s hold, so ``lost_at`` is marked
        in the same hold as the UNKNOWN write that loses the axis.
        """
        if self.outcome is not None:
            return False
        self.outcome = outcome
        self.fault = fault
        self.pending = None
        if outcome == 'faulted':
            self.lost_at = ask_now()
        return True

    def publish(self) -> None:
        """Settle the operation with the outcome: None on arrival, else what ended the move.

        Called outside ``_axis_state_lock``: a done-callback, or a waiter
        woken here, reads the motion state through that lock.
        """
        error = self.error()
        if error is None:
            concurrent.futures.Future.set_result(self.operation, None)
        else:
            concurrent.futures.Future.set_exception(self.operation, error)

    def error(self) -> MoveNotCompletedError | None:
        """What ended the move: None on arrival or while unsettled, else its error."""
        if self.outcome in (None, 'arrived'):
            return None
        # Only a fault carries its object; a later command's ending is its
        # own class, quiet, and every other ending is a stop.
        if self.fault is not None:
            return self.fault
        if self.outcome == 'superseded':
            return MoveSupersededError(self.axis, self.outcome)
        return MoveStoppedError(self.axis, self.outcome)


@api_fields('axis', 'axis_position')
@dataclasses.dataclass(frozen=True)
class PositionChanged:
    """A position event: a stage axis, and its state and position as ``axis_positions`` answers.

    Attributes:
        axis: The stage axis that changed: X, Y or Z.
        axis_position: Its state and position after the change.
    """

    axis: StageAxis
    axis_position: AxisPosition


@api_fields('status')
@dataclasses.dataclass(frozen=True)
class TurretChanged:
    """A turret event: its state and slot as ``turret_status`` answers.

    Attributes:
        status: The turret's state and slot after the change.
    """

    status: TurretStatus


@api_fields('on_off_fan', 'pwm_fan_pct', 'tachometer_rpm')
@dataclasses.dataclass(frozen=True)
class FanState:
    """The motor board's fans as the board states them when asked.

    Attributes:
        on_off_fan: What the on/off fan is set to; None when the unit has
            none.
        pwm_fan_pct: The PWM fan's percent; None when the unit has none.
        tachometer_rpm: The speed counted on the tachometer line over the
            board's last second. Both fans pulse the one line, and with both
            turning their pulses merge, so the count is neither fan's speed
            (``capabilities.tachometer_shared``); 0 for a fan with no
            tachometer wire as for one stopped. None when no fan is fitted.
    """

    on_off_fan: FanSpeed | None
    pwm_fan_pct: int | None
    tachometer_rpm: int | None


@dataclasses.dataclass(frozen=True)
class _FanRow:
    """One fan: the member that sets it, its stored choice, the part a refusal
    names when the unit lacks it, how a notice names it, and the judge of a
    choice (the value written, or ``ArgumentRefusedError``)."""

    member: str
    setting: str
    part: Part
    words: str
    judge: Callable[[object], FanSpeed | int]


# The one table over the fans: every refusal, write, store and bring-up step
# for a fan reads its row. The board's one write takes either fan's value,
# its kind naming the fan.
_FANS: Mapping[Fan, _FanRow] = {
    Fan.ON_OFF: _FanRow(
        'set_on_off_fan',
        'motion.fan.on_off',
        Part.ON_OFF_FAN,
        'on/off fan',
        functools.partial(refuse_unless_offered, FanSpeed, argument='speed'),
    ),
    Fan.PWM: _FanRow(
        'set_pwm_fan_pct',
        'motion.fan.pwm_pct',
        Part.PWM_FAN,
        'PWM fan',
        refuse_pwm_fan_pct,
    ),
}


class _Phase(enum.StrEnum):
    """Where a started turret change or a claimed home stands."""

    WAITING = 'waiting'
    DRIVING = 'driving'
    ENDED = 'ended'


class _Begun:
    """Whether a started turret change or a claimed home has begun, and its own stop.

    Its phase is written and read under ``_stop_lock``, the hold a STOP is
    sent in, and the counts it drives under are read in the hold that ends
    its wait. So its stop is always one of three: asked while it waits, it
    keeps the thing from beginning and sends nothing; while it drives, the
    board's STOP, which its counts tell from an arrival; once it has ended,
    nothing.
    """

    def __init__(self, motion: MotionAPI) -> None:
        self._motion = motion
        self._phase = _Phase.WAITING
        self._stopped_waiting = False

    @property
    def waiting(self) -> bool:
        return self._phase == _Phase.WAITING

    @contextlib.contextmanager
    def driving(self) -> Iterator[None]:
        """The thing's body: it begins on entry and has ended on exit."""
        motion = self._motion
        with motion._stop_lock:
            self._phase = _Phase.DRIVING
            counts = (
                _STOPPED_BEFORE_IT_BEGAN if self._stopped_waiting else motion._stop_counts_now()
            )
        try:
            with motion._driving_under(counts):
                yield
        finally:
            with motion._stop_lock:
                self._phase = _Phase.ENDED

    def stop(self) -> None:
        """Stop the thing, and nothing asked for beside it.

        Raises:
            HardwareCommandRefusedError, MotorStopFailedError: as ``stop_motion``,
                for one that drives.
        """
        with self._motion._stop_lock:
            if self._phase == _Phase.WAITING:
                self._stopped_waiting = True
                return
        self._motion._stop_motion_while(lambda: self._phase == _Phase.DRIVING)


class MotionAPI:
    """The stage (X and Y), focus (Z) and turret: moves, homes and positions.

    X, Y and Z are in um, a plate position in mm (``move_to_plate``,
    ``move_to_well``), the turret by slot. A move's ``start_*`` form returns
    an ``Operation`` to wait on or stop (over REST, a job); its blocking
    form, ``move_*`` or ``home``, waits and is in-process only.
    ``stop_motion`` stops every axis and ends the live run.

    A move's operation is done once every axis it drives has ended: at
    rest, given up, or taken by another move or a home. Its ``result()``
    answers when every axis arrived, and otherwise raises the ending of the
    first axis, X before Y, that did not: ``MoveFaultError``, the move
    failed and left its axis UNKNOWN; ``MoveStoppedError``, a stop or the
    lid ended it; ``MoveSupersededError``, another move or a home took its
    axis. Its ``stop()`` sends the board's STOP, which halts every axis;
    unlike ``stop_motion`` it ends neither a manual recording nor the live
    run.
    """

    _MOTION_POLL_INTERVAL = 0.02  # the wait between polls, not their period
    # How long an axis may sit MOVING with the motor board disconnected
    # before the monitor faults it to a terminal state. Well above a
    # transient USB blip, well below the 120s motion timeout.
    _DISCONNECT_FAULT_S = 3.0

    # Maps a motion axis to its frame-validity source. X and Y share
    # 'xy_move'; Z and the turret each have their own source so the
    # settle-check gates on the correct axis reaching IDLE. A turret
    # move that recorded 'xy_move' would clear the moment X/Y read idle,
    # before the turret physically finished.
    _AXIS_VALIDITY_SOURCE: ClassVar[dict[str, FrameValiditySource]] = {
        'Z': FrameValiditySource.Z_MOVE,
        'T': FrameValiditySource.TURRET,
    }

    def __init__(self, scope: Lumascope, driver: MotorBoardProtocol) -> None:
        # `driver` is asked only to tell this surface of its interlock stops,
        # and is not kept: `_driver` is a dynamic property that re-resolves
        # through `_scope` on every access. Lumascope reassigns
        # `_motion_driver` during connect() / disconnect() (e.g. swaps to
        # NullMotionBoard on disconnect); capturing the init-time handle
        # would leave this surface talking to a stale driver after every
        # reconnect.
        self._scope = scope

        # ------------------------------------------------------------------
        # Motion state slots.
        #
        # Locks and events are initialized here; per-axis dicts are
        # populated by _init_axes() called from Lumascope.__init__ after the
        # motion driver is constructed and present_axes is known.
        # ------------------------------------------------------------------
        self._pos_cache_lock = threading.Lock()

        # TimedLock on the hot axis-state lock records contention to
        # lock_trace.csv when profile_trace_enabled is set in settings.json.
        # Never hold it across a serial call (30-200 ms on the motor bus), a
        # log line, a listener or a move's publish: every motion read waits
        # behind it. Its bodies are read for that at build time
        # (tests/guards/test_the_axis_state_lock_holds_only_state_work.py);
        # a wall-clock hold time measures the scheduler, not the body.
        self._axis_state_lock = profile_trace.TimedLock(
            threading.Lock(), name='motion._axis_state_lock'
        )

        # Motion monitor wakeup -- set when any axis starts MOVING, cleared
        # when all axes are back to IDLE. The monitor thread sleeps on this.
        self._motion_wake = threading.Event()

        # Position change listeners -- push-based UI update mechanism.
        # A position listener is called with (axis, AxisPosition) whenever a
        # stage axis's position cache or state changes; a turret listener with
        # the TurretStatus whenever the turret's state or slot does. Both
        # fire from the IO executor thread, so they MUST hand UI work
        # to the UI thread (ScopeSession.post_to_ui).
        self._position_listeners_lock = threading.Lock()
        self._position_listeners: list = []
        self._turret_listeners: list = []
        self._stop_press_listeners_lock = threading.Lock()
        self._stop_press_listeners: list = []

        # The several-move commands open now (``one_command``): while any is,
        # no motion change settles, so a capture cannot take a frame from
        # between a command's moves. A count, since a turret change opens
        # its own inside going to a step's.
        self._commands_lock = threading.Lock()
        self._commands_open = 0
        # Those of them that turn the turret: the turret's own axis is at
        # rest while such a command moves Z, and the scope is still moving.
        self._turret_commands_open = 0
        # The latest still-moving read an arrival handed over while a command
        # was open: the earliest its last move can have stopped, which its
        # close gives the changes it stamps. None when no arrival carried one.
        self._command_moving_seen_ns: int | None = None

        # Motion monitor thread handle -- populated by _start_monitor().
        # Not started at __init__ because the motion driver and per-axis
        # dicts aren't ready yet; Lumascope.__init__ calls _start_monitor()
        # after _init_axes().
        self._motion_monitor_stop = threading.Event()
        self._motion_monitor_thread: threading.Thread | None = None
        # Per-axis monotonic timestamp first seen disconnected-while-moving;
        # used by the monitor to bound how long an axis stays MOVING after
        # the board vanishes. Only the monitor thread touches it.
        self._disconnect_since: dict[str, float] = {}
        # Per-axis (move, its progress watch): the watch is fed the axis's
        # microstep reading on every good read and fires once the reading
        # has held one value for the stall window, the clock starting when
        # the monitor first sees the move armed, so an axis never read fires
        # too. Bounds a connected-but-stalled axis the same way
        # _disconnect_since bounds a vanished board. Kept with its move, so a
        # retarget never inherits the earlier move's clock.
        # Without it, a move whose position_reached never fires wedges
        # every state-reader -- capture settle-checks, is_any_axis_moving pollers --
        # forever, while only explicit waiters carry their own timeout.
        # Only the monitor thread touches it.
        self._moving_since: dict[str, tuple[_Move, StallWatch]] = {}
        # When the last arrival read that found each moving axis not yet
        # arrived began: the earliest the axis can have stopped, handed to
        # frame validity with the arrival. Only the monitor thread touches it.
        self._moving_seen_ns: dict[str, int] = {}
        # Set when the monitor's loop has ended other than at the scope's
        # close: nothing would judge a move, so every later drive is refused
        # until the monitor is started again.
        self._monitor_ended = False
        # The move whose failed position read the monitor has already
        # warned of: once per move, not once per poll, which is about fifty
        # a second. Only the monitor thread touches it.
        self._unread_warned: dict[str, _Move] = {}
        # The same, for a failed arrival read.
        self._status_unread_warned: dict[str, _Move] = {}
        # The axis's current move: the record its MOVING write created,
        # kept after the move ends so a wait on the axis can read the fault
        # it ended with; None after a home starts, so a later wait never
        # raises an earlier move's fault. A verdict for one move -- the
        # monitor's IDLE or stall, the waiter's timeout -- is written only
        # while that move is still the axis's MOVING one: an IDLE or a fault
        # meant for a move a later one replaced must not end the later one.
        # Under _axis_state_lock.
        self._current_move: dict[str, _Move | None] = {}

        # Per-axis state dicts -- empty until _init_axes() fills them.
        self._pos_cache: dict = {}
        self._axis_state: dict = {}
        self._arrival_events: dict = {}

        # The turret slot in the light path: the slot last commanded by a
        # turret command (the turret move, either home) that returned
        # without error and with no stop issued while it ran. The turret
        # has no encoder, so this is the only truth there is about it; the
        # controller's step counter reports steps issued, not glass in the
        # path, and is never read as a slot. None -- unknown -- from the
        # moment a turret command starts until it succeeds, after any
        # failure, and whenever T goes UNKNOWN (``_set_axis_state``).
        # Written through ``_record_turret_slot``, which tells the turret
        # listeners, but for the UNKNOWN write, whose state change tells them.
        self._last_turret_position: int | None = None

        # Bumped by every stop_motion. A STOP sets target = actual on every
        # axis, so a move in flight then reports "reached" at a place
        # nobody commanded; a waited move compares this against the value
        # it saw before driving to tell a stop from an arrival.
        self._stop_generation = 0
        # The move's reason for each generation an interlock's stop began
        # keyed by that generation; a generation with no entry was begun by
        # a Stop. A move stopped short ends with the reason of the first
        # generation after its own (``_stop_reason``): the stop that halted
        # it. Written before the bump it names, so a move that reads the new
        # generation reads its reason. One entry per lid opening that halted
        # the stage, kept for the scope's life.
        self._interlock_stops: dict[int, str] = {}
        # Held for a write of the generation and its reason, and nothing
        # else: an interlock's stop is recorded under the driver's lock,
        # which a holder of _stop_lock waits for, so _stop_lock cannot
        # serialize the two writers. Taken last.
        self._generation_lock = threading.Lock()
        # Bumped by the Stops someone asked for (stop_motion), not by the
        # scope's own halt (_stop: the teardown, a stall) or a stop the stage
        # made in refusing for an interlock:
        # a home that has not driven yet is ended by an asked Stop, while
        # the lid's stop halts what was moving and the home's own interlock
        # read refuses it with the lid as the cause. Written and read under
        # _stop_lock.
        self._stops_asked = 0
        # Where the last press of stop_motion stands in the executors' one
        # ask order, refused or not: work asked before it drives nothing,
        # because the person pressed STOP after asking for it. Written and
        # read under _stop_lock.
        self._last_press_ask = 0
        self._stop_lock = threading.Lock()
        # The counts the turret change or home this thread runs drives under
        # (``_driving_under``); no ``counts`` on a thread running neither.
        self._drives_under = threading.local()
        # How many homes drive now on a board that cannot take a STOP until
        # the home ends: stop_motion is refused while any does, not queued
        # behind it. A count, as a scope built without a Session can run two
        # homes at once. Written and read under _stop_lock.
        self._unstoppable_homes_driving = 0

        if isinstance(driver, StopsForAnInterlock):
            driver.tell_interlock_stops(self._record_interlock_stop)

    def _init_axes(self, present_axes: list[str], homed_axes: list[str]) -> None:
        """Populate per-axis state dicts from the detected axes.

        Called from Lumascope.__init__ after the
        motion driver's detect_present_axes() has run. NullMotionBoard
        returns [] so a system with no motor hardware ends up with empty
        dicts -- all state-touching methods handle that via no-ops.

        An axis the hardware reports homed starts IDLE, not UNKNOWN.
        Seeding every axis UNKNOWN meant a fresh process was blind to a
        scope that was already homed and still powered, so the pre-drive
        gate refused it -- correct for a scope that has never been homed,
        wrong for one whose reference frame is live. The GUI never saw
        this because it homes at startup; every headless caller saw it
        always, and the only fixes available to them were to re-home
        (destroying the position they attached to measure) or to bypass
        the gate. Neither is acceptable, so the state store is told the
        truth instead.

        Homed is not enough on its own: IDLE says the cache holds where the
        axis is, so each axis's position is read here, and only a homed
        axis whose read succeeded starts IDLE. One whose read failed starts
        UNKNOWN, holding the 0.0 seed, which nothing read. The read is here
        rather than a later call so that no constructor can skip it and
        leave a homed axis IDLE on the seed.

        homed_axes is required rather than defaulted: a caller that
        forgets it would silently reintroduce the blind seeding, and
        that failure is invisible until a headless run is refused.

        Args:
            present_axes: List of axis names the hardware actually has.
            homed_axes: Those axes the hardware reports as already homed.
        """
        # Keyed by the members, so every answer read from these is too.
        present_axes = [Axis(ax) for ax in present_axes]
        self._pos_cache = dict.fromkeys(present_axes, 0.0)
        self._axis_state = dict.fromkeys(present_axes, AxisState.UNKNOWN)
        self._arrival_events = {ax: threading.Event() for ax in present_axes}
        for ev in self._arrival_events.values():
            ev.set()  # Start as "arrived" (not moving)
        self._current_move = dict.fromkeys(present_axes)
        read = self._refresh_position_cache()
        with self._axis_state_lock:
            for ax in present_axes:
                if ax in homed_axes and ax in read:
                    self._axis_state[ax] = AxisState.IDLE

    def _start_monitor(self) -> None:
        """Spawn the motion monitor thread.

        Called from Lumascope.__init__ after _init_axes() so the thread
        always sees fully populated state dicts. Separate from __init__
        so the scope's constructor starts it only once the axes are populated.
        """
        self._motion_monitor_stop.clear()
        self._monitor_ended = False
        self._motion_monitor_thread = threading.Thread(
            target=self._motion_monitor_loop,
            name='motion-monitor',
            daemon=True,
        )
        self._motion_monitor_thread.start()

    def _disconnect(self) -> None:
        """Stop the motion monitor and reset axis states.

        Called from Lumascope.disconnect() after its STOP and before the
        motor driver is swapped to NullMotionBoard. Until the monitor stops
        here it reads the board, so a move that arrived or that the STOP
        halted ends as such; one still moving now ends ``'stopped'`` at the
        UNKNOWN, as the STOP ended it. Sets all arrival events so any
        blocked waiters unblock cleanly.
        """
        self._motion_monitor_stop.set()
        self._motion_wake.set()  # unblock if sleeping
        if self._motion_monitor_thread is not None and self._motion_monitor_thread.is_alive():
            self._motion_monitor_thread.join(timeout=1.0)

        # Through the one writer of the state: it sets each arrival event,
        # so any blocked waiter unblocks, and clears the turret slot with
        # an UNKNOWN T.
        for ax in list(self._axis_state):
            self._set_axis_state(ax, AxisState.UNKNOWN)

    @property
    def _driver(self) -> MotorBoardProtocol:
        return self._scope._motion_driver

    # ------------------------------------------------------------------
    # Position-knowledge authority.
    #
    # _axis_state is the ONE store for "is this axis position known."
    # Three producers write UNKNOWN into it -- a failed home, the
    # disconnect fault, the stall fault -- and everything that asks the
    # question reads it here, so a new producer is automatically honored
    # by every consumer.
    # ------------------------------------------------------------------

    @staticmethod
    def _position_known(state: str) -> bool:
        """Whether an axis in ``state`` has a valid reference position.

        IDLE and MOVING both have one: a move in flight knows what frame
        it is moving in, it just does not know the instantaneous
        position. HOMING does not have one yet -- the reference is being
        established -- and UNKNOWN has lost it.
        """
        return state in (AxisState.IDLE, AxisState.MOVING)

    def _drive_failure(self, cause: Exception | None) -> str:
        """The reason of a move or a home the driver raised ``cause`` for:
        the board lost, the board's refusal to drive an axis whose motor
        driver failed its check, or any other failure of the command."""
        if self._board_lost():
            return 'board_lost'
        if isinstance(cause, BoardReportedError) and cause.code == 'DRIVER_FAULT':
            return 'driver_fault'
        return 'driver_failed'

    def _fail_drive(self, axis: str, move: _Move, cause: Exception) -> NoReturn:
        """A commanded move failed at the driver: the axis is UNKNOWN, and raise.

        The axis is MOVING and disarmed from the drive's start, so no
        verdict can end it, and left there it would read as moving forever;
        a raise from the driver lands here, which makes it terminal.

        A failure that lost the board is told as a lost board, the
        monitor's own reason: the presence record is asked here, so the
        exchange that finds the loss says what every later command says.

        Raises:
            MoveFaultError: the fault the move ended with --
                ``'board_lost'`` when the motor board is no longer
                connected, ``'driver_fault'`` when the board refused it for
                the axis's failed motor driver, else ``'driver_failed'``,
                chained from the driver's error; unless the monitor gave the axis up first
                (a lost board), whose object it then is. The one object
                its caller reports.
        """
        failed = MoveFaultError(axis, self._drive_failure(cause))
        failed.__cause__ = cause
        self._set_axis_state(axis, AxisState.UNKNOWN, fault=failed)
        raise move.fault or failed

    def _refuse_for_interlock(
        self,
        axis: str,
        move: _Move,
        state_before: str,
        cause: MotionInterlockError,
        member: str,
    ) -> NoReturn:
        """The stage's interlock refused a move's drive: raise the API's refusal.

        Refused before anything moved, no target of the move reached the
        board, so the axis gets back the state it had (``_give_back_states``),
        its position known. A stop the driver made in refusing has already
        moved the stop generation (``_record_interlock_stop``), so the
        refused move settles with the interlock's reason and a move waiting
        on another axis the stage halted raises it (``'lid_open_mid_move'``) instead of
        reading the halt as arrival. A refusal after something moved is not
        a refusal, and fails the drive as any driver error does.

        Raises:
            HardwareCommandRefusedError: the interlock's refusal before
                motion (``REFUSED_BEFORE_MOTION``), chained from the
                driver's error.
            MoveFaultError: ``'driver_failed'``, when the driver says
                the refused command had moved.
        """
        if cause.moved:
            self._fail_drive(axis, move, cause)
        self._give_back_states({axis: state_before})
        _api_log.info(f'{member} {axis} REFUSED: {cause.reason}')
        raise HardwareCommandRefusedError(REFUSED_BEFORE_MOTION[cause.reason], member) from cause

    def _give_back_states(self, states: Mapping[str, str]) -> None:
        """Put back the states a command the interlock refused found its axes in.

        Nothing of the refused command moved, so each axis is where it was.
        An axis that was moving had its move settled by the command's own
        HOMING or MOVING write, and a MOVING axis carries a move of its own,
        so it gets a new one, armed with no target, as a drive a stop
        withheld is: the monitor sets it IDLE where it comes to rest. Any
        other state is written back as it was, and a move it ends is
        settled against the current stop generation, so the refused move
        reads the interlock's reason when the stage stopped in refusing it.
        """
        for axis, state in states.items():
            if state == AxisState.MOVING:
                self._begin_move(axis, self._stop_generation)
                self._publish_drive(axis, False, None, after_leg=False)
            else:
                self._set_axis_state(axis, state, stop_generation=self._stop_generation)

    def _record_interlock_stop(self, reason: str) -> None:
        """The stage stopped every axis in refusing for the interlock ``reason``.

        Moves the generation as ``_send_stop`` moves it, recording the
        interlock as its reason, so every move on an axis the stage halted
        raises its reason (``'lid_open_mid_move'``) instead of reading the
        halt as arrival, and is not read as anyone's Stop.

        The driver calls it with its own lock held, before the board can be
        read again, so no read sees the halt without its record. A move that
        arrived just before the stop can still end by it, as one can by a
        Stop.
        """
        with self._generation_lock:
            self._interlock_stops[self._stop_generation + 1] = STOPPED_MID_MOVE[reason]
            self._stop_generation += 1

    def _stop_reason(self, stop_generation: int) -> str:
        """How a move begun under ``stop_generation`` and stopped short ends:
        the reason of the stop that halted it, the first after its own.

        ``'lid_open_mid_move'`` when that stop was the stage's for its lid,
        else ``'stopped'``. A move asked before a press (``_ASKED_BEFORE_A_STOP``)
        is that press's, so ``'stopped'``.
        """
        return self._interlock_stops.get(stop_generation + 1, 'stopped')

    def _axis_states(self, axes: Iterable[str]) -> dict[str, str]:
        """The states ``axes`` hold now, read together."""
        with self._axis_state_lock:
            return {axis: self._axis_state.get(axis) for axis in axes}

    def _board_lost(self) -> bool:
        """Whether the reads answer every axis UNKNOWN: no motor board is connected.

        The board's one presence record (``Lumascope.motor_connected``),
        asked when a read is made, so a board lost while every axis is idle
        reads as lost from the first exchange that finds it, with nothing
        written into the axis store. Until an exchange finds the loss the
        reads answer what was last known: no read polls the board.
        """
        return not self._scope.motor_connected

    def _read_axis_states(self) -> dict[str, str]:
        """Every axis's state as the reads answer it: each UNKNOWN while the board is lost."""
        lost = self._board_lost()
        with self._axis_state_lock:
            states = dict(self._axis_state)
        return dict.fromkeys(states, AxisState.UNKNOWN) if lost else states

    @contextlib.contextmanager
    def _driving_home(
        self,
        home: str,
        stops_asked: int,
        states_before: Mapping[str, str],
        turret_before: int | None,
        homed: Iterable[str] = (),
    ) -> Iterator[None]:
        """The span in which a home drives, entered immediately before it does.

        A home whose Stop landed before it drives ends here: ``stops_asked``
        is ``_stops_asked`` as the home read it when it was asked. The driver
        forgets a stop that came before its home began, so a Stop pressed
        just after Home would otherwise be lost and the whole home run. A
        stop the stage made for an interlock is not one: it halted what was
        moving, and the home's own interlock read refuses it with its cause.
        Nothing of the home has moved the axes it homes, so each gets back
        the state it had and the turret its slot, as a home the interlock
        refuses before it moves.

        On a board that cannot take a STOP mid-home, ``stop_motion`` is
        refused for the span: a STOP sent would wait out the home and then
        stop nothing. The stop check and the refusal's start share
        ``_stop_lock``, so no Stop falls between them.

        Raises:
            HomingStoppedError: ``'stopped'``, naming no axis left unknown and
                ``homed``, the axes this home homed before the span.
        """
        unstoppable = int(not self._driver.supports_stopping_a_home())
        with self._stop_lock:
            stopped = self._stops_asked != stops_asked
            if not stopped:
                self._unstoppable_homes_driving += unstoppable
        if stopped:
            self._give_back_states(states_before)
            if 'T' not in homed:
                self._record_turret_slot(turret_before)
            raise HomingStoppedError(home, 'stopped', (), homed)
        try:
            yield
        finally:
            with self._stop_lock:
                self._unstoppable_homes_driving -= unstoppable

    def _home_ending(
        self,
        home: str,
        stops_asked: int,
        axes: Iterable[str],
        cause: Exception | None,
        homed: Iterable[str] = (),
    ) -> HomingFailedError:
        """The outcome of a home that raised: a stop when a person's Stop landed during it, else the fault.

        ``stops_asked`` is ``_stops_asked`` as the home read it when it was
        asked. A halt the scope sent itself -- a stall's, an interlock's --
        moves the stop generation but is no one's Stop, so a home it ended
        ends in its fault: ``'board_lost'`` when the motor board is no
        longer connected, so the home that finds the loss says so, else as
        ``_drive_failure`` reads ``cause``, what was raised, which the caller
        chains it from.
        """
        with self._stop_lock:
            stopped = self._stops_asked != stops_asked
        if stopped:
            return HomingStoppedError(home, 'stopped', axes, homed)
        reason = self._drive_failure(cause)
        if reason != 'board_lost':
            return HomingFaultError(home, reason, axes, homed)
        # With the board gone no axis of a full home has a known position,
        # one it had homed or not yet reached included.
        lost = self._scope.capabilities.axes if home == 'ALL' else axes
        return HomingFaultError(home, reason, lost)

    @api(reads=True)
    def read_interlocks(self) -> frozenset[Interlock]:
        """The stage's hardware interlocks open now (``'lid_open'``, ``'stage_unpowered'``).

        Empty on a board with none. Asked of the driver directly, not
        queued on the motion lane: the driver reads it under its own lock,
        one exchange serialized with any in flight, so the answer never
        waits for a move or a home to finish, as the motion monitor's own
        reads do not. It does wait for what holds that lock now: one
        exchange or one poll of a home, and at most a Stop's settle (2 s).

        Returns:
            frozenset[Interlock]: The open interlocks.

        Raises:
            HardwareCommandRefusedError: ``'scope_disconnected'`` after
                the scope's shutdown; ``'not_connected'``, naming the motor
                controller. Nothing was asked.
            BoardNoReplyError: ``'board_no_reply'``, the board did not answer
                the read; the stage's state is unknown, which is not the same
                answer as none open.
            BoardPortFailedError: ``'board_port_failed'``, the port to the
                board failed or is not open; the state is unknown.
            BoardReplyUnreadableError: ``'board_reply_unreadable'``, the
                board's answer could not be read; the state is unknown.
            BoardReportedError: ``'board_reported_error'``, the board refused
                the read; the state is unknown.
        """
        self.refuse_controller_not_connected('interlocks')
        # The driver keeps its own words; the API names them by the set.
        return frozenset(Interlock(name) for name in self._driver.interlocks())

    def refuse_absent(self, member: str, axis: str | None = None) -> None:
        """Refuse a command for motion hardware this scope does not have.

        The one presence question every motion command asks, after its axis
        name is checked and before its value is, so a scope without the part
        says so before judging the value. No motor controller is
        ``motor_connected`` False -- none installed, or its cable pulled:
        the controller of a model that has one is not connected, and a
        manual model has no motors. With a controller, an axis outside
        ``capabilities.axes`` is not on this scope. An axis-less command (a
        stop, the acceleration limit, a full home) asks the controller half
        only.

        A consult seam, not part of the L2 API surface: a member above this
        API that acts on an axis (a driver-status read, a bookmark save) asks it, so
        it refuses a missing part in the words a motion command uses.

        Raises:
            HardwareCommandRefusedError: ``'scope_disconnected'`` after
                the scope's shutdown; ``'not_connected'`` or ``'axis_absent'``,
                naming the missing part. Nothing was sent.
        """
        refused = self.absent_refusal(member, axis)
        if refused is not None:
            raise refused

    def absent_refusal(
        self, member: str, axis: str | None = None
    ) -> HardwareCommandRefusedError | None:
        """The refusal ``refuse_absent`` raises, or None when it raises none.

        For a read that answers a refusal as a value rather than raising it
        (``RuntimeState.frame_point_plate``). A consult seam, not part of
        the L2 API surface.
        """
        refused = self._controller_refusal(member)
        if refused is not None:
            return refused
        if not self._scope.motor_connected:
            part = MissingPart(Part.MOTORS)
        elif axis is not None and axis not in self._scope.capabilities.axes:
            part = MissingPart.of_axis(axis)
        else:
            return None
        return HardwareCommandRefusedError(part.reason, member, missing=part)

    def refuse_controller_not_connected(self, member: str) -> None:
        """Refuse when this scope's model has a motor controller and none is connected.

        The controller half of the presence question every motion command
        asks, offered alone to a caller that works on a scope with no motors
        and must still be refused when a scope's motors are out of reach: a
        manual scope passes, a motorized one whose controller did not come
        up, or whose cable was pulled, does not.

        A consult seam, not part of the L2 API surface: an L2 caller's motion
        command asks it itself.

        After the scope's shutdown its lanes are shut and it answers as
        every command does then, ``scope_disconnected``, on every model: a
        caller asking off the lane (Go To Step, the plate position read)
        hears what a command on the lane would.

        Raises:
            HardwareCommandRefusedError: ``'scope_disconnected'`` after
                the scope's shutdown; ``'not_connected'``, naming the motor
                controller. Nothing was sent.
        """
        refused = self._controller_refusal(member)
        if refused is not None:
            raise refused

    def _controller_refusal(self, member: str) -> HardwareCommandRefusedError | None:
        """The refusal ``refuse_controller_not_connected`` raises, or None when it raises none."""
        if self._scope._lane_for(Board.MOTOR).pending_shutdown:
            return HardwareCommandRefusedError('scope_disconnected', member)
        if self._scope.has_motor_board and not self._scope.motor_connected:
            return self._controller_not_connected(member)
        return None

    @staticmethod
    def _controller_not_connected(member: str) -> HardwareCommandRefusedError:
        """The refusal of ``member`` because the motor controller is not connected."""
        part = MissingPart(Part.MOTOR)
        return HardwareCommandRefusedError(part.reason, member, missing=part)

    def _position_unread(self, member: str) -> HardwareCommandRefusedError:
        """The refusal of ``member`` when the board did not report the position it needs.

        Asked of the presence record: a read that lost the board is the
        controller not connected, so the command that finds the loss says
        what every later command says; a board still connected that did
        not answer is ``'position_unread'``, which a retry can clear. The
        caller chains it from the driver's error.
        """
        if self._board_lost():
            return self._controller_not_connected(member)
        return HardwareCommandRefusedError('position_unread', member)

    def _has_position(self, axis: str) -> bool:
        """Whether a position read of ``axis`` has hardware behind it.

        Not with the null board installed -- a manual model, a board that
        never came up, or after the scope's shutdown -- and not for an axis
        the scope does not have. A board whose cable was pulled is still
        installed: its axes keep the last number they reported.
        """
        return (
            not isinstance(self._driver, NullMotionBoard) and axis in self._scope.capabilities.axes
        )

    def _pre_drive(self, member: str) -> None:
        """Refuse to drive anything while the monitor has ended, or any axis of the scope has no known position.

        Every commanded move passes through here before it reaches the
        driver, so the refusal cannot be reintroduced by a new move
        caller that forgets to check -- there is no per-call-site check
        to forget.

        The scope's motion is one answer, whichever axis is asked to move:
        an unhomed X refuses a Z move, a jog, an objective change and a
        turret home alike. A move on a known axis while another is lost
        drives against a frame the scope already knows is partly gone, and
        a turret change parks Z and restores it, so a lost Z would come
        out of it reading as known at a number nobody established. Only a
        home (the whole-scope home, the Z home) runs then, and neither
        passes here.

        Only UNKNOWN refuses. HOMING is not a refusal: a move asked while a
        home runs waits behind the home on the motion lane, and this is
        read when it drives, so a home that fails first is seen.

        An ended motion monitor answers first: it gives up the axes it was
        watching, so they are UNKNOWN too, and a home cannot bring it back;
        told to home, the person would home and then be told to restart.

        This raises without notifying. The failure that made the axis
        UNKNOWN already notified when it happened (a failed home pops
        its own error), and the caller that provoked THIS refusal owns
        the response -- a REST client needs a status code, the GUI
        surfaces the executor's task failure. Notifying here would
        double the popup on the startup path. A window's request queued
        behind its own window's failed move is answered by that failure,
        quiet (``_motion_refusal``).

        Args:
            member: The API member asked, named in a ``'monitor_ended'``
                refusal.

        Raises:
            HardwareCommandRefusedError: ``'monitor_ended'``; see
                ``_refuse_if_monitor_ended``.
            AxisStateUnknownError: Naming every axis of the scope whose
                position is unknown.
            MoveBehindAFailureError: ``'behind_a_failure'``, to a window's
                request asked before a window's move failed and lost the
                axis; see ``_motion_refusal``.
        """
        self._refuse_if_monitor_ended(member)
        if refusal := self._motion_refusal(TRY_AGAIN):
            raise refusal

    def _motion_refusal(self, then: str) -> AxisStateUnknownError | MoveBehindAFailureError | None:
        """What refuses motion while an axis of the scope is lost: the one answer the gate and the consult raise.

        None while every axis's position is known. A request from a window
        (``Caller.GUI``) asked before every lost axis was lost, each by a
        move a window asked for that ended ``'faulted'``, was queued behind
        a failure that person was shown: ``MoveBehindAFailureError``, quiet.
        Every other request is refused ``AxisStateUnknownError``, shown. A
        request asked now (the consult before a gesture is submitted, run
        on no lane) is never asked before a loss, so it is refused shown.

        Args:
            then: What the user does once the scope knows its position,
                ending the refusal's sentence.
        """
        # A move's lost_at is marked in the hold that writes its axis UNKNOWN,
        # so every UNKNOWN in this copy already has its move's mark.
        with self._axis_state_lock:
            states = dict(self._axis_state)
            moves = dict(self._current_move)
        refused = self._refusing_motion(states)
        if not refused:
            return None
        if current_caller() == Caller.GUI and all(
            (move := moves.get(axis)) is not None
            and move.lost_at is not None
            and move.caller == Caller.GUI
            and asked_before(move.lost_at)
            for axis in refused
        ):
            return MoveBehindAFailureError(next(iter(refused)), 'behind_a_failure')
        return AxisStateUnknownError(refused, then=then)

    def _refuse_if_monitor_ended(self, member: str) -> None:
        """Refuse ``member`` once the motion monitor has ended: nothing would judge a move.

        Asked by the pre-drive gate, so it answers before an axis the monitor
        gave up does, and again as each drive is sent, since the monitor
        ends on its own thread and can end between the two.

        Raises:
            HardwareCommandRefusedError: ``'monitor_ended'``; nothing was sent.
        """
        if self._monitor_ended:
            raise HardwareCommandRefusedError('monitor_ended', member)

    def _axes_refusing_motion(self) -> dict[str, str]:
        """Every axis of the scope whose state refuses motion, to its state, in the scope's axis order."""
        with self._axis_state_lock:
            states = dict(self._axis_state)
        return self._refusing_motion(states)

    @classmethod
    def _refusing_motion(cls, states: dict[str, str]) -> dict[str, str]:
        """The axes of ``states`` whose state refuses motion, to their states, in its order."""
        return {axis: s for axis, s in states.items() if cls._drive_refused(s)}

    @staticmethod
    def _drive_refused(state: str | None) -> bool:
        """Whether an axis in ``state`` makes the pre-drive gate refuse the scope's motion.

        Only UNKNOWN: a HOMING axis must drive for its home to finish, and a
        move asked for while it homes waits behind the home on the motion
        lane. One rule, read by the gate and by ``refuse_unknown_positions``,
        so an answer given before a move is submitted cannot disagree with
        the gate that later drives it.
        """
        return state == AxisState.UNKNOWN

    def refuse_unknown_positions(self, axes: Iterable[str], *, recording: bool, then: str) -> None:
        """Refuse, once, a gesture that needs axes whose position is not known.

        A person's gesture often touches several axes -- going to a step
        moves X, Y, Z and the turret; saving a bookmark records a position.
        Refused axis by axis on the motion lane, one condition becomes one
        refusal per axis, each arriving after the gesture has moved on; and
        a recorded position is simply the last number the axis reported,
        real-looking and no longer true. This asks once, before anything is
        submitted or written, names every axis in one sentence, and tells
        the user once.

        Two questions. Moving asks what the pre-drive gate asks, of the
        whole scope: an ended motion monitor, then any axis with no known
        position, refuses the gesture whichever axes it needs, so this
        answer cannot pass a gesture the gate then refuses; an axis still
        homing does not, since its move queues behind the home and lands.
        Recording asks only about the axes it saves, and refuses a homing
        one too: its position is not yet one to save.

        A consult seam for the GUI's gestures, not part of the L2 API
        surface: an L2 caller's move meets the pre-drive gate, and the
        positions a script saves go through API members that ask for
        themselves.

        Args:
            axes: The axes the gesture needs. An axis this scope does not
                have is not asked about. A move is refused for any axis
                of the scope, named or not.
            recording: True when the gesture saves the position, False
                when it moves.
            then: What the user does once the scope knows its position,
                ending the refusal (e.g. ``'move it'``, ``'save the
                bookmark'``).

        Raises:
            ArgumentRefusedError: ``'not_offered'``, a name in *axes* is
                no axis name.
            HardwareCommandRefusedError: ``'monitor_ended'``, for a move,
                as the pre-drive gate refuses one; raised, not reported.
            AxisStateUnknownError: Naming every refused axis. Raised, not
                reported: the gesture's boundary reports it.
            MoveBehindAFailureError: ``'behind_a_failure'``, for a move asked
                on the lane by a window's gesture queued behind a window's
                failed move; see ``_motion_refusal``.
        """
        wanted = {refuse_unless_offered(Axis, axis, 'axes') for axis in axes}
        if not recording:
            self._refuse_if_monitor_ended('refuse_unknown_positions')
            if refusal := self._motion_refusal(then):
                raise refusal
            return
        with self._axis_state_lock:
            refused = {
                axis: s
                for axis, s in self._axis_state.items()
                if axis in wanted and not self._position_known(s)
            }
        if refused:
            raise AxisStateUnknownError(refused, then=then)

    # ------------------------------------------------------------------
    # Stateless method bodies.
    #
    # Order mirrors _lumascope.py source order.
    # ------------------------------------------------------------------

    @api(is_stop=True)
    def stop_motion(self) -> None:
        """Stop all in-flight motor moves.

        Idempotent. Each axis stops where it is. The stop does not wait
        behind queued moves, so it reaches the board while a move drives.

        A home is stopped only on a board that can take a STOP while it
        homes (the LS720's, and not the EL-0940 boards in the field); on any
        other, a Stop while the home drives is refused and the home runs to
        its end.

        A call -- taken, failed or refused -- withholds every move and every
        home asked before it that has not yet begun, from any client and any
        queue: a home still waiting its turn ends stopped, nothing homed.
        It ends the live run and a manual recording and stops a plugin's
        live run, even when the STOP itself is refused or fails: each is
        told to end before the STOP is sent. Work that stops a move of its
        own calls that move's ``Operation.stop``, which ends none of them. On a
        scope with no motors the call ends them and sends nothing: there
        is no board to send a STOP to, and nothing moves.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, this scope's
                motor controller is out of reach, so a stage it drove may
                still be moving; ``'scope_disconnected'`` after the scope's
                shutdown; ``'home_not_stoppable'`` while a home drives on a
                board that cannot stop one.
                Nothing was sent.
            MotorStopFailedError: the board did not take the STOP, so the
                stage may still be moving. Chained from the driver's
                error. The moves asked before it are withheld regardless.
        """
        logger.info(f'[SCOPE API ] stop_motion pressed by {current_caller().words}')
        self._stop_motion_while(lambda: True, pressed=True)

    def halt(self) -> None:
        """The scope's own stop of every motor move, for a run's end: ``stop_motion`` without its withholding.

        Sends the STOP as ``stop_motion`` does and is refused as it is, and
        refused ``'axis_absent'`` on a scope with no motors, but it
        withholds no move asked before it and ends neither the live run nor
        a manual recording. A run that ended on its own Stop or a fault halts
        its move here and then puts the stage back, and those moves were
        asked at the run's start, before the halt.

        Only the activity holding the scope halts it, acting under its
        taking: a stop that ends none of that work is the holder's own,
        and anyone else's stop goes through ``stop_motion``, which ends the
        holder's. Refused before anything is sent otherwise -- the scope
        idle, another activity or the controller holding it, an activity
        that has ended, a scope no session has bound.

        A seam for the protocol runner's end, not part of the L2 API: the
        runner's turret and grease moves are waited and answer no operation
        to stop.

        Raises:
            HardwareCommandRefusedError: ``'not_the_activity'``, the caller
                does not act under the activity holding the scope;
                ``'axis_absent'``, the scope has no motors; else as
                ``stop_motion``.
            MotorStopFailedError: as ``stop_motion``.
        """
        if not acts_for_the_holder(self._scope._activity_claim):
            raise HardwareCommandRefusedError('not_the_activity', 'halt')
        self._stop_motion_while(lambda: True)

    def _stop_motion_while(self, live: Callable[[], bool], *, pressed: bool = False) -> None:
        """``stop_motion``, for one operation's work: sent only while ``live()`` answers True.

        ``live()`` is asked and the STOP sent in one hold of ``_stop_lock``,
        and the work's end is written where that hold excludes it -- a
        home's body says it has ended under the lock, and the monitor reads
        the generation under it before it judges an arrival -- so a stop
        asked once the work has ended sends nothing. One asked while it is
        live is a Stop like any other: a move that supersedes the work
        while the STOP is being sent has its drive withheld, as every move
        started while a Stop lands does.

        ``pressed`` is ``stop_motion`` itself, a STOP for everything: it
        alone ends the work its listeners hold and withholds every move and
        home asked before it. Any other stop ends what it is the stop of.
        """
        if pressed:
            # A press of STOP is told before the STOP is sent, so no work a
            # listener ends starts during the exchange; outside _stop_lock,
            # which a listener's own stop of a run must not wait behind.
            # Before the refusal of an absent controller too: a run or a
            # recording still going when the board is lost ends on the
            # press, and only the STOP it could not send is refused.
            with self._stop_press_listeners_lock:
                listeners = list(self._stop_press_listeners)
            notifications.tell_listeners(listeners, category='Motion')
            # A press on a scope with no motors is taken: what it stops is
            # what its listeners end. A controller out of reach still
            # refuses it, since a stage it drove may still be moving.
            self.refuse_controller_not_connected('stop_motion')
            if not self._scope.motor_connected:
                return
        self.refuse_absent('stop_motion')
        with self._stop_lock:
            if not live():
                return
            # Before the send and before a refusal: a press the board cannot
            # take while it homes still withholds what was asked before it,
            # so the home runs to its end and nothing after it moves.
            if pressed:
                self._last_press_ask = ask_now()
            if self._unstoppable_homes_driving:
                raise HardwareCommandRefusedError('home_not_stoppable', 'stop_motion')
            # A person's Stop, which a home it ends ends as: counted before
            # the send, so a send that fails is counted too.
            self._stops_asked += 1
            self._send_stop()

    def _generation_asked(self) -> int:
        """The stop generation a move body drives under: that of the turret
        change or home it is a move of, read as that began; for any other,
        ``_ASKED_BEFORE_A_STOP`` when the work it runs in was asked before the
        last press of ``stop_motion``, else ``_stop_generation``.

        Every reader of a move's generation compares it with the current
        one, so a move asked before the press has its target write withheld
        and ends ``'stopped'`` wherever it is read -- a jog queued behind the
        lane when STOP was pressed drove after it, reporting that it arrived.
        """
        with self._stop_lock:
            return self._stop_counts_now().generation

    def _stop_counts_now(self) -> _StopCounts:
        """The counts work begun on this thread now drives under; the caller holds ``_stop_lock``."""
        counts = getattr(self._drives_under, 'counts', None)
        if counts is not None:
            return counts
        if asked_before(self._last_press_ask):
            return _STOPPED_BEFORE_IT_BEGAN
        return _StopCounts(self._stop_generation, self._stops_asked)

    @contextlib.contextmanager
    def _driving_under(self, counts: _StopCounts) -> Iterator[None]:
        """Every move this thread starts inside the block drives under ``counts``."""
        before = getattr(self._drives_under, 'counts', None)
        self._drives_under.counts = counts
        try:
            yield
        finally:
            self._drives_under.counts = before

    def refuse_home_stopped_before_it_began(self, home: HomeTarget) -> None:
        """End a home stopped while it waited, before anything of it is sent or recorded.

        Asked at the start of each home's body, and of the Session's startup
        motion, which holds the scope as one home (``claim_home``).

        Raises:
            HomingStoppedError: ``'stopped'``, naming no axis: its own stop, or
                a press of STOP made after it was asked for, came before it began.
        """
        with self._stop_lock:
            counts = self._stop_counts_now()
        if counts == _STOPPED_BEFORE_IT_BEGAN:
            raise HomingStoppedError(home, 'stopped', ())

    def _stop(self) -> None:
        """Send the STOP, refusing nothing: the scope's own halt, for its teardown (which asks presence first) and a stall."""
        # The generation moves inside this lock, after the board answered,
        # and a waited move reads it under the same lock: a move the STOP
        # ended cannot read the generation before the bump.
        with self._stop_lock:
            self._send_stop()

    def _send_stop(self) -> None:
        try:
            # The driver halts every axis on every firmware: by STOP where
            # the firmware has it, else axis by axis (field firmware,
            # 2024-09-10 EL-0940-02, has no STOP command).
            self._driver.motor_stop()
        except HardwareError as e:
            raise MotorStopFailedError() from e
        finally:
            # On every exit: the exchange may have failed after the board
            # took the STOP, so a move in flight cannot be vouched for as
            # arrived.
            with self._generation_lock:
                self._stop_generation += 1
            # A leg the STOP ended has no final target left to drive to:
            # the stage is where the STOP left it. Cleared after the bump,
            # so a drive publishing its leg after this hold sees the bump
            # and records none (``_publish_drive``). Nor is a move whose
            # first write is still in flight going where the move it
            # replaced was: the STOP halted that too.
            with self._axis_state_lock:
                for move in self._current_move.values():
                    if move is not None:
                        move.pending = None
                        move.standing = None
        logger.info('[SCOPE API ] stop_motion: motors stopped')

    @contextlib.contextmanager
    def _reference_position_logger(self) -> Iterator[None]:
        """Context manager that logs limit-switch status before and after homing.

        Use as ``with scope.motion._reference_position_logger(): ... home ...``.
        Emits forced-INFO log lines so the limit-switch state pre/post
        homing is preserved for diagnostics. A switch the board did not
        answer is written into the line as unread, with the board's error,
        so a log line never ends the home it describes; the home's own
        reads report a board that has stopped answering.
        """

        def read_axis(axis: str) -> tuple[int, int] | str:
            try:
                return self._driver.limit_switch_status(axis=axis)
            except HardwareError as e:
                return f'unread ({e})'

        def read() -> dict[str, tuple[int, int] | str]:
            # Keyed by each axis's plain name: the dict is written into a log
            # line, where a member's repr would stand in for the name.
            return {axis.value: read_axis(axis) for axis in self._scope.capabilities.axes}

        before = read()
        logger.info(f'Limit switch status before homing: {before}', extra={'force_error': True})
        yield
        after = read()
        logger.info(f'Limit switch status after homing: {after}', extra={'force_error': True})

    @slow_task_budget(_HOMING_SLOW_TASK_S)
    @_under_one_stop_count
    @_home_runs_its_own_moves
    def _home_impl(self, restore: bool = False) -> None:
        """Home every axis the motor board has.

        This is the unified "home everything" entry point used by
        startup and the GUI Home button: Z, then T, then X and Y together,
        for the axes the board has, by the board itself where it homes whole
        (``_home_steps``). Each axis with a position after home then goes
        there (``_park_after_home``).

        Returns only when every homed axis has a known position.

        Args:
            restore: When True, the turret goes back on the slot it was on
                and Z back to its target once the home has succeeded (see
                ``_restore_after_home``); X and Y stay where the home left them.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller (see
                ``refuse_absent``) or none of its axes on this scope; or an
                interlock reason, the stage's interlock refused the home
                before anything moved. Nothing was driven, and every axis
                keeps the state it had.
            HomingFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the driver raised a
                hardware fault; ``'position_unread_after_move'``, a homed
                axis's position could not be read; ``'board_lost'``, the motor
                board is no longer connected; ``'lid_open'``, the lid was
                opened while the home moved.
            HomingStoppedError: ``'stopped'``, a Stop ended it.
            MoveNotCompletedError, HardwareCommandRefusedError: the restore,
                as ``_restore_after_home`` raises; every axis keeps the position the
                home established.
        """
        # Asked before the driver: without it, a home with no controller
        # dispatches into the driver and fails there, and the person reads
        # a failed home that implies a homing-mechanics problem instead of
        # the cable.
        self.refuse_absent('home')
        present_axes = self._scope.capabilities.axes
        if not present_axes:
            # A board that is up and has no axis: one that cannot use its
            # unit file refuses the home, which would read as a failed one.
            part = MissingPart(Part.MOTORS)
            raise HardwareCommandRefusedError(part.reason, 'home', missing=part)
        self.refuse_home_stopped_before_it_began(HomeTarget.ALL)
        stop_generation, stops_asked = self._drives_under.counts
        _api_log.info('home START')
        # What the axes a home never drives are given back.
        states_before = self._axis_states(present_axes)
        turret_before = self._last_turret_position
        z_before = self._known_target('Z', states_before)
        for ax in present_axes:
            self._set_axis_state(ax, AxisState.HOMING)
        # A homing turret is in no known slot until the home succeeds.
        self._record_turret_slot(None)
        if 'Z' in present_axes:
            self._scope._frame_validity.invalidate(FrameValiditySource.Z_MOVE, began_ns=None)
        if 'X' in present_axes or 'Y' in present_axes:
            self._scope._frame_validity.invalidate(FrameValiditySource.XY_MOVE, began_ns=None)
        if 'T' in present_axes:
            self._scope._frame_validity.invalidate(FrameValiditySource.TURRET, began_ns=None)
        # One command, so the axes' changes come into force when it closes,
        # after the turret's slot is recorded: an axis saying IDLE first
        # would put the turret's change in force with no slot in the light
        # path, and a frame made then has no objective.
        with self._command(turns_turret='T' in present_axes):
            homed: list[str] = []
            try:
                with self._reference_position_logger():
                    for axes, drive in self._home_steps(present_axes):
                        self._home_step(
                            axes, drive, homed, stops_asked, states_before, turret_before
                        )
                self._park_after_home(homed, stops_asked)
            finally:
                _api_log.info('home DONE')
            # After the try, not in it: a restore's own failure is a move's.
            if restore and not self._stopped_since(stop_generation):
                self._restore_after_home(turret_before if 'T' in present_axes else None, z_before)

    def _home_steps(
        self, present: Iterable[str]
    ) -> list[tuple[tuple[str, ...], Callable[[], None]]]:
        """The full home's steps: the axes each homes together, and the driver's call that homes them.

        A board that homes itself whole is one step over every axis, in the
        board's own order. One that homes the axes it is given takes
        ``_HOME_ORDER``, kept to the axes the scope has.
        """
        if isinstance(self._driver, HomesWhole):
            return [(tuple(present), self._driver.home)]
        groups = (tuple(axis for axis in group if axis in present) for group in _HOME_ORDER)
        return [(axes, functools.partial(self._driver.home_axes, axes)) for axes in groups if axes]

    def _home_step(
        self,
        axes: tuple[str, ...],
        drive: Callable[[], None],
        homed: list[str],
        stops_asked: int,
        states_before: Mapping[str, str],
        turret_before: int | None,
    ) -> None:
        """Home ``axes`` with ``drive``, and add each that homed to ``homed``.

        A step that ends short leaves UNKNOWN each of its axes the board
        does not say homed; the axes of the steps after it, which are not
        run, get back what they had.

        Raises:
            HardwareCommandRefusedError: the stage's interlock refused the
                home before anything moved.
            HomingFaultError, HomingStoppedError: the step ended short,
                naming the axes left unknown and every axis homed so far.
        """
        undriven = {ax: s for ax, s in states_before.items() if ax not in homed}
        later = {ax: s for ax, s in undriven.items() if ax not in axes}

        def give_back(states: Mapping[str, str]) -> None:
            self._give_back_states(states)
            if 'T' in states:
                self._record_turret_slot(turret_before)

        lost: tuple[str, ...] = ()
        failure: Exception | None = None
        try:
            with self._driving_home('ALL', stops_asked, undriven, turret_before, homed):
                drive()
        except HomingStoppedError:
            raise
        except MotionInterlockError as e:
            if not e.moved:
                give_back(undriven)
                raise HardwareCommandRefusedError(REFUSED_BEFORE_MOTION[e.reason], 'home') from e
            lost, failure = axes, e
        except AxesNotHomedError as e:
            lost, failure = tuple(ax for ax in axes if ax in e.not_homed), e
        except HardwareError as e:
            lost, failure = axes, e
        except Exception:
            # Our own defect: it leaves as itself, and the axes it may have
            # moved are unknown all the same.
            for ax in axes:
                self._set_axis_state(ax, AxisState.UNKNOWN)
            give_back(later)
            raise
        for ax in lost:
            self._set_axis_state(ax, AxisState.UNKNOWN)
        # The position is read BEFORE an axis says IDLE: a reader that
        # samples at frame rate would otherwise pair "known" with the
        # pre-home number for the length of the serial round-trips.
        ended = [ax for ax in axes if ax not in lost]
        read = self._refresh_position_cache(ended)
        for ax in ended:
            if ax in read:
                self._set_axis_state(ax, AxisState.IDLE)
                homed.append(ax)
        # The turret homes to slot 1. Recording it also lets a following
        # move_turret(1) recognise the turret is already there instead of
        # running a redundant Z-retract / rotate / restore.
        if 'T' in ended and 'T' in read:
            self._record_turret_slot(1)
        unknown = tuple(ax for ax in axes if ax not in homed)
        if not unknown:
            return
        give_back(later)
        if failure is None and not self._board_lost():
            raise HomingFaultError('ALL', 'position_unread_after_move', unknown, homed)
        if isinstance(failure, MotionInterlockError):
            raise HomingFaultError('ALL', failure.reason, unknown, homed) from failure
        raise self._home_ending('ALL', stops_asked, unknown, failure, homed) from failure

    def _park_after_home(self, homed: list[str], stops_asked: int) -> None:
        """Send each homed axis with a position after home there, and wait for every one.

        Z starts first, never past the safe height of the objective the home
        left in the light path; with none known there, to its position after
        home. The moves drive under the home's own stop count, so a Stop that
        lands after the first withholds the rest.

        Raises:
            HomingStoppedError: a Stop ended it; every axis stopped where it
                was, its position known.
            HomingFaultError: a move did not arrive, or was refused.
        """
        with self._stop_lock:
            if self._stops_asked != stops_asked:
                raise HomingStoppedError('ALL', 'stopped', (), homed)
        moves: list[Operation] = []
        ended: list[Exception] = []
        try:
            for axis in sorted(homed, key='ZXYT'.index):
                position = self._driver.position_after_home_um(axis)
                if position is None:
                    continue
                if axis == 'Z':
                    # A scope no session has bound has no settings, so no
                    # objective is known on it.
                    bound = self._scope._settings_reader is not None
                    objective_id = (
                        self._scope.runtime_state.get_current_objective_id() if bound else None
                    )
                    if objective_id is not None:
                        position = min(position, self.max_safe_z_um(objective_id))
                moves.append(self._move_absolute_impl(axis, position=position, member='home'))
        except (
            MoveNotCompletedError,
            HardwareCommandRefusedError,
            AxisStateUnknownError,
        ) as e:
            ended.append(e)
        for move in moves:
            try:
                move.result()
            except MoveNotCompletedError as e:
                ended.append(e)
        if not ended:
            return
        # A fault halts the other axes, whose moves then end stopped: it is the cause.
        cause = next((e for e in ended if isinstance(e, MoveFaultError)), ended[0])
        states = self._read_axis_states()
        unknown = [ax for ax in homed if states[ax] == AxisState.UNKNOWN]
        known = [ax for ax in homed if ax not in unknown]
        if isinstance(cause, MoveStoppedError) and cause.reason == 'stopped':
            raise HomingStoppedError('ALL', 'stopped', unknown, known) from cause
        reason = _PARK_FAULTS.get(cause.reason)
        if reason is None:
            raise cause
        raise HomingFaultError('ALL', reason, unknown, known) from cause

    def _known_target(self, axis: str, states: Mapping[str, str]) -> float | None:
        """``axis``'s target when ``states`` holds it IDLE, else None: a home puts back only a number that was true."""
        if states.get(axis) != AxisState.IDLE:
            return None
        return self._target_position(axis)

    def _restore_after_home(self, slot: int | None, z_um: float | None) -> None:
        """After a home, put the turret back on ``slot``, then Z back at ``z_um``; None leaves that axis where the home left it.

        Nothing is put back while an axis of the scope has no known
        position: every move would be refused for it, and the home that
        recovered the others has still succeeded. The turret turns first,
        with Z parked, so the objective never turns at the sample's height.

        Raises:
            MoveNotCompletedError: the turret change or the Z move did not
                arrive, or a Stop ended it.
            HardwareCommandRefusedError: a move was refused before it drove
                (an interlock open, the motion monitor ended), named for
                ``'home'``, the request the person made.
        """
        if lost := self._axes_refusing_motion():
            _api_log.info(f'home put nothing back: {", ".join(lost)} has no known position')
            return
        if slot is not None:
            # Z is left parked when it goes to its own target next.
            self._move_turret_impl(slot, member='home', restore_z=z_um is None)
        if z_um is not None:
            self._move_absolute_impl('Z', position=z_um, member='home').result()

    @contextlib.contextmanager
    def _safe_turret_move(self, *, member: str, restore_z: bool = True) -> Iterator[int]:
        """Context manager that lowers Z to 0 before turret motion and restores after.

        Use as ``with scope.motion._safe_turret_move(member=...) as stop_generation:
        ... move turret ...``; it yields the stop generation read before Z
        was parked, the one a caller judges the whole change by. Holds the
        change open as one command from the park to the restore's arrival
        (``_command``), so no capture returns a frame with Z parked or at
        the old slot, and restores the original Z position even if the body
        raises -- unless a stop landed since Z was parked: the person
        stopped the scope, so Z stays parked; or an axis lost its position
        during the change (a turret move or home that failed leaves T
        unknown): nothing moves then, so Z stays parked and the change's
        own failure is what leaves, not the gate's refusal of the restore.

        The park and the restore pass the pre-drive gate as any move does.
        Every caller refuses an unhomed scope before entering, so the park
        drives a scope whose every axis is known.

        Args:
            member: The request the change is part of, named in the park's
                and the restore's refusals: ``'move_turret'``, or
                ``'home'`` for a turret home's.
            restore_z: When True (default), restore the original Z
                position on exit. Set to False when the immediate next
                operation will overwrite Z anyway (e.g. protocol
                step-navigation moves T then immediately moves Z to the
                step's target -- the restore is wasted motion). When
                False, Z is left at 0 and the caller is responsible for
                the next Z move. Standalone callers (UI turret button,
                the turret-home body) leave the default True.
        """
        # Save off the Z target before moving Z to 0: the restore returns Z
        # to the number the person commanded, not to the poll of it.
        logger.info('[SCOPE API ] Moving Z to 0', extra={'force_error': True})
        initial_z = self._target_position('Z')
        stop_generation = self._generation_asked()
        # The park inside the command too: a park that raises or is stopped
        # still closes it, and a capture cannot land between the park and
        # the turret's move.
        with self._command():
            self._move_absolute_impl('Z', position=0, member=member).result()
            try:
                yield stop_generation
            finally:
                # The restore drives under the change's own stop count, so a
                # stop withholds it too; asked here so a stopped change ends
                # as its own move ended, not as a restore that was refused.
                if self._stopped_since(stop_generation):
                    logger.info(
                        '[SCOPE API ] Leaving Z parked -- a stop landed during the turret change',
                        extra={'force_error': True},
                    )
                elif restore_z and (lost := self._axes_refusing_motion()):
                    logger.info(
                        f'[SCOPE API ] Leaving Z parked -- {", ".join(lost)} lost its '
                        'position during the turret change',
                        extra={'force_error': True},
                    )
                elif restore_z:
                    logger.info(
                        f'[SCOPE API ] Restoring Z to {initial_z}', extra={'force_error': True}
                    )
                    self._move_absolute_impl('Z', position=initial_z, member=member).result()
                else:
                    logger.info(
                        '[SCOPE API ] Skipping Z restore -- caller will overwrite Z next',
                        extra={'force_error': True},
                    )

    @slow_task_budget(_HOMING_SLOW_TASK_S)
    @_under_one_stop_count
    @_home_runs_its_own_moves
    def _home_turret_impl(self, restore: bool = False) -> None:
        """Home the turret axis. Moves Z to 0 during turret motion for safety.

        Returns when the turret is homed.

        Args:
            restore: When True, the turret goes back on the slot it was on
                once the home has succeeded, a turret change with its own Z
                park and restore (see ``_restore_after_home``). Z is back already: the
                home restores it.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no turret (see
                ``refuse_absent``); refused before Z is parked, and nothing
                was driven or recorded.
            AxisStateUnknownError: an axis of the scope has no known
                position; refused before Z is parked, and nothing was
                driven or recorded. The whole-scope home recovers it.
            HomingFaultError: the board's home raised a hardware fault, or
                the turret's position could not be read; ``'board_lost'``,
                the motor board is no longer connected. Z stays parked.
            HomingStoppedError: ``'stopped'``, a Stop landed before the
                board began the home.
            HardwareCommandRefusedError: the Z park was refused before Z
                moved (``'monitor_ended'``, or an interlock reason); the
                turret keeps its state and slot. The park goes to the
                bottom, where no backlash leg is taken, so it reads no
                position to be refused for.
            MoveFaultError: the Z park or the Z restore failed. Before the
                turret was driven, it keeps its state and slot; after, it is
                UNKNOWN.
            MoveStoppedError: a Stop ended the Z park or the Z restore,
                with the turret as for ``MoveFaultError``.
            MoveNotCompletedError, HardwareCommandRefusedError: the restore,
                as ``_restore_after_home`` raises; the turret was homed.
        """
        # Asked before the Z park: a scope with no turret would otherwise
        # park and restore Z and record slot 1 for a turret it does not
        # have, and one with no controller fail in the driver as a home
        # would.
        self.refuse_absent('home', 'T')
        self.refuse_home_stopped_before_it_began(HomeTarget.T)
        stop_generation, stops_asked = self._drives_under.counts
        # Refused before the park as the turret change is: the park is a Z
        # move, and with an axis lost nothing moves but a whole-scope or a
        # Z home.
        self._pre_drive('home')

        # T goes HOMING once Z is parked, not before: until then nothing
        # is turning it.
        _api_log.info('T home START')
        state_before = self._axis_states(('T',))['T']
        turret_before = self._last_turret_position
        # Whether the turret has been driven: until then, a park that fails
        # leaves it as it was, since nothing turned it.
        turret_driven = False
        # Outside the park's own command, so the turret's change comes into
        # force once its slot is recorded, not when the park's command closes
        # with the turret in no slot (see home()).
        with self._command(turns_turret=True):
            try:
                with (
                    self._reference_position_logger(),
                    # Before Z's park, and around it and the restore: a Stop
                    # already pressed parks nothing, and the park is the home's.
                    self._driving_home('T', stops_asked, {'T': state_before}, turret_before),
                    self._safe_turret_move(member='home'),
                ):
                    turret_driven = True
                    self._set_axis_state('T', AxisState.HOMING)
                    # A homing turret is in no known slot until the home succeeds.
                    self._record_turret_slot(None)
                    self._scope._frame_validity.invalidate(
                        FrameValiditySource.TURRET, began_ns=None
                    )
                    homed = False
                    try:
                        self._driver.thome()
                        homed = True
                    finally:
                        # Transition T out of HOMING on EVERY exit, including a
                        # raised driver call. The motion monitor polls MOVING, not
                        # HOMING, so nothing else ever takes T out of it: a
                        # still-HOMING T reads as the scope moving to every
                        # reader, and holds any wait_until_finished_moving begun
                        # during the home until its timeout. Failure -> UNKNOWN,
                        # success -> IDLE; both set the arrival event.
                        self._set_axis_state('T', AxisState.IDLE if homed else AxisState.UNKNOWN)
                read = self._refresh_position_cache()
                self._raise_unread_axes('T', ('T',), read)
                # Turret homes to slot 1 (see home() for why it is recorded). A
                # home a stop cut short did not reach it.
                if not self._stopped_since(stop_generation):
                    self._record_turret_slot(1)
            except HomingFailedError:
                raise
            except HardwareError as e:
                self._set_axis_state('T', AxisState.UNKNOWN)
                raise self._home_ending('T', stops_asked, ('T',), e) from e
            except Exception:
                # The Z park's or restore's own outcome, or our own defect:
                # each leaves as itself. A turret driven is unknown.
                if turret_driven:
                    self._set_axis_state('T', AxisState.UNKNOWN)
                raise
            finally:
                _api_log.info('T home DONE')
            # After the try and after slot 1 is recorded, not inside the
            # home's park: there a refused restore would make the turret
            # unknown, slot 1 would be recorded over it, and a Stop would be
            # refused on a board that cannot stop a home.
            if restore and not self._stopped_since(stop_generation):
                self._restore_after_home(turret_before, None)

    @slow_task_budget(_TURRET_MOVE_SLOW_TASK_S)
    @_under_one_stop_count
    def _move_turret_impl(self, slot: int, *, member: str, restore_z: bool = True) -> None:
        """Move the turret to a slot. Skips if already there.

        Args:
            slot: Target turret slot (1-4).
            member: The request the change is part of, named in its
                refusals: ``'move_turret'``, or ``'home'`` for a home's
                restore of the slot.
            restore_z: When True (default), restore the pre-move Z
                position after the turret move completes. Set to False
                when the caller will immediately set Z to a different
                value (e.g. protocol step navigation moves T then Z to
                the new step's target -- restoring Z first is wasted
                motion).

        Raises:
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no turret (see
                ``refuse_absent``); refused before Z is parked, and nothing
                was driven or recorded.
            AxisStateUnknownError: An axis of the scope has no known
                position; refused before Z is parked.
            PositionOutOfRangeError: The slot is not a whole number 1-4.
            MoveNotCompletedError: The Z park, the turret move or the Z
                restore did not arrive, or was stopped. The slot is unknown
                afterwards, whichever of the three it was; after a turret
                move that failed, Z stays parked. One stopped before the
                park keeps its slot: nothing moved.
        """
        self.refuse_absent(member, 'T')
        # Refused here as well as in the move's own refusals below, and both are
        # load-bearing: this one precedes the safety Z-retract and the
        # same-position short-circuit, so a nonsense slot cannot drop Z or
        # poison the position cache on its way to being refused.
        refuse_unless_turret_slot(slot)

        # Refuse BEFORE the safety Z-retract below, not inside it. The
        # retract is real motion; gating only the inner turret move would
        # drop Z to 0 and refuse afterwards.
        #
        # This also precedes the same-position short-circuit: once the
        # turret reference is gone, the cache saying "already at 3" is a
        # claim about a physical position nothing can still vouch for,
        # and honoring it would report success for a turret that may be
        # anywhere.
        self._pre_drive(member)

        # Commanding a move of the T axis is slow, even if the move is to the current position.
        # A request for the slot the last successful turret command left the
        # turret in is answered without moving.
        if self._last_turret_position == slot:
            return

        # Stopped before it began: nothing turned, so the slot is still known.
        begun_under = self._generation_asked()
        if self._stopped_since(begun_under):
            raise MoveStoppedError('T', self._stop_reason(begun_under))

        # Unknown from the start, and written only once the whole command --
        # park, move, restore -- returned: a raise anywhere in it leaves the
        # turret in no slot anyone can vouch for. Inside the command, so the
        # event that tells it says the turret is moving. The command is
        # outside the park's own, so the turret's change comes into force
        # once its slot is recorded (see home()).
        with self._command(turns_turret=True):
            self._record_turret_slot(None)
            with self._safe_turret_move(member=member, restore_z=restore_z) as stop_generation:
                logger.info(f'[SCOPE API ] Moving T to slot {slot}')
                self._move_absolute_impl('T', slot, member=member).result()
            # T's own wait judges only T; a stop after T arrived, before the
            # restore, ended the change all the same.
            if self._stopped_since(stop_generation):
                raise MoveStoppedError('T', self._stop_reason(stop_generation))
            self._record_turret_slot(int(slot))

    @api
    @property
    def turret_status(self) -> TurretStatus | None:
        """The turret's state and the slot in the light path, read together; None on a scope with no turret.

        The slot is the one the last turret command (``move_turret``, a
        home) left the turret in, recorded only when that command returned
        without error and no stop was issued while it ran. It is None before
        the first such command, while one is in flight, after one failed,
        and whenever the turret's position is lost. The turret has no
        encoder, so nothing else can say which slot is in the light path;
        the controller's step count is not a slot. The state is an
        ``AxisState``, which says what the slot alone cannot: whether the
        turret is homing, moving, or lost. It is ``moving`` from the start
        of a turret change to its end, while Z is lowered and put back as
        while the turret turns, and through a turret or whole-scope home
        wherever it is not ``homing``. Read the slot once the state is
        ``idle``: for an instant as a change starts or ends, the state is
        ``moving`` with a slot.

        A scope has a turret as ``capabilities.has_turret`` answers. With
        the motor board lost, or never come up, the turret is UNKNOWN with
        no slot. No serial I/O.

        Raises:
            Nothing.
        """
        # The state store holds the board's axes from bring-up on, before
        # the scope's capabilities exist; a home at bring-up tells this.
        # A board that did not come up put no T there, and only then is
        # the capability asked.
        lost = self._board_lost()
        with self._axis_state_lock:
            state = self._axis_state.get('T')
            slot = self._last_turret_position
            if state == AxisState.IDLE and self._turret_commands_open:
                state = AxisState.MOVING
        if state is None:
            if self._scope.capabilities.has_turret:
                return TurretStatus(AxisState.UNKNOWN, None)
            return None
        return TurretStatus(AxisState.UNKNOWN, None) if lost else TurretStatus(state, slot)

    def _record_turret_slot(self, slot: int | None) -> None:
        """Record the slot in the light path, and tell the turret listeners when it changed."""
        if slot == self._last_turret_position:
            return
        self._last_turret_position = slot
        self._fire_turret_listeners()

    @api(reads=True)
    def jog_step_um(self, axis: StageAxis, *, coarse: bool) -> float:
        """The jog step for ``axis`` under the active objective, in um.

        A jog's size scales with the objective, so the active objective's
        record answers: ``jog_z_coarse_um`` / ``jog_z_fine_um`` for Z,
        ``jog_xy_coarse_um`` / ``jog_xy_fine_um`` for X and Y, the units
        ``move_xy_by`` and ``move_z_by`` take.

        Args:
            axis: The axis to jog: ``'X'``, ``'Y'`` or ``'Z'``.
            coarse: True for the coarse step, False for the fine one.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, ``axis`` is not 'X',
                'Y' or 'Z': the turret has no jog.
            ObjectiveUnknownError: The objective in the light path is
                unknown; no step is guessed, so nothing should move. On a
                turret scope ``'slot_unknown'``, ``'slot_unassigned'`` or
                ``'slot_objective_not_in_catalog'``: the slot in the light path is not
                known, has no objective, or has one the catalog lacks.
                Without a turret ``'objective_not_confirmed'``: no objective has been
                confirmed.
        """
        _, objective = self._scope.runtime_state.resolve_current_objective()
        if axis == StageAxis.Z:
            return objective.jog_z_coarse_um if coarse else objective.jog_z_fine_um
        return objective.jog_xy_coarse_um if coarse else objective.jog_xy_fine_um

    @api(in_process=True, reads=True, engineering=True)
    def read_actual_position(self, axis: StageAxis) -> float | None:
        """The motor controller's own answer for a stage axis's position, in um: the bench's read, not a client's.

        A caller reads ``axis_positions``, which pairs each position with
        its axis's state. This one asks the board directly, past the cache
        those reads serve, so a bench probe can hold the cache against the
        board: ``tests/capability/motion_p13_arrival.py`` checks that a move
        arrived where the board says it is, and
        ``tests/capability/serial_p01_cable_pull.py`` watches the read meet
        a pulled cable. The commanded target is a third thing again --
        ``target_positions`` answers that.

        Costs one serial round-trip (~5ms).

        Args:
            axis: Axis name ("X", "Y", "Z"). The turret has a slot, not a
                position: ``turret_status``.

        Returns:
            float | None: Current position in um; None with the null board
            installed or for an axis this scope does not have.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, ``axis`` is not 'X',
                'Y' or 'Z'.
            HardwareCommandRefusedError: ``'not_connected'``, the installed
                motor controller is not connected (its cable pulled).
            BoardNoReplyError: ``'board_no_reply'``, the controller did not
                answer the read.
            BoardFirmwareStoppedError: ``'firmware_stopped'``, the
                controller's firmware is not running: its MicroPython
                answered the read.
            BoardReplyUnreadableError: ``'board_reply_unreadable'``, the
                controller's answer is not a position.
            BoardPortFailedError: ``'board_port_failed'``, the port to the
                controller failed or is not open.
            BoardReportedError: ``'board_reported_error'``, the controller
                refused the read.
        """
        if not self._has_position(axis):
            return None
        self.refuse_absent('read_actual_position')
        return self._driver.current_pos(axis)

    @api(admitted_by=(Admission.LANE_CALL,))
    def set_precision_mode(self, enabled: bool) -> None:
        """Set Z's precision mode: how tightly the focus motor stops.

        On, Z stops at the tight threshold and its final position is
        accurate; off, it stops at the loose threshold, sooner, and its
        final position drifts. Autofocus turns it off for its coarse passes
        and on for its fine pass and at its end. Precision is Z's alone: the
        other axes keep the threshold their controller gives them.

        Args:
            enabled: True for the tight threshold, False for the loose one.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no Z; nothing was
                sent.
        """
        return self._dispatch_motion(
            self._set_precision_mode_impl,
            'set_precision_mode',
            args=(enabled,),
            timeout_s=self._MOTION_WAIT_BASE_S,
        )

    def _set_precision_mode_impl(self, enabled: bool) -> None:
        self.refuse_absent('set_precision_mode', 'Z')
        self._driver.set_precision_mode('Z', enabled)

    def get_target_status(self, axis: str) -> bool:
        """Check if an axis has reached its target position.

        Args:
            axis: Axis name ("X", "Y", "Z", "T").

        Returns:
            bool: True when the motor board reports the axis at its target,
            False when it reports the axis short of it. An interlock found
            open while the axis moved (the LS720's lid) stops the stage:
            answered False, and that stop is a Stop, so every move in
            flight ends ``'stopped'``.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, ``axis`` is no axis
                name.
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no such axis (see
                ``refuse_absent``); nothing was sent.
            HardwareError: the board did not answer the read. A read that
                failed is not "short of the target", so it is never
                answered as False.
        """
        axis = refuse_unless_offered(Axis, axis, 'axis')
        self.refuse_absent('get_target_status', axis)
        return self._read_target_status(axis)

    def _read_target_status(self, axis: str) -> bool:
        """The board's answer to ``get_target_status``, with no refusal.

        The motion monitor's arrival read. Its reads are the scope watching
        its own board, through the close too: the lane-shut gate refuses a
        client's command, and refusing the monitor's read during the close
        blinded it, so a move that arrived or a STOP halted was given up as
        unread.

        Raises:
            HardwareError: the board did not answer the read.
        """
        try:
            return self._driver.target_status(axis)
        except MotionInterlockError as e:
            _api_log.warning(f'{axis} moving with {e.reason}: the stage stopped every axis')
            return False

    @api(in_process=True, reads=True, engineering=True)
    def read_limit_switches(self, axis: Axis) -> tuple[int, int]:
        """Get the limit switch status for an axis.

        Tells a caller WHY a move stopped short: an axis that reached a limit
        reports it here rather than raising, so the difference between "the
        move finished" and "the stage ran out of travel" is only visible by
        asking.

        A bench read, not a client's: it asks the board on the caller's
        thread and waits for the board's exchange, which a home holds until
        it replies, up to 240 s on an EL-0940.

        Args:
            axis: Axis name ("X", "Y", "Z", "T").

        Returns:
            tuple[int, int]: ``(left, right)``, each 1 when that switch is
            engaged and 0 when clear.

        Raises:
            BoardNoReplyError: ``'board_no_reply'``, the board did not answer
                the read.
            BoardFirmwareStoppedError: ``'firmware_stopped'``, the board's
                firmware is not running: its MicroPython answered the read.
            BoardReplyUnreadableError: ``'board_reply_unreadable'``, the
                board's answer is not a status.
            BoardPortFailedError: ``'board_port_failed'``, the port to the
                board failed or is not open.
            BoardReportedError: ``'board_reported_error'``, the board refused
                the read.
            ArgumentRefusedError: ``'not_offered'``, ``axis`` is no axis
                name.
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no such axis (see
                ``refuse_absent``); a switch the scope does not have is
                never answered as clear.
        """
        self.refuse_absent('read_limit_switches', axis)
        return self._driver.limit_switch_status(axis=axis)

    @_guarded_write
    def set_acceleration_limit_pct(self, limit_pct: int) -> None:
        """Set the motor controller acceleration limit (percent of max), and store it.

        Stored (``motion.acceleration_max_pct``) in the same lane task, once
        the motor controller took it, so the board and the stored limit the
        next bring-up gives it cannot disagree, whoever sets it.

        Firmware that does not implement the AMAX / DMAX query needs no
        handling here: the driver's own read already answers with a default
        for it, so a legacy board completes this call rather than failing it.
        A refusal that does reach this point is therefore a real one, and it
        belongs to the caller -- swallowing it left a scope configured from a
        value its firmware had rejected, with nothing said to anyone.

        Args:
            limit_pct: Acceleration limit as a percent of the firmware max.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller (see
                ``refuse_absent``); asked before the value, and nothing was
                sent.
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``,
                ``limit_pct`` is not a number from ``ACCELERATION_PCT_MIN``
                to ``ACCELERATION_PCT_MAX`` (``limits``). Refused on every board, real or simulated,
                before it is commanded.
            BoardNoReplyError: the board did not answer the limit's read or
                its write; the limits written before it stand.
            BoardPortFailedError: the board's port is closed, or failed
                before a command was sent.
            ConfigurationDefectError: ``'scope_not_composed'``, no session
                has bound this scope, so it has no settings to store the
                limit in; the board has taken it.
        """
        return self._dispatch_motion(
            self._set_and_store_acceleration_limit_impl,
            'set_acceleration_limit_pct',
            kwargs={'limit_pct': limit_pct},
            timeout_s=self._MOTION_WAIT_BASE_S,
        )

    def _set_and_store_acceleration_limit_impl(self, limit_pct: int) -> None:
        self._set_acceleration_limit_impl(limit_pct=limit_pct)
        self._scope._store_settings({'motion.acceleration_max_pct': limit_pct})

    def _set_acceleration_limit_impl(self, limit_pct: int) -> None:
        self.refuse_absent('set_acceleration_limit_pct')
        refuse_acceleration_pct(limit_pct)
        self._driver.set_acceleration_limits(val_pct=limit_pct)

    # ------------------------------------------------------------------
    # The run current
    # ------------------------------------------------------------------

    def _run_current_driver(self, member: str, axis: Axis) -> SetsRunCurrent:
        """The motor driver that sets ``axis``'s run current.

        Raises:
            HardwareCommandRefusedError: as ``refuse_absent``;
                ``'not_on_this_scope'``, ``MissingPart(Part.MOTOR_RUN_CURRENT)``,
                a controller that sets no run current (the field and 3.0
                firmwares, the TMCM-6110).
        """
        self.refuse_absent(member, axis)
        if not isinstance(self._driver, SetsRunCurrent):
            missing = MissingPart(Part.MOTOR_RUN_CURRENT)
            raise HardwareCommandRefusedError(missing.reason, member, missing=missing)
        return self._driver

    @api(in_process=True, reads=True, engineering=True)
    def run_current_normal(self, axis: Axis) -> int:
        """``axis``'s normal run current, the level its board states and writes at boot.

        A level n is (n + 1) / 32 of the motor driver's full scale. Stated
        by the board at connect, from its unit file, which cannot change
        while it runs; the normal that ``held_run_current`` puts back.

        Args:
            axis: Axis name ("X", "Y", "Z", "T").

        Returns:
            int: The level, ``RUN_CURRENT_LEVEL_MIN`` to ``RUN_CURRENT_LEVEL_MAX``.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, ``axis`` is no axis name.
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no such axis (see
                ``refuse_absent``); ``'not_on_this_scope'``,
                ``MissingPart(Part.MOTOR_RUN_CURRENT)``, a controller that
                sets no run current (the field and 3.0 firmwares, the
                TMCM-6110).
        """
        return self._run_current_driver('run_current_normal', axis).run_current_normal(axis)

    @api(in_process=True, engineering=True, admitted_by=(Admission.LANE_CALL,))
    @contextlib.contextmanager
    def held_run_current(self, axis: Axis, level: int) -> Iterator[None]:
        """Run ``axis`` at the run current ``level`` inside the ``with`` block.

        Use as ``with scope.motion.held_run_current('X', 5): ...``. The
        level is written on the motor board's lane before the block runs;
        when the block ends, however it ends, the axis's normal is written
        back (``run_current_normal``), after a level write that failed too,
        which the board may have taken. A failure of the block or of the
        level's write is the one raised, the normal's failing to be written
        back noted on it. The hold current and its delay are
        the board's and are not changed. For a bench measurement of an
        axis's margin over a stall: the moves inside the block are the
        caller's.

        A level outlives a block whose normal was not written back (the
        process killed, the board not answering), until the next connect
        to the board, which writes every axis's normal.

        Args:
            axis: Axis name ("X", "Y", "Z", "T").
            level: The run current, a whole number from
                ``RUN_CURRENT_LEVEL_MIN`` to ``RUN_CURRENT_LEVEL_MAX``;
                level n is (n + 1) / 32 of the motor driver's full scale.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, ``axis`` is no axis
                name; ``'out_of_range'``, ``level`` is outside the range
                (``limits``). Nothing was sent.
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no such axis (see
                ``refuse_absent``); ``'not_on_this_scope'``,
                ``MissingPart(Part.MOTOR_RUN_CURRENT)``, a controller that
                sets no run current (the field and 3.0 firmwares, the
                TMCM-6110). Nothing was sent.
            BoardReportedError: ``'board_reported_error'``, the board
                refused the write, ``code`` its word (``BUSY`` during a home).
            BoardNoReplyError: the board did not answer.
            BoardPortFailedError: the board's port is closed, or failed
                before a command was sent.
        """
        self._run_current_driver('held_run_current', axis)
        refuse_run_current_level(level)
        normal = self._driver.run_current_normal(axis)
        # The level's own write inside the try: a write the board took
        # but did not answer still leaves the level set.
        try:
            self._write_run_current(axis, level)
            yield
        except BaseException as failure:
            try:
                self._write_run_current(axis, normal)
            except Exception as not_restored:
                # The failure that ended the block is the one raised; the
                # restore's is carried on it, not put in its place.
                failure.add_note(
                    f"{axis}'s normal run current {normal} was not written back "
                    f'({type(not_restored).__name__}: {not_restored}); it is '
                    'written at the next connect to the board.'
                )
            raise
        self._write_run_current(axis, normal)

    def _write_run_current(self, axis: Axis, level: int) -> None:
        """Write ``axis``'s run current on the motor board's lane, and wait for it."""
        self._dispatch_motion(
            self._driver.set_run_current,
            'held_run_current',
            kwargs={'axis': axis, 'level': level},
            timeout_s=self._MOTION_WAIT_BASE_S,
        )

    # ------------------------------------------------------------------
    # The fans
    # ------------------------------------------------------------------

    def _refuse_fan(self, member: str, fan: Fan | None) -> None:
        """Refuse a fan command this scope cannot carry; ``fan`` None for the read of both.

        Raises:
            HardwareCommandRefusedError: as ``refuse_absent``;
                ``'fans_not_known'``, chained from the board's refusal at
                connect; ``'not_on_this_scope'``, the fan's part, for a fan
                not fitted, and the on/off fan's for a controller that
                drives no fan.
        """
        self.refuse_absent(member)
        if not isinstance(self._driver, DrivesFans):
            missing = MissingPart(_FANS[fan or Fan.ON_OFF].part)
            raise HardwareCommandRefusedError(missing.reason, member, missing=missing)
        fitted = self._scope.capabilities.fans
        if fitted is None:
            raise HardwareCommandRefusedError('fans_not_known', member) from (
                self._driver.fans_at_connect
            )
        if fan is not None and fan not in fitted:
            missing = MissingPart(_FANS[fan].part)
            raise HardwareCommandRefusedError(missing.reason, member, missing=missing)

    @api(reads=True)
    def read_fans(self) -> FanState:
        """The fans as the motor board states them now.

        Asked of the driver directly, not queued on the motion lane, as
        ``read_interlocks`` is: it answers while a run, a home or another
        client's control session holds the scope, waiting only for the
        board's one exchange in flight. Which fans the unit has is
        ``capabilities.fans``.

        Returns:
            FanState: Each fan as the board's pins drive it, and the
            tachometer's count.

        Raises:
            HardwareCommandRefusedError: ``'scope_disconnected'`` after the
                scope's shutdown; ``'not_connected'`` or ``'axis_absent'``,
                no motor controller;
                ``'not_on_this_scope'``, ``MissingPart(Part.ON_OFF_FAN)``, a
                controller whose firmware drives no fan (every firmware
                before 5.0); ``'fans_not_known'``, the controller did not
                state its fans when it came up. Nothing was asked.
            BoardNoReplyError: ``'board_no_reply'``, the board did not answer.
            BoardPortFailedError: ``'board_port_failed'``, the port to the
                board failed or is not open.
            BoardReplyUnreadableError: ``'board_reply_unreadable'``, the
                board's answer could not be read.
            BoardReportedError: ``'board_reported_error'``, the board refused
                the read.
        """
        self._refuse_fan('read_fans', None)
        now = self._driver.read_fans()
        return FanState(now.on_off, now.pwm_pct, now.tachometer_rpm)

    @api(sets='on_off_fan', admitted_by=(Admission.LANE_CALL, Admission.GUARDED_WRITE))
    @_guarded_write
    def set_on_off_fan(self, speed: FanSpeed) -> FanSpeed:
        """Set the on/off fan high, low or off, and store it.

        Stored (``motion.fan.on_off``) in the same lane task, once the board
        took it, and set again at every bring-up over how the board starts
        it (high). The fan cools the electronics; off is allowed, and a
        stored off is told at each start, as a caution.

        Args:
            speed: The speed: high, low or off.

        Returns:
            FanSpeed: ``on_off_fan`` after the write: the speed stored.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller;
                ``'not_on_this_scope'``, ``MissingPart(Part.ON_OFF_FAN)``,
                the unit has no on/off fan or its controller drives none;
                ``'fans_not_known'``, the controller did not state its fans
                when it came up. Asked before the value; nothing was sent.
            ArgumentRefusedError: ``'not_offered'``, ``speed`` is not a
                ``FanSpeed``.
            BoardNoReplyError: the board did not answer; nothing is stored.
            BoardPortFailedError: the board's port is closed or failed;
                nothing is stored.
            BoardReportedError: the board refused the setting; nothing is
                stored.
        """
        self._dispatch_motion(
            self._set_and_store_fan_impl,
            'set_on_off_fan',
            args=(Fan.ON_OFF, speed),
            timeout_s=self._MOTION_WAIT_BASE_S,
        )
        return self.on_off_fan

    @api
    @property
    def on_off_fan(self) -> FanSpeed | None:
        """The on/off fan's stored setting, which every bring-up sets; None
        when none is stored and the fan runs as the board starts it (high).

        What the fan does now is ``read_fans``. Answers whether or not the
        unit has the fan.

        Raises:
            ConfigurationDefectError: ``'scope_not_composed'``, no session
                has bound this scope, so it has no settings to read.
        """
        stored = self._scope.read_setting(_FANS[Fan.ON_OFF].setting)
        return None if stored is None else FanSpeed(stored)

    @api(sets='pwm_fan_pct', admitted_by=(Admission.LANE_CALL, Admission.GUARDED_WRITE))
    @_guarded_write
    def set_pwm_fan_pct(self, pct: int) -> int:
        """Set the PWM fan to a whole percent, and store it.

        Stored (``motion.fan.pwm_pct``) in the same lane task, once the
        board took it, and set again at every bring-up over the percent the
        unit's own file starts it at.

        Args:
            pct: A whole number from 0 to 100.

        Returns:
            int: ``pwm_fan_pct`` after the write: the percent stored.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller;
                ``'not_on_this_scope'``, ``MissingPart(Part.PWM_FAN)``, the
                unit has no PWM fan or its controller drives none;
                ``'fans_not_known'``, the controller did not state its fans
                when it came up. Asked before the value; nothing was sent.
            ArgumentRefusedError: ``'not_a_number'``, ``'wrong_kind'`` or
                ``'out_of_range'``, ``pct`` is not a whole number from 0 to
                100 (``limits``).
            BoardNoReplyError: the board did not answer; nothing is stored.
            BoardPortFailedError: the board's port is closed or failed;
                nothing is stored.
            BoardReportedError: the board refused the setting; nothing is
                stored.
        """
        self._dispatch_motion(
            self._set_and_store_fan_impl,
            'set_pwm_fan_pct',
            args=(Fan.PWM, pct),
            timeout_s=self._MOTION_WAIT_BASE_S,
        )
        return self.pwm_fan_pct

    @api
    @property
    def pwm_fan_pct(self) -> int | None:
        """The PWM fan's stored percent, which every bring-up sets; None when
        none is stored and the fan runs at the percent the unit's file
        starts it at.

        What the fan does now is ``read_fans``. Answers whether or not the
        unit has the fan.

        Raises:
            ConfigurationDefectError: ``'scope_not_composed'``, no session
                has bound this scope, so it has no settings to read.
        """
        return self._scope.read_setting(_FANS[Fan.PWM].setting)

    def _set_fan_impl(self, fan: Fan, choice: object) -> FanSpeed | int:
        """Set ``fan`` to ``choice`` on the board: presence first, then the
        value; the value written, as its row's judge gives it."""
        row = _FANS[fan]
        self._refuse_fan(row.member, fan)
        written = row.judge(choice)
        self._driver.set_fan(written)
        return written

    def _set_and_store_fan_impl(self, fan: Fan, choice: object) -> None:
        written = self._set_fan_impl(fan, choice)
        self._scope._store_settings({_FANS[fan].setting: written})

    def _apply_fan_choices(self) -> None:
        """Bring-up's fan step: set each fan to the person's stored choice.

        Composition wiring for ``Lumascope.initialize``, on a scope whose
        motor controller is connected, before any host serves: the bodies,
        never the guarded setters. A fan with no choice stored is left as
        the board started it. A controller whose firmware drives no fan (every
        firmware before 5.0) has no fans to the person: nothing is set,
        recorded or told, and the stored choices are kept for a board that
        drives them. Each problem is kept on the motor part of the
        bring-up record and told once: fans the board would not state
        (``'fans_unread'``, the choices kept, since which fans the unit has
        is not known; not told beside a unit file the board could not use,
        which is the same file and told already); a choice the board refused (``'fan_not_set'``, the
        choice kept). A choice for a fan the unit lacks is cleared, recorded
        as a substitution and told (``FanAbsentNotice``). A stored off is
        told (``FanOffNotice``), so a person learns at each start that the
        fan is off.
        """
        if not isinstance(self._driver, DrivesFans):
            return
        fitted = self._scope.capabilities.fans
        if fitted is None:
            fault = self._driver.fans_at_connect
            self._scope._record_part_problem(Board.MOTOR, PartReason.FANS_UNREAD, fault)
            if self._scope._bring_up_parts[Board.MOTOR].reason != PartReason.UNIT_FILE_UNUSABLE:
                notifications.report_outcome(fault, solicited=False, category='Motion')
            return
        for fan, row in _FANS.items():
            choice = self._scope.read_setting(row.setting)
            if choice is None:
                continue
            if fan not in fitted:
                self._scope._store_settings({row.setting: None})
                self._scope._bring_up_substitutions.append(
                    Substitution(row.setting, saved=choice, used=None)
                )
                notifications.report_outcome(
                    FanAbsentNotice(row.words), solicited=False, category='Motion'
                )
                continue
            try:
                written = self._set_fan_impl(fan, choice)
            except HardwareError as fault:
                self._scope._record_part_problem(Board.MOTOR, PartReason.FAN_NOT_SET, fault)
                notifications.report_outcome(fault, solicited=False, category='Motion')
                continue
            if written == FanSpeed.OFF:
                notifications.report_outcome(FanOffNotice(), solicited=False, category='Motion')

    # ------------------------------------------------------------------
    # Stateful method bodies.
    #
    # State slots (_pos_cache, _axis_state, _arrival_events,
    # _position_listeners, _motion_wake, _motion_monitor_*, _commands_open)
    # live on this surface.
    # ------------------------------------------------------------------

    def _command_open(self) -> bool:
        """Whether a several-move command is open (``one_command``).

        Takes no lock: frame validity's settle check asks it under frame
        validity's own lock, and a lock here would be taken in the opposite
        order by a command closing.
        """
        return self._commands_open > 0

    @contextlib.contextmanager
    def one_command(
        self, axes: Iterable[str], *, then: str, turns_turret: bool = False
    ) -> Iterator[None]:
        """Run a person's several-move command as one change.

        Use as ``with motion.one_command(axes, then=...): ...start the
        moves...``. Asks ``refuse_unknown_positions(axes, recording=False,
        then=then)`` once, then holds the command open until the body
        returns or raises. While it is open no motion change settles, so a
        capture asked during it waits until its last move is under way and
        then for that move: it never returns a frame from between two of
        its moves, such as Z parked during a turret change or the new X at
        the old Y. A capture asked before the command's first move waits
        with the command, as one asked during it does.

        A seam for the session's and the GUI's gestures, not part of the L2
        API surface, as ``refuse_unknown_positions`` is not.

        Args:
            axes: The axes the command needs; see ``refuse_unknown_positions``.
            then: What the user does once the scope knows its position.
            turns_turret: Whether one of the moves turns the turret; see
                ``_command``.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, a name in *axes* is no
                axis name; nothing was opened.
            AxisStateUnknownError: Naming every refused axis; nothing was
                opened.
        """
        self.refuse_unknown_positions(axes, recording=False, then=then)
        with self._command(turns_turret=turns_turret):
            yield

    @contextlib.contextmanager
    def _command(self, *, turns_turret: bool = False) -> Iterator[None]:
        """Hold a command open around its moves; ``one_command`` without the question.

        For a command whose moves ask for themselves (the turret change's
        pre-drive gate). When the last open command closes, each motion
        change whose axis arrived while it was open, and so was given no
        in-force time, is given the close's: the moment its frames began to
        count. A change stamped before the command keeps its own time, so a
        command never moves the in-force time of a change it did not make.
        Each is given, with it, the latest read that saw one of the
        command's moves still moving, since its arrival stamped nothing: a
        turret change shows only once its last move is done.

        While one that turns the turret is open, ``turret_status`` says
        ``moving`` where the turret's own axis is at rest, and
        ``is_any_axis_moving`` is True. The turret listeners are told as it
        opens and once it has closed: nothing else tells them the change
        has ended.
        """
        with self._commands_lock:
            if self._commands_open == 0:
                self._command_moving_seen_ns = None
            self._commands_open += 1
            if turns_turret:
                self._turret_commands_open += 1
        try:
            if turns_turret:
                self._fire_turret_listeners()
            yield
        finally:
            with self._commands_lock:
                self._commands_open -= 1
                if turns_turret:
                    self._turret_commands_open -= 1
                closed = self._commands_open == 0
                moving_seen_ns = self._command_moving_seen_ns
            if closed:
                closed_ns = host_clock.steady_ns()
                frame_validity = self._scope._frame_validity
                for source, change in frame_validity.changes().items():
                    # motion_settled stamps only a change that waits on an
                    # axis now settled; an axis still moving is stamped by
                    # its own arrival, which comes later.
                    if change.in_force_ns is None:
                        frame_validity.motion_settled(
                            source, closed_ns, moving_seen_ns=moving_seen_ns
                        )
            if turns_turret:
                self._fire_turret_listeners()

    def _home_moves_turret(self, action) -> bool:
        """Whether the home body ``action`` moves the turret.

        The whole-scope home homes every axis the board has, so it moves the
        turret exactly when the scope has one.
        """
        if action == self._home_turret_impl:
            return True
        return action == self._home_impl and self._scope.capabilities.has_turret

    def get_axis_state(self, axis: Axis) -> AxisState:
        """Get the current state of an axis.

        The frame-settle check's read, which needs an absent axis's answer
        that ``axis_positions`` and ``turret_status`` leave out; a caller
        reads those.

        Args:
            axis: Axis name ("X", "Y", "Z", "T").

        Returns:
            AxisState: UNKNOWN, IDLE, MOVING or HOMING; UNKNOWN for an axis
            this scope does not have.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, ``axis`` is no axis
                name.
        """
        axis = refuse_unless_offered(Axis, axis, 'axis')
        with self._axis_state_lock:
            return self._axis_state.get(axis, AxisState.UNKNOWN)

    @api(in_process=True, event=PositionChanged)
    def add_position_listener(self, listener: Callable[[PositionChanged], None]) -> None:
        """Register a callback for position/state changes on a stage axis: X, Y or Z.

        The listener is called with a ``PositionChanged`` whenever an
        axis's position or state changes: the axis, its state and its
        position as ``axis_positions`` answers them then -- not the target,
        and no position (None) while the axis is HOMING or UNKNOWN. The
        turret's changes go to ``add_turret_listener``. It is called on the
        thread that made the change, not the caller's, so a listener
        **must** hand any UI work to its own UI thread.

        A listener returns quickly and never waits for the scope: on the
        motion monitor's thread, which ends every move, a waiting form
        (``move_z``, ``home``, ``save_still``, ``Operation.result`` and the
        rest) is refused ``BlockingCallRefusedError``
        ``'wait_on_motion_monitor'``, reported as the listener's raise. Any
        other call that takes its turn on a lane holds every move meanwhile,
        and may run out its wait. The next step is chained from an
        ``Operation``'s done-callback, or handed to a thread of the
        caller's own.

        Args:
            listener: ``callable(changed: PositionChanged)``

        Raises:
            Nothing.
        """
        with self._position_listeners_lock:
            self._position_listeners.append(listener)

    @api(in_process=True)
    def remove_position_listener(self, listener: Callable[[PositionChanged], None]) -> None:
        """Unregister a position listener.

        Args:
            listener: A callable previously passed to
                ``add_position_listener``. Silently ignores listeners that
                are not currently registered.

        Raises:
            Nothing.
        """
        with self._position_listeners_lock:
            try:
                self._position_listeners.remove(listener)
            except ValueError:
                pass

    @api(in_process=True, event=TurretChanged)
    def add_turret_listener(self, listener: Callable[[TurretChanged], None]) -> None:
        """Register a callback for each change of the turret's state or slot.

        The listener is called with a ``TurretChanged`` holding the
        ``TurretStatus`` that ``turret_status`` answers then: on each
        change of the turret's state (homing, moving, idle, unknown), on
        each read the motion monitor makes of it while it turns, and as a
        turret change or a home starts and ends. The last event of one that
        succeeded is ``idle`` with the slot it reached; one before it may
        carry a slot while the state is still ``moving``. It fires
        from the thread that caused the change, so listeners **must**
        hand any UI work to their own UI thread. Never called on a
        scope with no turret. A wait in one is refused, and the next step
        chained, as ``add_position_listener`` says.

        Args:
            listener: ``callable(changed: TurretChanged)``

        Raises:
            Nothing.
        """
        with self._position_listeners_lock:
            self._turret_listeners.append(listener)

    @api(in_process=True)
    def remove_turret_listener(self, listener: Callable[[TurretChanged], None]) -> None:
        """Unregister a turret listener.

        Args:
            listener: A callable previously passed to
                ``add_turret_listener``. Silently ignores listeners that
                are not currently registered.

        Raises:
            Nothing.
        """
        with self._position_listeners_lock:
            try:
                self._turret_listeners.remove(listener)
            except ValueError:
                pass

    def add_stop_press_listener(self, listener: Callable[[], None]) -> None:
        """Register a callback for each press of ``stop_motion`` (not part of the L2 API surface).

        The hook of the work a press ends, for every client that presses
        STOP, each registered once for its owner's life: the run engine's
        (the live run), the session's (a manual recording) and the plugin
        registry's (a plugin's live run).

        Called with no arguments as STOP is pressed, before the STOP is sent
        and whether or not the board takes it, on the presser's thread, so a
        listener must not wait.

        Args:
            listener: ``callable()``
        """
        with self._stop_press_listeners_lock:
            self._stop_press_listeners.append(listener)

    def _fire_position_listeners(self, axis: str):
        """Notify the listeners of a change on *axis*: a stage axis's as ``axis_positions`` answers it, the turret's as ``turret_status`` does."""
        if axis == Axis.T:
            self._fire_turret_listeners()
            return
        stage_axis = StageAxis(axis)
        changed = PositionChanged(stage_axis, self.axis_positions[stage_axis])
        with self._position_listeners_lock:
            listeners = list(self._position_listeners)
        notifications.tell_listeners(listeners, changed, category='Motion')

    def _fire_turret_listeners(self):
        """Notify all turret listeners of the turret's state and slot, as ``turret_status`` answers them."""
        status = self.turret_status
        if status is None:
            return
        with self._position_listeners_lock:
            listeners = list(self._turret_listeners)
        notifications.tell_listeners(listeners, TurretChanged(status), category='Motion')

    def is_any_axis_moving(self) -> bool:
        """Check if any axis is currently MOVING or HOMING, or a command that turns the turret is under way.

        Reads from the in-memory state dict -- zero serial I/O.

        Returns:
            bool: True if any axis is in MOVING or HOMING state. A Z move
            is MOVING from its first target write, its backlash leg
            included. True from a turret change's start to its end, the
            gaps between its moves included.
        """
        with self._axis_state_lock:
            return self._turret_commands_open > 0 or any(
                s in (AxisState.MOVING, AxisState.HOMING) for s in self._axis_state.values()
            )

    @api(reads=True)
    def axis_limits(self, axis: Axis) -> AxisLimits | None:
        """Get the travel limits for an axis, in um.

        Args:
            axis: Axis name ("X", "Y", "Z", or "T").

        Returns:
            The travel moves are refused against, or ``None`` if the axis
            has no configured limits (typical for the turret T axis).
            Callers must handle the None case.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, ``axis`` is no axis
                name.
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no such axis; an
                axis the scope does not have has no travel to answer with.
                ``'scope_disconnected'`` after the scope's shutdown.
        """
        self.refuse_absent('axis_limits', axis)
        limits = self._driver.axis_limits(axis=axis)
        if limits is None:
            return None
        return AxisLimits(min_um=float(limits['min']), max_um=float(limits['max']))

    @api(reads=True)
    def plate_reach(
        self,
        axis: PlateAxis,
        *,
        labware_id: str | None = None,
        stage_offset: StageOffset | None = None,
    ) -> PlateReach | None:
        """The band of plate coordinates on ``axis`` the stage reaches, in mm.

        The plate coordinates whose stage target lies within the axis's
        travel (``axis_limits``): what ``start_move_to_plate`` takes, and
        the band its refusal states. Each end is stated to two decimals
        and rounded inward, so every number in the band is one a move
        takes: at a stage offset other than whole tens of um, an end
        rounded to nearest converts back a few um outside travel.

        Args:
            axis: The plate axis, ``'X'`` or ``'Y'``.
            labware_id: The plate the band is stated on; None for the
                selected plate.
            stage_offset: Where the plate is mounted on the stage, in um;
                None for the live offset.

        Returns:
            The band, or ``None`` when the axis has no travel limits, so
            no plate coordinate is refused for its reach.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, ``axis`` is not
                ``'X'`` or ``'Y'``; ``'not_a_number'``, an offset axis is
                not a finite number.
            CatalogNameRefusedError: ``'labware_unknown'``, ``labware_id``
                is not a plate the catalog has.
            ConfigurationDefectError: ``'scope_not_composed'``, no session
                has bound this scope, and ``labware_id`` or
                ``stage_offset`` was left to the settings.
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no such axis, or
                ``'scope_disconnected'`` after the scope's shutdown, as
                ``axis_limits``.
        """
        limits = self.axis_limits(axis)
        if limits is None:
            return None
        frame = {'labware_id': labware_id, 'stage_offset': stage_offset}

        def reachable(edge_mm: float) -> bool:
            return limits.min_um <= self._plate_to_stage_um(axis, edge_mm, **frame) <= limits.max_um

        # The transform may invert the axis, so the travel's ends are sorted
        # once converted. Rounding moves an end at most 5 um, so one 0.01 mm
        # step inward brings it back inside travel.
        low, high = sorted(
            self._stage_to_plate_mm(axis, travel_end, **frame)
            for travel_end in (limits.min_um, limits.max_um)
        )
        low = round(low, 2)
        if not reachable(low):
            low = round(low + 0.01, 2)
        high = round(high, 2)
        if not reachable(high):
            high = round(high - 0.01, 2)
        return PlateReach(min_mm=low, max_mm=high)

    # --- XY calibration: where a unit's index sits against its plate ---

    def _xy_index_driver(self, member: str) -> PlacesItsXyIndex:
        """The motor driver, for a scope whose owner calibrates its XY stage.

        Raises:
            HardwareCommandRefusedError: as ``refuse_absent`` for X;
                ``'not_on_this_scope'``, ``MissingPart(Part.XY_CALIBRATION)``.
        """
        self.refuse_absent(member, 'X')
        if not self._scope.capabilities.has_xy_calibration:
            missing = MissingPart(Part.XY_CALIBRATION)
            raise HardwareCommandRefusedError(missing.reason, member, missing=missing)
        return self._driver

    def xy_index_positions(self) -> tuple[StagePosition, StagePosition]:
        """The index positions in use and the shipped ones, which are equal on a unit not calibrated.

        For the support report. A consult seam, not part of the L2 API surface.

        Raises:
            HardwareCommandRefusedError: as ``xy_calibration_wells``.
        """
        driver = self._xy_index_driver('xy_index_positions')
        return StagePosition(*driver.xy_index_um()), StagePosition(*driver.shipped_xy_index_um())

    @api(reads=True)
    def xy_calibration_wells(
        self, *, a1_centered: StagePosition | None = None
    ) -> XyCalibrationWells:
        """Where the two wells an XY calibration centers are: A1 and AF48 of the 1536 well microplate.

        ``start_move_to_calibration_well`` drives to them: to A1, which the
        person centers under the crosshairs, then to AF48 with the place
        they centered A1 at, and they center that. Then ``calibrate_xy``
        takes both places and the ``index_position`` answered here. The
        plate selected is neither read nor changed.

        Args:
            a1_centered: Where the stage was with A1 centered
                (``target_positions``), so AF48 is answered moved by A1's
                shift: nearer its place than to the well beside it. None
                before A1 is centered.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no X axis;
                ``'not_on_this_scope'``, ``MissingPart(Part.XY_CALIBRATION)``,
                a stage its owner does not calibrate
                (``capabilities.has_xy_calibration``);
                ``'scope_disconnected'`` after the scope's shutdown.
            XyCalibrationRefusedError: ``'a1_not_centered'``, ``a1_centered``
                is where the scope puts A1, so nobody centered it.
            AxisStateUnknownError: ``a1_centered`` is given and X or Y has no
                known position, so the stage is at no place to give.
            ArgumentRefusedError: ``'not_a_number'``, an axis of
                ``a1_centered`` is not a finite number.
            CatalogNameRefusedError: ``'labware_unknown'``, the
                installation's catalog has no 1536 well microplate.
            ConfigurationDefectError: ``'scope_not_composed'``, no session
                has bound this scope, so it has no stage offset.
        """
        index_position = StagePosition(*self._xy_index_driver('xy_calibration_wells').xy_index_um())
        if a1_centered is not None:
            # Before the place is read: target_positions answers None for an
            # axis that does not know where it is, and what clears that is a home.
            self.refuse_unknown_positions(('X', 'Y'), recording=True, then=_THEN_CALIBRATE)
        a1, af48 = (
            StagePosition(
                x_um=self._plate_to_stage_um('X', x_mm, labware_id=CALIBRATION_PLATE),
                y_um=self._plate_to_stage_um('Y', y_mm, labware_id=CALIBRATION_PLATE),
            )
            for x_mm, y_mm in xy_calibration.corner_wells_mm(self._scope.labware(CALIBRATION_PLATE))
        )
        if a1_centered is not None:
            af48 = xy_calibration.moved(af48, xy_calibration.a1_shift(a1_centered, a1))
        return XyCalibrationWells(a1=a1, af48=af48, index_position=index_position)

    @api(stop='Operation.stop', admitted_by=(Admission.LANE_CALL,))
    def start_move_to_calibration_well(
        self, *, a1_centered: StagePosition | None = None
    ) -> Operation[None]:
        """Start X and Y moving to the next well an XY calibration centers; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        Well A1 of the 1536 well microplate, then, with the place the person
        centered it at, AF48: where ``xy_calibration_wells`` answers them.
        The plate selected is neither read nor changed.

        Args:
            a1_centered: Where the stage was with A1 centered
                (``target_positions``), to go to AF48, moved by A1's shift.
                None to go to A1.

        Returns:
            One ``Operation`` for the X and Y moves, done once both have
            ended; its ``result()`` is None when both arrived, else it
            raises the ending of the first axis, X before Y, that did not arrive.

        Raises:
            XyCalibrationRefusedError: ``'a1_not_centered'``, as
                ``xy_calibration_wells``. Nothing was driven.
            ArgumentRefusedError: ``'not_a_number'``, an axis of
                ``a1_centered`` is not a finite number. Nothing was driven.
            HardwareCommandRefusedError: ``'not_connected'``,
                ``'axis_absent'`` or ``'not_on_this_scope'``, as
                ``xy_calibration_wells``; ``'monitor_ended'`` or
                ``'lid_open_before_motion'``, as ``start_move_xy``. Nothing
                was driven.
            PositionOutOfRangeError: ``'position_out_of_range'``, the well is
                outside the stage's travel. Nothing was driven.
            AxisStateUnknownError: An axis of the scope does not know its
                position. Nothing was driven.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer. Nothing was
                driven.
            CatalogNameRefusedError: ``'labware_unknown'``, as
                ``xy_calibration_wells``.
            ConfigurationDefectError: ``'scope_not_composed'``, as
                ``xy_calibration_wells``.
            MoveFaultError: ``'driver_fault'``, ``'driver_failed'`` or
                ``'board_lost'``, as ``start_move_xy``; the operation raises
                the endings that member's does.
            MotorStopFailedError: as ``start_move_xy``.
            MoveStoppedError: ``'stopped'``, a stop ended the move, or
                ``'lid_open_mid_move'``, the lid was opened while it moved; the
                operation raises it, never the call.
            MoveSupersededError: ``'superseded'``, another move or a home took
                an axis first; the operation raises it, never the call.
        """
        return self._dispatch_motion(
            self._calibration_well_move_impl,
            'start_move_to_calibration_well',
            args=(a1_centered,),
            timeout_s=self._MOTION_WAIT_BASE_S,
        )

    def _calibration_well_move_impl(self, a1_centered: StagePosition | None) -> Operation:
        """The move to a calibration well, on the lane: the scope and its axes asked once, the well, X and Y."""
        member = 'start_move_to_calibration_well'
        self._xy_index_driver(member)
        with self.one_command(('X', 'Y'), then=_THEN_CALIBRATE):
            wells = self.xy_calibration_wells(a1_centered=a1_centered)
            well = wells.a1 if a1_centered is None else wells.af48
            return self._move_xy_impl(member, well.x_um, well.y_um, ignore_limits=False)

    @api(admitted_by=(Admission.LANE_CALL, Admission.GUARDED_WRITE))
    @_guarded_write
    def calibrate_xy(
        self,
        a1_centered: StagePosition,
        af48_centered: StagePosition,
        *,
        index_position: StagePosition,
    ) -> StagePosition:
        """Calibrate where the plate sits on this stage, from two centered corner wells.

        The stage's X and Y index positions move by the average of how far
        the two wells were from where the scope put them, and every
        position, limit and move on the plate follows. The stage does not
        move; its position reads differently from here on. A calibration
        replaces the one before it. Kept until the scope is disconnected.

        Protocol steps, tiles and bookmarks are places on the plate, so all
        of them go where the calibration puts them.

        Args:
            a1_centered: Where the stage was with well A1 of the 1536 well
                microplate centered (``target_positions``).
            af48_centered: Where it was with well AF48 centered.
            index_position: The index positions both places were read under,
                as ``xy_calibration_wells`` answered them.

        Returns:
            StagePosition: The index positions in use now, in um.

        Raises:
            XyCalibrationRefusedError: ``'corners_do_not_fit'``, the two
                places are not the plate's corner wells apart;
                ``'a1_not_centered'`` or ``'af48_not_centered'``, the well
                was left where the stage was driven to;
                ``'index_position_changed'``, the index positions are no
                longer ``index_position``. The calibration in use stands.
            ArgumentRefusedError: ``'not_a_number'``, an axis of a place is
                not a finite number.
            HardwareCommandRefusedError: ``'not_connected'``,
                ``'axis_absent'``, ``'not_on_this_scope'`` or
                ``'scope_disconnected'``, as ``xy_calibration_wells``;
                ``'monitor_ended'``; ``'scope_held'``, a run, a diagnostic, a
                home or a recording holds the scope.
            AxisStateUnknownError: an axis of the scope has no known
                position.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer.
            AxisMovingError: ``'axis_moving'``, an axis is moving.
            CatalogNameRefusedError: ``'labware_unknown'``, as
                ``xy_calibration_wells``.
            ConfigurationDefectError: ``'scope_not_composed'``, as
                ``xy_calibration_wells``.
        """
        return self._dispatch_motion(
            self._calibrate_xy_impl,
            'calibrate_xy',
            args=(a1_centered, af48_centered, index_position),
            timeout_s=self._MOTION_WAIT_BASE_S,
            falsifies_recording=True,
        )

    @api(admitted_by=(Admission.LANE_CALL, Admission.GUARDED_WRITE))
    @_guarded_write
    def clear_xy_calibration(self) -> None:
        """Put the stage's X and Y index positions back to the shipped ones.

        The stage does not move; its position reads differently from here
        on, as after ``calibrate_xy``. A stage not calibrated stays as it is.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``,
                ``'axis_absent'``, ``'not_on_this_scope'``,
                ``'scope_disconnected'``, ``'monitor_ended'`` or
                ``'scope_held'``, as ``calibrate_xy``.
            AxisStateUnknownError: an axis of the scope has no known
                position.
            MoveBehindAFailureError: ``'behind_a_failure'``, as
                ``calibrate_xy``.
            AxisMovingError: ``'axis_moving'``, an axis is moving.
        """
        self._dispatch_motion(
            self._clear_xy_calibration_impl,
            'clear_xy_calibration',
            timeout_s=self._MOTION_WAIT_BASE_S,
            falsifies_recording=True,
        )

    def _calibrate_xy_impl(
        self,
        a1_centered: StagePosition,
        af48_centered: StagePosition,
        index_position: StagePosition,
    ) -> StagePosition:
        wells = self.xy_calibration_wells()
        # Before the places are read: one read while an axis did not know
        # where it was is no number, and what clears that is a home.
        self._pre_drive('calibrate_xy')
        if index_position != wells.index_position:
            raise XyCalibrationRefusedError('index_position_changed')
        calibrated = xy_calibration.calibrated_index(
            wells.index_position,
            xy_calibration.a1_shift(a1_centered, wells.a1),
            xy_calibration.shift(af48_centered, wells.af48, 'af48_centered'),
            self._scope.labware(CALIBRATION_PLATE),
        )
        self._place_xy_index('calibrate_xy', calibrated)
        return calibrated

    def _clear_xy_calibration_impl(self) -> None:
        driver = self._xy_index_driver('clear_xy_calibration')
        self._place_xy_index('clear_xy_calibration', StagePosition(*driver.shipped_xy_index_um()))

    def _place_xy_index(self, member: str, index: StagePosition) -> None:
        """Place the stage's index, and take what this API holds of X and Y into the new frame.

        Runs on the motion lane, so no move starts beside it. The arrived
        moves are dropped, as a home drops them: a target held in the old
        frame would answer a later move to the same number as one already
        made. The cached positions move by what the index did, targets and
        positions in one hold: the board's counts have not changed, so
        nothing is read, and no failed read can leave the frame half changed.

        Raises:
            HardwareCommandRefusedError, AxisStateUnknownError,
            MoveBehindAFailureError: as ``_pre_drive``.
            AxisMovingError: an axis is moving.
        """
        driver = self._xy_index_driver(member)
        self._pre_drive(member)
        with self._axis_state_lock:
            moving = [
                axis
                for axis, state in self._axis_state.items()
                if state in (AxisState.MOVING, AxisState.HOMING)
            ]
        if moving:
            raise AxisMovingError(moving)
        was_x, was_y = driver.xy_index_um()
        driver.place_xy_index(index.x_um, index.y_um)
        with self._axis_state_lock, self._pos_cache_lock:
            for axis, by_um in (('X', index.x_um - was_x), ('Y', index.y_um - was_y)):
                self._current_move[axis] = None
                self._pos_cache[axis] += by_um
        _api_log.info(
            f'{member}: XY index X {was_x:.0f} -> {index.x_um:.0f} um, '
            f'Y {was_y:.0f} -> {index.y_um:.0f} um'
        )
        for axis in ('X', 'Y'):
            self._fire_position_listeners(axis)

    @api(reads=True)
    def max_safe_z_um(self, objective_id: str) -> float:
        """The highest Z, in um, LVP drives to on its own with ``objective_id`` mounted.

        At this Z the objective's top is still 1 mm below the stage floor.
        Every objective is 45 mm parfocal and its working distance is the
        gap from its end to the focal plane, so its top sits that far below
        the Z in focus; the floor is where the optics focus on it, the
        unit's calibration from its motor config (4 mm on the EL-0940
        scopes, 2 mm on the LS720). So the answer is the floor plus the
        working distance less 1 mm, and never past Z's travel limit.

        The bound for LVP's own moves, a focus scan's among them; not a
        limit on a person's moves, since a sample has height. Nothing here
        refuses or clamps a move.

        Args:
            objective_id: The objective's catalog key.

        Raises:
            CatalogNameRefusedError: ``'objective_not_in_catalog'``, the
                catalog holds no objective keyed ``objective_id``.
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no Z; a scope
                that cannot move Z has no height to answer with.
                ``'scope_disconnected'`` after the scope's shutdown.
        """
        self.refuse_absent('max_safe_z_um', 'Z')
        objective = self._scope.objective_helper.get_objective_info(objective_id)
        top_clear_um = (
            self.floor_focus_z_um
            + objective.working_distance_mm * 1000.0
            - _SAFE_MAX_Z_CLEARANCE_UM
        )
        return min(top_clear_um, float(self._driver.axis_limits(axis='Z')['max']))

    @api
    @property
    def floor_focus_z_um(self) -> float:
        """The Z, in um, at which the optics focus on the stage floor.

        The unit's calibration from its motor config (4 mm on the EL-0940
        scopes, 2 mm on the LS720), in the Z every move takes. Nothing
        to focus on lies below it, so a focus search starts here, and
        ``max_safe_z_um`` counts every objective's clearance from it.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no Z; a scope
                that cannot move Z has no floor to answer with.
                ``'scope_disconnected'`` after the scope's shutdown.
        """
        self.refuse_absent('floor_focus_z_um', 'Z')
        return float(self._driver.floor_focus_z_um())

    @slow_task_budget(_HOMING_SLOW_TASK_S)
    @_under_one_stop_count
    @_home_runs_its_own_moves
    def _zhome_impl(self, restore: bool = False) -> None:
        """Home the Z axis (focus).

        Returns when Z is homed and its position read.

        Args:
            restore: When True, Z goes back to its target once the home has
                succeeded (see ``_restore_after_home``).

        Raises:
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no Z (see
                ``refuse_absent``); or an interlock reason, the stage's
                interlock refused the home before anything moved. Nothing
                was driven, and Z keeps the state it had.
            HomingFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the driver raised a
                hardware fault (no response, a firmware error);
                ``'position_unread_after_move'``, Z's position could not be
                read; ``'board_lost'``, the motor board is no longer connected;
                ``'lid_open'``, the lid was opened while the home moved.
            HomingStoppedError: ``'stopped'``, a Stop ended it.
            MoveNotCompletedError, HardwareCommandRefusedError: the restore,
                as ``_restore_after_home`` raises; Z keeps the position the home
                established.
        """
        # Asked before the driver, as the full home does: its
        # exchange_command would fail there and the user see a homing
        # fault instead of the actual cause.
        self.refuse_absent('home', 'Z')
        self.refuse_home_stopped_before_it_began(HomeTarget.Z)
        stop_generation, stops_asked = self._drives_under.counts
        _api_log.info('Z home START')
        # What a home the interlock refuses before anything moves gives back.
        state_before = self._axis_states(('Z',))['Z']
        z_before = self._known_target('Z', {'Z': state_before})
        self._set_axis_state('Z', AxisState.HOMING)
        self._scope._frame_validity.invalidate(FrameValiditySource.Z_MOVE, began_ns=None)
        # One command around the home and its restore, so no frame is
        # counted at the home's height on the way back.
        with self._command():
            try:
                with (
                    self._reference_position_logger(),
                    self._driving_home(
                        'Z', stops_asked, {'Z': state_before}, self._last_turret_position
                    ),
                ):
                    self._driver.zhome()
                read = self._refresh_position_cache()
                if 'Z' in read:
                    self._set_axis_state('Z', AxisState.IDLE)
                self._raise_unread_axes('Z', ('Z',), read)
            except HomingFailedError:
                raise
            except MotionInterlockError as e:
                if not e.moved:
                    self._give_back_states({'Z': state_before})
                    raise HardwareCommandRefusedError(
                        REFUSED_BEFORE_MOTION[e.reason], 'home'
                    ) from e
                self._set_axis_state('Z', AxisState.UNKNOWN)
                raise HomingFaultError('Z', e.reason, ('Z',)) from e
            except HardwareError as e:
                self._set_axis_state('Z', AxisState.UNKNOWN)
                raise self._home_ending('Z', stops_asked, ('Z',), e) from e
            except Exception:
                # Our own defect: it leaves as itself, and Z is unknown all the same.
                self._set_axis_state('Z', AxisState.UNKNOWN)
                raise
            finally:
                _api_log.info('Z home DONE')
            # After the try, as the whole-scope home's restore is.
            if restore and not self._stopped_since(stop_generation):
                self._restore_after_home(None, z_before)

    @api
    @property
    def axes_without_position(self) -> dict[Axis, AxisState]:
        """Which of this scope's axes do not know their position, and why.

        The question a run asks before it starts and before each capture:
        every run moves every axis the scope has, and an image taken where
        an axis is not known is saved with a position that is not true.
        Each axis is answered with its own state because the two causes
        need different words -- a HOMING axis is about to know, and its
        user should wait; an UNKNOWN one has lost its reference, and its
        user must home.

        A caller whose move is optional asks here and skips the move, in
        place of provoking the refusal. A HOMING axis is answered here,
        since its reference is still being established, though a move lets
        it drive so the home can finish.

        A scope with no axes answers nothing: it has no position to lose,
        so nothing about it is unknown.

        Returns:
            dict[Axis, AxisState]: Axis to its state (``AxisState.UNKNOWN``
                or ``AxisState.HOMING``) for every axis whose position is
                not known, in the scope's axis order. Empty when every
                axis knows its position. Every axis, UNKNOWN, with the
                motor board lost.

        Raises:
            Nothing.
        """
        return {
            axis: state
            for axis, state in self._read_axis_states().items()
            if not self._position_known(state)
        }

    @api
    @property
    def axis_positions(self) -> dict[StageAxis, AxisPosition]:
        """Every stage axis's state and its position, or None where the position is not known.

        One snapshot: the state and the cache are read together, so a
        caller writing a position into a file cannot pair a number with a
        state that changed between two reads. An axis is answered with a
        position only while it is IDLE or MOVING; UNKNOWN and HOMING
        answer None whatever the cache holds, because the cache keeps the
        last number an axis reported after its reference is lost. X, Y and
        Z, in um; the turret has a slot, not a position (``turret_status``).
        With the motor board lost every axis is UNKNOWN, with no position.
        No serial I/O.

        Returns:
            dict[StageAxis, AxisPosition]: Stage axis to (state, position), in
                the scope's axis order.

        Raises:
            Nothing.
        """
        lost = self._board_lost()
        # The state lock first and the cache lock inside it: every path that
        # nests the two takes them in this order, so it cannot meet its reverse.
        with self._axis_state_lock:
            states = dict(self._axis_state)
            with self._pos_cache_lock:
                cache = dict(self._pos_cache)
        if lost:
            states = dict.fromkeys(states, AxisState.UNKNOWN)
        return {
            StageAxis(ax): AxisPosition(
                state, cache.get(ax) if self._position_known(state) else None
            )
            for ax, state in states.items()
            if ax != Axis.T
        }

    @api(reads=True)
    def positions_to_keep(
        self, axes: Iterable[StageAxis], *, then: str = TRY_AGAIN
    ) -> dict[StageAxis, float]:
        """The positions of ``axes``, each one an axis at rest whose reference is known.

        The read for a caller that keeps a position: a sweep's center, a
        reference written into a result, the Z a measurement returns to.
        An axis's number is one to keep only while it is IDLE: while it
        moves, the number is the motion monitor's last poll, a place the
        axis was passing through; while it is UNKNOWN or HOMING, it is the
        last number the axis reported before its reference was lost. The
        states and the numbers come from one snapshot, so a home or a move
        that starts between a separate state question and the read cannot
        pass the number it left behind. X, Y and Z, in um. No serial I/O.

        Args:
            axes: The axes the caller keeps.
            then: What the caller does once the scope knows the position,
                ending the refusal (e.g. ``'start the measurement'``); by
                default ``'try again'``: "Please home the scope, then try again."

        Returns:
            dict[StageAxis, float]: Axis to its position, in the order asked.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, a name in ``axes`` is not
                'X', 'Y' or 'Z'.
            HardwareCommandRefusedError: ``'scope_disconnected'`` after
                the scope's shutdown; ``'not_connected'`` or ``'axis_absent'``,
                an asked axis has no motor behind it.
            AxisMovingError: ``'axis_moving'``, naming every asked axis
                that is moving.
            AxisStateUnknownError: ``'position_unknown'``, naming every
                asked axis that is UNKNOWN or HOMING.
        """
        wanted, states, cache = self._snapshot_to_keep('positions_to_keep', StageAxis, axes)
        unknown = {axis: states[axis] for axis in wanted if not self._position_known(states[axis])}
        if unknown:
            raise AxisStateUnknownError(unknown, then=then)
        return {StageAxis(axis): cache[axis] for axis in wanted}

    def settled_positions(self, axes: Iterable[str]) -> dict[Axis, float]:
        """The positions of ``axes`` to keep, refused while any of them moves.

        The read for an in-process path that states the live position in
        something whose owner judges an unknown position after the read: a
        step's ``position_unknown``, a run's ``prepare``. While an
        axis is MOVING its cached number is the place it left until the
        motion monitor first reads it after the move's write, then the
        monitor's last poll, so keeping it would keep a place the axis was
        passing through. The states and the numbers
        come from one snapshot, as ``positions_to_keep`` takes them; an
        IDLE number is true, written only with a read taken after the
        arrival.

        Only MOVING is refused. An axis whose position is not known
        (UNKNOWN, HOMING) answers its cached number, which the owner then
        refuses in its own words; it is asked after the read, so a home
        that starts between the two is refused, not kept. For that reason
        it is not part of the L2 API surface: alone it would hand a caller
        the stale number ``positions_to_keep`` refuses. No serial I/O.

        Args:
            axes: The axes the caller keeps.

        Returns:
            dict[Axis, float]: Axis to its position, in the order asked.
                An axis never read since bring-up answers 0.0, which
                nothing read; it is UNKNOWN, so its owner refuses it.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, a name in *axes* is no
                axis name.
            HardwareCommandRefusedError: ``'scope_disconnected'``,
                ``'not_connected'`` or ``'axis_absent'``, an asked axis has
                no motor behind it (see ``refuse_absent``).
            AxisMovingError: ``'axis_moving'``, naming every asked axis
                that is moving. Raised, not reported: the caller's boundary
                reports it.
        """
        wanted, _, cache = self._snapshot_to_keep('settled_positions', Axis, axes)
        return {axis: cache.get(axis, 0.0) for axis in wanted}

    def _snapshot_to_keep[E: (Axis, StageAxis)](
        self, member: str, names: type[E], axes: Iterable[str]
    ) -> tuple[list[E], dict[str, str], dict[str, float]]:
        """The asked axes, and one snapshot of every state and number, once no asked axis moves.

        An asked axis this scope has no motor for is refused, not answered:
        its cache holds no number, and a 0.0 in its place would be kept as
        a place the scope never measured.

        The state lock is taken first and the cache lock inside it, as
        ``axis_positions`` takes them.
        """
        wanted = [refuse_unless_offered(names, axis, 'axes') for axis in axes]
        for axis in wanted:
            self.refuse_absent(member, axis)
        with self._axis_state_lock:
            states = dict(self._axis_state)
            with self._pos_cache_lock:
                cache = dict(self._pos_cache)
        moving = [axis for axis in wanted if states[axis] == AxisState.MOVING]
        if moving:
            raise AxisMovingError(moving)
        return wanted, states, cache

    def _raise_unread_axes(self, home: str, homed: tuple | list, read: set[str]) -> None:
        """After a home: raise when a homed axis could not be read.

        A home whose mechanics succeeded but whose position could not be
        read has not established a reference: the axis is already UNKNOWN
        (the refresh set it) and the caller must hear a failure, not a
        return that every consumer reads as "the scope knows where it is".
        Only an axis the board has is read, so an absent one (a turret
        home on a scope with no turret) is never counted unread.

        Raises:
            HomingFaultError: ``'position_unread_after_move'``, naming the
                unread axes.
        """
        present = self._scope.capabilities.axes
        unread = [ax for ax in homed if ax in present and ax not in read]
        if unread:
            raise HomingFaultError(home, 'position_unread_after_move', unread)

    def _refresh_position_cache(self, axes: Iterable[str] | None = None) -> set[str]:
        """Read the position of ``axes``, every axis by default, from the hardware into the cache.

        Called after a home, and by ``_init_axes``, to sync the cache
        with the hardware; during normal operation the cache is updated
        by move commands and the motion monitor. An axis whose read fails
        is set UNKNOWN, a move it ends ending ``'position_unread_after_move'``, and its
        cache entry is left alone:
        a number nobody read is not a position, and a caller that writes
        positions into a file would otherwise record it as one.

        The axes are the state store's own, the present axes ``_init_axes``
        was given: it runs before the scope's capabilities exist.

        Returns:
            set[str]: The axes whose position was read.
        """
        positions = {}
        for ax in list(self._axis_state) if axes is None else axes:
            try:
                positions[ax] = self._driver.target_pos(axis=ax)
            except HardwareError as e:
                _api_log.warning(f'position read on {ax} failed ({e}); axis UNKNOWN')
                self._set_axis_state(
                    ax, AxisState.UNKNOWN, fault=MoveFaultError(ax, 'position_unread_after_move')
                )

        with self._pos_cache_lock:
            self._pos_cache.update(positions)
        for ax in positions:
            self._fire_position_listeners(ax)
        return set(positions)

    def _read_position_cache(self, axis: str) -> float:
        """Shared cache-read primitive for the position-query methods.

        Pure cache access -- no T-axis policy here; callers decide their
        own sentinel for the "axis requested but not present" case (see
        _target_position's None for an axis with no hardware). 0.0 if the axis is
        missing from the cache.
        """
        with self._pos_cache_lock:
            return self._pos_cache.get(axis, 0.0)

    @staticmethod
    def _commanded_target(state: str, move: _Move | None) -> float | None:
        """The target rule: the move's commanded target where it is in flight or arrived, else None (the caller answers the cache).

        The commanded target is the final target the move wrote, or, while
        its backlash leg runs, the final target it will write once the leg
        arrives (``_Move.pending``): a move in its leg is going there, and
        every reader -- the published targets, the turret's Z restore, a
        home's restore, a relative move's base -- answers that one place.
        A move whose first write is not yet known (not armed) answers where
        the move it replaced was going (``_Move.standing``): the board
        drives there until the write lands, so a chain of moves never reads
        back to the polled position between two targets.

        Called with ``_axis_state_lock`` held, so the move cannot be settled
        between the tests. An UNKNOWN after an arrival leaves the move
        settled 'arrived', so the state is tested as well as the outcome.
        """
        if (
            move is None
            or state not in (AxisState.MOVING, AxisState.IDLE)
            or move.outcome not in (None, 'arrived')
        ):
            return None
        if not move.armed:
            return move.standing
        if move.target is not None:
            return float(move.target)
        if move.pending is not None:
            return float(move.pending)
        return None

    def _target_position(self, axis: str) -> float | None:
        """One axis's target by the rule ``target_positions`` uses, read from the axis store as it stands; None for an axis with no hardware behind it (``_has_position``).

        Unlike the published read, an axis whose position is not known
        answers its cached number: the home's restore and the turret's Z
        restore read it, and each judges the axis's state itself.
        """
        if not self._has_position(axis):
            return None
        with self._axis_state_lock:
            target = self._commanded_target(
                self._axis_state.get(axis, AxisState.UNKNOWN), self._current_move.get(axis)
            )
        return target if target is not None else self._read_position_cache(axis)

    @api
    @property
    def target_positions(self) -> dict[StageAxis, float | None]:
        """The target of every stage axis the scope has a position for (where it is commanded to go), by axis name, in um.

        The last target this API wrote to the board for each axis, while
        the move runs and after it arrives: the commanded number, not the
        polled position, which sits up to a microstep off it. While a Z
        move's backlash leg runs, it is the move's final target, the one it
        approaches from below once the leg arrives. A relative
        move's target is the board's own target plus the offset, so it
        carries that target's microstep rounding. While a move is being
        sent, before the board has taken its target, it is where the move
        it replaces was going, which the board still drives to. Where no
        target was reached it is the polled position: before the axis's
        first move, after a home that leaves the axis where its home ends
        (one that sends it to a position after home is a move there), and
        after a STOP ended the move, its leg included. A refused move writes nothing, so the previous target
        stands, unless the interlock stopped the stage in refusing it: then
        it is the polled position, as after any STOP.

        An axis whose position is not known -- UNKNOWN or HOMING, or every
        axis while the motor board is lost, as ``axis_positions`` answers
        it -- answers None: no move stands and none may start, so it has
        no target. The states, the moves and the numbers come from one
        snapshot.

        An axis with no hardware behind it is left out, and so is the
        turret, which has a slot (``turret_status``). No serial I/O.

        Raises:
            Nothing.
        """
        wanted = [
            ax for ax in self._scope.capabilities.axes if ax != Axis.T and self._has_position(ax)
        ]
        lost = self._board_lost()
        with self._axis_state_lock:
            with self._pos_cache_lock:
                cache = dict(self._pos_cache)
            states = dict(self._axis_state)
            commanded = {
                ax: self._commanded_target(self._axis_state.get(ax), self._current_move.get(ax))
                for ax in wanted
            }
        if lost:
            states = dict.fromkeys(states, AxisState.UNKNOWN)
        answers: dict[StageAxis, float | None] = {}
        for ax in wanted:
            if not self._position_known(states.get(ax, AxisState.UNKNOWN)):
                answers[StageAxis(ax)] = None
            elif commanded[ax] is not None:
                answers[StageAxis(ax)] = commanded[ax]
            else:
                answers[StageAxis(ax)] = cache.get(ax, 0.0)
        return answers

    def get_current_position(self, axis: StageAxis) -> float | None:
        """Get the current position for a stage axis, in um.

        Reads from the in-memory position cache. During MOVING the cache
        holds the place the axis left until _motion_monitor_loop first
        reads the motor's actual position after the move's write (on a
        bench LS850T, up to about 150 ms for Y, written after X), then
        each cycle's read; during IDLE the cache holds the last confirmed
        position.

        Args:
            axis: Axis name ("X", "Y", "Z"). The turret has a slot, not a
                position: ``turret_status``.

        Returns:
            float | None: The position in um, or None for an axis with no
                hardware behind it (see ``_has_position``); a present axis
                keeps its number, its reference lost or not, and one never
                read since bring-up is UNKNOWN at 0.0, which nothing read.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, ``axis`` is not 'X',
                'Y' or 'Z'.
        """
        axis = refuse_unless_offered(StageAxis, axis, 'axis')
        if not self._has_position(axis):
            return None
        return self._read_position_cache(axis)

    def get_current_positions(self) -> dict[StageAxis, float]:
        """The position of every stage axis the scope has a position for, by axis name, as ``get_current_position`` answers each.

        An axis with no hardware behind it is left out, and so is the
        turret, which has a slot (``turret_status``). No serial I/O.
        """
        return {
            StageAxis(ax): self.get_current_position(ax)
            for ax in self._scope.capabilities.axes
            if ax != Axis.T and self._has_position(ax)
        }

    def _plate_target_to_stage(self, axis: str, plate_mm: float) -> float:
        """Check a plate target for X or Y against what this stage can reach, then convert.

        A plate coordinate is the number a user types into the position
        boxes, in mm from the plate's top-left. Converting it before
        checking it is what produced refusals quoting a negative stage
        micron value for a positive typed number: the transform inverts
        the axis, so a coordinate past the plate becomes a target below
        zero, and the travel check then reported THAT number.

        The converted target is judged against the axis's travel, the
        check the drive applies, so this refuses exactly what the drive
        would; the refusal states the reachable band (``plate_reach``) in
        the unit the caller gave. The labware extent is wider than the
        band, so checking it would pass a coordinate the stage still
        cannot serve.
        """
        stage_position = self._plate_to_stage_um(axis, plate_mm)

        limits = self.axis_limits(axis)
        if limits is not None and not (limits.min_um <= stage_position <= limits.max_um):
            reach = self.plate_reach(axis)
            raise PositionOutOfRangeError(
                axis,
                plate_mm,
                reach.min_mm,
                reach.max_mm,
                bound='reachable range',
                quantity='plate position',
            )

        return stage_position

    def _plate_to_stage_um(
        self,
        axis: str,
        plate_mm: float,
        *,
        labware_id: str | None = None,
        stage_offset: StageOffset | None = None,
    ) -> float:
        """``plate_mm`` on X or Y as a stage target in um, not bounded; the frame as ``RuntimeStateAPI.plate_to_stage``'s."""
        # Each stage axis depends only on its own plate axis, so the one
        # coordinate stands for both and the other half is not read.
        converted = self._scope.runtime_state.plate_to_stage(
            plate_mm, plate_mm, labware_id=labware_id, stage_offset=stage_offset
        )
        return converted.x_um if axis == 'X' else converted.y_um

    def _held_to_travel(self, axis: str, um: float) -> float:
        """A stage target ``um`` on ``axis``, moved to the nearer travel limit when outside it.

        The one hold for a person's gesture past the end: a jog, a center on
        a point of the frame, a click on the plate map. Judged in the stage
        frame, against the travel the drive checks, never against the
        rounded plate band, whose edge converts back outside travel at some
        offsets; so the target returned is one the drive takes. An axis
        with no configured travel is returned as asked.
        """
        limits = self.axis_limits(axis)
        if limits is None:
            return um
        return min(max(um, limits.min_um), limits.max_um)

    def _move_absolute_impl(
        self,
        axis: str,
        position: float,
        approach_from_below: bool = True,
        ignore_limits: bool = False,
        *,
        member: str,
    ) -> Operation:
        """Start an axis moving to an absolute position; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        Returns once the board has taken the command and the axis is
        MOVING. The returned operation's ``result()`` is the move's outcome;
        a caller that needs the axis where it was sent waits on it.

        Args:
            axis (str): Axis name ("X", "Y", "Z", "T").
            position (float): Target position -- um for X/Y/Z; turret slot (1-4) for T.
            approach_from_below: Whether a Z move approaches from below, taking
                the backlash the same way each time.
            ignore_limits: If True, skip software limit checks.
            member: The request the move is part of, named in its
                refusals: ``'move_turret'`` for a turret change's moves,
                ``'home'`` for a home's.

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, the position is not a
                finite number, refused before any limit, the safety limit on
                the ``ignore_limits`` path included. The callers, the turret
                change's and a home's moves, pass axis literals.
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no such axis (see
                ``refuse_absent``); nothing was driven.
            PositionOutOfRangeError: The target is outside the axis's
                configured travel and ``ignore_limits`` is False. A
                ValueError subclass.
            AxisStateUnknownError: An axis of the scope has no known
                position (see ``_pre_drive``); nothing was driven.
            HardwareCommandRefusedError: ``'position_unread'``, a Z move
                whose backlash leg can fire, from a place no arrival
                tells, whose position the board did not report; nothing
                was driven.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take the command; ``'board_lost'``, the board is no longer
                connected.
        """
        self._refuse_absolute(member, axis, position, 'position', ignore_limits)
        return self._drive(
            member, axis, position, approach_from_below, f'move_abs {axis}={position:.1f}um'
        )

    def _refuse_absolute(
        self,
        member: str,
        axis: str,
        position: float,
        argument: str,
        ignore_limits: bool,
    ) -> None:
        """Every refusal of a move of ``axis`` to ``position``, in order; nothing is driven.

        The checks of an absolute move without its drive, so a request for
        several axes asks each of them for every axis before any drives.
        ``argument`` names ``position`` in a ``'not_a_number'`` refusal.
        The raises are ``_move_absolute_impl``'s, but for the Z leg's read,
        which is the drive's.
        """
        self.refuse_absent(member, axis)
        refuse_unless_finite_number(position, argument)

        # Refuse a target beyond the axis's travel; this is the only travel
        # check, the drivers have none. A move stopped short at a limit
        # reports success at a position nobody asked for, so a protocol step saved beyond this scope's
        # travel images the wrong place and the log cannot tell that from a
        # step that went where it was told. Axes with no configured travel
        # return None here -- the turret, whose position is a slot rather
        # than a distance -- so THIS check cannot refuse anything for them.
        # That does not make them unbounded: the turret's own bound is
        # checked below, against its slots.
        if not ignore_limits:
            limits = self.axis_limits(axis)
            if limits is not None and not (limits.min_um <= position <= limits.max_um):
                raise PositionOutOfRangeError(axis, position, limits.min_um, limits.max_um)

        # The turret's bound, which the travel check above cannot express: a
        # slot is not a distance, so axis_limits returns None for T and
        # nothing there refuses anything. Without this, a T target of 99 is
        # 24.5 revolutions. No public move takes T; the caller that reaches
        # this body with T is move_turret, and the bound keeps that one
        # honest too.
        #
        # Before the ceiling below for the same reason travel is: the bound
        # that knows what the number MEANS answers first, so the turret gives
        # one vocabulary for every bad slot rather than naming slots for 5 and
        # a metre for 2000000.
        if axis == 'T':
            refuse_unless_turret_slot(position)

        # The coarse sanity ceiling, checked AFTER the bounds above so the
        # bound that knows the axis answers first. For any axis that publishes
        # travel, travel lies inside this bound, and the turret is refused by
        # slot above, so reaching here means no bound that understands this
        # axis could speak for it. Ordering it the other way gave a user two
        # different answers for one mistake: a typed value a little past
        # travel named the travel range, and a larger one named a 1 m ceiling
        # that means nothing to them. Not gated on ignore_limits: that hatch
        # is for driving outside TRAVEL deliberately, not for handing the
        # motor an arbitrary number.
        if abs(position) > MOTOR_POSITION_LIMIT:
            raise PositionOutOfRangeError(
                axis,
                position,
                -MOTOR_POSITION_LIMIT,
                MOTOR_POSITION_LIMIT,
                bound='safety limit',
            )

        self._pre_drive(member)

    def _drive(
        self, member: str, axis: str, position: float, approach_from_below: bool, said: str
    ) -> Operation:
        """Drive ``axis`` to ``position``, refused already; return the started move.

        The one drive of a move to a place or by a distance, once its
        refusals have passed. ``said`` is the move as the API log names it.

        An axis IDLE where its current move arrived, at exactly
        ``position``, is not driven: the board is sent nothing and frame
        validity is not invalidated, since re-sending the target the
        open-loop board already holds moves nothing and tells nothing. A
        new operation is returned, settled as an arrival settles, so each
        call is its own move to whoever follows it (a REST client's job is
        one per operation). A STOP that ended the move, a home, a fault,
        or another move each end or replace that arrival, so the axis is
        driven again after them.

        Raises:
            HardwareCommandRefusedError: ``'position_unread'``, a Z move
                whose backlash leg can fire, from a place no arrival
                tells, whose position the board did not report;
                the interlock's reason (``'lid_open_before_motion'``); ``'monitor_ended'``.
                Nothing of this axis was driven.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take the command; ``'board_lost'``, the board is no longer
                connected. For the move's first target only: a final target
                written after a backlash leg that fails ends the move, through
                its ``Operation``.
            None of these for a move to the target the axis holds, which
            reads and sends nothing.
        """
        arrived = self._arrived_move(axis)
        if arrived is not None and arrived.target == float(position):
            _api_log.log(VERBOSE, f'{said}: held already, not driven')
            return Operation.all_of(())
        leg = self._backlash_leg(
            axis,
            position,
            approach_from_below,
            member,
            arrived.target if arrived is not None else None,
        )
        stop_generation = self._generation_asked()
        # A move with a backlash leg writes the leg here and returns; the
        # monitor writes the final target once the leg arrives
        # (_finish_leg), so the start never waits on the stage.
        first = position if leg is None else leg
        try:
            move, written = self._send_drive(
                axis,
                stop_generation,
                lambda: self._write_unless_stopped(axis, first, stop_generation),
                member,
            )
        except (HardwareCommandRefusedError, ControlSessionRefusedError):
            raise
        except Exception:
            _api_log.error(f'{said} FAILED')
            raise
        self._publish_drive(axis, written, float(position), after_leg=leg is not None)
        # No move-init cache write: the cache holds the CURRENT position
        # until _motion_monitor_loop reads it from hardware on its first
        # cycle. The target is the move's own (_Move.target, or
        # _Move.pending through its leg), where _target_position reads it.
        self._fire_position_listeners(axis)
        _api_log.log(VERBOSE, said)
        return move.operation

    def _wait_for_axis_to_stop(self, axis: str, timeout_s: float) -> bool:
        """Wait for ``axis``'s arrival event; True when it was set within ``timeout_s``.

        The event is set when the axis goes IDLE or UNKNOWN, so True says
        only that the axis stopped moving; the state says how.
        """
        return self._arrival_events[axis].wait(timeout=timeout_s)

    def _stopped_since(self, stop_generation: int) -> bool:
        """Whether a stop landed after ``_stop_generation`` read ``stop_generation``.

        Read under the lock stop_motion holds across its exchange, so a
        caller whose motion that stop ended waits for the bump instead of
        reading the value from before it.
        """
        with self._stop_lock:
            return self._stop_generation != stop_generation

    def _refuse_relative(self, member: str, axis: str, distance: float, argument: str) -> float:
        """Every refusal of a move of ``axis`` by ``distance``, in order; the target it drives to.

        The checks of a relative move without its drive, as
        ``_refuse_absolute`` is for an absolute one. ``argument`` names
        ``distance`` in a ``'not_a_number'`` refusal. The raises are
        ``start_move_z_by``'s, but for the Z leg's read, which is the
        drive's.
        """
        self.refuse_absent(member, axis)
        refuse_unless_finite_number(distance, argument)
        self._refuse_past_safety(axis, distance)

        # This path does NOT route through the absolute one, so it needs
        # the gate of its own.
        self._pre_drive(member)

        target_pos = self._relative_base(member, axis) + float(distance)

        # The same travel refusal as the absolute path, against the target
        # this move is about to publish. Without it the driver turned the
        # offset into an absolute move beyond travel and nothing refused it,
        # so a relative move past a limit reported success from wherever the
        # stage stopped.
        limits = self.axis_limits(axis)
        if limits is not None and not (limits.min_um <= target_pos <= limits.max_um):
            raise PositionOutOfRangeError(axis, target_pos, limits.min_um, limits.max_um)
        return target_pos

    @staticmethod
    def _refuse_past_safety(axis: str, distance: float) -> None:
        """Refuse a move of ``axis`` by ``distance`` beyond the safety limit."""
        if abs(distance) > MOTOR_POSITION_LIMIT:
            # Same refusal as the absolute path, reachable the same way.
            raise PositionOutOfRangeError(
                axis,
                distance,
                -MOTOR_POSITION_LIMIT,
                MOTOR_POSITION_LIMIT,
                bound='safety limit',
                quantity='distance',
            )

    def _relative_base(self, member: str, axis: str) -> float:
        """Where a move of ``axis`` by a distance starts from: the target the board is driving to.

        Raises:
            HardwareCommandRefusedError: ``'position_unread'``, no move is in
                flight and the board did not report its target.
        """
        # The offset is added to the board's own target: a move still in
        # flight on this axis is added to, so chained jogs accumulate, and
        # after a stop the target is where the stage stopped. This one
        # number is range-checked, published and driven. The API's cache was
        # the base before, beside the driver driving TARGET_R plus the
        # offset, and the cache can hold a position the monitor never read.
        # A move in its backlash leg is going to its final target, not to
        # the leg's point the board holds, so that is the base; a STOP
        # clears it, and the base is then where the STOP left the stage.
        with self._axis_state_lock:
            in_flight = self._current_move.get(axis)
            start_pos = in_flight.pending if in_flight is not None else None
        if start_pos is None:
            try:
                start_pos = self._driver.target_pos(axis)
            except HardwareError as e:
                raise self._position_unread(member) from e
        return start_pos

    def _move_xy_impl(
        self, member: str, x_um: float | None, y_um: float | None, ignore_limits: bool
    ) -> Operation:
        """Start X and Y moving to a place, each that is asked for; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        Every axis asked for is refused before either drives, then each is
        driven, X first, on this one lane task. An axis given as None is
        not read, refused, written or begun, whatever it is doing.
        ``member`` names the request in a refusal.

        Returns:
            One ``Operation`` for the axes driven (``Operation.all_of``),
            done at once when neither is asked for.
        """
        targets = tuple((axis, um) for axis, um in (('X', x_um), ('Y', y_um)) if um is not None)
        for axis, um in targets:
            self._refuse_absolute(member, axis, um, f'{axis.lower()}_um', ignore_limits)
        return self._drive_xy(
            member, tuple((axis, um, f'move_abs {axis}={um:.1f}um') for axis, um in targets)
        )

    def _move_xy_by_impl(self, dx_um: float | None, dy_um: float | None) -> Operation:
        """Start X and Y moving by a distance, each that is asked for; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        As ``_move_xy_impl``: every axis asked for has its distance added
        to the board's target and is refused before either drives.
        """
        targets = tuple(
            (axis, d, self._refuse_relative('move_xy_by', axis, d, f'd{axis.lower()}_um'))
            for axis, d in (('X', dx_um), ('Y', dy_um))
            if d is not None
        )
        return self._drive_xy(
            'move_xy_by',
            tuple((axis, target, f'move_rel {axis}={d:+.1f}um') for axis, d, target in targets),
        )

    def _drive_xy(self, member: str, legs: tuple[tuple[str, float, str], ...]) -> Operation:
        """Drive each ``(axis, target, said)`` leg, refused already, X first; return the started moves.

        One request: a leg whose drive raises stops the legs already
        driving (``starting_together``) before the raise goes on.
        """
        with self.starting_together() as started:
            for axis, target, said in legs:
                started.append(self._drive(member, axis, target, False, said))
        return Operation.all_of(tuple(started))

    def _move_z_impl(
        self, z_um: float, approach_from_below: bool, ignore_limits: bool
    ) -> Operation:
        """Start Z moving to a place, approaching from below as ``approach_from_below`` says (``_backlash_leg``); returns its ``Operation`` without waiting for it to end, and ``result()`` waits."""
        self._refuse_absolute('move_z', 'Z', z_um, 'z_um', ignore_limits)
        return self._drive('move_z', 'Z', z_um, approach_from_below, f'move_abs Z={z_um:.1f}um')

    def _move_z_by_impl(self, dz_um: float, approach_from_below: bool) -> Operation:
        """Start Z moving by a distance, approaching from below as ``approach_from_below`` says; returns its ``Operation`` without waiting for it to end, and ``result()`` waits."""
        target = self._refuse_relative('move_z_by', 'Z', dz_um, 'dz_um')
        return self._drive(
            'move_z_by', 'Z', target, approach_from_below, f'move_rel Z={dz_um:+.1f}um'
        )

    # --- Public dispatch ---
    # These are what every caller reaches: an SDK script, a REST
    # handler, the GUI -- and the run, the autofocus sweep and the diagnostics,
    # which call them under their taking so the lane admits their work while
    # they hold the scope. From a task already on the lane's worker the lane
    # runs the body inline.

    # Liveness margin for a dispatched motion command that waits for no
    # motion (a move's command, a precision mode or acceleration write):
    # queue residence plus the serial round-trips, with headroom. A home and
    # a turret move wait for their body with no bound of their own: the
    # board bounds a home, and each of a turret move's moves is judged.
    _MOTION_WAIT_BASE_S = 30.0

    # How long a moving axis's microstep reading may hold one value, with
    # the board saying it has not arrived, before the monitor gives it up as
    # stalled. A healthy move holds a reading only through its ramps: 0.14 s
    # at most on an LS850T on field firmware (X, Y and the turret, 2026-10-14,
    # tests/capability/motion_p11_stop_halts_and_progress_reads.py), 0.08 s in
    # the simulator, Z included.
    _MOVE_STALL_WINDOW_S = 2.0

    # How long a request that raised waits for the moves it started to
    # settle once it has stopped them (``starting_together``). Twice the
    # stall window, so a move that does not answer the STOP is first given
    # up by the monitor and settles with its fault. Per
    # PERFORMANCE_BUDGETS.md row failed_start_stop_settle_s.
    _STARTED_STOP_SETTLE_S = 2 * _MOVE_STALL_WINDOW_S

    def _dispatch_motion(
        self,
        impl,
        name,
        args=(),
        kwargs=None,
        *,
        timeout_s,
        slow_task_threshold_sec=None,
        falsifies_recording=False,
    ):
        """Run one motion command for an external caller on the motor board's lane, and wait for it.

        The scope's ``_call_on_board`` for the motor board: its refusals,
        its bounds and its slow-task budget are that member's. A move's
        body starts it and returns; the motion monitor writes what the move
        sends later (a Z move's target after its backlash leg) under the
        stop's lock.
        """
        return self._scope._call_on_board(
            Board.MOTOR,
            impl,
            name,
            args,
            kwargs,
            timeout_s=timeout_s,
            slow_task_threshold_sec=slow_task_threshold_sec,
            falsifies_recording=falsifies_recording,
        )

    @api(stop='Operation.stop', admitted_by=(Admission.LANE_CALL,))
    def start_move_to_plate(self, at: PlateLocation) -> Operation[None]:
        """Start X and Y moving to ``at`` on the selected plate; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        ``at`` is in mm from the plate's top-left, at the live stage
        offset. An axis that
        is None is left where it is, a move under way on it included, so a
        caller moving X alone leaves Y alone. Every axis of the scope is
        asked once whether it knows its position, and the axes given are
        started on one task of the motion lane, so a capture asked meanwhile never takes the new X at the
        old Y. Each is checked against the plate positions
        this stage can reach, and refused in mm, before either moves.

        Args:
            at: Where X and Y go, in mm on the selected plate; an axis that is None is
                left where it is.

        Returns:
            One ``Operation`` for the moves started, done once every one
            has ended; its ``result()`` is None when every axis arrived,
            else it raises the ending of the first axis, X before Y, that did not arrive. With no axis given
            nothing moves and it is done at once.

        Raises:
            ArgumentRefusedError: ``'plate_frame_axis'``, a Z given: a plate
                position has no Z; ``'not_a_number'``, an axis given is not a
                finite number. Nothing was submitted.
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no such axis;
                ``'lid_open_before_motion'``, the stage's lid is open; ``'monitor_ended'``,
                the motion monitor has ended. Nothing was driven.
            PositionOutOfRangeError: ``'position_out_of_range'``, an axis
                given is outside the plate positions this stage can reach,
                in plate mm. Nothing was driven.
            AxisStateUnknownError: An axis of the scope does not know its
                position, whichever axes the move names. Nothing was driven.
            CatalogNameRefusedError: ``'labware_unknown'``, the selected plate is
                not in the catalog. Nothing was driven.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer. Nothing was
                driven.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take a command; ``'board_lost'``, the board is no longer
                connected. When it is Y's, the X already driving is stopped
                first, by one STOP that withholds no move asked before it, and
                waited on until it settles. The operation raises the motion
                monitor's ``'stalled'``, ``'position_unread_after_move'``,
                ``'status_unread'`` or ``'monitor_ended_mid_move'``, or
                ``'faulted'``, an axis that did not arrive and is UNKNOWN, and
                ``'board_lost'`` when the board is lost mid-move.
            MotorStopFailedError: Y's command failed after X was driven, and
                the board did not take that STOP or X did not settle after it.
            MoveStoppedError: ``'stopped'``, a stop ended the move, or
                ``'lid_open_mid_move'``, the lid was opened while it moved; the
                operation raises it, never the call.
            MoveSupersededError: ``'superseded'``, another move or a home took
                an axis first; the operation raises it, never the call.
        """
        targets = _plate_axes_given(at)
        return self._start_plate_moves('start_move_to_plate', lambda: targets)

    @api(in_process=True, admitted_by=(Admission.LANE_CALL,))
    def move_to_plate(self, at: PlateLocation) -> None:
        """Move X and Y to ``at`` on the selected plate, and return once they have arrived.

        ``start_move_to_plate`` followed by its operation's ``result()``.

        Args:
            at: Where X and Y go, in mm on the selected plate; an axis that is None is
                left where it is.

        Raises:
            ArgumentRefusedError: ``'plate_frame_axis'`` or
                ``'not_a_number'``, as ``start_move_to_plate``.
            HardwareCommandRefusedError: ``'not_connected'``,
                ``'axis_absent'``, ``'lid_open_before_motion'`` or ``'monitor_ended'``, as
                ``start_move_to_plate``.
            PositionOutOfRangeError: As ``start_move_to_plate``.
            AxisStateUnknownError: As ``start_move_to_plate``.
            CatalogNameRefusedError: ``'labware_unknown'``, as ``start_move_to_plate``.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer. Nothing was
                driven.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take a command; or an axis did not arrive and is UNKNOWN, the
                motion monitor's ``'stalled'``, ``'board_lost'``,
                ``'position_unread_after_move'``, ``'status_unread'`` or
                ``'monitor_ended_mid_move'``, or ``'faulted'``; see
                ``start_move_z``.
            MoveStoppedError: ``'stopped'``, a stop ended a move;
                ``'lid_open_mid_move'``, the lid was opened while it moved.
            MoveSupersededError: ``'superseded'``, another move or a home
                took an axis first.
            MotorStopFailedError: as ``start_move_to_plate``.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_move_to_plate``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was driven.
        """
        refuse_waiting_on_this_thread('move_to_plate')
        self.start_move_to_plate(at).result()

    @api(stop='Operation.stop', admitted_by=(Admission.LANE_CALL,))
    def start_move_to_plate_nearest(self, at: PlateLocation) -> Operation[PlateLocation]:
        """Start X and Y moving to ``at`` on the selected plate, or as near it as the stage reaches; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        For a point a person picks on a picture of the plate, which is
        drawn wider than the stage reaches: each axis given whose target is
        outside its travel goes to the nearer travel limit instead of being
        refused, told quietly (``'clamped_to_travel'``, logged, never shown),
        as a jog and a center on a point of the frame are.
        Every other refusal is ``start_move_to_plate``'s. A typed position,
        a bookmark or a protocol step means that place and is refused when
        the stage cannot reach it (``start_move_to_plate``).

        Args:
            at: Where X and Y go, in mm on the selected plate; an axis that is None is
                left where it is.

        Returns:
            One ``Operation`` for the moves started, done once every one is;
            its ``result()`` is the point on the plate the stage went to, in
            mm, an axis not given None, or raises the ending of the first axis, X before Y, that did not arrive.

        Raises:
            ArgumentRefusedError: ``'plate_frame_axis'`` or
                ``'not_a_number'``, as ``start_move_to_plate``.
            HardwareCommandRefusedError: ``'not_connected'``,
                ``'axis_absent'``, ``'lid_open_before_motion'`` or ``'monitor_ended'``, as
                ``start_move_to_plate``.
            AxisStateUnknownError: As ``start_move_to_plate``.
            CatalogNameRefusedError: ``'labware_unknown'``, as ``start_move_to_plate``.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer. Nothing was
                driven.
            MoveFaultError: ``'driver_fault'``, ``'driver_failed'`` or
                ``'board_lost'``, as ``start_move_to_plate``. The operation
                raises the motion monitor's ``'stalled'``,
                ``'position_unread_after_move'``, ``'status_unread'`` or
                ``'monitor_ended_mid_move'``, or ``'faulted'``, an axis that
                did not arrive and is UNKNOWN, and ``'board_lost'`` when the
                board is lost mid-move.
            MotorStopFailedError: as ``start_move_to_plate``.
            MoveStoppedError: ``'stopped'``, a stop ended the move, or
                ``'lid_open_mid_move'``, the lid was opened while it moved; the
                operation raises it, never the call.
            MoveSupersededError: ``'superseded'``, another move or a home took
                an axis first; the operation raises it, never the call.
        """
        given = _plate_axes_given(at)
        return self._dispatch_motion(
            self._nearest_plate_moves_on_lane,
            'start_move_to_plate_nearest',
            args=(at, given),
            timeout_s=self._MOTION_WAIT_BASE_S,
        )

    @api(in_process=True, admitted_by=(Admission.LANE_CALL,))
    def move_to_plate_nearest(self, at: PlateLocation) -> PlateLocation:
        """Move X and Y to ``at`` on the selected plate, or as near it as the stage reaches; return where they went, once arrived.

        ``start_move_to_plate_nearest`` followed by its operation's ``result()``.

        Args:
            at: Where X and Y go, in mm on the selected plate; an axis that is None is
                left where it is.

        Returns:
            The point on the plate the stage went to, in mm; an axis not
            given is None.

        Raises:
            ArgumentRefusedError: ``'plate_frame_axis'`` or
                ``'not_a_number'``, as ``start_move_to_plate``.
            HardwareCommandRefusedError: ``'not_connected'``,
                ``'axis_absent'``, ``'lid_open_before_motion'`` or ``'monitor_ended'``, as
                ``start_move_to_plate``.
            AxisStateUnknownError: As ``start_move_to_plate``.
            CatalogNameRefusedError: ``'labware_unknown'``, as ``start_move_to_plate``.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer. Nothing was
                driven.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take a command; or an axis did not arrive and is UNKNOWN, the
                motion monitor's ``'stalled'``, ``'board_lost'``,
                ``'position_unread_after_move'``, ``'status_unread'`` or
                ``'monitor_ended_mid_move'``, or ``'faulted'``; see
                ``start_move_z``.
            MoveStoppedError: ``'stopped'``, a stop ended a move;
                ``'lid_open_mid_move'``, the lid was opened while it moved.
            MoveSupersededError: ``'superseded'``, another move or a home
                took an axis first.
            MotorStopFailedError: as ``start_move_to_plate``.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_move_to_plate_nearest``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was driven.
        """
        refuse_waiting_on_this_thread('move_to_plate_nearest')
        return self.start_move_to_plate_nearest(at).result()

    def _nearest_plate_moves_on_lane(
        self, at: PlateLocation, given: tuple[tuple[StageAxis, float], ...]
    ) -> Operation[PlateLocation]:
        """The lane half of ``start_move_to_plate_nearest``: every axis given converted, held to travel, then one XY request."""
        member = 'start_move_to_plate_nearest'
        for axis, _ in given:
            self.refuse_absent(member, axis)
        asked: dict[str, float] = {}
        stage: dict[str, float] = {}
        went_mm: dict[str, float] = {}
        for axis, mm in given:
            asked[axis] = self._plate_to_stage_um(axis, mm)
            stage[axis] = self._held_to_travel(axis, asked[axis])
            # An axis that goes where it was asked states the number asked,
            # not its round trip through the stage frame.
            held = stage[axis] != asked[axis]
            went_mm[axis] = self._stage_to_plate_mm(axis, stage[axis]) if held else mm
        went = PlateLocation(x_mm=went_mm.get('X'), y_mm=went_mm.get('Y'), z_um=None)
        started = Operation.all_of((self._drive_on_plate(member, stage),), result=went)
        # Told after the drive, so a drive that raises leaves no line for a
        # move that never happened. No position is read here, so a click
        # past an end the axis is already at is told each click: one line
        # per click is the record of what it did, not worth a board read.
        for axis in stage:
            if stage[axis] != asked[axis]:
                notifications.report_outcome(
                    ClampedToTravel(member, axis, asked[axis], stage[axis]),
                    solicited=True,
                    category='Motion',
                )
        return started

    def _stage_to_plate_mm(
        self,
        axis: str,
        stage_um: float,
        *,
        labware_id: str | None = None,
        stage_offset: StageOffset | None = None,
    ) -> float:
        """``stage_um`` on X or Y as a plate coordinate in mm; the frame as ``RuntimeStateAPI.stage_to_plate``'s."""
        # As _plate_to_stage_um: the one coordinate stands for both.
        converted = self._scope.runtime_state.stage_to_plate(
            stage_um, stage_um, labware_id=labware_id, stage_offset=stage_offset
        )
        return converted.x_mm if axis == 'X' else converted.y_mm

    @api(stop='Operation.stop', admitted_by=(Admission.LANE_CALL,))
    def start_move_to_well(self, well: str) -> Operation[None]:
        """Start X and Y moving to the center of ``well`` on the selected plate; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        ``well`` is the label the plate gives it (``'A1'``, ``'H12'``),
        read from the plate selected when the move is on the lane, so the
        plate the well is found on is the plate the move converts on.
        Otherwise as ``start_move_to_plate`` for both axes.

        Args:
            well: The well's label on the selected plate, such as ``'A1'``.

        Returns:
            One ``Operation`` for the X and Y moves, done once both have
            ended; its ``result()`` is None when both arrived, else it
            raises the ending of the first axis, X before Y, that did not arrive.

        Raises:
            ArgumentRefusedError: ``'well_unknown'``, the selected plate has
                no well of that label (a plate with no wells has none).
                Nothing was driven.
            HardwareCommandRefusedError: ``'not_connected'``,
                ``'axis_absent'``, ``'lid_open_before_motion'`` or ``'monitor_ended'``, as
                ``start_move_to_plate``.
            PositionOutOfRangeError: As ``start_move_to_plate``.
            AxisStateUnknownError: As ``start_move_to_plate``.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer. Nothing was
                driven.
            CatalogNameRefusedError: ``'labware_unknown'``, as ``start_move_to_plate``.
            MoveFaultError: ``'driver_fault'``, ``'driver_failed'`` or
                ``'board_lost'``, as ``start_move_to_plate``. The operation
                raises the motion monitor's ``'stalled'``,
                ``'position_unread_after_move'``, ``'status_unread'`` or
                ``'monitor_ended_mid_move'``, or ``'faulted'``, an axis that
                did not arrive and is UNKNOWN, and ``'board_lost'`` when the
                board is lost mid-move.
            MotorStopFailedError: as ``start_move_to_plate``.
            MoveStoppedError: ``'stopped'``, a stop ended the move, or
                ``'lid_open_mid_move'``, the lid was opened while it moved; the
                operation raises it, never the call.
            MoveSupersededError: ``'superseded'``, another move or a home took
                an axis first; the operation raises it, never the call.
        """

        def targets() -> tuple[tuple[str, float], ...]:
            labware = self._scope.runtime_state.get_labware()
            for x_mm, y_mm, label in labware.get_positions_with_labels():
                if label == well:
                    return (('X', x_mm), ('Y', y_mm))
            raise ArgumentRefusedError(
                'well_unknown', argument='well', value=well, labware_id=labware.id
            )

        return self._start_plate_moves('start_move_to_well', targets)

    @api(in_process=True, admitted_by=(Admission.LANE_CALL,))
    def move_to_well(self, well: str) -> None:
        """Move X and Y to the center of ``well`` on the selected plate, and return once they have arrived.

        ``start_move_to_well`` followed by its operation's ``result()``.

        Args:
            well: The well's label on the selected plate, such as ``'A1'``.

        Raises:
            ArgumentRefusedError: ``'well_unknown'``, as ``start_move_to_well``.
            HardwareCommandRefusedError: ``'not_connected'``,
                ``'axis_absent'``, ``'lid_open_before_motion'`` or ``'monitor_ended'``, as
                ``start_move_to_plate``.
            PositionOutOfRangeError: As ``start_move_to_plate``.
            AxisStateUnknownError: As ``start_move_to_plate``.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer. Nothing was
                driven.
            CatalogNameRefusedError: ``'labware_unknown'``, as ``start_move_to_plate``.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take a command; or an axis did not arrive and is UNKNOWN, the
                motion monitor's ``'stalled'``, ``'board_lost'``,
                ``'position_unread_after_move'``, ``'status_unread'`` or
                ``'monitor_ended_mid_move'``, or ``'faulted'``; see
                ``start_move_z``.
            MoveStoppedError: ``'stopped'``, a stop ended a move;
                ``'lid_open_mid_move'``, the lid was opened while it moved.
            MoveSupersededError: ``'superseded'``, another move or a home
                took an axis first.
            MotorStopFailedError: as ``start_move_to_plate``.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_move_to_well``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was driven.
        """
        refuse_waiting_on_this_thread('move_to_well')
        self.start_move_to_well(well).result()

    def _start_plate_moves(
        self, member: str, targets: Callable[[], tuple[tuple[str, float], ...]]
    ) -> Operation:
        """Put the plate moves *targets* names on one motion-lane task; the operation of the moves.

        *targets* is read on the lane, with the plate and offset the
        conversion uses.
        """
        return self._dispatch_motion(
            self._plate_moves_on_lane,
            member,
            args=(member, targets),
            timeout_s=self._MOTION_WAIT_BASE_S,
        )

    def _plate_moves_on_lane(
        self, member: str, targets: Callable[[], tuple[tuple[str, float], ...]]
    ) -> Operation:
        """The lane half of a plate move: every axis converted and checked, then one XY request."""
        given = targets()
        for axis, _ in given:
            self.refuse_absent(member, axis)
        # Every target is converted before any axis moves, so a refusal of
        # one leaves the other where it was.
        stage = {axis: self._plate_target_to_stage(axis, mm) for axis, mm in given}
        return self._drive_on_plate(member, stage)

    def _drive_on_plate(self, member: str, stage: dict[str, float]) -> Operation:
        """The plate move's drive: the converted ``stage`` targets, in um, as one XY request on one command."""
        with self.one_command(tuple(stage), then='move on the plate'):
            return self._move_xy_impl(member, stage.get('X'), stage.get('Y'), False)

    @api(
        stop='Operation.stop',
        in_process_arguments=('ignore_limits',),
        admitted_by=(Admission.LANE_CALL,),
    )
    def start_move_xy(
        self,
        x_um: float | None = None,
        y_um: float | None = None,
        *,
        ignore_limits: bool = False,
    ) -> Operation[None]:
        """Start X and Y moving to a place, in um, each that is given; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        One request: every axis given is refused before either drives, so
        a refusal of one moves neither. An axis that is None is left as it
        is and is not read, though the move is refused while any axis of
        the scope is unknown. With neither given nothing moves and the
        move is done at once.

        Args:
            x_um: Where X goes, in um on the stage; None leaves X as it is.
            y_um: Where Y goes, in um on the stage; None leaves Y as it is.
            ignore_limits: True to drive past the configured travel,
                never past the motor's safety limit (1,000,000 um either
                way). In-process only: a wire request that sends it is
                refused as ``invalid_request``.

        Returns:
            One ``Operation`` for the axes given, done once every one has
            ended; its ``result()`` is None when every axis arrived, else it
            raises the ending of the first axis, X before Y, that did not. Its ``stop()``
            sends the board's STOP while a move still has its axis, which
            halts every axis; it is no press of Stop: unlike
            ``stop_motion`` it ends neither a manual recording nor the
            live run.

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, an axis given is not a
                finite number. Nothing was driven.
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no such axis;
                ``'monitor_ended'``, the motion monitor has ended, so
                nothing would judge the move. Nothing was driven.
                ``'lid_open_before_motion'``, the stage's lid is open: nothing was driven
                when it was open before the request; when it opened after X
                was commanded, the stage stopped X and Y was not driven.
            PositionOutOfRangeError: ``'position_out_of_range'``, an axis
                given is outside its configured travel and ``ignore_limits``
                is False. Nothing was driven.
            AxisStateUnknownError: An axis of the scope does not know its
                position, whichever axes the move names. Nothing was driven.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer. Nothing was
                driven.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take a command; ``'board_lost'``, the board is no longer
                connected. When it is Y's, the X already driving is stopped
                first, by one STOP that withholds no move asked before it, and
                waited on until it settles. The operation raises the motion
                monitor's ``'stalled'``, ``'position_unread_after_move'``,
                ``'status_unread'`` or ``'monitor_ended_mid_move'``, or
                ``'faulted'``, an axis that did not arrive and is UNKNOWN, and
                ``'board_lost'`` when the board is lost mid-move.
            MotorStopFailedError: Y's command failed after X was driven, and
                the board did not take that STOP or X did not settle after it.
            MoveStoppedError: ``'stopped'``, a stop ended the move, or
                ``'lid_open_mid_move'``, the lid was opened while it moved; the
                operation raises it, never the call.
            MoveSupersededError: ``'superseded'``, another move or a home took
                an axis first; the operation raises it, never the call.
        """
        return self._dispatch_motion(
            self._move_xy_impl,
            'start_move_xy',
            args=('move_xy', x_um, y_um, ignore_limits),
            timeout_s=self._MOTION_WAIT_BASE_S,
        )

    @api(in_process=True, admitted_by=(Admission.LANE_CALL,))
    def move_xy(
        self,
        x_um: float | None = None,
        y_um: float | None = None,
        *,
        ignore_limits: bool = False,
    ) -> None:
        """Move X and Y to a place, in um, each that is given, and return once they have arrived.

        ``start_move_xy`` followed by its operation's ``result()``.

        Args:
            x_um: Where X goes, in um on the stage; None leaves X as it is.
            y_um: Where Y goes, in um on the stage; None leaves Y as it is.
            ignore_limits: True to drive past the configured travel,
                never past the motor's safety limit (1,000,000 um either
                way).

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, as ``start_move_xy``.
            HardwareCommandRefusedError: ``'not_connected'``,
                ``'axis_absent'``, ``'monitor_ended'`` or ``'lid_open_before_motion'``, as
                ``start_move_xy``.
            PositionOutOfRangeError: ``'position_out_of_range'``, as ``start_move_xy``.
            AxisStateUnknownError: As ``start_move_xy``.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer. Nothing was
                driven.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take a command; or an axis did not arrive and is UNKNOWN, the
                motion monitor's ``'stalled'``, ``'board_lost'``,
                ``'position_unread_after_move'``, ``'status_unread'`` or
                ``'monitor_ended_mid_move'``, or ``'faulted'``; see
                ``start_move_z``.
            MoveStoppedError: ``'stopped'``, a stop ended a move;
                ``'lid_open_mid_move'``, the lid was opened while it moved.
            MoveSupersededError: ``'superseded'``, another move or a home
                took an axis first.
            MotorStopFailedError: as ``start_move_xy``.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_move_xy``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was driven.
        """
        refuse_waiting_on_this_thread('move_xy')
        self._dispatch_motion(
            self._move_xy_impl,
            'move_xy',
            args=('move_xy', x_um, y_um, ignore_limits),
            timeout_s=self._MOTION_WAIT_BASE_S,
        ).result()

    @api(stop='Operation.stop', admitted_by=(Admission.LANE_CALL,))
    def start_move_xy_by(
        self, dx_um: float | None = None, dy_um: float | None = None
    ) -> Operation[None]:
        """Start X and Y moving by a distance, in um, each that is given; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        As ``start_move_xy``. Each distance is added to the axis's board
        target, so a move still under way on it is added to, and every
        target is read and refused before either axis drives. The move
        added to then ends ``MoveSupersededError`` at once,
        though the stage still travels its distance: of moves added one to
        another, only the last one's operation ends with the motion.

        Args:
            dx_um: How far X moves, in um; None leaves X as it is.
            dy_um: How far Y moves, in um; None leaves Y as it is.

        Returns:
            One ``Operation`` for the axes given, done once every one has
            ended; its ``result()`` is None when every axis arrived, else it
            raises the ending of the first axis, X before Y, that did not.

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, a distance given is not
                a finite number. Nothing was driven.
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no such axis;
                ``'position_unread'``, the board did not report a target to
                add to; ``'monitor_ended'``, as ``start_move_xy``. Nothing
                was driven. ``'lid_open_before_motion'``, as ``start_move_xy``.
            PositionOutOfRangeError: ``'position_out_of_range'``, a distance
                is beyond the safety limit (1,000,000 um) or its target is
                outside the axis's travel. Nothing was driven.
            AxisStateUnknownError: An axis of the scope does not know its
                position, whichever axes the move names. Nothing was driven.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer. Nothing was
                driven.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take a command; ``'board_lost'``, the board is no longer
                connected. When it is Y's, the X already driving is stopped
                first, by one STOP that withholds no move asked before it, and
                waited on until it settles. The operation raises the motion
                monitor's ``'stalled'``, ``'position_unread_after_move'``,
                ``'status_unread'`` or ``'monitor_ended_mid_move'``, or
                ``'faulted'``, an axis that did not arrive and is UNKNOWN, and
                ``'board_lost'`` when the board is lost mid-move.
            MotorStopFailedError: Y's command failed after X was driven, and
                the board did not take that STOP or X did not settle after it.
            MoveStoppedError: ``'stopped'``, a stop ended the move, or
                ``'lid_open_mid_move'``, the lid was opened while it moved; the
                operation raises it, never the call.
            MoveSupersededError: ``'superseded'``, another move or a home took
                an axis first; the operation raises it, never the call.
        """
        return self._dispatch_motion(
            self._move_xy_by_impl,
            'start_move_xy_by',
            args=(dx_um, dy_um),
            timeout_s=self._MOTION_WAIT_BASE_S,
        )

    @api(in_process=True, admitted_by=(Admission.LANE_CALL,))
    def move_xy_by(self, dx_um: float | None = None, dy_um: float | None = None) -> None:
        """Move X and Y by a distance, in um, each that is given, and return once they have arrived.

        ``start_move_xy_by`` followed by its operation's ``result()``.

        Args:
            dx_um: How far X moves, in um; None leaves X as it is.
            dy_um: How far Y moves, in um; None leaves Y as it is.

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, as
                ``start_move_xy_by``.
            HardwareCommandRefusedError: ``'not_connected'``,
                ``'axis_absent'``, ``'position_unread'``,
                ``'monitor_ended'`` or ``'lid_open_before_motion'``, as
                ``start_move_xy_by``.
            PositionOutOfRangeError: ``'position_out_of_range'``, as ``start_move_xy_by``.
            AxisStateUnknownError: As ``start_move_xy_by``.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer. Nothing was
                driven.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take a command; or an axis did not arrive and is UNKNOWN, the
                motion monitor's ``'stalled'``, ``'board_lost'``,
                ``'position_unread_after_move'``, ``'status_unread'`` or
                ``'monitor_ended_mid_move'``, or ``'faulted'``; see
                ``start_move_z``.
            MoveStoppedError: ``'stopped'``, a stop ended a move;
                ``'lid_open_mid_move'``, the lid was opened while it moved.
            MoveSupersededError: ``'superseded'``, another move or a home
                took an axis first.
            MotorStopFailedError: as ``start_move_xy_by``.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_move_xy_by``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was driven.
        """
        refuse_waiting_on_this_thread('move_xy_by')
        self._dispatch_motion(
            self._move_xy_by_impl,
            'move_xy_by',
            args=(dx_um, dy_um),
            timeout_s=self._MOTION_WAIT_BASE_S,
        ).result()

    @api(
        stop='Operation.stop',
        in_process_arguments=('ignore_limits',),
        admitted_by=(Admission.LANE_CALL,),
    )
    def start_move_z(
        self,
        z_um: float,
        *,
        approach_from_below: bool = True,
        ignore_limits: bool = False,
    ) -> Operation[None]:
        """Start Z moving to a place, in um; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        A move of Z to a place approaches it from below, so the backlash
        is always taken the same way. Returns once the move is started,
        whichever way Z goes: a move down drives first to the backlash below
        the target and then up to it, and both run after the return.

        Args:
            z_um: Where Z goes, in um.
            approach_from_below: Whether Z approaches the target from
                below, taking the backlash the same way each time; True, the
                default.
            ignore_limits: True to drive past Z's configured travel,
                never past the motor's safety limit (1,000,000 um either
                way). In-process only: a wire request that sends it is
                refused as ``invalid_request``.

        Returns:
            The move's ``Operation``. It is done once Z has been set at
            rest, or given up, and the position listeners told: its
            ``result()`` returns None when Z arrived, and raises
            otherwise: ``MoveFaultError``
            (``'stalled'``, ``'board_lost'``, ``'position_unread_after_move'``,
            ``'status_unread'`` or ``'monitor_ended_mid_move'``, or
            ``'driver_fault'`` or
            ``'driver_failed'``, the board did not take the target after a
            move down's backlash leg) or
            ``'faulted'``, each leaving Z UNKNOWN;
            ``MoveStoppedError`` ``'stopped'``, a stop the board took while
            it moved, or ``'lid_open_mid_move'``, the lid opened while it moved;
            ``MoveSupersededError`` ``'superseded'``, another move or
            a home took Z first. The outcome is the one the move ended
            with, however late it is read. Its ``stop()`` sends the board's
            STOP while this move still has Z, and nothing once it has
            ended; the board's STOP halts every axis. It is no press of
            Stop: unlike ``stop_motion`` it ends neither a manual recording
            nor the live run. A move down
            that has started finishes its approach from below even if
            another session takes control of the scope during it.

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, the position is not a
                finite number. Nothing was driven.
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no Z;
                ``'position_unread'``, an approach from below needs where Z
                stands, and neither Z's last move nor the board could say; ``'monitor_ended'``, the motion
                monitor has ended, so nothing would judge the move. Nothing
                was driven.
            PositionOutOfRangeError: ``'position_out_of_range'``, the target
                is outside Z's configured travel and ``ignore_limits`` is
                False. Nothing was driven.
            AxisStateUnknownError: An axis of the scope does not know its
                position, Z or another. Nothing was driven.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer. Nothing was
                driven.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take the move's first target; ``'board_lost'``, the board is no
                longer connected. The operation raises the motion monitor's
                ``'stalled'``, ``'position_unread_after_move'``,
                ``'status_unread'`` or ``'monitor_ended_mid_move'``, or
                ``'faulted'``, an axis that did not arrive and is UNKNOWN, and
                ``'board_lost'`` when the board is lost mid-move.
            MoveStoppedError: ``'stopped'``, a stop ended the move, or
                ``'lid_open_mid_move'``, the lid was opened while it moved; the
                operation raises it, never the call.
            MoveSupersededError: ``'superseded'``, another move or a home took
                an axis first; the operation raises it, never the call.
        """
        return self._dispatch_motion(
            self._move_z_impl,
            'start_move_z',
            args=(z_um, approach_from_below, ignore_limits),
            timeout_s=self._MOTION_WAIT_BASE_S,
        )

    @api(in_process=True, admitted_by=(Admission.LANE_CALL,))
    def move_z(
        self,
        z_um: float,
        *,
        approach_from_below: bool = True,
        ignore_limits: bool = False,
    ) -> None:
        """Move Z to a place, in um, and return once it has arrived.

        ``start_move_z`` followed by its operation's ``result()``.

        Args:
            z_um: Where Z goes, in um.
            approach_from_below: Whether Z approaches the target from
                below, as ``start_move_z`` says; True, the default.
            ignore_limits: True to drive past Z's configured travel,
                never past the motor's safety limit (1,000,000 um either
                way).

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, as ``start_move_z``.
            HardwareCommandRefusedError: ``'not_connected'``,
                ``'axis_absent'``, ``'position_unread'`` or
                ``'monitor_ended'``, as ``start_move_z``.
            PositionOutOfRangeError: ``'position_out_of_range'``, as ``start_move_z``.
            AxisStateUnknownError: As ``start_move_z``.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer. Nothing was
                driven.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take a command; or an axis did not arrive and is UNKNOWN, the
                motion monitor's ``'stalled'``, ``'board_lost'``,
                ``'position_unread_after_move'``, ``'status_unread'`` or
                ``'monitor_ended_mid_move'``, or ``'faulted'``; see
                ``start_move_z``.
            MoveStoppedError: ``'stopped'``, a stop ended a move;
                ``'lid_open_mid_move'``, the lid was opened while it moved.
            MoveSupersededError: ``'superseded'``, another move or a home
                took an axis first.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_move_z``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was driven.
        """
        refuse_waiting_on_this_thread('move_z')
        self._dispatch_motion(
            self._move_z_impl,
            'move_z',
            args=(z_um, approach_from_below, ignore_limits),
            timeout_s=self._MOTION_WAIT_BASE_S,
        ).result()

    @api(stop='Operation.stop', admitted_by=(Admission.LANE_CALL,))
    def start_move_z_by(
        self, dz_um: float, *, approach_from_below: bool = False
    ) -> Operation[None]:
        """Start Z moving by a distance, in um; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        The distance is added to Z's board target, so a move still under
        way is added to: that move then ends ``MoveSupersededError``
        at once, though the stage still travels its
        distance, and only the last of moves added one to another ends with
        the motion. A move by a distance takes no approach from below
        unless ``approach_from_below`` asks for one.

        Args:
            dz_um: How far Z moves, in um.
            approach_from_below: Whether Z approaches the target from
                below, taking the backlash the same way each time; False,
                the default.

        Returns:
            The move's ``Operation``, done once Z has been set at rest, given
            up, or taken by another move or a home; its ``result()`` is None when Z arrived, else it raises
            the move's ending, with the reasons ``start_move_z`` names.

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, the distance is not a
                finite number. Nothing was driven.
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no Z;
                ``'position_unread'``, the board did not report the target
                to add to (or, approaching from below, the position);
                ``'monitor_ended'``, as ``start_move_z``. Nothing was driven.
            PositionOutOfRangeError: ``'position_out_of_range'``, the
                distance is beyond the safety limit (1,000,000 um) or its
                target is outside Z's travel. Nothing was driven.
            AxisStateUnknownError: An axis of the scope does not know its
                position, Z or another. Nothing was driven.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer. Nothing was
                driven.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take the command; ``'board_lost'``, the board is no longer
                connected. The operation raises the motion monitor's
                ``'stalled'``, ``'position_unread_after_move'``,
                ``'status_unread'`` or ``'monitor_ended_mid_move'``, or
                ``'faulted'``, an axis that did not arrive and is UNKNOWN, and
                ``'board_lost'`` when the board is lost mid-move.
            MoveStoppedError: ``'stopped'``, a stop ended the move, or
                ``'lid_open_mid_move'``, the lid was opened while it moved; the
                operation raises it, never the call.
            MoveSupersededError: ``'superseded'``, another move or a home took
                an axis first; the operation raises it, never the call.
        """
        return self._dispatch_motion(
            self._move_z_by_impl,
            'start_move_z_by',
            args=(dz_um, approach_from_below),
            timeout_s=self._MOTION_WAIT_BASE_S,
        )

    @api(in_process=True, admitted_by=(Admission.LANE_CALL,))
    def move_z_by(self, dz_um: float, *, approach_from_below: bool = False) -> None:
        """Move Z by a distance, in um, and return once it has arrived.

        ``start_move_z_by`` followed by its operation's ``result()``.

        Args:
            dz_um: How far Z moves, in um.
            approach_from_below: Whether Z approaches the target from
                below, taking the backlash the same way each time; False,
                the default.

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, as
                ``start_move_z_by``.
            HardwareCommandRefusedError: ``'not_connected'``,
                ``'axis_absent'``, ``'position_unread'`` or
                ``'monitor_ended'``, as ``start_move_z_by``.
            PositionOutOfRangeError: ``'position_out_of_range'``, as ``start_move_z_by``.
            AxisStateUnknownError: As ``start_move_z_by``.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer. Nothing was
                driven.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take a command; or an axis did not arrive and is UNKNOWN, the
                motion monitor's ``'stalled'``, ``'board_lost'``,
                ``'position_unread_after_move'``, ``'status_unread'`` or
                ``'monitor_ended_mid_move'``, or ``'faulted'``; see
                ``start_move_z``.
            MoveStoppedError: ``'stopped'``, a stop ended a move;
                ``'lid_open_mid_move'``, the lid was opened while it moved.
            MoveSupersededError: ``'superseded'``, another move or a home
                took an axis first.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_move_z_by``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was driven.
        """
        refuse_waiting_on_this_thread('move_z_by')
        self._dispatch_motion(
            self._move_z_by_impl,
            'move_z_by',
            args=(dz_um, approach_from_below),
            timeout_s=self._MOTION_WAIT_BASE_S,
        ).result()

    @api(stop='Operation.stop', admitted_by=(Admission.LANE_CALL,))
    def start_jog(self, axis: StageAxis, steps: float, *, coarse: bool) -> Operation[None]:
        """Start ``axis`` moving by ``steps`` of the active objective's jog step; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        A jog is a move by a distance (``start_move_z_by``, or
        ``start_move_xy_by`` for X or Y) of ``steps`` times ``jog_step_um``.
        Its refusals come in the order every move's do: the lane's (a run,
        a home or another session's control holds the scope), then the
        motion gate's, then the objective's. The step is asked only once
        the scope may move: while an axis has no known position the
        objective is not what stops the jog, and the gate's refusal names
        what helps, a home of the scope.

        A jog that would pass either end of the axis's travel goes to that
        end, and one asked at that end, toward it, stays there. A jog is a
        person driving the stage by hand -- the wheel's focus, the jog
        buttons -- for whom "as far as it goes" is what the gesture asks,
        and a refusal mid-gesture stops them short of the end. The clamp is
        a quiet outcome, logged and never shown; ``axis_positions`` says
        where the jog ended. A move by an exact distance,
        ``start_move_z_by`` or ``start_move_xy_by``, refuses a target past
        travel instead, since a number typed or computed that stopped short
        would be a wrong result.

        Args:
            axis: The axis to jog: ``'X'``, ``'Y'`` or ``'Z'``.
            steps: How many steps, signed: ``1`` or ``-1`` for one step up
                or down, a fraction or a multiple for a gesture that scales
                it.
            coarse: True for the coarse step, False for the fine one.

        Returns:
            The move's ``Operation``, done once the axis has been set at
            rest, given up, or taken by another move or a home; its ``result()`` is None when the jog ended,
            at its distance or at the end of the travel, else it raises the
            move's ending.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, ``axis`` is not 'X',
                'Y' or 'Z'; ``'not_a_number'``, ``steps`` is not a finite
                number. Nothing was driven.
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no such axis;
                ``'position_unread'``, the board did not report a target to
                add to; ``'monitor_ended'``, as ``start_move_z_by``;
                ``'lid_open_before_motion'``, as ``start_move_xy_by``.
                Nothing was driven.
            AxisStateUnknownError: An axis of the scope does not know its
                position, whichever axis is jogged. Nothing was driven.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer. Nothing was
                driven.
            ObjectiveUnknownError: The scope may move but its active
                objective is unknown, so no step can be sized:
                ``'slot_unknown'``, ``'slot_unassigned'``,
                ``'slot_objective_not_in_catalog'``, or ``'objective_not_confirmed'`` (no turret, no
                objective confirmed). Nothing was driven.
            PositionOutOfRangeError: ``'position_out_of_range'``, the jog
                is beyond the safety limit (1,000,000 um). Nothing was driven.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take the command; ``'board_lost'``, the board is no longer
                connected. The operation raises the motion monitor's
                ``'stalled'``, ``'position_unread_after_move'``,
                ``'status_unread'`` or ``'monitor_ended_mid_move'``, or
                ``'faulted'``, an axis that did not arrive and is UNKNOWN, and
                ``'board_lost'`` when the board is lost mid-move.
            MoveStoppedError: ``'stopped'``, a stop ended the move, or
                ``'lid_open_mid_move'``, the lid was opened while it moved; the
                operation raises it, never the call.
            MoveSupersededError: ``'superseded'``, another move or a home took
                an axis first; the operation raises it, never the call.
        """
        return self._dispatch_motion(
            self._jog_impl,
            'start_jog',
            args=(axis, steps, coarse),
            timeout_s=self._MOTION_WAIT_BASE_S,
        )

    def _jog_impl(self, axis: StageAxis, steps: float, coarse: bool) -> Operation:
        """Start a jog on the lane: the axis and argument checks, the gate, the step, the move to its target within travel."""
        axis = refuse_unless_offered(StageAxis, axis, 'axis')
        self.refuse_absent('start_jog', axis)
        refuse_unless_finite_number(steps, 'steps')
        self._pre_drive('start_jog')
        distance = steps * self.jog_step_um(axis, coarse=coarse)
        self._refuse_past_safety(axis, distance)
        base = self._relative_base('start_jog', axis)
        asked = base + distance
        target = self._held_to_travel(axis, asked)
        said = f'jog {axis}={distance:+.1f}um'
        if axis == StageAxis.Z:
            started = self._drive('start_jog', axis, target, False, said)
        else:
            started = self._drive_xy('start_jog', ((axis, target, said),))
        # Told only for a jog that moved toward the end: a tick asked with
        # the axis already there is the same gesture held, not news.
        if target != asked and target != base:
            notifications.report_outcome(
                ClampedToTravel('start_jog', axis, asked, target),
                solicited=True,
                category='Motion',
            )
        return started

    @api(stop='Operation.stop', admitted_by=(Admission.LANE_CALL,))
    def start_center_on(self, x_fraction: float, y_fraction: float) -> Operation[None]:
        """Start X and Y moving so a point of the camera's frame comes to its center; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        The point is ``x_fraction`` of the frame's width from its column 0
        and ``y_fraction`` of its height from its row 0, in the frame as the
        API returns it (``capture_still().image``): row 0 is the top of the
        picture, as in the live view and a saved file. The stage moves to
        X's and Y's positions as the board reports them when the center-on
        is asked, plus ``RuntimeState.frame_point_distance`` for that
        point: a move to a place, never a distance added to a target. Asked
        while X or Y moves, it replaces the move under way, whose operation
        ends ``MoveSupersededError``; the stage goes to the
        point as the board placed the stage at the ask, so a frame taken
        while the stage covered ground is off by what it covered since.
        A point past the stage's travel is a person pointing at the picture,
        not a place asked for: each axis goes as near it as it reaches, an
        axis past an end to that end, told quietly (``'clamped_to_travel'``,
        logged, never shown) for each axis that moved toward the end, as a
        jog and a click on the plate map are; a place that must be reached
        exactly is ``start_move_xy``'s, which refuses past the travel.
        Its refusals come in this order: the lane's, the arguments, an
        absent X or Y, any axis of the scope that does not know its
        position and the motion gate's, the objective's and the scale's,
        then the board's reading of X and Y. Every axis is asked once
        whether it knows its position, X and Y are
        read and started on one task of the motion lane, where
        every move is started, so no move begins between the reading and
        the drive and a capture asked meanwhile never takes the new X at
        the old Y.

        Args:
            x_fraction: How far across the frame's width, from 0 to 1.
            y_fraction: How far down the frame's height, from 0 at the top
                to 1.

        Returns:
            One ``Operation`` for the X and Y moves, done once both have
            ended; its ``result()`` is None when both arrived, else it
            raises the ending of the first axis, X before Y, that did not arrive.

        Raises:
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``,
                a fraction that is not a number from 0 to 1. Nothing was
                driven.
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no X or Y;
                ``'not_connected'`` naming the camera, no camera is
                connected; ``'monitor_ended'`` or
                ``'lid_open_before_motion'``, as ``start_move_xy``;
                ``'position_unread'``, the board did not report X's or Y's
                position. Nothing was driven.
            AxisStateUnknownError: An axis of the scope does not know its
                position. Nothing was driven.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer. Nothing was
                driven.
            ObjectiveUnknownError: The active objective is unknown, so no
                distance can be measured: ``'slot_unknown'``,
                ``'slot_unassigned'``, ``'slot_objective_not_in_catalog'`` or
                ``'objective_not_confirmed'``. Nothing was driven.
            PixelSizeUnknownError: ``'optics_undeclared'``,
                ``'binning_unread'`` or ``'frame_size_unread'``, the
                objective is known but no distance can be measured.
                Nothing was driven.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take the command; ``'board_lost'``, the board is no longer
                connected. When it is Y's, the X already driving is stopped
                first, by one STOP that withholds no move asked before it, and
                waited on until it settles. The operation raises the motion
                monitor's ``'stalled'``, ``'position_unread_after_move'``,
                ``'status_unread'`` or ``'monitor_ended_mid_move'``, or
                ``'faulted'``, an axis that did not arrive and is UNKNOWN, and
                ``'board_lost'`` when the board is lost mid-move.
            MotorStopFailedError: Y's command failed after X was driven, and
                the board did not take that STOP or X did not settle after it.
            MoveStoppedError: ``'stopped'``, a stop ended the move, or
                ``'lid_open_mid_move'``, the lid was opened while it moved; the
                operation raises it, never the call.
            MoveSupersededError: ``'superseded'``, another move or a home took
                an axis first; the operation raises it, never the call.
        """
        return self._dispatch_motion(
            self._center_on_impl,
            'start_center_on',
            args=(x_fraction, y_fraction),
            timeout_s=self._MOTION_WAIT_BASE_S,
        )

    def _center_on_impl(self, x_fraction: float, y_fraction: float) -> Operation:
        """Center on the lane: the argument checks, X and Y asked once, the distance, the board's X and Y, the moves."""
        refuse_unless_frame_point(x_fraction, y_fraction)
        for axis in ('X', 'Y'):
            self.refuse_absent('start_center_on', axis)
        with self.one_command(('X', 'Y'), then='center on the point'):
            self._pre_drive('start_center_on')
            distance = self._scope.runtime_state.resolve_frame_point_distance(
                'start_center_on', x_fraction, y_fraction
            )
            # The board's own reading, never the cache: at a move's start
            # the cache holds the place the axis left until the monitor
            # first reads it, a whole move behind.
            here = {}
            for axis in ('X', 'Y'):
                try:
                    here[axis] = self._driver.steps_to_position(
                        axis, self._driver.current_pos_steps(axis)
                    )
                except HardwareError as e:
                    raise self._position_unread('start_center_on') from e
            asked = {'X': here['X'] + distance.dx_um, 'Y': here['Y'] + distance.dy_um}
            held = {axis: self._held_to_travel(axis, um) for axis, um in asked.items()}
            started = self._move_xy_impl(
                'start_center_on', held['X'], held['Y'], ignore_limits=False
            )
            # Told after the drive, so a drive that raises leaves no line,
            # and only for an axis that moved toward the end: a click past
            # an end the axis already rests at is the gesture repeated.
            for axis in (StageAxis.X, StageAxis.Y):
                if held[axis] != asked[axis] and held[axis] != here[axis]:
                    notifications.report_outcome(
                        ClampedToTravel('start_center_on', axis, asked[axis], held[axis]),
                        solicited=True,
                        category='Motion',
                    )
            return started

    @api(in_process=True, admitted_by=(Admission.LANE_CALL,))
    def home(self, target: HomeTarget = HomeTarget.ALL, *, restore: bool | None = None) -> None:
        """Home the given target, and wait for it.

        Returns only when the home established a reference: every homed
        axis has a known position (for ``'ALL'``, the axes the board has).
        ``'ALL'`` leaves each axis at the position after home its board's
        configuration sets, which differs by model (on the LS850, Z at
        4000 um and the stage at the middle of its travel; on the LS720, Z
        at 2000 um), Z never past ``max_safe_z_um`` for the objective in the
        light path; ``'Z'`` leaves Z at 0, the bottom; the turret is left
        on slot 1 -- unless it puts back: then the turret returns to the slot
        it was on and Z to its target, each only when its position was
        known before the home. Nothing is put back while any axis of the
        scope has no known position. X and Y are never put back.
        The API sets no time limit on the wait: the home ends when the board
        ends it, which bounds each of its phases and halts when one runs out,
        or when the driver stops waiting for a board that has stopped
        answering; either ends it in ``HomingFaultError``.

        While it runs, the home holds the scope as a run does: every other
        request to the scope is refused, naming the home, until it ends.
        Asked by an activity that already holds the scope (a diagnostic), it
        runs as that activity's work and takes no claim of its own.

        Args:
            target: ``'Z'`` homes the Z axis only. ``'T'`` homes the turret
                (parks Z at 0, homes T, restores Z), and is refused while
                any axis has no known position, since its park is a move.
                ``'ALL'`` (default) homes every axis the board has, Z, then
                T, then X and Y. ``'ALL'`` and
                ``'Z'`` run whatever the axes' state.
            restore: Whether the home puts the turret and Z back; None
                (default) as the stored setting ``motion.restore_after_home``
                says, read when the home is asked.

        Raises:
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread; nothing was started (``start_home`` is the form for a
                button). ``'wait_on_motion_monitor'``, called in a position or
                turret listener on the motion monitor's thread.
            ArgumentRefusedError: ``'not_offered'``, ``target`` is not
                ``'Z'``, ``'T'`` or ``'ALL'``; nothing was asked of the scope.
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller, no axis, or no Z or
                turret to home; ``'scope_held'``,
                a run, a diagnostic or a recording holds the scope;
                ``'home_in_flight'``, a home asked earlier, by any caller,
                has not ended; ``'lid_open_before_motion'``, the stage's
                lid is open, or ``'stage_unpowered_before_motion'``, the stage
                has no power, and nothing moves. After a home that succeeded,
                the restore's move refused before it drove
                (``'lid_open_before_motion'``, ``'monitor_ended'``). For
                ``'T'``, the Z park before the turret's home refused before
                Z moved (``'monitor_ended'``, or an interlock reason), the
                turret as it was.
            HomingFaultError: the home was driven and did not establish a
                reference: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the driver raised;
                ``'board_lost'``, the motor board is no longer connected;
                ``'position_unread_after_move'``, a homed axis's position could
                not be read; ``'lid_open'``, the lid was opened while the home
                moved; and for ``'ALL'``, once every axis had homed,
                ``'stalled'``, ``'faulted'``, ``'status_unread'``,
                ``'monitor_ended_mid_move'`` or ``'stage_unpowered'``, an axis
                did not reach its position after home. Its ``axes`` are
                UNKNOWN; its ``homed`` keep the position the home gave them.
            HomingStoppedError: a Stop ended the home. Its ``axes`` are
                UNKNOWN and its ``homed`` known, as above; both are empty
                when the Stop landed before the home was driven.
            AxisStateUnknownError: for ``'T'``, an axis of the scope has no
                known position; nothing was driven. ``'ALL'`` recovers it.
            MoveFaultError: for ``'T'``, ``'driver_fault'``, the board refused
                it for a failed motor driver; ``'driver_failed'``, the board
                did not take a command; or the Z park before the turret's home
                or the Z restore after it did not arrive and Z is UNKNOWN, the
                motion monitor's ``'stalled'``, ``'board_lost'``,
                ``'position_unread_after_move'``, ``'status_unread'`` or
                ``'monitor_ended_mid_move'``, or ``'faulted'``; see
                ``start_move_z``. The turret keeps its state and slot when it
                was never driven, else it is UNKNOWN. A park refused before Z
                moved is a ``HardwareCommandRefusedError``, above. After a home
                that succeeded, the restore's turret change or Z move did not
                arrive; every homed axis keeps the position the home
                established.
            MoveStoppedError: for ``'T'``, ``'stopped'``, a Stop ended the Z
                park or the Z restore, or ``'lid_open_mid_move'``, the lid was
                opened while Z moved, the turret as for ``MoveFaultError``; or
                either ended the restore after a home that succeeded, every
                homed axis keeping the position the home established. The
                home holds the scope, so no other move takes Z from it.
            ConfigurationDefectError: ``'scope_not_composed'``, ``restore``
                is None and no session has bound this scope, so there is no
                setting to read; nothing was asked of the scope.
        """
        refuse_waiting_on_this_thread('home')
        impl = self._home_body(target)
        body, release_if_unrun, _stop, taking = self.claim_home(self._homing(impl, restore))
        try:
            with acting(taking):
                self._dispatch_motion(
                    body,
                    'home',
                    timeout_s=None,
                    falsifies_recording=self._home_moves_turret(impl),
                )
        except BaseException:
            release_if_unrun()
            raise

    @api(stop='Operation.stop', admitted_by=(Admission.LANE_SUBMIT,))
    def start_home(
        self, target: HomeTarget = HomeTarget.ALL, *, restore: bool | None = None
    ) -> Operation[None]:
        """Start the home ``home`` runs; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        For a caller that must not block for the length of a home -- a
        button. The home is asked, and refused or put on the motion lane, before
        this returns, so a second home asked while this one is in flight is
        refused at once rather than queued behind it. The operation is done
        once the home has released the scope, with what ``home`` would have
        returned or raised; its ``stop()`` ends the home and nothing asked for
        beside it: a home still waiting its turn homes nothing and the board
        is sent nothing; one that drives is sent the board's STOP, refused
        ``'home_not_stoppable'`` on a board that cannot stop a home; and
        one that has ended is sent nothing. It is no press of
        Stop: unlike ``stop_motion`` it ends neither a manual recording nor
        the live run.

        Args:
            target: What to home: ``'Z'``, ``'T'`` (the turret) or ``'ALL'``, every axis
                the scope has.
            restore: Whether the home puts the turret and Z back, as for
                ``home``.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, ``target`` is not
                ``'Z'``, ``'T'`` or ``'ALL'``; nothing was asked of the scope.
            HardwareCommandRefusedError: ``'not_connected'``, no motor
                controller, or ``'axis_absent'``, no turret for ``'T'``,
                asked before the scope is taken; ``'home_in_flight'``, while
                a home asked earlier has not ended; ``'scope_held'``, a run, a
                diagnostic or a recording holds the scope. The operation
                raises the refusals of the home's own body, as ``home``:
                ``'lid_open_before_motion'``, ``'stage_unpowered_before_motion'``
                or ``'monitor_ended'``.
            ConfigurationDefectError: ``'scope_not_composed'``, as for ``home``.
            HomingFaultError: ``'driver_fault'``, ``'driver_failed'``,
                ``'board_lost'``, ``'position_unread_after_move'`` or
                ``'lid_open'``, as ``home``; the operation raises it, never the
                call.
            HomingStoppedError: ``'stopped'``, a Stop ended the home; the
                operation raises it, never the call.
            AxisStateUnknownError: ``'position_unknown'``, for ``'T'``, an
                axis of the scope has no known position; the operation
                raises it, never the call.
            MoveFaultError: for ``'T'``, or the restore after a home, as
                ``home``: ``'driver_fault'``, ``'driver_failed'``,
                ``'stalled'``, ``'board_lost'``,
                ``'position_unread_after_move'``, ``'status_unread'``,
                ``'monitor_ended_mid_move'`` or ``'faulted'``; the operation
                raises it, never the call.
            MoveStoppedError: for ``'T'``, or the restore after a home, as
                ``home``: ``'stopped'`` or ``'lid_open_mid_move'``; the
                operation raises it, never the call.
        """
        impl = self._home_body(target)
        # Asked at the call, before the scope is taken, as every motion
        # command asks it before the lane: a missing board or turret is
        # refused to the caller, not an operation that fails. The body asks
        # again, for a board lost while the home is queued.
        self.refuse_absent('start_home', None if target == HomeTarget.ALL else target)
        body, release_if_unrun, stop, taking = self.claim_home(self._homing(impl, restore))
        waiter: concurrent.futures.Future[None] = concurrent.futures.Future()
        # Marked running before the lane holds it, so only the lane settles
        # it and nothing cancels it beside the claim.
        waiter.set_running_or_notify_cancel()
        try:
            with acting(taking):
                self._scope._lane_for(Board.MOTOR).submit(
                    IOTask(action=body, falsifies_recording=self._home_moves_turret(impl)),
                    'home',
                    waiter=waiter,
                )
        except BaseException:
            release_if_unrun()
            raise
        return Operation.following(waiter, stop=stop, first=release_if_unrun)

    def _home_body(self, target: HomeTarget) -> Callable[..., None]:
        """The home body for ``target``."""
        if target == HomeTarget.Z:
            return self._zhome_impl
        if target == HomeTarget.T:
            return self._home_turret_impl
        return self._home_impl

    def _homing(self, impl: Callable[..., None], restore: bool | None) -> Callable[[], None]:
        """The home body ``impl``, putting back as ``restore`` says, or as the stored setting does when it is None.

        Wrapped so the lane still names the task and reads its slow-task
        budget from the body; ``_home_moves_turret`` is asked of the body
        itself, never of this.
        """
        if restore is None:
            restore = self._scope.read_setting('motion.restore_after_home')

        @functools.wraps(impl)
        def homing() -> None:
            impl(restore=restore)

        return homing

    def claim_home(
        self, impl: Callable[[], None]
    ) -> tuple[Callable[[], None], Callable[[], None], Callable[[], None], Taking | None]:
        """Take the scope for a home of ``impl``, or refuse this one.

        ``impl`` is a home, or the Session's startup sequence, which holds the
        scope as one home from its first move to its last.

        Returns the lane body, which runs ``impl`` and releases the claim when
        it ends; the release for a body the lane never ran: refused at
        admission, refused while queued, or dropped (a body that started
        releases its own, so the second is a no-op then); the home's stop
        (``_Begun.stop``), which reaches nothing asked for beside the home,
        nor motion begun after it as it lets go; and the taking the home is
        submitted under, so the lane runs it while the claim holds.

        Asked under a live activity's taking, the home is that activity's
        work: it is submitted under that taking and takes nothing. Asked by a
        control session's holder, it is the holder's own home, and takes the
        scope as any home does. On a scope no session has bound there is no
        claim, and the home takes nothing either.

        Raises:
            HardwareCommandRefusedError: ``'home_in_flight'`` while another
                home holds the scope; ``'scope_held'``,
                naming the holder, while anything else does.
            ControlSessionRefusedError: ``'control_session_held'``, naming
                the session, while one is held by someone else.
        """
        current = current_taking()
        activity = activity_taking(current)
        claim = self._scope._activity_claim
        held = None
        if claim is not None and (activity is None or not activity.holds):
            held = claim.try_claim(WorkKind.HOME)
            if held is None:
                holder = claim.holder
                if holder is not None and holder.kind == WorkKind.HOME:
                    raise HardwareCommandRefusedError('home_in_flight', 'home')
                raise HardwareCommandRefusedError(
                    'scope_held', 'home', holder.kind if holder else None
                )
        begun = _Begun(self)

        def release() -> None:
            if held is not None:
                held.release()

        # The lane names a task by its action and reads the cost it declared
        # (``@slow_task_budget``) from it, so the body carries both from the home.
        @functools.wraps(impl)
        def body() -> None:
            # Its end is written before the claim lets anything else take the
            # scope, so the home's stop never reaches what does.
            try:
                with begun.driving():
                    impl()
            finally:
                release()

        def release_if_unrun() -> None:
            if begun.waiting:
                release()

        return body, release_if_unrun, begun.stop, held if held is not None else current

    @api(in_process=True, admitted_by=(Admission.LANE_CALL,))
    def move_turret(self, slot: int, *, restore_z: bool = True) -> None:
        """Move the turret to a slot, and wait for it; a turret already there is not moved.

        Three moves -- the Z park, the turret move itself and the Z restore
        -- each judged as every move is, so the wait sets no time limit of
        its own.

        Args:
            slot: The turret slot, 1 to 4.
            restore_z: True to put Z back where it was before the park once
                the turret has arrived; False for a caller that sets Z next
                anyway, such as a protocol step moving to its own Z.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no turret, refused
                before Z is parked, with nothing driven or recorded; or
                ``'scope_held'``, a run, a diagnostic, a home
                or a recording holds the scope (a recording's frames carry the
                pixel size of the objective it started with).
            AxisStateUnknownError: An axis of the scope does not know its
                position, the turret or another.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer. Nothing was
                driven.
            PositionOutOfRangeError: The slot is not a whole number 1 to 4.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take a command; or the Z park, the turret move or the Z restore
                did not arrive and its axis is UNKNOWN, the motion monitor's
                ``'stalled'``, ``'board_lost'``,
                ``'position_unread_after_move'``, ``'status_unread'`` or
                ``'monitor_ended_mid_move'``, or ``'faulted'``. The slot is
                unknown afterwards, whichever of the three it was.
            MoveStoppedError: ``'stopped'``, a stop ended one of the three;
                ``'lid_open_mid_move'``, the lid was opened while it moved.
                The slot is unknown afterwards, and Z stays where the stop
                left it, parked or part way back: the focus height is lost,
                and the next change puts Z back where this one left it.
            MoveSupersededError: ``'superseded'``, another move or a home
                took the axis of one of the three first. The slot is unknown
                afterwards.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread; nothing was started. ``'wait_on_motion_monitor'``,
                called in a position or turret listener on the motion monitor's
                thread.
        """
        refuse_waiting_on_this_thread('move_turret')
        return self._dispatch_motion(
            self._move_turret_impl,
            'move_turret',
            args=(slot,),
            kwargs={'member': 'move_turret', 'restore_z': restore_z},
            timeout_s=None,
            falsifies_recording=True,
        )

    @api(stop='Operation.stop', admitted_by=(Admission.LANE_SUBMIT,))
    def start_move_turret(self, slot: int, *, restore_z: bool = True) -> Operation[None]:
        """Start the turret change ``move_turret`` makes; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        For a caller that must not block for the three moves of a turret
        change -- a button. The change is refused, or put on the motion lane,
        before this returns. The operation is done once the change has ended,
        with what ``move_turret`` would have returned or raised; its
        ``stop()`` ends the change, the moves of it still to come included,
        and nothing asked for beside it. One still waiting its turn moves
        nothing, keeps its slot, and the board is sent nothing; one that
        drives is sent the board's STOP, which halts every axis. It is no
        press of Stop: unlike ``stop_motion`` it does not end the live run.

        Args:
            slot: The turret slot, 1 to 4.
            restore_z: As for ``move_turret``.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller or no turret; or
                ``'scope_held'``, a run, a diagnostic, a home
                or a recording holds the scope. Nothing was driven.
            PositionOutOfRangeError: The slot is not a whole number 1 to 4.
                Nothing was driven.
            AxisStateUnknownError: ``'position_unknown'``, an axis of the scope
                does not know its position, the turret or another; the
                operation raises it, never the call.
            MoveFaultError: ``'driver_fault'``, ``'driver_failed'``,
                ``'stalled'``, ``'board_lost'``,
                ``'position_unread_after_move'``, ``'status_unread'``,
                ``'monitor_ended_mid_move'`` or ``'faulted'``, as
                ``move_turret``; the operation raises it, never the call.
            MoveStoppedError: ``'stopped'`` or ``'lid_open_mid_move'``, as
                ``move_turret``; the operation raises it, never the call.
            MoveSupersededError: ``'superseded'``, as ``move_turret``; the
                operation raises it, never the call.
        """
        # Asked here, before the lane holds it, so a request no change can
        # meet is refused to its caller rather than ending its operation.
        self.refuse_absent('start_move_turret', 'T')
        refuse_unless_turret_slot(slot)
        begun = _Begun(self)

        # The lane names a task by its action and reads its slow-task budget
        # from it, so the body carries both from the change.
        @functools.wraps(self._move_turret_impl)
        def body() -> None:
            with begun.driving():
                self._move_turret_impl(slot, member='move_turret', restore_z=restore_z)

        waiter: concurrent.futures.Future[None] = concurrent.futures.Future()
        # Marked running before the lane holds it, so only the lane settles it.
        waiter.set_running_or_notify_cancel()
        self._scope._lane_for(Board.MOTOR).submit(
            IOTask(action=body, falsifies_recording=True), 'move_turret', waiter=waiter
        )
        return Operation.following(waiter, stop=begun.stop)

    @api(in_process=True)
    def wait_until_finished_moving(self, timeout_s: float = 120.0) -> None:
        """Block until every axis moving now has stopped; raise if one did not stop well.

        For motion the caller did not start, or started without keeping its
        operation. A move the caller started is judged by its operation's
        ``result()``, which also knows when a stop or a later move ended it;
        this wait judges only whether each axis stopped with a known
        position. An axis a stop halted is IDLE where it stopped, so after a
        stop this returns.

        The axes it waits for are those MOVING or HOMING when it is called.
        An axis that was not moving is not this wait's business -- one that
        was never homed among them -- so a scope with unhomed X and Y can
        still wait on its Z. Waits on the per-axis arrival events the motion
        monitor sets; no serial I/O from the calling thread.

        Args:
            timeout_s: Maximum seconds to wait for all of them (default 120s).

        Raises:
            MoveFaultError: An axis it waited for ended UNKNOWN (the
                monitor's own object when it gave the axis up: ``'stalled'``,
                ``'board_lost'``, ``'position_unread_after_move'``,
                ``'status_unread'`` or ``'monitor_ended_mid_move'``;
                else ``'faulted'``).
            MoveStoppedError: An axis it waited for ended UNKNOWN after a
                STOP ended its move, as the close's does: ``'stopped'``.
            MoveSupersededError: ``'superseded'``, an axis it waited for
                ended UNKNOWN and its last move had been taken by another
                move or a home.
            MoveWaitExpiredError: ``'still_moving'``, a ``TimeoutError``: an
                axis was still moving when ``timeout_s`` ran out; its state
                is left to its own move.
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``,
                ``timeout_s`` is not a wait from 0 to 30 days: a NaN deadline
                would end the wait at once, and one longer than the host can
                hold would raise out of it.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, which a wait of up to ``timeout_s`` would freeze.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread.
        """
        refuse_waiting_on_this_thread('wait_until_finished_moving')
        refuse_unless_wait_s(timeout_s, 'timeout_s')
        with self._axis_state_lock:
            moving = [
                ax
                for ax, state in self._axis_state.items()
                if state in (AxisState.MOVING, AxisState.HOMING)
            ]
        deadline = time.monotonic() + timeout_s
        for ax in moving:
            if not self._wait_for_axis_to_stop(ax, max(0.0, deadline - time.monotonic())):
                raise MoveWaitExpiredError(ax, 'still_moving')
        for ax in moving:
            with self._axis_state_lock:
                unknown = self._axis_state.get(ax) == AxisState.UNKNOWN
                move = self._current_move.get(ax)
            ended = move.error() if move is not None else None
            if unknown:
                # A move that arrived before the axis was found UNKNOWN, or
                # none (a home's), still did not stop with a known position.
                raise ended if ended is not None else MoveFaultError(ax, 'faulted')

    def _set_axis_state(
        self,
        axis: str,
        state: str,
        *,
        verdict_for: _Move | None = None,
        armed_only: bool = False,
        move: _Move | None = None,
        fault: MoveFaultError | None = None,
        stop_generation: int | None = None,
        moving_seen_ns: int | None = None,
    ) -> bool:
        """Set the state of an axis: the one writer of it.

        The state, the axis's current move, and the arrival event (cleared
        for MOVING and HOMING, set for IDLE and UNKNOWN so waiters unblock)
        are written in one hold of ``_axis_state_lock``, so a verdict can
        never land between a state and its event. Fires position listeners
        after every write.

        A verdict -- the monitor's IDLE or its stall, the waiter's timed-out
        UNKNOWN -- passes ``verdict_for``, the move it judges: the write
        happens only if the axis is still MOVING with that move and, with
        ``armed_only``, that move is armed. Otherwise the axis has moved on
        (a later move or a home owns it, or a drive is in flight) and
        nothing is written. An IDLE verdict is refused, too, for a move
        whose final target is still pending (``_Move.pending``): the reached
        bit it read was the backlash leg's, which is no arrival.

        The axis's current move is settled in the same hold as the write
        that ends it (see ``_Move``), so no exit from MOVING leaves it open:
        IDLE settles it arrived, or 'stopped' when ``stop_generation`` -- the
        generation the monitor read once the board said reached -- is not
        the one the move began under; UNKNOWN settles it with ``fault``, or
        with none 'stopped' when a STOP was taken since the move began, else
        'faulted'; MOVING or HOMING settles it 'superseded', or 'stopped'
        when a STOP was taken since the move began. MOVING is
        written only with the new ``move`` (``_begin_move``), which becomes
        the current one; HOMING leaves none. The settled move's operation is
        done after the hold is released and the listeners are told
        (``_Move.publish``).

        An IDLE or UNKNOWN write stamps the axis's change in force
        (``FrameValidity.motion_settled``) with ``moving_seen_ns``, when the
        monitor's last read that found the axis still moving began; None
        from every writer that read no such thing. While a command is open
        the stamp waits for its close, which is given the latest such read.

        Returns:
            bool: Whether the write happened. False for an axis that is not
            present on this hardware: per-axis dicts are sized to
            detect_present_axes() at init, so hardcoded callers like the
            turret-home path (T) automatically degrade to no-ops on scopes
            that lack those axes.
        """
        if (state == AxisState.MOVING) != (move is not None):
            raise ValueError('MOVING is written with its new move, and only MOVING (_begin_move)')
        if axis not in self._arrival_events:
            return False
        with self._axis_state_lock:
            old_state = self._axis_state.get(axis, AxisState.UNKNOWN)
            if verdict_for is not None and (
                old_state != AxisState.MOVING
                or self._current_move.get(axis) is not verdict_for
                or (armed_only and not verdict_for.armed)
                or (state == AxisState.IDLE and verdict_for.pending is not None)
            ):
                return False
            current = self._current_move.get(axis)
            # Read before the replaced move is settled, which ends its answer.
            # A move begun before a STOP the board has since taken is not
            # going where it was: the STOP left the stage short of it.
            if (
                move is not None
                and current is not None
                and current.stop_generation == self._stop_generation
            ):
                move.standing = self._commanded_target(old_state, current)
            ended = None
            if old_state == AxisState.MOVING and current is not None:
                if state == AxisState.IDLE:
                    stopped = stop_generation is not None and (
                        stop_generation != current.stop_generation
                    )
                    settled = current.settle(
                        self._stop_reason(current.stop_generation) if stopped else 'arrived'
                    )
                elif (
                    state == AxisState.UNKNOWN
                    and fault is None
                    and (self._stop_generation != current.stop_generation)
                ):
                    # An UNKNOWN with no fault of its own after a STOP, as the
                    # close writes after its STOP: the STOP ended the move.
                    settled = current.settle(self._stop_reason(current.stop_generation))
                elif state == AxisState.UNKNOWN:
                    settled = current.settle('faulted', fault or MoveFaultError(axis, 'faulted'))
                else:
                    # A STOP the board took before this write halted the
                    # move, though the monitor has not yet seen it at rest.
                    stopped = self._stop_generation != current.stop_generation
                    settled = current.settle(
                        self._stop_reason(current.stop_generation) if stopped else 'superseded'
                    )
                if settled:
                    ended = current
            self._axis_state[axis] = state
            # One place for every route that loses the turret -- a fault, a
            # failed home, a stall, a lost board: a turret whose position is
            # unknown is in no known slot.
            if axis == 'T' and state == AxisState.UNKNOWN:
                self._last_turret_position = None
            if state in (AxisState.MOVING, AxisState.HOMING):
                self._current_move[axis] = move
                # Clear arrival event -- axis is now in motion
                self._arrival_events[axis].clear()
            elif state in (AxisState.IDLE, AxisState.UNKNOWN):
                # Signal arrival -- unblocks any wait_for_axis() callers. IDLE
                # (arrived) and UNKNOWN (no longer moving, position
                # indeterminate -- e.g. a failed home or a disconnect
                # mid-move) are both terminal not-in-motion states; a waiter
                # must unblock rather than hang on a cleared event until the
                # 120s motion timeout.
                self._arrival_events[axis].set()
                # Taken in the hold, so it is the moment the settle check
                # began to see this state, not when the stamp lands.
                settled_ns = host_clock.steady_ns()
        # The ended move's operation is the only thing that ends its waiters,
        # so it settles on every exit from here.
        try:
            if profile_trace.ENABLE_PROFILE_TRACE and old_state != state:
                profile_trace.trace(
                    'motion_trace.csv',
                    'ts_ms,duration_ms,event,axis,detail',
                    [int(time.time() * 1000), 0, 'transition', axis, f'{old_state}->{state}'],
                    recording_id=profile_trace.NO_RECORDING,
                )

            # A move wakes the monitor where it is armed (_publish_drive):
            # until then its axis has nothing to read.
            if state == AxisState.HOMING:
                self._motion_wake.set()
            elif state != AxisState.MOVING:
                # Inside a command this arrival stamps nothing; its close
                # does, and needs the read.
                if moving_seen_ns is not None:
                    with self._commands_lock:
                        if self._commands_open and (
                            self._command_moving_seen_ns is None
                            or moving_seen_ns > self._command_moving_seen_ns
                        ):
                            self._command_moving_seen_ns = moving_seen_ns
                self._scope._frame_validity.motion_settled(
                    self._AXIS_VALIDITY_SOURCE.get(axis, FrameValiditySource.XY_MOVE),
                    settled_ns,
                    moving_seen_ns=moving_seen_ns,
                )

            self._fire_position_listeners(axis)
        finally:
            if ended is not None:
                ended.publish()
        return True

    def _arrived_move(self, axis: str) -> _Move | None:
        """``axis``'s current move while the axis is IDLE where it arrived, else None.

        The open-loop board holds the target its arrived move wrote, so
        until a STOP, a home, a fault or another move ends the arrival, the
        move's target is where the axis is.
        """
        with self._axis_state_lock:
            move = self._current_move.get(axis)
            if (
                self._axis_state.get(axis) == AxisState.IDLE
                and move is not None
                and move.outcome == 'arrived'
                and move.target is not None
            ):
                return move
        return None

    def _backlash_leg(
        self,
        axis: str,
        position: float,
        approach_from_below: bool,
        member: str,
        arrived_at: float | None,
    ) -> float | None:
        """Where a move's backlash leg goes, or None when it has none.

        On a board with a backlash, a Z move down to a target clear of the
        bottom first drives to the backlash below it, so the backlash is always taken the same way.
        Whether the leg can fire at all is config, so Z's position is read
        only when it can: from ``arrived_at``, the target of the move Z is
        IDLE where it arrived (``_arrived_move``), else from the board.
        Decided before the move disarms the axis: a refusal here leaves the
        axis as it was. "Down" is compared in microsteps, through the
        drive's own conversion of the target, so a target that rounds to
        the microstep Z holds takes no leg: the position read back in um
        lands a few nm either side of the float asked for.

        A board that stopped answering is not found here when the
        position comes from the arrival or no leg can fire; the move's
        target write meets it instead (``MoveFaultError``).

        Raises:
            HardwareCommandRefusedError: ``'position_unread'``, the leg
                can fire, no arrival tells where Z is, and the board did
                not report Z, so whether to approach from below is not
                known; nothing was driven.
        """
        if not (approach_from_below and axis == 'Z'):
            return None
        backlash = self._driver.backlash_um()
        # A board with no backlash, or a target within it of the bottom,
        # has no approach leg.
        if backlash <= 0 or position <= backlash + 50:
            return None
        if arrived_at is not None:
            current_steps = self._driver.position_to_steps('Z', arrived_at)
        else:
            try:
                current_steps = self._driver.current_pos_steps('Z')
            except HardwareError as e:
                raise self._position_unread(member) from e
        if current_steps > self._driver.position_to_steps('Z', position):
            return position - backlash
        return None

    def _finish_leg(self, axis: str, move: _Move) -> None:
        """Drive ``move`` from its arrived backlash leg to its final target: the monitor's write.

        The leg is the move's first target; the start wrote it and returned,
        and the monitor, finding the leg's reached bit, sends the final
        target here, so the approach from below is made without anyone
        waiting on the leg. Written under ``_stop_lock``, as every target
        write is (``_write_unless_stopped``), and only while ``move`` still
        has its final target pending, read in that hold: a STOP, another
        move or a home that took the axis has cleared it, and nothing is
        written. A move another session took control of meanwhile still
        finishes: its approach was admitted with the move, as a ramp the
        board was already sent runs on.

        A board that does not take the write ends the move here, given up
        with ``_drive_failure``'s reason for ``move`` alone,
        outside ``_stop_lock``, which a stall's halt takes.
        """
        failed = None
        with self._stop_lock:
            with self._axis_state_lock:
                final = move.pending if self._current_move.get(axis) is move else None
            if final is None:
                return
            try:
                self._driver.move_abs_pos(axis, final)
            except HardwareError as e:
                failed = e
            else:
                with self._axis_state_lock:
                    move.target = final
                    move.pending = None
        if failed is not None:
            self._give_axis_up(
                axis,
                self._drive_failure(failed),
                verdict_for=move,
                cause=failed,
            )

    def _write_unless_stopped(self, axis: str, position: float, stop_generation: int) -> bool:
        """Write ``axis``'s target unless a stop landed since the move read ``stop_generation``.

        Under the lock ``stop_motion`` holds across its exchange, so a STOP
        lands wholly before this write, which is then withheld, or wholly
        after it, and stops it. Without the lock a STOP between the check
        and the write moved the stage after the stop. The generation is
        compared directly: ``_stopped_since`` takes the same lock, which is
        not reentrant.

        Returns:
            bool: Whether the target was written.
        """
        with self._stop_lock:
            if self._stop_generation != stop_generation:
                return False
            self._driver.move_abs_pos(axis, position)
            return True

    def _begin_move(self, axis: str, stop_generation: int) -> _Move:
        """Set ``axis`` MOVING with a new move: the one way an axis goes MOVING.

        Args:
            axis: The axis to drive.
            stop_generation: ``_stop_generation`` as the move's body read it
                before driving.

        Returns:
            The new move's record, settled when the move ends.
        """
        move = _Move(axis, stop_generation, lambda: self._stop_move(move))
        self._set_axis_state(axis, AxisState.MOVING, move=move)
        return move

    def _stop_move(self, move: _Move) -> None:
        """A started move's stop: ``stop_motion`` while ``move`` still has its axis, else nothing.

        A move that has ended -- arrived, stopped, or its axis taken by a
        later move or a home -- may still be telling its listeners before
        its operation is done; a stop asked of it then must not halt the
        motion that took its axis.
        """

        def live() -> bool:
            with self._axis_state_lock:
                return self._current_move.get(move.axis) is move and move.outcome is None

        self._stop_motion_while(live)

    @contextlib.contextmanager
    def starting_together(self) -> Iterator[list[Operation]]:
        """Start several moves as one request: a raise inside stops the ones started, then goes on.

        The starter appends each operation as it starts and, on a clean
        exit, joins them (``Operation.all_of``). A raise inside the block
        is handed back with the stage stopped, never while a move the
        request started still travels with nothing to stop or wait on:
        one STOP of the scope's own (``halt``'s kind, withholding nothing
        asked before it), sent while one of them is still under way, then a
        wait for every one to settle. Nested blocks send one STOP between
        them: the inner block's moves have settled by the time the outer
        one asks.

        Nothing is sent, and the raise goes on as it is, when another
        activity holds the scope (its holder owns the stage), or when no
        STOP can be sent: no motor controller, or a home driving on a board
        that cannot stop one.

        A consult seam for the Session's starters, not part of the L2 API.

        Raises:
            MotorStopFailedError: the board did not take the STOP, or a
                started move had not settled ``_STARTED_STOP_SETTLE_S``
                after it; raised while the request's own raise is being
                handled, so that raise is its ``__context__``.
            Otherwise the block's own raise.
        """
        started: list[Operation] = []
        try:
            yield started
        except BaseException:
            self._stop_what_was_started(tuple(started))
            raise

    def _stop_what_was_started(self, started: tuple[Operation, ...]) -> None:
        """``starting_together``'s stop and wait, for a request that raised with ``started`` begun."""

        # An operation not yet done is still under way, or still telling its
        # listeners that it ended; the STOP is board-wide either way.
        def live() -> bool:
            return any(not op.done() for op in started)

        if not live():
            return
        claim = self._scope._activity_claim
        if claim is not None and claim.holder is not None and not acts_for_the_holder(claim):
            return
        if self._controller_refusal('stop_motion') is not None or self._unstoppable_homes_driving:
            return
        self._stop_motion_while(live)
        _, unsettled = concurrent.futures.wait(started, timeout=self._STARTED_STOP_SETTLE_S)
        if unsettled:
            raise MotorStopFailedError()

    def _send_drive(self, axis: str, stop_generation: int, send, member: str) -> tuple[_Move, bool]:
        """Set ``axis`` MOVING and disarmed, then send its drive.

        The one way a move body reaches the driver. The move is motion from
        its first target write, so every reader -- the waits, the state,
        the positions, frame validity -- sees it from here, a Z backlash
        leg included. ``send`` writes the move's first target: the final
        one, or the leg's, whose arrival the monitor answers with the final
        write (``_finish_leg``). Until ``_publish_drive`` arms the axis, the
        board's reached bit is the previous target's, and the monitor does
        not read the axis. A raise makes the axis UNKNOWN
        (``_fail_drive``), or, for the interlock's refusal before anything
        moved, gives the axis back the state it had
        (``_refuse_for_interlock``), so no exit ends MOVING and disarmed.

        Returns:
            The move's record, and what ``send`` returned: whether the
            target was written.

        Raises:
            HardwareCommandRefusedError: the stage's interlock refused the
                drive before anything moved; see ``_refuse_for_interlock``.
                ``'monitor_ended'``: the motion monitor has ended, so
                nothing would judge the move; nothing was sent.
            MoveFaultError: the drive raised a hardware fault; see
                ``_fail_drive``. Our own defect leaves as itself, the axis
                UNKNOWN all the same.
        """
        self._refuse_if_monitor_ended(member)
        state_before = self._axis_states((axis,))[axis]
        move = self._begin_move(axis, stop_generation)
        try:
            self._scope._frame_validity.invalidate(
                self._AXIS_VALIDITY_SOURCE.get(axis, FrameValiditySource.XY_MOVE), began_ns=None
            )
            return move, send()
        except MotionInterlockError as e:
            self._refuse_for_interlock(axis, move, state_before, e, member)
        except HardwareError as e:
            self._fail_drive(axis, move, e)
        except Exception:
            self._set_axis_state(axis, AxisState.UNKNOWN)
            raise

    def _publish_drive(
        self, axis: str, written: bool, target_pos: float | None, *, after_leg: bool
    ) -> None:
        """Publish a sent drive's target, then arm ``axis`` and wake the monitor: its verdicts may land.

        The target is the move's own (``_Move.target``), so it stays the
        move's after the move ends; it is written in the hold that arms the
        axis, so no arrival can land before it. A withheld target is
        published nowhere -- the stage is where the stop left it -- but the
        axis is armed all the same, so the monitor judges it there. An axis
        given up while its drive was sent (a lost board) is left as it is:
        neither target nor arming belongs to it.

        With ``after_leg``, the drive sent was the backlash leg, and
        ``target_pos`` is the final target still to write: it is recorded
        as pending (``_Move.pending``) for the monitor to write once the leg
        arrives, unless a STOP landed since the move began. The STOP moves
        the generation before it clears pending targets in this lock, so a
        publish after it sees the new generation and records none, and one
        before it is cleared by it.
        """
        with self._axis_state_lock:
            move = self._current_move.get(axis)
            if self._axis_state.get(axis) != AxisState.MOVING or move is None:
                return
            if written and not after_leg:
                move.target = target_pos
            elif written and self._stop_generation == move.stop_generation:
                move.pending = target_pos
            move.armed = True
        self._motion_wake.set()

    def _give_axis_up(
        self,
        axis: str,
        reason: str,
        *,
        verdict_for: _Move | None = None,
        cause: Exception | None = None,
    ) -> bool:
        """The monitor gives a moving axis up: one fault, reported, then UNKNOWN.

        The fault is reported before the UNKNOWN write that settles the
        move with it, because that write is what wakes a waiter: the waiter
        then raises the object already reported, and the reporter shows an
        object once. Nobody waits on a jog, so the monitor's report is
        its only popup; for a waited move, a report the reporter suppressed
        (an unattended run, the dedup window) leaves it for the waiter's
        caller to show.

        A stall passes ``verdict_for``, the move whose clock ran out: the
        report and the write each happen only while the axis is still that
        move's armed MOVING one. A lost board passes none: a
        lost board is lost whichever move holds the axis. A failed final
        write after a backlash leg (``_finish_leg``) passes its move, and the
        driver's error as ``cause``, chained to the fault.

        Returns:
            bool: Whether the axis was given up.
        """
        fault = MoveFaultError(axis, reason)
        fault.__cause__ = cause
        with self._axis_state_lock:
            if verdict_for is not None and (
                self._axis_state.get(axis) != AxisState.MOVING
                or self._current_move.get(axis) is not verdict_for
                or not verdict_for.armed
            ):
                return False
        if reason == 'stalled':
            # The board is still driving the axis at whatever holds it. The
            # halt is the scope's own STOP, which refuses nothing -- the
            # public stop_motion is refused while a home drives, and a stall
            # inside a turret home's Z park must still be halted -- and is
            # not a person's Stop, so a home it ends ends in its fault.
            try:
                self._stop()
            except MotorStopFailedError as halt_failed:
                notifications.report_outcome(halt_failed, solicited=False, category='Motion')
        notifications.report_outcome(fault, solicited=False, category='Motion')
        return self._set_axis_state(
            axis,
            AxisState.UNKNOWN,
            verdict_for=verdict_for,
            armed_only=verdict_for is not None,
            fault=fault,
        )

    def _motion_monitor_loop(self):
        """Background thread: judges every move, and ends leaving none unjudged.

        The loop ends only at the scope's close. Should it end any other
        way -- a defect in its own code -- every axis it was watching is
        given up, ``'monitor_ended_mid_move'``, before the thread exits with what
        ended it, and every later drive is refused: an axis left MOVING
        with no monitor would hold every waiter, run and sweep forever.
        """
        this_thread_is_the_motion_monitor()
        try:
            self._judge_moves()
        finally:
            if not self._motion_monitor_stop.is_set():
                self._monitor_ended = True
                with self._axis_state_lock:
                    moving = [ax for ax, st in self._axis_state.items() if st == AxisState.MOVING]
                for ax in moving:
                    self._give_axis_up(ax, 'monitor_ended_mid_move')

    def _judge_moves(self):
        """Poll firmware for axis arrival, ``_MOTION_POLL_INTERVAL`` apart.

        Sleeps on ``_motion_wake`` when no move is armed. Wakes when a move
        is armed (``_publish_drive``), and between polls waits on the same
        wake, so a move armed then is polled at once. Polls
        ``_read_target_status()`` per armed MOVING axis -- the board's
        answer, refused by nothing, so it reads through the close until
        ``_disconnect`` stops it -- and transitions them to IDLE on
        arrival. An axis MOVING and not yet armed is not read: its target
        write is in flight, so the board's reached bit is the previous
        target's, and a read then waited behind the write and was thrown
        away, costing the move a poll. This is the
        single place where firmware target-status queries happen during
        normal operation -- all other code reads the in-memory axis state.

        A poll is two exchanges per moving axis, so its rate is the
        board's, not the interval's: about 7 polls a second with X and Y
        moving on an LS850T over Windows (2026-10-14). Its listeners are
        told once every moving axis is read, so a reader of
        ``axis_positions`` told of one axis finds the others from the same
        poll; told as each axis was read, the stage drew X's new position
        beside Y's from the poll before, and a diagonal move crossed the
        plate in steps.
        """
        while not self._motion_monitor_stop.is_set():
            # Sleep until something starts moving (or shutdown)
            self._motion_wake.wait()
            if self._motion_monitor_stop.is_set():
                break

            # Poll moving axes until all arrive
            while not self._motion_monitor_stop.is_set():
                with self._axis_state_lock:
                    moving = [ax for ax, st in self._axis_state.items() if st == AxisState.MOVING]
                    moving_axes = [ax for ax in moving if self._current_move[ax].armed]
                    # Cleared in the hold that lists the armed axes: a move
                    # is armed in this lock and sets the wake after it, so a
                    # move armed once the lock is let go wakes the wait
                    # below. Cleared after the lock, that move's wake was
                    # erased and it waited out the interval, or, with no
                    # axis armed here, was never judged.
                    self._motion_wake.clear()

                # A stall clock left over from a finished move would fault
                # the axis's NEXT move at whatever time the old entry says,
                # so the clock tracks only axes moving RIGHT NOW.
                for ax in list(self._moving_since):
                    if ax not in moving:
                        self._moving_since.pop(ax, None)
                for ax in list(self._moving_seen_ns):
                    if ax not in moving:
                        self._moving_seen_ns.pop(ax, None)

                if not moving_axes:
                    # Every axis arrived, or a move is still being armed,
                    # which wakes the sleep
                    break

                # Query firmware for each MOVING axis
                read_this_poll = []
                with profile_trace.timer(
                    'motion_trace.csv',
                    'ts_ms,duration_ms,event,axis,detail',
                    lambda ma=moving_axes: ['poll', ','.join(ma), ''],
                ):
                    for ax in moving_axes:
                        if self._motion_monitor_stop.is_set():
                            break
                        if not self._driver.is_connected():
                            # A board that vanishes mid-move would otherwise
                            # leave the axis MOVING forever -- is_any_axis_moving() never
                            # clears, so autofocus and the protocol runner wedge
                            # silently. Bound the disconnect: after a short
                            # deadline, fault the axis to a terminal state
                            # (UNKNOWN fires the arrival event so waiters and
                            # is_any_axis_moving() unblock) and notify the user once.
                            first = self._disconnect_since.setdefault(ax, time.monotonic())
                            if time.monotonic() - first > self._DISCONNECT_FAULT_S:
                                self._disconnect_since.pop(ax, None)
                                self._give_axis_up(ax, 'board_lost')
                            continue
                        # Reconnected (or never lost) before the deadline.
                        self._disconnect_since.pop(ax, None)
                        # Note the move being judged before asking the board:
                        # the verdict is written only if the axis is still
                        # that move's when the answer comes back.
                        with self._axis_state_lock:
                            noted = self._current_move.get(ax)
                            armed = noted is not None and noted.armed
                            in_leg = armed and noted.pending is not None
                        # The arrival check: firmware-authoritative via the
                        # position_reached (STATUS_R bit 22) signal. The motor
                        # owns this -- it knows when XACTUAL == XTARGET at the
                        # microstep level, including final-step settling and
                        # the firmware Zstop logic. Asked BEFORE the position
                        # read below, so the position kept on arrival was read
                        # after the exchange that saw it: where the axis
                        # stopped, not where it was one exchange earlier.
                        # None while the board has not said: a failed read
                        # is neither an arrival nor a stall, so the move's
                        # clock runs on and, at the bound, the move is
                        # given up as unread.
                        arrived: bool | None = None
                        read_began_ns = host_clock.steady_ns()
                        try:
                            arrived = self._read_target_status(ax)
                            if arrived is False:
                                self._moving_seen_ns[ax] = read_began_ns
                        except HardwareError as e:
                            if self._status_unread_warned.get(ax) is not noted:
                                self._status_unread_warned[ax] = noted
                                _api_log.warning(
                                    f'motion monitor: {ax} arrival read failed ({e}); '
                                    f'retrying until the stall window'
                                )
                        # A move in its backlash leg that reads reached has
                        # reached the leg's point: the final target is
                        # written now, and the bit, the leg's, is no
                        # arrival, so this poll judges nothing.
                        if arrived and in_leg:
                            self._finish_leg(ax, noted)
                            arrived = False
                        # A STOP sets target = actual, so the board then
                        # reports reached wherever the axis halted: a reached
                        # bit is a stop, not an arrival, when a STOP was taken
                        # since the move began. Read under the lock the STOP
                        # holds until its generation moves, so a STOP that
                        # made this bit is counted.
                        if arrived:
                            with self._stop_lock:
                                stop_generation = self._stop_generation
                        # Read the motor's actual position into the cache so
                        # get_current_position (and the crosshair, through the
                        # position listener) tracks the motor instead of a
                        # prediction: a ramp-model predictor ran 5-10x ahead
                        # of the motor. On arrival the
                        # cache holds this read -- the actual motor position,
                        # which may differ from the commanded target by up to
                        # ~1 microstep (X/Y ~0.078 um, Z ~0.025 um) of
                        # quantization -- so it stays honest about where the
                        # motor physically is.
                        # The watch is the move's own, started when the
                        # monitor first sees it armed; the reading it is fed
                        # is the microstep count, since the turret's position
                        # is its slot number and holds still for most of a
                        # turn.
                        watched = None
                        if armed:
                            watched = self._moving_since.get(ax)
                            if watched is None or watched[0] is not noted:
                                watched = (noted, StallWatch(self._MOVE_STALL_WINDOW_S))
                                watched[1].stalled(_NOT_YET_READ, time.monotonic())
                                self._moving_since[ax] = watched
                        try:
                            steps = self._driver.current_pos_steps(ax)
                            actual = self._driver.steps_to_position(ax, steps)
                            with self._pos_cache_lock:
                                self._pos_cache[ax] = float(actual)
                            read = True
                            if watched is not None:
                                watched[1].stalled(steps, time.monotonic())
                        except HardwareError as e:
                            if self._unread_warned.get(ax) is not noted:
                                self._unread_warned[ax] = noted
                                _api_log.warning(
                                    f'motion monitor: {ax} position read failed ({e}); '
                                    f'retrying until the stall window'
                                )
                            read = False
                        # An arrival is written only with the position read
                        # after it: IDLE with an unread cache was an axis
                        # "known" at a number nobody read.
                        if (
                            arrived
                            and read
                            and armed
                            and self._set_axis_state(
                                ax,
                                AxisState.IDLE,
                                verdict_for=noted,
                                armed_only=True,
                                stop_generation=stop_generation,
                                moving_seen_ns=self._moving_seen_ns.pop(ax, None),
                            )
                        ):
                            # Its clock goes with it: a back-to-back move
                            # landing within one poll interval starts its own.
                            self._moving_since.pop(ax, None)
                            continue
                        # Still moving per firmware. A connected axis whose
                        # reading has held one value for the stall window
                        # is stalled: position_reached will never fire, so
                        # nothing else can ever clear it. Halt it, fault it
                        # to UNKNOWN (terminal; fires the arrival event so
                        # waiters and state-readers unblock, and the
                        # settle-check treats UNKNOWN as settled) and tell
                        # the user once -- the same shape as the disconnect
                        # fault. The verdict lives HERE, after the arrival
                        # check, so an arriving report always wins over the
                        # stall. An axis the board says arrived but whose
                        # position it will not report, or whose arrival it
                        # will not report, feeds the watch nothing, and is
                        # given up as that, not as a stall.
                        if (
                            watched is not None
                            and not (arrived and read)
                            and watched[1].quiet_for_s(time.monotonic())
                            >= self._MOVE_STALL_WINDOW_S
                        ):
                            self._moving_since.pop(ax, None)
                            reason = (
                                'status_unread'
                                if arrived is None
                                else 'position_unread_after_move'
                                if arrived
                                else 'stalled'
                            )
                            if self._give_axis_up(ax, reason, verdict_for=noted):
                                continue
                        # No verdict this poll (still moving, a drive in
                        # flight, or the reached bit was another move's):
                        # propagate the refreshed cache value to UI listeners.
                        read_this_poll.append(ax)

                for ax in read_this_poll:
                    self._fire_position_listeners(ax)
                self._motion_wake.wait(self._MOTION_POLL_INTERVAL)
