# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""
ScopeSession -- GUI-independent state container for a microscope session.

Holds the shared state of a session, never a module-level global.  LumaViewPro, the REST API, and standalone scripts
can each create (or share) a ScopeSession instance and pass it to the
functions in config_helpers and Lumascope's executor-backed command API.

Usage
-----
    from _lumascope.modules.scope_session import ScopeSession

    session = ScopeSession.create(settings=settings, installation_path=installation_path)
    # or, with no GUI, from the user's configuration on disk:
    session = ScopeSession.create(
        ScopeSession.load_user_settings(installation_path),
        installation_path=installation_path,
        simulate=True,
    )
"""

import concurrent.futures
import contextlib
import copy
import dataclasses
import datetime
import enum
import functools
import os
import pathlib
import stat
import threading
import time
import types
import typing
import warnings
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np

import _lumascope.modules.settings_init as settings_init
from _lumascope.drivers.exceptions import BoardBootloaderError, HardwareError
from _lumascope.drivers.simulated_camera import SimulatedStall
from _lumascope.lvp_logger import logger
from _lumascope.modules import (
    common_utils,
    host_network,
    host_resources,
    image_utils,
    ui_queue,
    live_work,
    path_utils,
    settings_paths,
    wall_time,
    windows_update,
)
from _lumascope.modules.channel_record import (
    ChannelSliders,
    offered_or_off,
    refuse_unknown_channel,
)
from _lumascope.modules.composition import COMPOSED_BY_CREATE, refuse_unless_composed
from _lumascope.modules.activity_claim import (
    SCOPE_HOLDING_KINDS,
    ActivityClaim,
    ActivityHolder,
    ControlSession,
    ControlTaken,
    HeldClaim,
    a_guarded_write,
    acting,
    command_refused,
    control_refused,
    current_taking,
    guarded_write,
    the_holder_named,
)
from _lumascope.modules.caller import Caller
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    ClaimStillLentError,
    CameraDriverRepairedNotice,
    CameraDriverRepairFailedError,
    CameraDriverRepairRefusedError,
    CatalogNameRefusedError,
    ConfigError,
    ConfigurationDefectError,
    ControlSessionRefusedError,
    DiagnosticRefusedError,
    FileWriterNotStuckError,
    FileWriterReplacedError,
    FirmwareUpdateRefusedError,
    HARDWARE_STATE_REASONS,
    HardwareCommandRefusedError,
    HomingFailedError,
    LiveFolderFileNotWrittenError,
    PathRefusedError,
    MissingPart,
    MoveStoppedError,
    ObjectiveUnknownError,
    ProtocolControlsNotOfferedNotice,
    ProtocolNotLoadedError,
    ProtocolRunRefusedError,
    RemedyName,
    ScopeDisconnectFailedError,
    ScopeModelDeferredNotice,
    SessionClosingError,
    SettingRefusedError,
    SimulatorTierFallbackNotice,
    SettingsFileNotWrittenError,
    SettingsNotSavedNotice,
    TRY_AGAIN,
    UiDispatcherNotSetError,
    ValueClampedNotice,
)
from _lumascope.modules.host_resources import DrawingGpu, HostReading
from _lumascope.modules.image_mode import (
    DepthAdvisories,
    depth_truncation_warning_active,
    jpg_depth_warning_active,
)
from _lumascope.modules.scope_parts import Board, Part
from _lumascope.modules.ui_queue import UiDispatcher
from _lumascope.modules.keep_awake import KeepAwake
from _lumascope.modules.live_work import LiveWork, SessionLifecycle, WorkItem, WorkKind
from _lumascope.modules.lumascope_api import AxisPosition, TurretStatus
from _lumascope.modules.lumascope_api.diagnostics import ORIGINAL_FIRMWARE, UsbIdentityBindings
from _lumascope.modules.lumascope_api.firmware import (
    FirmwareOffer,
    FirmwareUpdateRequest,
    UpdatableBoard,
    UpdateAtStart,
    needs_lvp,
    read_update_package,
    take_updates_at_start,
)
from _lumascope.modules.lumascope_api.imaging import SlowCameraStop
from _lumascope.modules.lumascope_api._constants import (
    SimulatorFirmware,
    SimulatorTier,
    refuse_inverted_gain_range,
    refuse_unless_turret_slot,
)
from _lumascope.modules.objectives_loader import OBJECTIVE_CONFIRMED_ON_A_TURRET
from _lumascope.modules.lumascope_api.bring_up import CONFIGURING, LOADING_PLUGINS, report_step
from _lumascope.modules.lumascope_api.illumination import (
    LedState,
    LedTransition,
    LedTransitionCtx,
    lit_other_than,
)
from _lumascope.modules.finite_number import (
    SUM_COUNT_RANGE,
    cap_stored_value,
    refuse_unless_count,
    refuse_unless_wait_s,
)
from _lumascope.modules.lumascope_api.camera import CameraAPI
from _lumascope.lib.fans import TACHOMETER_COUNT_S
from _lumascope.modules.lumascope_api.motion import FanState, MotionAPI
from _lumascope.modules.lumascope_api.frame_record import CapturedStill, SumProgress
from _lumascope.modules.lumascope_api.runtime_state import slots_holding
from _lumascope.modules.manual_capture import ManualCaptureController
from _lumascope.modules.notification_center import Notification, notifications
from _lumascope.modules.operation import Operation, refuse_waiting_on_this_thread
from _lumascope.modules.manual_recording import ManualRecordingController, sweep_recording_scratch
from _lumascope.modules.config_helpers import DisplayRates, log_environment_once
from _lumascope.modules.coord_transformations import PlateLocation
from _lumascope.modules.acquire_mode import AcquireMode
from _lumascope.modules.protocol import (
    NOT_THIS_FIELD,
    ChannelSettings,
    protocol_row_of,
)
from _lumascope.modules.axes import HomeTarget, StageAxis
from _lumascope.modules.closed_sets import refuse_unless_offered
from _lumascope.modules.video_cadence import video_sizing_fps
import _lumascope.modules.write_size as write_size
from _lumascope.modules.metrics_logger import ENGINEERING_METRICS_INTERVAL_S, MetricsLogger
from _lumascope.modules.plugins import PLUGIN_API_LEVEL, PluginRegistry, PluginsToLoad
from _lumascope.modules.python_values import python_values
from _lumascope.modules.scheduler import Scheduler, ThreadingTimerScheduler
from _lumascope.modules.settings_saver import SettingsSaver
from _lumascope.modules.sequential_io_executor import (
    IOTask,
    refuse_blocking_on_a_lane_worker,
    refuse_blocking_on_a_worker,
    slow_task_budget,
)
from _lumascope.modules.api_surface import (
    API,
    Admission,
    ExistingPath,
    FilePath,
    ProgressCallback,
    api,
    api_fields,
    host_wiring,
    mark_of,
    sets_of,
)

# How long a diagnostic's end waits for a run it lent its claim to. The
# window of one autofocus inside a characterization. Per
# PERFORMANCE_BUDGETS.md row diagnostic_exit_run_idle_wait_s.
DIAGNOSTIC_EXIT_RUN_IDLE_WAIT_S = 120.0

# How long the full support report may run before "Slow task" means
# anything: it homes, times the serial link and copies the files, which
# the report itself tells the person takes 5-10 minutes.
# Module-level because the decorator runs at class-body time. Budget row:
# support_report_slow_task_s in PERFORMANCE_BUDGETS.md.
SUPPORT_REPORT_SLOW_TASK_S = 600.0

# How long the startup motion may run before "Slow task" means anything: the
# home's declared 120 s and the turret move's 15 s, the two motions it waits
# for in turn (derived from those declarations, not measured whole).
STARTUP_MOTION_SLOW_TASK_S = 135.0

# How long after the metrics start the memory profiler's settled startup
# footprint is taken, so the camera and the display have finished their own
# start first.
COLD_START_SNAPSHOT_DELAY_S = 5.0

# A Session member that writes settings or files, admitted and counted by the
# session's claim (``guarded_write``).
_guarded_write = guarded_write(lambda session: session._activity_claim)

# The work a session counts while it runs, by its live-work kind: work that
# holds no claim for all of its length, so no claim names it.
_COUNTED_WORK = (
    live_work.WorkKind.SUPPORT_REPORT,
    live_work.WorkKind.LOGS_ZIP,
    live_work.WorkKind.PLUGIN_RUN,
    live_work.WorkKind.STARTUP,
)

# The session's work as a status names it while it is done ('Homing'), by
# its live-work kind: the holders that are not runs and the counted work. A
# run is named by its mode's ``doing``, a recording by where it has got.
# A status, where a refusal's sentence names a holder by ``the_holder_named``.
_WORK_WORDS = {
    live_work.WorkKind.HOME: 'Homing',
    live_work.WorkKind.DIAGNOSTIC: 'Running a diagnostic',
    live_work.WorkKind.SUPPORT_REPORT: 'Writing a support report',
    live_work.WorkKind.LOGS_ZIP: 'Writing a logs zip',
    live_work.WorkKind.PLUGIN_RUN: 'Running a plugin',
    live_work.WorkKind.STARTUP: 'Ending the startup',
}


# A channel's fields the camera takes, and with the illumination those the
# shown channel's hardware takes when they are written.
_CAMERA_FIELDS = frozenset({'gain_db', 'exposure_ms', 'auto_gain'})
_HARDWARE_FIELDS = _CAMERA_FIELDS | {'illumination_ma'}

# Each ChannelSettings field, which is the key it is stored at under a
# channel's settings block.
_CHANNEL_FIELDS = tuple(field.name for field in dataclasses.fields(ChannelSettings))


# ProtocolRunner is referenced only in the field's annotation; it is
# imported where the session builds it, to avoid a circular import. Declare
# it here for the annotation without a runtime import.
if TYPE_CHECKING:
    from _lumascope.modules.lumascope_api import Lumascope
    from _lumascope.modules.lumascope_api.bring_up import BringUpRecord, SettingsSetAside
    from _lumascope.modules.lumascope_api.camera import (
        AutoGainLock,
        CameraSettingsInEffect,
    )
    from _lumascope.modules.lumascope_api.simulation import SimulatedScope
    from _lumascope.modules.protocol import Protocol, ProtocolSizeAdvisory
    from _lumascope.modules.protocol_image_writer import RunWriteBatch
    from _lumascope.modules.lumascope_api.protocols import StepTargets, TurretSlotQuestion
    from _lumascope.modules.protocol_runner import ProtocolRunner
    from _lumascope.modules.protocol_state_machine import SequencedCaptureRunMode
    from _lumascope.modules.run_outcome import RunOutcome
    from _lumascope.modules.sequential_io_executor import SequentialIOExecutor
    from _lumascope.modules.plugins import PluginHealth
    from _lumascope.modules.plugins.panel import PanelRunState
    from _lumascope.modules.post_processing_api import PostProcessingAPI
    from _lumascope.modules.settings_init import SettingValue
    from _lumascope.modules.tech_support_report import SupportReportSaved
    from _lumascope.modules.tiling_config import TilingConfig


def simulated_stuck_write(seconds: float) -> None:
    """A write to a simulated drive that has stopped answering: it returns after *seconds*."""
    time.sleep(seconds)


def _scheduler_callback_error(exc: BaseException) -> None:
    """A scheduled callback died on its timer thread; say so loudly.

    The scheduler's default is to swallow the exception, which is the
    wrong default here: the callbacks the session schedules include the
    recording health check, whose entire purpose is loud failure. No caller
    waits on a timer, so this is where the fault's flight stops.
    """
    from _lumascope.modules.notification_center import notifications

    notifications.report_outcome(exc, solicited=False, category='Scheduler')


def _apply_logging(settings: dict) -> None:
    """Put the settings' log level on the main log, and the autofocus score log on or off.

    Logging is process-wide, so the settings of the session a host builds
    decide it, on every host: applied when the session is created, before
    its scope is brought up, and again when either setting is written, so
    the logger never disagrees with the store. The level goes on 'LVP',
    the main log's logger and the parent of every module's logger, and on
    the serial, camera and api logs' files
    (``log_helpers.apply_session_level``). ``debug_mode`` is the
    installation's switch for a detailed log: on, the level is DEBUG, as
    lvp_logger set it from the first line; off, it is ``logging.default.level``.
    """
    import _lumascope.modules.autofocus_functions as autofocus_functions
    from _lumascope.lib import log_helpers

    level = 'DEBUG' if settings['debug_mode'] else settings['logging']['default']['level'].upper()
    log_helpers.apply_session_level(level)
    logger.info(f'[Session  ] Log level {level}')
    autofocus_functions.enable_af_score_logging(enable=bool(settings['logging']['autofocus']))


def _apply_profile_trace(settings: dict) -> None:
    """Turn the profile tracer on when the settings say so; never turn it off.

    The tracer is process-wide, and src/_lumascope/lib/ reads no setting, so the session a
    host builds decides it, on every host, before its scope is constructed
    (every lane, lock and driver a trace site sits in is built after this).
    Only on, and only when it is off: a second session in one process (the
    GUI's fallback onto the template, where the setting is off) keeps the
    first's run in one directory, and a bench probe that turned it on into
    its own folder keeps its rows there. The process's exit seals the run.
    """
    from _lumascope.lib import profile_trace
    from _lumascope.lvp_logger import git_revision
    from _lumascope.modules.path_utils import get_source_root

    if not settings['profile_trace_enabled'] or profile_trace.ENABLE_PROFILE_TRACE:
        return
    output_dir = settings['profile_trace_output_dir'] or (get_source_root() / 'logs' / 'profile')
    profile_trace.enable(output_dir=output_dir, commit=git_revision())


def _apply_memory_profile(settings: dict) -> None:
    """Start the memory profiler when the settings say so; never stop it.

    Process-wide like the profile tracer, and decided by the same rule in
    the same place: every program that brings a scope up profiles when its
    settings say so. Only on, and only when it is off, which
    ``memory_profile.start`` itself holds.
    """
    from _lumascope.lib import memory_profile

    memory_profile.start(
        enabled=settings['memory_profile_enabled'],
        interval_s=settings['memory_profile_interval_s'],
    )


def _apply_handle_trace(settings: dict) -> None:
    """Turn the handle trace on when the settings say so; never turn it off.

    Process-wide like the profile tracer, and decided by the same rule in
    the same place. Before the scope is constructed, so its first labeled
    tick, on a grab or a save, already counts.
    """
    if not settings['profiling']['handle_trace_enabled']:
        return
    from _lumascope.lib import handle_trace

    handle_trace.enable()


def _owner_of(member: settings_paths.SettingMember) -> type:
    """The class an owned setting's member is declared on, one per ``SettingOwner``."""
    return {
        settings_paths.SettingOwner.SESSION: ScopeSession,
        settings_paths.SettingOwner.CAMERA: CameraAPI,
        settings_paths.SettingOwner.MOTION: MotionAPI,
    }[member.owner]


def owned_setting_read(path: str) -> tuple[settings_paths.SettingMember, str] | None:
    """The member that owns the setting at ``path`` and the name of its read, or None.

    None when ``ScopeSession.setting`` reads the path: it has no member, or
    its member has no read (a setting only the host moves). The one answer
    for ``setting``'s refusal and for the reference's Settings table.
    """
    member = settings_paths.member_for(path)
    if member is None:
        return None
    read = sets_of(getattr(_owner_of(member), member.name)) or member.read
    return None if read is None else (member, read)


def _tell_stored_replacements(pending: list[tuple[str, object, object]]) -> None:
    """Tell, as one notice, the stored settings a load replaced, and empty ``pending``.

    One notice per load: the notification center shows one notice of a kind
    at a time and drops a repeat within its window, so a second notice from
    the same load would hide the first's values. Emptied as it is told, so
    each way out of a bring-up can tell it and the load is told once.
    """
    if not pending:
        return
    from _lumascope.modules.exceptions import StoredSettingReplacedNotice
    from _lumascope.modules.notification_center import notifications

    told = list(pending)
    pending.clear()
    notifications.report_outcome(
        StoredSettingReplacedNotice(told), solicited=False, category='Settings'
    )


@dataclasses.dataclass(frozen=True)
class _AskedChannelWrite:
    """A channel write asked and not yet made: built only by ``ScopeSession._ask_channel_write``.

    The one channel write (``ScopeSession._write_channels``) takes only this,
    so no write reaches the hardware or the store unjudged or past a limit.

    Attributes:
        fields: Each channel's values by key, judged and held to the
            hardware's limits.
        clamped: ``(channel, setting, asked, applied)`` for each value set at
            a limit, told once the write is stored.
    """

    fields: dict[str, dict[str, object]]
    clamped: tuple[tuple[str, str, float, float], ...]


@dataclasses.dataclass(frozen=True)
class _ChannelWriting:
    """What one channel write stores: built only by ``ScopeSession._channel_writing``.

    The one store of a channel's fields (``ScopeSession._write_channel_fields``)
    takes only this. A mapping of each channel's values by key is not one:
    stored path by path, each channel's name would replace its whole block.

    Attributes:
        paths: Each value stored, by dotted settings path (``'BF.gain_db'``),
            read-only; the mapping the shown channel's camera is asked for
            first.
        locks: The auto-gain lock taken for each channel the write turned
            auto-gain off on, read-only.
    """

    paths: Mapping[str, object]
    locks: Mapping[str, 'AutoGainLock']


@api_fields('choices', 'proposed', 'turret_slot')
@dataclasses.dataclass(frozen=True)
class ObjectiveQuestion:
    """Which objective is in the light path; what to ask the user.

    Returned by ``ScopeSession.objective_question`` when no one has ever
    confirmed the objective on this install, or the turret sits on a slot
    with no assignment; and by ``current_slot_objective_question`` whenever
    a person asks to say what the current turret slot holds, or on a scope
    without a turret which objective is installed. The pixel size
    derived from the objective is stamped into the scale bar and every
    saved image's metadata, and a wrong scale cannot be told from a
    measured one afterwards -- so the session exposes the question instead
    of assuming silently, and a host renders it however it likes. The answer goes back through
    ``ScopeSession.confirm_objective``.

    Attributes:
        turret_slot: The slot the answer binds to, or None on a
            non-turret model.
        proposed: The catalog id to offer as the default.
        choices: The catalog, in its shipped order.
    """

    turret_slot: int | None
    proposed: str
    choices: tuple[str, ...]


@api_fields('question')
@dataclasses.dataclass(frozen=True)
class ObjectiveQuestionChanged:
    """An objective question event: ``objective_question``'s answer after a change of it.

    Attributes:
        question: The question to ask a person now, or None when nothing
            can be asked now.
    """

    question: ObjectiveQuestion | None


@api_fields('run_named', 'control_named', 'recording')
@dataclasses.dataclass(frozen=True)
class ControlsLock:
    """Which of a person's controls the Session locks now, and why.

    The Session's editing policy for the controls a person works, not an
    API refusal: a REST client may still make any call the API accepts,
    and what the API refuses it refuses whatever this says.

    It locks two sets of controls: the run controls, those that would
    start other work or change the scope's settings under the work that
    holds it (a run, a recording, the camera's and the scope's settings),
    and the capture, stage, channel and protocol controls, which a live
    recording locks as well: it leaves the run controls free, its own stop
    among them.

    Attributes:
        run_named: What holds the run controls -- a run, a diagnostic, a
            home, or a finished run's files still writing -- as a sentence
            a person reads; None while nothing does. A display that pauses
            for that work reads this, so it keeps showing the scope under
            an idle control session.
        control_named: The control session held, as a sentence a person
            reads; None while none is. It holds the run controls too, the
            holder's own run included.
        recording: Whether a manual recording is taking frames. One that
            has stopped and is still writing its frames is not: it frees
            the controls while it still refuses new runs.
    """

    run_named: str | None
    control_named: str | None
    recording: bool

    @api
    @property
    def run_lockout(self) -> bool:
        """True while something holds the run controls: ``run_named`` or ``control_named``.

        A finished run's files hold it until the last one is written,
        though the run has freed its claim: the controls stay locked until
        the queue empties.

        Raises:
            Nothing.
        """
        return self.run_named is not None or self.control_named is not None

    @api
    @property
    def named(self) -> str | None:
        """The sentence for what locks the controls now, None while nothing does.

        The control session's while one is held, the holder's own run
        included; else what holds the run controls; else a live recording.

        Raises:
            Nothing.
        """
        if self.control_named is not None:
            return self.control_named
        if self.run_named is not None:
            return self.run_named
        return 'A recording is in progress.' if self.recording else None

    @api
    @property
    def controls_locked(self) -> bool:
        """True while the capture, stage, channel and protocol controls lock: the run controls are held, or a recording is live.

        Raises:
            Nothing.
        """
        return self.run_lockout or self.recording


@api_fields(
    'live_work',
    'controls_lock',
    'control',
    'something_to_stop',
    'run_refused',
    'axis_positions',
    'turret_status',
    'camera_streaming',
    'host_reading',
    'slow_camera_stop',
    'simulator_tier',
)
@dataclasses.dataclass(frozen=True)
class Status:
    """What the scope is doing, in one read, for a client that has just connected.

    ``ScopeSession.status`` reads it now; the event stream's ``status``
    event carries it as read at a run-state edge. Each field is read in
    turn, so two fields can describe slightly different moments: an axis can read HOMING in
    ``axis_positions`` a moment before the home appears in ``live_work``.
    Each field that copies a member carries its name, but
    ``camera_streaming``: a fresh read of the camera
    (``ImagingAPI.read_streaming``), named for the camera in a session-wide
    record, where ``streaming`` alone would name a held read that does not
    exist. ``run_refused``, ``slow_camera_stop`` and ``simulator_tier`` are
    read here alone.

    Attributes:
        live_work: Everything the session is still doing
            (``ScopeSession.live_work``).
        controls_lock: Which of a person's controls the Session locks, and why
            (``ScopeSession.controls_lock``): its editing policy, not a
            refusal.
        control: The control session held, None when none is
            (``ScopeSession.control``).
        something_to_stop: Whether a press of STOP has anything to stop
            (``ScopeSession.something_to_stop``). A ``status`` event's is as
            of its run-state edge, as its ``axis_positions`` are; to follow moves,
            watch the position and turret events.
        run_refused: The refusal a run's start would give now for the
            scope's state alone, None when the state refuses none. None does not
            promise a run starts: the protocol, an axis's position, the
            camera feed and the interlocks are judged when the run is asked.
        axis_positions: Each stage axis's state and position, None where the
            position is not known (``MotionAPI.axis_positions``): X, Y and
            Z, in um. Moving now: an axis whose state is ``moving`` or
            ``homing``, or ``turret_status`` in either.
        turret_status: The turret's state and slot (``MotionAPI.turret_status``),
            None on a scope with no turret; ``moving`` or ``homing`` from
            the start of a turret change or home to its end, Z's moves included.
        camera_streaming: Whether the camera is grabbing frames, asked of
            the camera itself (``ImagingAPI.read_streaming``); None when the
            camera did not answer, the failure reported in the log at each ask.
        host_reading: This PC's resources as read over the session's
            startup (``ScopeSession.host_reading``); None until the startup
            motion has ended.
        slow_camera_stop: The camera's slow stop (``SlowCameraStop``): the
            first stop this session that outlasted the camera's maximum
            exposure by 5 s, told then as ``'camera_stop_stalled'``. None
            until one is told.
        simulator_tier: The tier the simulated scope runs on: the
            ``simulator_tier`` setting's, or ``fast`` where this computer has
            no MicroPython runtime for it, told then as
            ``'simulator_tier_fallback'``. None on a real scope.
    """

    live_work: LiveWork
    controls_lock: ControlsLock
    control: ControlSession | None
    something_to_stop: bool
    run_refused: ProtocolRunRefusedError | None
    axis_positions: dict[StageAxis, AxisPosition]
    turret_status: TurretStatus | None
    camera_streaming: bool | None
    host_reading: HostReading | None
    slow_camera_stop: SlowCameraStop | None
    simulator_tier: SimulatorTier | None


@api_fields('paths')
@dataclasses.dataclass(frozen=True)
class SettingsChanged:
    """Settings one write stored, told once the write has finished.

    Attributes:
        paths: The dotted paths stored, each once, in the order stored.
    """

    paths: tuple[str, ...]


class SettingsLock:
    """The settings store's lock: what a hold stored is told once the hold is released.

    Every write to the store is made under it, and ``_store_setting`` records
    each path it stores, so the paths a hold stored -- two to five for some
    members -- are told together after the release, outside the lock: never
    one by one mid-batch, never to a listener that would read under it. A
    hold that stored nothing, a reader's, tells nothing.
    """

    def __init__(self, tell: Callable[[tuple[str, ...]], None]) -> None:
        self._lock = threading.Lock()
        self._stored: list[str] = []
        self._tell = tell

    def __enter__(self) -> 'SettingsLock':
        self._lock.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        # Told even when the hold raised part-way: what it stored is stored.
        stored, self._stored = self._stored, []
        self._lock.release()
        if stored:
            self._tell(tuple(dict.fromkeys(stored)))

    def locked(self) -> bool:
        return self._lock.locked()

    def stored(self, path: str) -> None:
        """Record *path* as stored under this hold; called under the lock."""
        self._stored.append(path)


@api_fields('channel', 'lit')
@dataclasses.dataclass(frozen=True)
class ShownChannel:
    """The channel the scope shows: the channel whose camera settings are on
    the camera, and whether its LED is lit with every other one dark.

    Attributes:
        channel: The channel's key name.
        lit: Whether its LED is lit, as the scope last set it, whoever lit it. An
            LED whose last write went unanswered reads unknown there, and is
            not lit here; the ``led`` event carries its unknown state.
    """

    channel: str
    lit: bool


class EntryKind(enum.StrEnum):
    """What a live-folder listing's entry is."""

    FILE = 'file'
    FOLDER = 'folder'


@api_fields('name', 'kind', 'size_bytes', 'modified')
@dataclasses.dataclass(frozen=True)
class LiveFolderEntry:
    """One file or folder in a live-folder listing.

    Attributes:
        name: Its full name under the live folder, ``/``-separated on every
            host: what a path parameter, a download and a further listing
            take.
        kind: Whether it is a file or a folder.
        size_bytes: Its size in bytes, as the file system reports it.
        modified: When it was last modified, in local time with its offset.
    """

    name: str
    kind: EntryKind
    size_bytes: int
    modified: datetime.datetime


@api_fields('remedy', 'images_given_up', 'usb_bindings')
@dataclasses.dataclass(frozen=True)
class RemedyAnswer:
    """What a remedy taken through ``ScopeSession.apply_remedy`` answered.

    One record for every remedy, its own answer in its own field, so a
    remedy added later adds a field and changes no answer a caller reads.

    Attributes:
        remedy: The remedy taken.
        images_given_up: ``recover_file_writer``'s answer: how many of the
            run's images it gave up on; None for any other remedy.
        usb_bindings: ``repair_camera_driver``'s answer: the camera's USB
            identity bindings, read after the repair; None for any other
            remedy.
    """

    remedy: RemedyName
    images_given_up: int | None = None
    usb_bindings: tuple[UsbIdentityBindings, ...] | None = None


class _ReadOnlySettings(Mapping):
    """The live settings, or a block of them, readable and never writable.

    A block or a list it hands out is a view too, so a write at any depth
    raises rather than reaching the store past
    ``set_setting``, which refuses a value out of range, a path that is
    no setting and a write while another holds the control session.
    ``copy.deepcopy`` of a view answers plain dicts and lists, for a caller
    that edits its own copy.
    """

    __slots__ = ('_store',)

    def __init__(self, store: dict):
        self._store = store

    def __getitem__(self, key):
        return _read_only(self._store[key])

    def __iter__(self):
        return iter(self._store)

    def __len__(self):
        return len(self._store)

    def __contains__(self, key):
        return key in self._store

    def __deepcopy__(self, memo):
        return copy.deepcopy(self._store, memo)

    def __repr__(self):
        return f'{type(self).__name__}({self._store!r})'


class _ReadOnlySettingsList(Sequence):
    """A list in the live settings, readable and never writable.

    It equals the list it reads, so a block holding it still equals a
    plain copy of that block.
    """

    __slots__ = ('_store',)

    def __init__(self, store: list):
        self._store = store

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [_read_only(item) for item in self._store[index]]
        return _read_only(self._store[index])

    def __len__(self):
        return len(self._store)

    def __eq__(self, other):
        if isinstance(other, (list, _ReadOnlySettingsList)):
            return list(self) == list(other)
        return NotImplemented

    __hash__ = None

    def __deepcopy__(self, memo):
        return copy.deepcopy(self._store, memo)

    def __repr__(self):
        return f'{type(self).__name__}({self._store!r})'


def _read_only(value):
    if isinstance(value, dict):
        return _ReadOnlySettings(value)
    if isinstance(value, list):
        return _ReadOnlySettingsList(value)
    return value


class _FanWatch:
    """One running fan watch: its ticks on the session's scheduler and the operation they settle.

    A tick runs on the scheduler's thread, and the scheduler arms the next
    only once a tick returns, so no read starts while the last is out. The
    lock orders a tick's end against ``stop``: the operation is settled
    once, and no listener call follows a ``stop`` that has returned.
    Reentrant, since a listener may stop its own watch.
    """

    def __init__(
        self,
        read: Callable[[], FanState],
        listener: Callable[[FanState], None],
        scheduler: Scheduler,
        ended: Callable[['_FanWatch'], None],
    ) -> None:
        self._read = read
        self._listener = listener
        self._scheduler = scheduler
        self._ended = ended
        self._lock = threading.RLock()
        self.operation: Operation[None] = Operation(stop=self.stop)
        with self._lock:
            self._handle = scheduler.schedule_interval(self._tick, TACHOMETER_COUNT_S)

    def _tick(self) -> None:
        if concurrent.futures.Future.done(self.operation):
            return
        try:
            state = self._read()
        except Exception as failed:
            # Nobody waits on a tick: the read's failure is reported here,
            # as nobody's request, and the watch ends with it.
            notifications.report_outcome(failed, solicited=False, category='Motion')
            self._end(failed)
            return
        with self._lock:
            if not concurrent.futures.Future.done(self.operation):
                self._listener(state)

    def stop(self) -> None:
        self._end(None)

    def _end(self, failed: Exception | None) -> None:
        with self._lock:
            if concurrent.futures.Future.done(self.operation):
                return
            self._scheduler.unschedule(self._handle)
            if failed is None:
                concurrent.futures.Future.set_result(self.operation, None)
            else:
                concurrent.futures.Future.set_exception(self.operation, failed)
        self._ended(self)


class _BroughtUpFrom(typing.NamedTuple):
    """What a bring-up configures its session from: the prepared settings, the file it saves them to, and its engineering mode."""

    settings: dict
    settings_file: FilePath | None
    engineering_mode: bool


@api_fields('manual_capture', 'manual_recording', 'post_processing', 'protocol_runner', 'scope')
@host_wiring(
    'io_executor',
    'motion_executor',
    'camera_executor',
    'executor_bundle',
    'settings',
    'settings_lock',
    'in_flight_named',
    'open_protocol',
    'open_remembered_protocol',
    'shown_protocol',
    'new_shown_protocol',
    'as_a_guarded_write',
    'status_at_edge',
    'attach_metrics_display',
    'metrics_logger',
)
class ScopeSession:
    """One microscope session: ``create`` brings the scope up, ``shutdown`` ends it.

    Session things are its members; hardware is ``scope``
    (``session.scope.<api>``).

    Attributes:
        manual_capture: The manual still, one at a time, captured and saved
            (``ManualCaptureController``).
        manual_recording: The manual recording, from start to its finished
            file (``ManualRecordingController``).
        post_processing: The post-processing builds: stitch, z-project,
            composite, video, enhance, cell count and graph
            (``PostProcessingAPI``).
        protocol_runner: The run starter: a scan, a protocol, a composite,
            an autofocus or a z-stack (``ProtocolRunner``).
        scope: The microscope this session drives (``Lumascope``).
    """

    # What the session holds, set during construction.
    manual_capture: ManualCaptureController
    manual_recording: ManualRecordingController
    post_processing: 'PostProcessingAPI'
    protocol_runner: 'ProtocolRunner'
    scope: 'Lumascope'

    def __init__(
        self,
        settings: dict,
        scope,
        executor_bundle,
        protocol_thread=None,
        autofocus_runner=None,
        autofocus_thread=None,
        scheduler: Scheduler | None = None,
        engineering_mode: bool = False,
        *,
        settings_set_aside: tuple[str, str] | None = None,
        _composition: object = None,
    ):
        refuse_unless_composed(_composition, 'A ScopeSession')
        self._settings = settings
        # The user's settings file this session's load set aside, as
        # ``(path, reason)``, or None: while it is held the session runs on
        # the shipped template, saves nothing and defers the objective
        # question. This session's alone; the start-over clears it
        # (``retire_set_aside_settings``). Set before the scope is bound
        # below, whose bring-up record reads it.
        self._set_aside = settings_set_aside
        # The lock lives with the store it guards. Readers on other threads
        # take a snapshot; every write is set_setting's or a member's.
        self._settings_listeners: list = []
        self.settings_lock = SettingsLock(self._tell_settings_changed)
        # The plugins this session hosts, or None until its host asks for
        # them (load_plugins): a session nobody asked plugins for has none,
        # whatever is installed, so a script or a test is not changed by the
        # machine it runs on.
        self._plugins: PluginRegistry | None = None
        self.scope = scope
        # One scheduler per session, owned here and shared by every
        # periodic consumer -- metrics, camera-temp logging, and the
        # recording health check. Plain daemon timers on every host,
        # never a UI clock: a safety bound armed on a UI loop stops
        # when the UI freezes, and one timebase means the GUI, tests,
        # and headless all exercise the same path. Injectable so tests
        # fire callbacks by hand. Metrics start at the startup motion's
        # end; the scheduler existing does not start them.
        if scheduler is None:
            scheduler = ThreadingTimerScheduler(
                name_prefix='LVP-SessionTimer',
                on_callback_error=_scheduler_callback_error,
            )
        self._scheduler = scheduler
        # The fan watches running now: each removes itself as it ends, and
        # the teardown stops the rest. The lock makes a watch's ask of the
        # lifecycle and its joining one step against the teardown's shutdown
        # of the scheduler, so no watch is started on a scheduler gone down
        # or left out of the teardown's stop.
        self._fan_watches: set[_FanWatch] = set()
        self._fan_watches_lock = threading.Lock()
        # The one store for "metrics are running"; _start_metrics and
        # _stop_metrics are its only writers, each under the lock. The start
        # runs on the diagnostics lane, which the close does not wait for, so
        # the lock and the start's ask of the lifecycle are what keep a start
        # from landing after the close's stop.
        self._metrics_lock = threading.Lock()
        self._metrics_started = False
        # The host's read at create's entry, until the startup motion's end
        # takes it for the session's one reading; the reading once taken.
        self._host_opened: host_resources.HostSnapshot | None = None
        self._host_reading: HostReading | None = None
        # The GPU the host's window draws on, which the reading judges;
        # None for a host with no window.
        self._drawing_gpu: DrawingGpu | None = None
        # The tier a simulated scope runs on, set by create; None on a real one.
        self._simulator_tier_run: SimulatorTier | None = None
        # A diagnostic's claim whose lent run outlived the diagnostic's wait:
        # released when that run ends, so a claim is never left with nobody
        # to release it -- a close would wait on it for ever.
        self._release_at_run_idle: list[HeldClaim] = []
        self._release_at_run_idle_lock = threading.Lock()
        # Held for the whole of a close, so a close asked on another thread
        # meanwhile waits for it and then finds it done; re-entrant, so a
        # close asked from inside the close (a listener it calls) returns
        # rather than waiting on itself. Whether a close runs or has finished
        # is the claim's lifecycle, its one store.
        self._close_lock = threading.RLock()
        # Support reports, logs zips and plugin runs in flight, by kind: each
        # runs on its caller's thread -- the GUI's diagnostics lane, a
        # script's own, a plugin's -- so the members count them, and the
        # live-work read sees a script's report as it sees the GUI's.
        self._counted_work = dict.fromkeys(_COUNTED_WORK, 0)
        self._counted_lock = threading.Lock()
        # The file every accepted settings write is saved to, and the thread
        # that saves it: both set by create when its host names a file, and
        # None otherwise, when the session saves nothing.
        self._settings_file: str | None = None
        self._settings_saver: SettingsSaver | None = None
        # The reasons a save was withheld that the session has told,
        # so each is said once (_save_settings_file).
        self._unsaved_told: set[str] = set()
        # The one store for engineering mode. Set from what the host was
        # built in; the engineering plugin turns it on when it loads, through
        # set_engineering_mode, its one writer. Every reader -- a run, a
        # still, the metrics cadence, the GUI -- reads it through
        # engineering_mode.
        self._engineering_mode = engineering_mode
        # The session stops the bundle it holds at shutdown(), whoever built
        # it: a caller that hands one to the constructor hands it over. The
        # IO, MOTION and CAMERA lanes the bundle holds are the scope's, and stop
        # when the scope disconnects.
        self.executor_bundle = executor_bundle
        # The one FILE lane, from the bundle: the run engine and
        # ProtocolRunner write through it, and the session reads the
        # file-drain facts from it.
        self.file_io_executor = executor_bundle.file_io_executor
        # The post-processing builds, on their own lane from the bundle, so
        # a build never queues in front of a run's writes on the file lane.
        from _lumascope.modules.post_processing_api import PostProcessingAPI

        # The folder of the last file saved, whoever asked for it: written by
        # the four producers that save (each told it through on_saved when its
        # file has landed), read by last_save_folder. None before any save.
        self._last_save_folder: pathlib.Path | None = None
        self.post_processing = PostProcessingAPI(
            lane=executor_bundle.post_processing_executor,
            tiling_grids=scope.protocols.tiling_grids(),
            has_turret=lambda: scope.capabilities.has_turret,
            settings_snapshot=lambda: self.settings_snapshot,
            channel_colors=lambda: self.channel_colors,
            # Read as each build starts; the claim is made further down.
            scope_holder=lambda: self._activity_claim.holder,
            files_still_writing=lambda before: self._sequenced_capture_runner.files_still_writing(
                before
            ),
            on_saved=self._saved,
            claim=lambda: self._activity_claim,
            plugins=lambda: self._plugins,
        )
        # Run-state listeners: zero-argument callables notified on every
        # run-state transition edge (claim grant/release, a run's return
        # to IDLE after its cleanup, file-drain exit) and as work that holds
        # no claim ends. They fire on the TRANSITIONING thread
        # with none of its locks held (``ActivityClaim.telling_after``), so a
        # listener may read the session or stop what it hears begin. It
        # re-reads the level-derivation properties below, and never trusts
        # edge context.
        self._run_state_listeners: list = []
        # The channel the scope shows, the one store of it: show_channel,
        # go_to_step and a run's steps write it. Whether it is lit is the
        # LED store's, read at each read, never kept here. The GUI opens on
        # BF, and so does the store.
        self._shown_channel = common_utils.DEFAULT_CHANNEL
        self._shown_channel_listeners: list = []
        # The protocol the person has open, the one store of it: the window
        # shows it, New, Load and Save act on it, and its file is the one the
        # next start opens. None until bring-up builds an empty one. The lock
        # holds a change of it together with the write of the next start's
        # file, and Save's question of it together with that write, so a Save
        # on one thread and a Load on another never leave the file naming one
        # protocol while another is shown. Taken before settings_lock, never
        # under it.
        self._shown_protocol: Protocol | None = None
        self._shown_protocol_lock = threading.Lock()
        # The objective question as last told, the event's one store: None
        # until the first startup motion ends, and written only by the
        # bundle's OBJECTIVE_QUESTION worker, which asks one at a time, so the
        # answer told last is the answer now. A listener added after the first
        # tell is ungreeted until its own tell of the answer, and a change
        # passes it by meanwhile, so it hears each answer once.
        self._objective_question_lock = threading.Lock()
        self._objective_question_told: ObjectiveQuestionChanged | None = None
        self._objective_question_listeners: list = []
        self._objective_question_ungreeted: list = []
        # The channel shown as a run's first lit step found it, shown again
        # once the run's cleanup has restored the camera; None outside a run
        # whose steps have lit. Written and read on the protocol thread.
        self._shown_before_run: str | None = None
        # True only while a hold of settings_lock stores channel fields: the
        # one channel write, or bring-up placing whole channel blocks.
        self._channel_store_open = False
        # The step the last go_to_step previewed, as (protocol, index, the
        # step list's revision the index was read at): a repeat of it is a
        # re-click, whose preview would put out a channel the person lit in
        # between. Once the list has changed the index may name another step,
        # so a visit to it is a first one. Forgotten at every run transition, so
        # the first click after a run previews whatever the run left.
        self._last_step_gone_to: tuple | None = None
        # The scope was taken, let go or changed by its holder since the
        # objective question was last asked again for it: the next tell asks.
        self._objective_ask_owed = False
        # Held by one go-to-step from its refusals to the camera's channel,
        # across its motion lane and LED board's lane halves, so a second
        # cannot interleave with it. Taken by no lane worker.
        self._going_to_a_step = threading.Lock()
        # How many capture_still calls naming the shown channel are under way.
        # Counted, since several clients may each be inside one.
        self._stills_of_the_shown_channel = 0
        self._stills_of_the_shown_channel_lock = threading.Lock()
        # The lock each channel's last turning off of auto-gain took, by
        # channel: what the camera reached, readable after the setter has
        # answered (a setting's URL answers only its read). A record of that
        # turning off, not of the channel now, so no later write forgets it.
        # In memory only. Written by the one channel write under settings_lock.
        self._auto_gain_locks: dict[str, AutoGainLock] = {}
        # Outcome listeners this session registered on the notification
        # center, so its shutdown takes back exactly what it gave.
        self._outcome_listeners: list = []
        # What each board's install at this process's start ended in, taken
        # by the create that returns this session; none for a board no
        # install ran for.
        self._firmware_updates_at_start: Mapping[Board, UpdateAtStart] = {}
        # The single arbitration point for exclusive activities: a
        # protocol run and a video recording each claim here before
        # committing, so the two can never run concurrently. Enforcement
        # lives with the claimants (the sequenced-capture runner's
        # refusal gate and the recording engine's start), which take
        # this handle by injection. Ending a control session on it stops the
        # run or recording taken for that session, whoever ends it.
        self._activity_claim = ActivityClaim(
            on_transition=self.notify_run_state,
            on_change=self._scope_changed_hands,
            on_control_ended=self._stop_the_work_taken_for,
        )
        # The device lanes ask the claim before running work, so while a run,
        # a diagnostic or a home holds the scope only its own work reaches the
        # hardware, whoever submits. The IO key is kept for the one named
        # override on that lane, shutdown's LED drain; the camera key goes to
        # the scope for its temperature read, so the lanes ask before the
        # scope is serviced. The motion lane has no named override.
        self._io_override_key = self.io_executor.ask_claim(self._activity_claim)
        self.motion_executor.ask_claim(self._activity_claim)
        self._camera_override_key = self.camera_executor.ask_claim(self._activity_claim)
        # The post-processing lane tells for everything run on it: only once
        # it lets a task go does live_work stop listing the build.
        executor_bundle.post_processing_executor.after_letting_go(
            self._activity_claim.tell_work_ended, category='Run State'
        )
        # The scope reads the configuration it acts on -- labware, stage
        # offset, turret map, objective, scale bar -- from these settings,
        # their one store, so it holds no copy to keep in step; and the
        # settings file set aside the same way, for its bring-up record.
        # After the claim: the lanes refuse a second session over this scope
        # there, before it could point the scope at its own settings.
        scope.bind_settings(
            self._read_stored_setting, self._store_settings, self._settings_set_aside
        )
        # Service the scope NOW, before any collaborator is composed: the
        # temperature log reads the camera under the key, and the protocol
        # constructors resolve their data files from the source path.
        self._register_scope_services(scope)
        # The session's periodic metrics: it holds the scheduler that starts
        # them, the bundle the watchdog snapshots and the settings the system
        # tick reads, so it builds the logger with all three at once.
        self.metrics_logger = MetricsLogger(
            scope=scope,
            executor_bundle=executor_bundle,
            settings_snapshot=lambda: self.settings_snapshot,
        )
        # Manual video recording, composed with the session claim so a
        # recording and a protocol run are mutually exclusive for every
        # caller tier (GUI, L2, REST).
        self.manual_recording = ManualRecordingController(
            scope=scope,
            settings_snapshot=lambda: self.settings_snapshot,
            shown_channel=lambda: self._shown_channel,
            channel_colors=lambda: self.channel_colors,
            activity_claim=self._activity_claim,
            scheduler=self._scheduler,
            post_processing=self.post_processing,
            on_saved=self._saved,
        )
        # A press of STOP, from any client, ends a manual recording, as the
        # run engine's own listener ends the live run.
        scope.motion.add_stop_press_listener(self.manual_recording.stop)
        # Manual stills: one at a time, taken on the camera lane, which
        # already refuses them while a run holds the camera, and written on
        # the FILE lane. No activity claim -- a still must not refuse Record,
        # a run or a reconnect.
        self.manual_capture = ManualCaptureController(
            scope=scope,
            settings_snapshot=lambda: self.settings_snapshot,
            shown_channel=lambda: self._shown_channel,
            engineering_mode=lambda: self.engineering_mode,
            channel_colors=lambda: self.channel_colors,
            file_lane=self.file_io_executor,
            # Read as each still is asked for; the engine is built below.
            files_still_writing=lambda before: self._sequenced_capture_runner.files_still_writing(
                before
            ),
            on_saved=self._saved,
            on_ended=self._activity_claim.tell_work_ended,
        )

        # The run engine and its autofocus pair are SESSION-composed:
        # one SequencedCaptureRunner per session, shared by the GUI,
        # ProtocolRunner, and (later) REST -- a second engine instance
        # would duplicate run state beside the shared claim. Hosts
        # inject their own AF pair / protocol thread; bundle-building
        # factories construct real ones; a bare session composes an
        # engine with what it has (an AF-bearing run then refuses or
        # fails loudly at the producer site).
        self.protocol_thread = protocol_thread or executor_bundle.protocol_thread
        self.autofocus_runner = autofocus_runner
        self.autofocus_thread = autofocus_thread
        from _lumascope.modules.sequenced_capture_runner import SequencedCaptureRunner

        self._sequenced_capture_runner = SequencedCaptureRunner(
            scope=scope,
            protocol_thread=self.protocol_thread,
            file_io_executor=self.file_io_executor,
            autofocus_thread=autofocus_thread,
            autofocus_runner=autofocus_runner,
            activity_claim=self._activity_claim,
            channel_colors=lambda: self.channel_colors,
            post_processing=self.post_processing,
            on_run_idle=self._run_went_idle,
            on_protocol_files_written=self._run_protocol_complete_processors,
            on_step_lit=self._step_lit_by_run,
            on_run_ending=self._show_the_channel_shown_before_the_run,
            on_saved=self._saved,
            set_channel_settings=self.set_channel_settings,
            on_run_committed=self._run_committed,
        )
        from _lumascope.modules.protocol_runner import ProtocolRunner

        # The session's run starter, its one engine's: its members start a
        # scan, a protocol, a composite, an autofocus or a z-stack.
        self.protocol_runner = ProtocolRunner(session=self, engine=self._sequenced_capture_runner)
        # The computer is kept awake while the session is open, in every host
        # (the GUI, REST, a script), since a sleep drops the scope's USB
        # devices whatever the session is doing. Last, so a constructor that
        # raises before it leaves nothing held: only a built session has a
        # teardown to release it.
        self._keep_awake = KeepAwake()

    @property
    def io_executor(self) -> 'SequentialIOExecutor':
        """The scope's IO lane, the LED board's. Read from the scope, never held as a copy."""
        return self.scope.io_lane()

    @property
    def motion_executor(self) -> 'SequentialIOExecutor':
        """The scope's MOTION lane. Read from the scope, never held as a copy."""
        return self.scope.motion_lane()

    @property
    def camera_executor(self) -> 'SequentialIOExecutor':
        """The scope's CAMERA lane. Read from the scope, never held as a copy."""
        return self.scope.camera_lane()

    @api(in_process=True)
    @property
    def installation_path(self) -> pathlib.Path:
        """The installation folder this session runs on, the one holding ``data/``: its scope's, never a copy.

        Raises:
            Nothing.
        """
        return self.scope.installation_path

    def _register_scope_services(self, scope) -> None:
        """Register the session's services on a scope (the one bring-up).

        The camera override key and the activity claim its homes take live
        on the scope but belong to the session's composition. Construction
        comes through here so no scope the session drives can be left
        un-serviced -- the bring-up steps are spelled out exactly once.
        """
        scope.set_camera_override_key(self._camera_override_key)
        scope.set_activity_claim(self._activity_claim)

    @api(in_process=True)
    @contextlib.contextmanager
    def diagnostic_claim(self) -> Iterator[HeldClaim]:
        """Hold the scope for a diagnostic for the length of a ``with`` block.

        A diagnostic -- a characterization, a support report's hardware
        steps -- drives every axis, the LEDs and the camera directly. While
        it holds the claim, a run or a recording start is refused, the
        controls lock and the objective cannot change, exactly as during a
        run. The claim is released when the block ends, including on a
        raise, so no caller owns the release path. Before it is released,
        the shown channel's stored settings go back on the camera, and on
        its LED when lit.

        A run the diagnostic lent its claim to (``start_autofocus(claim=...)``)
        may still be live when the block ends -- a caller that raised
        between starting it and waiting on it. The release waits for that
        run to go idle first: its LED lease lives under this claim, and
        releasing underneath a live run hands the scope to the next taker
        mid-sweep. If the run is still live after the wait, this raises and
        the claim is kept with the run, released when the run ends.

        Yields:
            The held claim.

        Raises:
            DiagnosticRefusedError: ``'scope_held'``, a
                run, a recording, a home or another diagnostic holds the
                scope. Nothing was taken.
            ControlSessionRefusedError: ``'control_session_held'``, a
                control session is held by someone else. Nothing was taken.
            ClaimStillLentError: ``'claim_still_lent'``, at the end of a
                block that ended cleanly, a run under this claim was still
                live after the wait; the claim is released when the run ends.
                When the block raised, its own exception is raised and this is
                reported once instead. Still a ``RuntimeError``.
            CameraSettingFailedError: at the end of a block that ended
                cleanly, the camera did not take a shown channel's setting
                as it was put back: ``'camera_rejected'``, it refused one or
                its driver raised from the write (chained);
                ``'camera_no_answer'``, it answered neither of two tries, so
                whether it took it is not known; ``'camera_read_failed'``, the
                camera's gain and exposure range could not be read, so none
                was sent. The claim is released. When the block
                raised, its own exception is raised and this is reported
                once instead.
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, when it leaves as the settings are put back after a
                clean block. The claim is released. After a raised block
                this is reported once instead.
        """
        held = self._activity_claim.try_claim(WorkKind.DIAGNOSTIC)
        if held is None:
            holder = self._activity_claim.holder
            kind = holder.kind if holder is not None else None
            # The holder can release between the failed take and this read;
            # the refusal still stands, it just cannot name who refused it.
            named = the_holder_named(holder)
            raise DiagnosticRefusedError(
                reason='scope_held',
                message=f'{named} is using the microscope. Please let it finish, then try again.',
                holder=kind,
                holder_trigger=(holder.run_started_by if holder is not None else None),
            )
        # Set by the block's own raise, never read from sys.exc_info(): a
        # clean block opened inside a caller's except would read as raised.
        block_raised = False
        try:
            with acting(held), held.in_block():
                yield held
        except BaseException:
            block_raised = True
            raise
        finally:
            if not self._sequenced_capture_runner.wait_for_run_idle(
                DIAGNOSTIC_EXIT_RUN_IDLE_WAIT_S
            ):
                with self._release_at_run_idle_lock:
                    self._release_at_run_idle.append(held)
                # The run can have ended between the wait and the hand-over,
                # its idle already told: then nobody else will release it.
                if not self._sequenced_capture_runner.run_in_progress():
                    self._run_went_idle()
                kept = ClaimStillLentError(DIAGNOSTIC_EXIT_RUN_IDLE_WAIT_S)
                if not block_raised:
                    raise kept
                # A raise here would replace the block's own exception, the
                # one its caller is owed; the kept claim is told once instead.
                notifications.report_outcome(kept, solicited=False, category='Diagnostic')
            else:
                try:
                    with acting(held):
                        self._apply_shown_channel(self.scope.illumination.apply_transition)
                except Exception as ex:
                    # A raise here would replace the block's own exception;
                    # after a clean block it is the caller's.
                    if not block_raised:
                        raise
                    notifications.report_outcome(ex, solicited=False, category='Diagnostic')
                finally:
                    held.release()

    @api
    @property
    def support_report_moves_the_stage(self) -> bool:
        """Whether a support report homes and moves this scope's stage.

        What a client asks before a report, to tell a person to clear the
        stage only when it will move: true with a connected motor board and
        any axis to home. What holds the scope now is not part of the
        answer: a report asked for while something holds it is refused
        (``make_support_report``), and one that starts once the holder is
        done homes the stage.

        Raises:
            Nothing.
        """
        scope = self.scope
        return bool(scope.motor_connected and scope.capabilities.axes)

    @api
    def take_control(self, name: str) -> ControlTaken:
        """Take the one control session: from now on only work in it writes to the scope.

        While it is held every other caller's write -- a lane command, a
        setting, a file, a run, a recording, a home, a diagnostic -- is
        refused, the display preferences aside; a stop never is. Work in the
        session is a call made inside ``acting_in_control`` with its id, or
        a REST request naming it. Taken only while nothing of anyone else's
        is under way, so no one's work is ever put under a client's control:
        no other session, no run, recording, home or diagnostic, no setting
        or file being written, and no run or recording that has ended still
        finishing its files.

        A session ends when its holder goes silent. Once 180 s pass with no
        call in it, no request naming it (``renew_control``) and nothing it
        started -- a
        move, a run, a recording, any operation -- still running, the next
        caller it would refuse, or the next take, ends it instead, and its
        holder's next call is refused ``'control_session_ended'``. Nothing
        ends it while no one else asks. A holder that waits longer between
        calls renews it.

        Args:
            name: What the person at the scope is told holds it.

        Returns:
            The session's id, told to its taker and to no one else -- what a
            call in the session names, and what ends it -- with the session
            taken. ``control`` reads the session without it.

        Raises:
            ArgumentRefusedError: ``'control_name_invalid'``, a name that is
                blank, over 80 characters or not one printable line (a
                line break, a tab, a control character): the person at the
                scope reads it beside the button that takes control back.
                Judged first, so a refused name ends no silent session.
            ControlSessionRefusedError: ``'control_session_held'``, another
                session is held; ``'scope_held'``, a run, a
                recording, a home or a diagnostic holds the scope;
                ``'write_in_flight'``, a setting or a file is being written.
                Work still finishing after it let the scope go answers as it
                does elsewhere: a run still ending, or a recording closing
                its file, ``'scope_held'``, naming it; a
                finished run's images or video, ``'files_writing'``, or
                ``'files_writing_stalled'`` with the writer's recovery, as a
                run's start is told; a build on the post-processing lane,
                which a capture in the session would overlap,
                ``'post_processing_running'``. Nothing was taken.
            SessionClosingError: ``'session_closing'``, the session's close
                is running or has finished.
        """
        controller = self._activity_claim.take_control(name, finishing=self._finishing_refusal)
        return ControlTaken(control_session_id=controller.id, control_session=controller.session)

    def _finishing_refusal(self) -> ControlSessionRefusedError | None:
        """Why a control take is refused for work still finishing after it let the scope go; None when nothing is.

        Each finishing work answers what it answers elsewhere. A run still
        ending, or a recording closing its file, occupies the scope as it
        did while it held the claim. A run's images are the drain's one
        judgment, as a run's start and a build are told it. A build is a
        build running. Read lock-free, as ``_finishing_work`` is, so the
        claim can ask it under its own lock.
        """
        runner = self._sequenced_capture_runner
        if runner.run_live:
            return ControlSessionRefusedError(
                'scope_held',
                holder=WorkKind.PROTOCOL,
                holder_trigger=runner.last_run_started_by(),
            )
        for item in self._finishing_work():
            if item.kind == live_work.WorkKind.RECORDING_FINISH:
                return ControlSessionRefusedError('scope_held', holder=WorkKind.RECORDING)
            if item.kind == live_work.WorkKind.RUN_VIDEO_FINISH:
                return ControlSessionRefusedError(
                    'files_writing', message="A run's video is still being written. Please wait."
                )
        writing = runner.files_still_writing('taking control')
        if writing is not None:
            return ControlSessionRefusedError(
                writing.reason,
                message=writing.message,
                holder_trigger=writing.holder_trigger,
                remedy=writing.remedy,
            )
        if self.post_processing.has_work():
            return ControlSessionRefusedError('post_processing_running')
        return None

    @api
    def end_control(self, control_session_id: str) -> ControlSession:
        """End the control session named by its id: its taker ends it; the person at the scope uses ``take_back_control``.

        The session ends at once, and the run or recording taken in it is
        stopped: it unwinds under its own claim and holds the scope until it
        has, as any stopped run does. A run or recording begun after it is
        not stopped. A home or a diagnostic taken in it ends on its own. A
        write of the session's already under way finishes whole, and no new
        session is taken until it has. A request naming the ended session
        is refused from now on.

        Args:
            control_session_id: The ``id`` the session was taken with.

        Returns:
            The session ended.

        Raises:
            ControlSessionRefusedError: ``'control_session_ended'``, no
                session is held, or the live one has another id.
        """
        return self._activity_claim.end_control(control_session_id)

    @api
    def renew_control(self, control_session_id: str) -> None:
        """Renew the control session named by its id, so it does not go silent (``take_control``).

        Every call in the session renews it; this renews it without one. The
        REST server renews it for every request that names it, a job poll
        included.

        Args:
            control_session_id: The ``id`` the session was taken with.

        Raises:
            ControlSessionRefusedError: ``'control_session_ended'``, no
                session is held, or the live one has another id: the session
                has ended, and its holder takes control again to act.
        """
        if not self._activity_claim.renew_control(control_session_id):
            raise ControlSessionRefusedError('control_session_ended')

    def renew_named_control(self, control_session_id: str) -> None:
        """Renew the control session a request names, when it is the live one.

        For a host's request that names a session without acting in it -- a
        read or a job poll over REST. An id that names no live session
        renews nothing and is not refused here: a request that acts is
        refused where it enters the session, and one that only reads is
        anyone's. The holder's own keep-alive is ``renew_control``, which
        refuses an ended session.

        Raises:
            Nothing.
        """
        self._activity_claim.renew_control(control_session_id)

    @api(in_process=True)
    def take_back_control(self) -> ControlSession | None:
        """End whatever control session is held, and stop the run or recording taken in it, as ``end_control``.

        For the person at the scope, who holds no id (the window's Take
        back control). Kept off the wire: a client ends only the session
        whose id it was told.

        Returns:
            The session ended, or None when none was held.

        Raises:
            Nothing.
        """
        return self._activity_claim.end_live_control()

    def _stop_the_work_taken_for(self, ended: ControlSession) -> None:
        """Stop the run or recording taken for the session just ended; nothing begun after it.

        The claim's ``on_control_ended``: every end of a session but the
        close's and a silent one's runs it.
        """
        # Ended before its work is stopped: the run or recording still holds
        # the slot until it unwinds, so nothing is taken in between.
        self._sequenced_capture_runner.stop_the_run_taken_for(ended)
        self.manual_recording.stop_the_recording_taken_for(ended)

    @api(in_process=True)
    @contextlib.contextmanager
    def acting_in_control(self, control_session_id: str) -> Iterator[ControlSession]:
        """Act in the control session named by its id for the length of a ``with`` block.

        Every call the block makes on this thread is the session's, and so
        is the lane work it hands on. A callback the API runs on a thread of
        its own -- an operation's done-callback -- runs outside the block,
        and is refused as any non-holder's call while the session is held.
        The block renews the session as it enters and as it leaves, and the
        session cannot go silent while it runs (``take_control``).

        Args:
            control_session_id: The ``id`` the session was taken with.

        Yields:
            The session.

        Raises:
            ControlSessionRefusedError: ``'control_session_ended'``, no
                session is held, or the live one has another id. The block
                did not run.
        """
        with self._activity_claim.calling_in(control_session_id) as controller, acting(controller):
            yield controller.session

    @_guarded_write
    def as_a_guarded_write[R](self, write: Callable[[], R]) -> R:
        """Run ``write`` as one of this session's guarded writes; returns what it returns.

        For a host's own write that no Session member makes: the REST
        server letting go of a handle a caller was given. It is refused
        while a control session is held by someone else, as every Session
        write is, and before ``write`` runs.

        Raises:
            ControlSessionRefusedError: ``'control_session_held'``. ``write``
                did not run.
        """
        return write()

    @api
    @property
    def engineering_mode(self) -> bool:
        """Whether the session runs in engineering mode, as ``create`` began it
        or ``set_engineering_mode`` last set it.

        In engineering mode a saved still or run image on a scope with a
        turret names the slot it was taken at, and the system metrics are
        sampled more often unless the settings name an interval, and an
        autofocus whose caller does not say saves its characterization data.
        A run reads it once, when it is prepared; a still, when it is asked
        for.

        Raises:
            Nothing.
        """
        return self._engineering_mode

    @api(sets='engineering_mode', admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def set_engineering_mode(self, enabled: bool) -> bool:
        """Turn engineering mode on or off.

        A plugin may turn it on when the host loads plugins. A run already
        prepared keeps the mode it was prepared with.

        Args:
            enabled: True turns engineering mode on, False off.

        Returns:
            Whether engineering mode is on, as ``engineering_mode`` reads it.

        Raises:
            ControlSessionRefusedError: ``'control_session_held'``, a control
                session is held by someone else. Nothing is written.
        """
        if enabled != self._engineering_mode:
            self._engineering_mode = enabled
            logger.info(f'[Session  ] Engineering mode {"on" if enabled else "off"}')
        return self.engineering_mode

    @api(reads=True)
    def firmware_update_at_start(self, board: UpdatableBoard) -> UpdateAtStart | None:
        """What ``board``'s firmware install at this session's start ended in; None when none ran.

        An update asked for in an earlier session (``request_firmware_update``)
        is installed as the scope is built, before any board connects, and
        its outcome is reported then; this keeps it for the session's life,
        for a client that connects afterwards. It answers for a board gone
        since, which ``firmware_offer`` may offer nothing for.

        Args:
            board: The board, ``led`` or ``motor``.

        Returns:
            UpdateAtStart | None: The notice, the failure or the refusal;
            None when no install of the board ran.

        Raises:
            Nothing.
        """
        return self._firmware_updates_at_start.get(board)

    @api(reads=True)
    def firmware_offer(self, board: UpdatableBoard) -> FirmwareOffer | None:
        """What an update of ``board``'s firmware would install, and whether it may be asked for now.

        A board already on the build offered is offered it again: installing
        it again is how a damaged install is repaired. A scope with no such
        board is offered nothing, its LED or its motors being on no board
        LumaViewPro's firmware runs, and a request for one is refused
        ``no_package`` (``request_firmware_update``). A board the scope
        should have and that is gone is offered all the same, its
        ``refusal`` ``board_absent``, so a client says which board an update
        of the whole scope leaves out, and an update of it that waits can be
        withdrawn.

        The motor board is found on USB whatever firmware it runs, one
        waiting in its bootloader among them, where the drives of this
        computer are searched for it.

        Args:
            board: The board. The LED board's (``led``) update installs
                files alone, its MicroPython being unchangeable in the field;
                the motor board's (``motor``) installs its MicroPython too.

        Returns:
            FirmwareOffer | None: The offer; None when the scope has no such
            board.

        Raises:
            InstallationFileError: ``'installation_file_unusable'``, the firmware this LumaViewPro carries
                cannot be read, or is not what its manifest states.
            FirmwareUpdateRecordError: ``'firmware_update_record_unusable'``, the waiting request's record could
                not be read, or is not a request.
        """
        firmware = self.scope.firmware
        unmet = None
        try:
            firmware.request_now(board)
        except (FirmwareUpdateRefusedError, BoardBootloaderError) as refused:
            # An LED board's request goes at the next start whatever it ends
            # in, so a person is never left with one to withdraw.
            if board == Board.LED and refused.reason == 'no_package':
                return None
            unmet = refused
        waiting = firmware.waiting_request(board)
        if unmet is not None and unmet.reason == 'no_package' and waiting is None:
            return None
        diagnostics = self.scope.diagnostics
        info = diagnostics.led_info if board == Board.LED else diagnostics.motor_info
        # The original firmware states no version; a person tells it apart
        # by its date. A board no firmware answered on states neither.
        if info.firmware_version == ORIGINAL_FIRMWARE:
            stated = info.firmware_date or ORIGINAL_FIRMWARE
        else:
            stated = info.firmware_version
        return FirmwareOffer(
            board=board,
            installed=info.build or stated,
            package_build=read_update_package(board).build,
            needs_lvp=needs_lvp(board),
            waiting=waiting,
            update_at_start=self._firmware_updates_at_start.get(board),
            refusal=(
                unmet
                if self._engineering_mode
                else FirmwareUpdateRefusedError('not_released', board=board)
            ),
        )

    @api(admitted_by=(Admission.GUARDED_WRITE,), wire_allowed_by='allow_firmware_update')
    @_guarded_write
    def request_firmware_update(
        self, board: UpdatableBoard, *, confirmed_needs_lvp: str
    ) -> FirmwareUpdateRequest:
        """Ask for ``board``'s firmware to be updated at LumaViewPro's next start.

        ``request_firmware_updates`` asks for every board of the scope in
        one call. Nothing on the board changes in this session: the request is
        recorded, and the next start of any host on this installation
        installs it before the scope comes up, then reports the outcome
        (``firmware_update_at_start``). A second request for a board replaces its first,
        but for a motor board's update that was begun and did not finish: asked for
        again, it is finished with the board's files its first try kept.
        Nothing is held afterwards: a run started before the next start is
        stopped by the close, as every close stops one. Over REST it is
        served only where the installation's ``rest_api.allow_firmware_update``
        is true (false as shipped); a caller in LumaViewPro's own process is
        not affected.

        Args:
            board: The board, ``led`` or ``motor``.
            confirmed_needs_lvp: The version the offer names as the one the
                board needs afterwards (``FirmwareOffer.needs_lvp``), sent
                back as the person's confirmation.

        Returns:
            FirmwareUpdateRequest: What was recorded.

        Raises:
            HardwareCommandRefusedError: ``'scope_held'``, a run, a
                recording, a home or a diagnostic holds the scope.
            FirmwareUpdateRefusedError: ``'needs_lvp_not_confirmed'``;
                ``'not_released'``, the session is not in engineering mode;
                ``'board_absent'``, the board is not on this computer;
                ``'no_package'``, the scope has no such board that runs
                LumaViewPro's firmware; ``'another_board_unfinished'``, the
                motor board connected is not the one whose update did not
                finish. Nothing is recorded.
            BoardBootloaderError: ``'two_boards'`` or ``'drive_not_read'``:
                which motor board is meant cannot be told. Nothing is
                recorded.
            InstallationFileError: ``'installation_file_unusable'``, the firmware this LumaViewPro carries
                cannot be read, or is not what its manifest states.
            FirmwareUpdateRecordError: ``'firmware_update_record_unusable'``, the request could not be recorded,
                or the motor board's record there before could not be read.
        """
        return self._firmware_updates_requested(
            {board: confirmed_needs_lvp}, member='request_firmware_update'
        )[board]

    @api(admitted_by=(Admission.GUARDED_WRITE,), wire_allowed_by='allow_firmware_update')
    @_guarded_write
    def request_firmware_updates(
        self, confirmed_needs_lvp: Mapping[UpdatableBoard, str]
    ) -> dict[Board, FirmwareUpdateRequest]:
        """Ask for the firmware of every board named to be updated at LumaViewPro's next start.

        What ``request_firmware_update`` does for one board, for several in
        one call: every board is judged before any is recorded, so where one
        is refused none is asked for. The next start installs them one after
        the other, the LED board first, and reports each. Over REST it is
        served only where ``request_firmware_update`` is.

        Args:
            confirmed_needs_lvp: By board, ``led`` or ``motor``, the version
                its offer names as the one it needs afterwards
                (``FirmwareOffer.needs_lvp``), sent back as the person's
                confirmation. A board not named is not asked for.

        Returns:
            dict[Board, FirmwareUpdateRequest]: What was recorded, by board.

        Raises:
            ArgumentRefusedError: ``'missing_key'``, no board is named;
                ``'not_offered'``, a board named is not ``led`` or
                ``motor``. Nothing is recorded.
            HardwareCommandRefusedError: ``'scope_held'``, a run, a
                recording, a home or a diagnostic holds the scope.
            FirmwareUpdateRefusedError: ``'needs_lvp_not_confirmed'``,
                ``'not_released'``, ``'board_absent'``, ``'no_package'`` or
                ``'another_board_unfinished'``, as
                ``request_firmware_update``, for the first board refused, its
                ``board``. Nothing is recorded.
            BoardBootloaderError: ``'two_boards'`` or ``'drive_not_read'``:
                which motor board is meant cannot be told. Nothing is
                recorded.
            InstallationFileError: ``'installation_file_unusable'``, the firmware this LumaViewPro carries
                cannot be read, or is not what its manifest states. Nothing
                is recorded.
            FirmwareUpdateRecordError: ``'firmware_update_record_unusable'``, the motor board's record there
                before could not be read, and nothing is recorded; or a
                request, its ``board``'s, could not be recorded, and one
                recorded before it waits (``FirmwareOffer.waiting``).
        """
        if not confirmed_needs_lvp:
            raise ArgumentRefusedError(
                'missing_key', argument='confirmed_needs_lvp', value=confirmed_needs_lvp
            )
        return self._firmware_updates_requested(
            {
                refuse_unless_offered(
                    Board,
                    board,
                    f'confirmed_needs_lvp[{board!r}]',
                    within=(Board.LED, Board.MOTOR),
                ): version
                for board, version in confirmed_needs_lvp.items()
            },
            member='request_firmware_updates',
        )

    def _firmware_updates_requested(
        self, confirmed_needs_lvp: Mapping[Board, str], *, member: str
    ) -> dict[Board, FirmwareUpdateRequest]:
        """Judge the update of every board named, then record each; ``member`` is the call a refusal names."""
        holder = self._activity_claim.holder
        if holder is not None:
            raise HardwareCommandRefusedError(
                'scope_held', member, holder.kind, holder_trigger=holder.run_started_by
            )
        firmware = self.scope.firmware
        requests = {}
        for board, confirmed in confirmed_needs_lvp.items():
            if confirmed != needs_lvp(board):
                raise FirmwareUpdateRefusedError('needs_lvp_not_confirmed', board=board)
            if not self._engineering_mode:
                raise FirmwareUpdateRefusedError('not_released', board=board)
            requests[board] = firmware.request_now(board)
        for board, request in requests.items():
            firmware.record_request(board, request)
        return requests

    @api(admitted_by=(Admission.GUARDED_WRITE,), wire_allowed_by='allow_firmware_update')
    @_guarded_write
    def withdraw_firmware_update(self, board: UpdatableBoard) -> None:
        """Withdraw ``board``'s firmware update waiting for the next start, if one is.

        A motor board's update that was begun and did not finish is withdrawn
        too, as for a mainboard since replaced, and no start tells of it
        again. Where it had changed the board, that is reported
        (``firmware_update_withdrawn``) with the folder the board's files are
        kept in, which stays. A request whose record cannot be read is
        withdrawn too, and reported (``firmware_update_withdrawn_unread``),
        since it may have. Over REST it is served only where
        ``request_firmware_update`` is.

        Args:
            board: The board, ``led`` or ``motor``.

        Raises:
            FirmwareUpdateRecordError: ``'firmware_update_record_unusable'``, the request's record could not be
                removed.
        """
        to_tell = self.scope.firmware.withdraw_request(board)
        if to_tell is not None:
            notifications.report_outcome(to_tell, solicited=True, category='Firmware')

    @api
    @property
    def control(self) -> ControlSession | None:
        """The control session held now, None when none is.

        Raises:
            Nothing.
        """
        return self._activity_claim.control

    @api(reads=True)
    def held_by_other(self, run: 'Operation | None' = None) -> bool:
        """Whether the scope is held by anything but ``run``, the operation a run member returned.

        What to check before offering a second run, while ``run`` itself
        stays stoppable (``live_work`` names what holds the scope). A held
        control session holds it for every caller, its holder included, as
        ``controls_lock`` counts one (``control`` names it).

        Args:
            run: The operation a run member returned, whose own hold is not
                counted. None, the default, asks whether anything holds the
                scope at all.

        Raises:
            Nothing.
        """
        return self._sequenced_capture_runner.held_by_other(run)

    @api
    def last_run(self) -> 'Operation[RunOutcome] | None':
        """The last run's operation, live or ended, whoever started it; None before any run.

        Every ``ProtocolRunner`` start is a run: a scan, a protocol, a
        composite, an autofocus, a z-stack. A client that learns of a run
        from the ``status`` edges -- one the GUI, a script or the SDK
        started -- reads it here. Over REST it answers the run's job id,
        whoever started the run; a run that has already ended answers its
        job with its outcome, so a short run is not missed. Its per-step
        events go only to its starter.

        A POST, not a read: it hands out a running call. A finished job a
        client forgot is held again when this names it, so its id is read.

        Raises:
            Nothing.
        """
        return self._sequenced_capture_runner.last_run_operation()

    # ------------------------------------------------------------------
    # Run-state facts and derivations
    #
    # Each FACT has exactly one owner (the claim, the recording engine,
    # the file writer, the scope config); everything a consumer needs is
    # a synchronous DERIVATION over them. All reads are lock-free
    # attribute/queue reads, so these properties are safe from any
    # thread, including inside a transition listener.
    # ------------------------------------------------------------------

    @api(in_process=True)
    @property
    def live_work(self) -> LiveWork:
        """Everything the session is still doing, each piece from its owner.

        What holds the scope (a run, a recording, a home, a diagnostic and
        any run acting under its lent claim -- and a run starting or
        unwinding with no holder yet or any more);
        then what finishes after it lets go: a recording's file, a run's
        video steps, a finished run's images and its post-run builds;
        post-processing builds running and queued; a support report or logs
        zip; a plugin's run, from its press to its end; a still
        being taken and saved (``manual_capture``'s), a sum with the frames
        it still has to take. Each item says how much it has left,
        a build how far it has got, and a run's images the write that is
        stuck, once one is. Read from any thread; its ``lifecycle`` is
        ``CLOSING`` while the close runs and ``CLOSED`` once the session has
        shut down. A wire client reads it in ``status``.

        Raises:
            Nothing.
        """
        work: list[WorkItem] = []
        runner = self._sequenced_capture_runner
        holder = self._activity_claim.holder
        if holder is not None:
            work.append(self._holder_work(holder))
            # A run lent the holder's claim (an autofocus inside a
            # diagnostic) holds no claim of its own, so it is named here
            # beside the activity it runs inside.
            lent_run = self._activity_claim.run_holder
            if lent_run is not None and lent_run is not holder:
                work.append(self._holder_work(lent_run))
        elif runner.run_live:
            work.append(WorkItem(live_work.WorkKind.PROTOCOL, 'Starting or ending a run'))
        work.extend(self._finishing_work())
        work.extend(self.post_processing.work())
        # One item for each under way: the count is of pieces of work, not
        # of what one piece has left.
        for kind, count in self._counted_work_now().items():
            work.extend(WorkItem(kind, _WORK_WORDS[kind]) for _ in range(count))
        panel_run = None if self._plugins is None else self._plugins.panels.live_run_named()
        if panel_run is not None:
            work.append(WorkItem(live_work.WorkKind.PLUGIN_RUN, f'Running {panel_run}'))
        if self.manual_capture.in_flight:
            work.append(self._still_work(self.manual_capture.sum_progress))
        return LiveWork(work=tuple(work), lifecycle=self._activity_claim.lifecycle)

    @staticmethod
    def _still_work(progress: SumProgress | None) -> WorkItem:
        """The still being taken or saved, with the frames its sum still has to take while it takes them."""
        if progress is None:
            return WorkItem(live_work.WorkKind.STILL, 'Capturing a still')
        left = progress.of - progress.kept
        return WorkItem(
            live_work.WorkKind.STILL,
            'Capturing a summed still',
            left=left or None,
            total_count=progress.of,
        )

    def _holder_work(self, holder: ActivityHolder) -> WorkItem:
        """What holds the scope as a status, with how long it has recorded when it is recording."""
        kind = holder.kind
        if kind == live_work.WorkKind.RECORDING:
            recording = self.manual_recording
            if recording.is_recording:
                return WorkItem(
                    kind, 'Recording', elapsed_s=recording.elapsed_s, keeps_captures=True
                )
            # The claim is held from the press through the recording's
            # set-up, before its first frame, and again while the frames it
            # took are written after it stops; it is let go before the file
            # is closed.
            if recording.is_draining:
                return WorkItem(kind, 'Stopping the recording', keeps_captures=True)
            return WorkItem(kind, 'Starting the recording', keeps_captures=True)
        if kind == live_work.WorkKind.PROTOCOL:
            doing = holder.run.mode.doing
            step = self._sequenced_capture_runner.recording_video_step
            if step is not None:
                return WorkItem(
                    kind,
                    f'{doing}, recording video',
                    elapsed_s=step.elapsed_s,
                    total_s=step.total_s,
                    keeps_captures=holder.run.keeps_captures,
                )
            return WorkItem(kind, doing, keeps_captures=holder.run.keeps_captures)
        return WorkItem(kind, _WORK_WORDS[kind])

    def _finishing_work(self) -> list[WorkItem]:
        """What finishes after its activity stops: a recording's frames and file, a run's video and images.

        A recording's frames drain with its claim still held; its file is
        closed after the claim is let go. Read lock-free, and never through the activity claim, so the claim
        can ask it under its own lock (``take_control``).
        """
        work: list[WorkItem] = []
        runner = self._sequenced_capture_runner
        recording = self.manual_recording
        # A recording is listed for as long as it is finishing: the close and
        # the control session wait on it. Its frames left, and the discard of
        # them, only while they are being written; after that it is closing
        # its file or building its stack, which the lane's own item names.
        if recording.is_busy and not recording.is_recording:
            draining = recording.is_draining
            work.append(
                WorkItem(
                    live_work.WorkKind.RECORDING_FINISH,
                    "Saving the recording's frames" if draining else 'Finishing the recording',
                    left=recording.pending_writes if draining else None,
                    discardable=draining,
                )
            )
        if runner.video_drain_busy:
            draining = runner.video_draining
            work.append(
                WorkItem(
                    live_work.WorkKind.RUN_VIDEO_FINISH,
                    ("Saving the run's video frames" if draining else "Finishing the run's video"),
                    left=runner.video_pending_writes if draining else None,
                    discardable=draining,
                )
            )
        files = self._draining_batch()
        if files is not None:
            from _lumascope.modules.protocol_image_writer import WRITE_STALL_FATAL_S

            work.append(
                WorkItem(
                    live_work.WorkKind.RUN_FILES,
                    "Saving the run's images",
                    left=files.pending,
                    stuck_write=(
                        files.describe_stuck_write() if files.stalled(WRITE_STALL_FATAL_S) else None
                    ),
                )
            )
        return work

    @api
    @property
    def status(self) -> Status:
        """What the scope is doing: its work, its axes and its camera, in one read.

        The read a client makes first and polls as its health check. Each
        field comes from its owner, one after another rather than under one
        lock (``Status``); no field does serial I/O. The parts not connected
        now are ``Lumascope.unconnected_parts``; what bring-up found of each,
        ``bring_up_record``.

        Raises:
            Nothing.
        """
        return self.status_at_edge()()

    def status_at_edge(self) -> Callable[[], Status]:
        """The status as of now but for the camera's answer, which the returned call reads.

        For a run-state listener, which is told on the thread making the
        transition and must not wait there: every field but
        ``camera_streaming`` is read on the calling thread, at the edge, and
        the camera is asked when the call is made, on a thread that may
        wait (a grab stop holds the camera SDK for as long as the camera
        takes to stop). ``status`` makes the call at once.

        Raises:
            Nothing.
        """
        at_edge = {
            'live_work': self.live_work,
            'controls_lock': self.controls_lock,
            'control': self._activity_claim.control,
            'something_to_stop': self.something_to_stop,
            'run_refused': self._sequenced_capture_runner.state_refusal(self._activity_claim),
            'axis_positions': self.scope.motion.axis_positions,
            'turret_status': self.scope.motion.turret_status,
            'host_reading': self._host_reading,
            'slow_camera_stop': self.scope.imaging.slow_camera_stop,
            'simulator_tier': self._simulator_tier_run,
        }
        return lambda: Status(**at_edge, camera_streaming=self._camera_streaming())

    def _camera_streaming(self) -> bool | None:
        """Whether the camera is grabbing, or None when it did not answer.

        The one reader of the streaming state for ``status``, its run-state
        edge and bring-up's last line. None of them is a caller a failed read
        can be raised to, so the failure is reported once, log only, and the
        answer is None: one ERROR line per failed read per ask, at the rate
        the askers ask (a client's poll, the event stream).
        """
        try:
            return self.scope.imaging.read_streaming()
        except HardwareError as failed:
            notifications.report_outcome(failed, solicited=False, category='Camera', log_only=True)
            return None

    @contextlib.contextmanager
    def _count_in_flight(self, kind: str):
        """Count a support report, logs zip, plugin run or skipped startup motion from its entry to its exit, then tell the status listeners."""
        with self._counted_lock:
            self._counted_work[kind] += 1
        try:
            yield
        finally:
            with self._counted_lock:
                self._counted_work[kind] -= 1
            self._activity_claim.tell_work_ended()

    def _counted_work_now(self) -> dict[str, int]:
        """The counted work in flight, by kind, read at once."""
        with self._counted_lock:
            return dict(self._counted_work)

    @api(in_process=True)
    @contextlib.contextmanager
    def plugin_run_in_flight(self) -> Iterator[None]:
        """Deprecated, removed in 5.0.0: count a plugin's run as live work from entry to exit, entered and left on any threads.

        Use a panel's run instead (``PanelRegistry.start_run``), which is
        live work named for the plugin and the run, and which the close
        stops and waits for. Until its removal this works as it did in
        4.0, and each entry gives a ``FutureWarning``.

        For a plugin whose run starts on one thread and ends on a worker it
        starts: entered at the press, before the worker, and left as the
        worker ends, so ``live_work`` names the run
        across the gap before its own claim and after it -- a confirmation
        asked first, the worker's end. A run that holds a claim takes it as
        it always did; this holds no claim and refuses nothing, and the
        close waits for it as for any live work, after the plugins are told
        to stop.

        Raises:
            Nothing.
        """
        # Level 3 is the plugin's own ``with`` line: this generator, then
        # contextlib's ``__enter__``, stand between.
        warnings.warn(
            'ScopeSession.plugin_run_in_flight is deprecated and is removed in 5.0.0: '
            "use a panel's run (PanelRegistry.start_run), which is live work by itself.",
            FutureWarning,
            stacklevel=3,
        )
        with self._count_in_flight(live_work.WorkKind.PLUGIN_RUN):
            yield

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def discard_pending_video(self) -> None:
        """Drop every video frame not yet written, a manual recording's and a run's.

        For a close or any caller that will not wait on the video frames
        ``live_work`` lists; each file is finished with the frames already
        on disk. It does not wait for a frame a writer is already writing:
        that frame may land after the file is finished, one per writer at
        most, on disk but uncounted by the manifest and unnamed in
        ``RecordingFinished.files``.

        Raises:
            Nothing.
        """
        self.manual_recording.discard_pending()
        self._sequenced_capture_runner.discard_video_pending()

    def _draining_batch(self) -> 'RunWriteBatch | None':
        """A finished run's write batch from the run's end until its last file is written; else None.

        None while the run is live -- the run's own state answers then --
        and once its files are all on disk or given up on.
        """
        batch = self._sequenced_capture_runner.write_batch()
        return batch if batch is not None and batch.draining else None

    @api(in_process=True)
    @property
    def controls_lock(self) -> ControlsLock:
        """Which of a person's controls the Session locks now, and why: its editing policy, not a refusal.

        The run controls are held by a run by its kind, a diagnostic as one
        (a characterization and the support report share its claim), a
        home, a finished run's files still writing, or a control session;
        the capture, stage, channel and protocol controls also by a live
        manual recording. A wire client reads it in ``status``. It locks for the holder of a control session too:
        it is the GUI's editing policy, and the GUI is never the holder.

        Raises:
            Nothing.
        """
        holder = self._activity_claim.holder
        if holder is not None and holder.kind in SCOPE_HOLDING_KINDS:
            run_named = f'{the_holder_named(holder)} is in progress.'
        elif self._draining_batch() is not None:
            run_named = "A protocol's files are still being written."
        else:
            run_named = None
        control = self._activity_claim.control
        return ControlsLock(
            run_named=run_named,
            control_named=f'{control.name} has remote control.' if control is not None else None,
            recording=self.manual_recording.is_recording,
        )

    @api(in_process=True)
    @property
    def something_to_stop(self) -> bool:
        """Whether ``MotionAPI.stop_motion`` has anything to stop now (the window's STOP lights on it).

        True while anything holds the scope -- a run, a home, a diagnostic,
        a manual recording -- or a run is starting or unwinding with no
        holder; while a plugin's run is live, held or not (its setup
        question, before its claim, after it); while any axis or the
        turret moves or homes; and while any axis's position is unknown on
        a connected motor board, since the API cannot then say the stage
        is at rest. False otherwise: while
        the only work under way is work STOP does not stop (a finished
        run's files, a build, a still), and with the motor board lost and
        nothing running, when a press would only be refused. A wire client
        reads it in ``status``.

        Raises:
            Nothing.
        """
        if self._activity_claim.holder is not None or self._sequenced_capture_runner.run_live:
            return True
        if self._plugins is not None and self._plugins.panels.live_run_named() is not None:
            return True
        motion = self.scope.motion
        if motion.is_any_axis_moving():
            return True
        return self.scope.motor_connected and bool(motion.axes_without_position)

    def in_flight_named(self) -> list[str]:
        """What a gesture started that is still running, each as a sentence; empty when nothing is.

        The read a walk's ``wait`` makes before its next step, and the
        one place the answer is composed, so the GUI reads nothing below the
        Session: what holds the scope (``controls_lock``); each queued
        lane with a task running or queued, since a turret pick or a build
        blocks on its lane; an axis still traveling, since a jog, a go-to
        or a stage click starts its move on the lane and the lane is idle
        while the stage moves; an autofocus sweep, which holds no scope
        claim; a plugin run from its press to its end
        (``plugin_run_in_flight``), which holds its claim for only part of
        that. A plugin panel's run is named once, by the plugin-run lane's
        line, whose task is named for the plugin and the run.
        """
        still = []
        holding = self.controls_lock.run_named
        if holding is not None:
            still.append(holding)
        for name, lane in self.executor_bundle.queued_executors():
            if lane.is_busy():
                still.append(f'the {name} lane ({lane.describe_running_task()})')
        if self.scope.motion.is_any_axis_moving():
            still.append('an axis moving')
        if self.autofocus_thread.is_running:
            still.append('an autofocus sweep')
        if self._counted_work_now()[live_work.WorkKind.PLUGIN_RUN]:
            still.append('a plugin run')
        return still

    @api(in_process=True, event=Status)
    def add_status_listener(self, listener: Callable[[], None]) -> None:
        """Call ``listener()`` once now and again at each change of ``status``'s run state.

        Work the status lists is told as it ends too -- a still, a
        composite's merge, a support report, a plugin's run -- so once
        nothing is under way, the last status read here lists no work.

        Over REST, the event stream sends the session's ``status`` at each
        change, in the order the changes happen: every field read at the
        edge but the camera's, which is asked just after; a field that
        changes with no edge (an axis, a part, the camera) is as of that
        edge.

        The listener may read anything the session answers, and may stop
        the run or the recording it hears begin: the start still returns
        its operation, which ends as stopped. It is called on the thread
        that made the change, before the call that made it returns. Two
        threads may call it at once; it is then called once more after
        both, so a program that keeps what it read keeps the newer.

        Args:
            listener: Called with no arguments at each run-state transition,
                and once now; it re-reads whatever state it shows. Changes
                made in one step are one call.

        Raises:
            Nothing.
        """
        self._run_state_listeners.append(listener)
        listener()

    @api(in_process=True)
    def remove_status_listener(self, listener: Callable[[], None]) -> None:
        """Stop telling ``listener`` of run-state transitions; a listener never added is a no-op.

        Args:
            listener: The callable ``add_status_listener`` registered.

        Raises:
            Nothing.
        """
        with contextlib.suppress(ValueError):
            self._run_state_listeners.remove(listener)

    @api(in_process=True)
    def start_fan_watch(self, listener: Callable[[FanState], None]) -> Operation[None]:
        """Start reading the fans, now and once a second after, handing each answer to ``listener``; returns its ``Operation``, whose ``stop()`` ends it.

        The board counts its tachometer once a second, so the count a set
        leaves settles over the
        reads that follow it, and a faster read would return the same count.
        The first read is ``MotionAPI.read_fans`` on the calling thread,
        before this returns, so it refuses and fails as that read does and
        nothing is started; each later read is on the session's scheduler,
        and a read still out holds back the next. A listener that draws
        hands the answer to its own thread. A REST client polls
        ``read_fans`` at its own rate instead.

        A later read that fails is reported once, as nobody's request, and
        the watch ends with that failure; a new watch reads again. The
        session's shutdown stops every watch still running.

        Args:
            listener: Called with each ``FanState``: the first on the
                calling thread, the rest on the scheduler's.

        Returns:
            Operation[None]: The watch: ``stop()`` ends it, settled with
            None; ended by a failed read, it raises that read's error.

        Raises:
            HardwareCommandRefusedError: ``'scope_disconnected'`` after the
                scope's shutdown; ``'not_connected'`` or ``'axis_absent'``,
                no motor controller; ``'not_on_this_scope'``, a controller
                whose firmware drives no fan; ``'fans_not_known'``, the
                controller did not state its fans. Nothing was started.
            SessionClosingError: ``'session_closing'``, the session's close
                has begun. The first read may have reached ``listener``;
                nothing was started.
            BoardNoReplyError: ``'board_no_reply'``, the first read was not
                answered. Nothing was started.
            BoardPortFailedError: ``'board_port_failed'``, the port to the
                board failed or is not open. Nothing was started.
            BoardReplyUnreadableError: ``'board_reply_unreadable'``, the
                first answer could not be read. Nothing was started.
            BoardReportedError: ``'board_reported_error'``, the board
                refused the first read. Nothing was started.
        """
        read = self.scope.motion.read_fans
        listener(read())
        with self._fan_watches_lock:
            self._refuse_once_closing('start_fan_watch')
            watch = _FanWatch(read, listener, self._scheduler, self._fan_watches.discard)
            self._fan_watches.add(watch)
        return watch.operation

    def _run_went_idle(self) -> None:
        """The engine's run has ended: release any claim waiting on it, then tell the listeners.

        Told through the claim, as every edge is: its tells are what keep
        two made at once from leaving a listener with the older state.
        """
        with self._release_at_run_idle_lock:
            waiting, self._release_at_run_idle = self._release_at_run_idle, []
        for held in waiting:
            held.release()
        self._activity_claim.announce()

    def _scope_changed_hands(self) -> None:
        """The scope was taken, let go or changed by its holder.

        The next go-to-step is a first visit, and the objective question is
        owed another ask. The ask itself waits for the tell: this runs under
        whatever lock the announcing thread holds, so it only stores.
        """
        self._last_step_gone_to = None
        self._objective_ask_owed = True

    def _panel_run_changed(self, state: 'PanelRunState') -> None:
        """Tell the status listeners once a panel has no run live: it ended, or its start was refused."""
        if state.run_name is None:
            self._activity_claim.tell_work_ended()

    def notify_run_state(self) -> None:
        """Notify every run-state listener (level semantics: listeners
        re-read the derivations; an extra notification is harmless).

        Each listener's raise is reported and the rest are still told: no
        caller waits on a notification, so this is where its fault stops.
        """
        from _lumascope.modules.notification_center import notifications

        notifications.tell_listeners(list(self._run_state_listeners), category='Run State')
        # A grant or release, of an activity or a control session, can
        # withhold the question or free it; the end of work that never held
        # the scope cannot. Cleared before the ask, so a change made
        # meanwhile is asked by its own tell.
        if self._objective_ask_owed:
            self._objective_ask_owed = False
            self._ask_objective_question_again()

    @api(in_process=True, event=Notification)
    def add_outcome_listener(self, listener: Callable[['Notification'], None]) -> None:
        """Hear every outcome the scope reports from now on.

        Each ``Notification`` carries its ``kind``, words, ``reason``,
        ``remedy``, ``outcome_id`` and ``shown``: an outcome muted when it
        happened (during an unattended run, as a repeat within 10 s of one
        just shown with the same title, or during shutdown) arrives with
        ``shown`` False, and arrives again with the same ``outcome_id`` and
        ``shown`` True if it is later shown.

        Bring-up has happened by the time a session exists; pass the listener
        to ``create(outcome_listener=...)`` to hear it. The outcomes heard are
        every session's in this process, as the notification center is one
        per process. ``shutdown()`` removes the listener.

        Args:
            listener: Called as ``listener(notification)`` once per delivery,
                on the thread that reported it, so it must return promptly
                and must not wait on the scope.

        Raises:
            Nothing.
        """
        from _lumascope.modules.notification_center import Severity, notifications

        notifications.add_listener(listener, min_severity=Severity.DEBUG)
        self._outcome_listeners.append(listener)

    @api(in_process=True)
    def remove_outcome_listener(self, listener: Callable[['Notification'], None]) -> None:
        """Stop ``listener`` hearing outcomes; a listener never added is a no-op.

        Args:
            listener: The callable ``add_outcome_listener`` (or ``create``'s
                ``outcome_listener``) registered.

        Raises:
            Nothing.
        """
        from _lumascope.modules.notification_center import notifications

        notifications.remove_listener(listener)
        self._outcome_listeners = [cb for cb in self._outcome_listeners if cb != listener]

    @api(in_process=True)
    def start_request[R](
        self,
        call: Callable[[], R],
        *,
        label: str,
        redraw: Callable[[], None] | None = None,
        ahead_of_queue: bool = False,
    ) -> 'Operation[R]':
        """Start a person's request from a window, off its UI thread; report what it raises, then redraw.

        A window's one door for what a person asks of the scope: ``call``
        runs on the session's one ordered worker, so requests run in the
        order they were made and the window's thread stays free while
        each waits on the scope. What ``call`` raises is reported once,
        under ``UI:<label>``, as the person's answer: the outcome
        listeners hear it and the log has it, so the window shows it from
        its listener and writes no handler of its own. The rule a caller
        keeps: return the ``Operation`` your call starts, and its end is
        reported under your label; a call that returns anything else is
        reported at its return alone. ``redraw``, when
        given, then runs once on the UI thread (``set_ui_dispatcher``),
        whatever the outcome, to show the state read back from the API.

        A request sent after an earlier one waits for it, a Stop
        included: ``ahead_of_queue=True`` goes ahead of every request still
        queued, not ahead of the one running. What a request started is
        stopped through the request's own ``Operation.stop()``, which only
        asks and may be called on the window's thread: it stops the
        ``Operation`` the call returns, held while the request is queued or
        its call runs and sent on the moment the call returns, so a scan's
        Stop pressed while the request still moves the stage ends the scan
        before it captures. It does not shorten the call's own waits. A
        window's close is
        ``start_request(session.shutdown, label=...)``, after the person's
        earlier requests, in order; a request sent after it waits for the
        whole close, so the close's escape, ``discard_pending_video``, is
        called directly, never through here.

        Args:
            call: The request, closed over every value the window holds; it
                reads no widget.
            label: The request's name in the log; its outcome's category
                is ``UI:<label>``.
            redraw: Shows the API's state on the UI thread once the request
                has ended; None for none.
            ahead_of_queue: A Stop: ahead of every request still queued.

        Returns:
            The request's ``Operation``, settled before ``redraw`` is run:
            with ``call``'s return (a ``start_`` member's own ``Operation``);
            with what it raised, after it was reported, so reporting it
            again shows nothing; with ``SessionClosingError``
            (``'session_closing'``) when the session closed before it ran.
            Its ``stop()`` stops the ``Operation`` the call returned, before
            and after the request settled; with any other return it stops
            nothing.

        Raises:
            Nothing.
        """
        from _lumascope.modules.gui_request import submit_reported

        return submit_reported(
            call,
            redraw,
            label,
            ahead_of_queue=ahead_of_queue,
            lane=self.executor_bundle.worker_pool,
        )

    @api(in_process=True)
    @staticmethod
    def report_uncaught(exception: Exception) -> None:
        """Report a raise no call caught in a window, once, as a fault nobody asked for.

        A window's toolkit hands what escaped its callbacks to one hook
        (Tk's ``report_callback_exception``, Qt's ``sys.excepthook``); the
        hook passes it here. It is reported under ``UI:UNCAUGHT``: the log
        has it with its traceback and the outcome listeners hear it, so the
        window shows it from its listener. A raise already reported adds
        nothing.

        The policy LVP's own windows keep, which a window's hook states for
        itself: before the window's start has finished, a raise is a start
        that failed, and the window ends; after it, the raise is reported
        here and the loop goes on. Anything not an ``Exception`` (an exit
        request, a ``KeyboardInterrupt``) ends the window and is never
        passed here.

        Args:
            exception: The raise the toolkit's hook received.

        Raises:
            Nothing.
        """
        from _lumascope.modules.notification_center import notifications

        notifications.report_outcome(exception, solicited=False, category='UI:UNCAUGHT')

    # ------------------------------------------------------------------
    # Factory helpers
    # ------------------------------------------------------------------

    @api(in_process=True)
    @staticmethod
    def set_ui_dispatcher(dispatcher: UiDispatcher | None) -> None:
        """Set how the process hands a callback to its UI thread.

        A process has one UI thread, so this is one setting for the process,
        not for a session: every lane's completion callback, every run
        delivery and every listener the GUI marshals reads it at the moment
        it dispatches, whichever session or scope it belongs to. A GUI host
        sets it before it builds a session, and may swap in a dispatcher
        that keeps what it is handed and runs none of it once its loop has
        ended (``UiDispatcher``); a host with no UI thread (a script, a
        REST server) never sets it. Callbacks still waiting for
        the UI thread go to the new dispatcher in their order, or with None
        run here, each raise reported. A raise from ``dispatcher.schedule``
        when this hands them over reaches this call; they keep waiting, and
        setting a dispatcher again hands them over.

        Args:
            dispatcher: What hands each callback to the UI thread:
                ``dispatcher.thread`` is the thread ``schedule`` delivers on,
                and on that thread a waiting form
                (``ProtocolRunner.run_protocol`` and the rest), or
                ``Operation.result()`` or ``Operation.exception()`` on an
                operation not yet done, is refused
                (``BlockingCallRefusedError``, ``'wait_on_ui_thread'``), since
                what it waits for is delivered there. None (the default) calls
                each callback directly on the thread that dispatches it, and
                a callback's raise is reported rather than raised.

        Raises:
            BlockingCallRefusedError: ``'swap_in_delivery'``, called from a
                callback the dispatcher is delivering, since the swap waits
                for that delivery to finish.
        """
        ui_queue._set_ui_dispatcher(dispatcher)

    @api(in_process=True)
    @staticmethod
    def post_to_ui(func: Callable[[], object]) -> None:
        """Run ``func()`` once on the UI thread, after everything posted before it.

        For an event: an operation that ended, an outcome heard, a popup to
        open. Callable from any thread. The post joins the one ordered queue
        LumaViewPro's own callbacks reach the UI thread by (a lane's
        completion, ``start_request``'s ``redraw``), so it runs after every
        one of them posted before it, and never ahead of one. With no
        dispatcher set (``set_ui_dispatcher``) there is no UI thread, and
        ``func`` runs now, on this thread. A raise from ``func`` reaches the
        toolkit's handler for an uncaught raise, as any callback's on that
        thread does; with no dispatcher it is reported.

        Args:
            func: Called with no arguments, once.

        Raises:
            Nothing.
        """
        ui_queue.schedule_ui(lambda dt: func())

    @api(in_process=True)
    @staticmethod
    def post_state_to_ui(key: Hashable, func: Callable[[], object]) -> None:
        """Show the newest state posted under ``key`` on the UI thread: only the newest runs.

        For an update that shows a state (a position, a frame, a progress
        bar) and may be posted faster than the UI thread runs it. One entry
        waits per key, moved to the back of the queue with its newest
        ``func``, so a held-up UI thread holds one entry per state however
        long it waits, the state is shown after every event posted before
        it, and an older value waiting when a newer one arrives is never
        shown. Callable from any thread; with no dispatcher set, ``func``
        runs now, on this thread, as for ``post_to_ui``.

        Args:
            key: Names what the update shows, carrying its owner,
                ``(owner, name)``, so two windows' states never share an
                entry.
            func: Called with no arguments, once each time it runs.

        Raises:
            Nothing.
        """
        ui_queue.schedule_ui_latest(key, lambda dt: func())

    @api(in_process=True)
    @classmethod
    def create(
        cls,
        settings: dict,
        installation_path: FilePath | None = None,
        *,
        simulate: bool = False,
        engineering_mode: bool = False,
        simulated_scope: 'SimulatedScope | None' = None,
        outcome_listener: Callable[['Notification'], None] | None = None,
        settings_file: FilePath | None = None,
        on_progress: ProgressCallback | None = None,
        drawing_gpu: DrawingGpu | None = None,
        plugins: PluginsToLoad | None = None,
    ) -> 'ScopeSession':
        """Build a session and bring its scope up.

        The GUI, REST and scripts all build their session here, passing what
        only a host knows as the keyword arguments below. The session's data
        folder and catalogs are its scope's.

        A process that has not started its logging starts the log folder
        here, as ``load_user_settings`` does; ``lumascope.configure_logging``
        called first starts it earlier, or opens no file. The settings' log
        level and autofocus score log are applied to the process's logging
        first, so every host logs as its settings say, bring-up included.

        The scope is brought up before this returns (configured from the
        settings, the camera's frames started, then BF's stored settings put
        on the camera) and is torn down by ``shutdown()``. A recording scratch an earlier release left in the
        live folder is deleted before anything records.

        Every raise from this call, a refused argument or setting included,
        is reported before it reaches the caller (to the log, and to
        ``outcome_listener`` before it is taken back), so a host shows
        nothing of it itself; one that is not an ``Exception`` (a
        ``KeyboardInterrupt``) is not.

        A window brings its session up with ``start_window_bring_up``, which runs this
        on a thread of its own and returns at once; on the UI thread, which
        bring-up would hold, this is refused.

        Args:
            settings: The user configuration the session configures the
                scope from (``load_user_settings`` reads the installation's).
                The session holds its own copy: the dict stays the caller's,
                unchanged, and a write into it afterwards changes no setting
                (``set_setting`` does). The copy is completed from the
                shipped template as a stored file is, and every value in it
                is held to the ranges a write is.
            installation_path: The installation folder this call builds the
                scope on, the one holding ``data/``; None (the default) is
                the installation LumaViewPro runs from: for a program run
                from the source, the checkout it imports ``lumascope`` from,
                whatever folder it runs in.
            simulate: Build a simulated scope (the model from
                ``settings['microscope']``, the motor board's tier from
                ``settings['simulator_tier']``, the firmware it runs there
                from ``settings['simulator_firmware']``, the LED board's
                from ``settings['simulator_led_firmware']``).
            engineering_mode: The session's engineering mode to begin with;
                a plugin may turn it on as it loads (``plugins``).
            simulated_scope: The scope a simulated session is built as and the
                faults it shows from bring-up on (``SimulatedScope``, the
                simulator surface's); None (the default) is the declared
                model with no fault. Refused unless ``simulate``.
            outcome_listener: Heard from before the scope is built, so it
                hears what bring-up reports; the session's
                ``add_outcome_listener`` says what it receives. When this
                call raises, it takes the listener back once the listener has heard the raise;
                otherwise the session's ``shutdown()`` does.
            settings_file: The file the session saves its settings to,
                one second after the first unsaved write and once at
                ``shutdown()``, whole or not at all; the hosts name the
                installation's ``user_settings_file(installation_path)`` on
                a scope, and none when simulating. None (the default)
                saves nothing: a script's or a test's handed dict stays in
                memory. Writes are kept unsaved while the settings are
                provisional, and the session says so once
                (``'settings_provisional'``), and when the scope found no
                hardware at bring-up, which it logs. Saving starts once
                the scope is up, so a factory that raises writes no file.
            on_progress: Told before each of bring-up's steps (each part
                connected, then the scope configured), with the share of
                the steps already done, and the step's words: 0, 25, 50 and
                75 for the four steps, since each is told as it begins, the
                plugins' load (``plugins``) at 75 too; no
                100 is told, as this call's return is bring-up's end. On
                this call's thread, so a caller running this off its UI
                thread can say what bring-up is doing. A raise from it is a
                raise from here, reported and torn down as any other; a
                ``concurrent.futures.CancelledError`` is logged and never
                shown (``start_window_bring_up``'s ``stop()`` raises one).
                None (the default) reports the steps to the log only.
            drawing_gpu: The GPU the host's window draws on, as its OpenGL
                context names it, read on the thread that owns the context;
                the startup reading judges it against the discrete GPU of a
                PC Windows types as hybrid. None (the default) for a host with no
                window: nothing drawn is judged.
            plugins: The plugins to load into the session, once its scope is
                up and before this returns (``PluginsToLoad``): the installed
                ones, then the built-ins. Each plugin's ``register`` is
                handed the session as its ctx, on this call's thread. A
                plugin that does not load is reported and the rest load;
                ``plugin_health`` keeps why. None (the default) loads none,
                and the session has none (``session.plugins`` is None).

        Raises:
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_window_bring_up``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was started.
            ArgumentRefusedError: ``'not_an_installation'``, an ``installation_path``
                that holds no ``data/settings.json`` template.
                ``'wrong_kind'``, a block of ``settings`` that is not the
                kind the shipped template holds (``argument`` names it).
                ``'gain_range_inverted'``, the auto-gain range in
                ``settings`` with its minimum gain above its maximum
                (``argument`` names ``auto_gain``).
                ``'needs_simulated_scope'``, ``simulated_scope``
                without ``simulate``: a real scope's file lane writes to a
                real drive, and only a simulated scope's boards and camera
                take a fault. The rest are of ``simulated_scope`` alone:
                ``'needs_simulated_camera'``, the record's
                ``focal_spread_um`` or
                ``camera_supports_high_conversion_gain`` for a model simulated with an FX2
                or with ``camera_present`` False (``argument`` names the
                scope's ``sim_focal_spread_um`` or
                ``sim_camera_supports_high_conversion_gain``).
                ``'not_injectable_on_board'``, its
                ``refused_camera_writes`` or
                ``classic_running_lumaview_firmware`` for a scope whose
                board or camera cannot show it;
                ``'fault_unknown'``, its
                ``refused_camera_writes`` with
                ``camera_present`` False, a camera the scope does not have;
                ``'fault_bound'``, a
                refusal's count below 1; ``'not_offered'``, a node or an
                answer the camera's write does not give.
                ``'needs_simulated_firmware'``, the record's ``unit_config``
                for a scope whose motor board runs no simulated motor
                firmware: the ``fast`` simulator tier (chosen, or run
                where this machine has no MicroPython runtime, which the
                words then say) or a model with no EL-0940 motor board;
                ``'missing_key'`` or ``'wrong_kind'``, a ``unit_config``
                without the ``Microscope``, ``Axis Present`` or ``IniFiles``
                the simulator boots it by (``IniFiles`` on the field
                firmware alone), on the field firmware one marking no axis
                present, or on the 5.0 firmware one no unit file can be made
                from;
                ``'not_offered'``, a register table its ``IniFiles`` names
                that the simulated firmware does not carry (``argument``
                names the scope's ``sim_unit_config`` throughout);
                ``'needs_simulated_firmware'``, the record's ``motor_fan``
                for a scope whose motor board is not the simulated 5.0
                motor firmware (``argument`` ``sim_motor_fan``).
            SettingRefusedError: ``'wrong_kind'`` or ``'out_of_range'``, a
                value in ``settings`` the writer refuses: a dict handed to a
                session is a write of every key at once, held to the same
                ranges.
            ScopeInUseError: ``'scope_in_use'``, a session with
                ``simulate=False`` asked for while another LumaViewPro, REST
                server or script drives the microscope, or while another
                real scope in this process is open. Nothing was opened.
            CatalogNameRefusedError: ``'model_unknown'``, the scope is to
                be built as a model the catalog does not list: the stored
                ``microscope`` with no motor board reporting a model to stand
                in its place, or, for a simulated scope, ``simulated_scope.model``
                (``argument`` names the stored setting or ``simulated_scope``).
                Nothing it started is left running.
            InstallationFileError: ``'installation_file_unusable'``, an installation data file the scope is
                built from is missing, unreadable, or not the shape its
                reader needs; ``file_path`` names it. The installation is at
                fault, not ``settings``. Nothing it started is left running.
            DriverNotLiveError: with ``simulate``, a simulated board that
                never answered as the scope came up. Nothing it started is
                left running.
        """
        return cls._compose(
            cls._handed(settings, installation_path, settings_file, engineering_mode),
            installation_path,
            simulate=simulate,
            simulated_scope=simulated_scope,
            outcome_listener=outcome_listener,
            on_progress=on_progress,
            drawing_gpu=drawing_gpu,
            plugins=plugins,
        )

    @staticmethod
    def _handed(
        settings: dict,
        installation_path: FilePath | None,
        settings_file: FilePath | None,
        engineering_mode: bool,
    ) -> 'Callable[[pathlib.Path], _BroughtUpFrom]':
        """The source ``_compose`` brings a dict handed in up from, saved to ``settings_file``."""

        def source(root: pathlib.Path) -> _BroughtUpFrom:
            # The one preparation every settings dict gets: a dict a caller
            # hands in is completed from the shipped template as the file is,
            # so nothing below hedges for a key it lacks, and is held to the
            # writer's ranges as a write is. On a copy: the store is the
            # session's alone, so a write into the caller's dict reaches no
            # setting past set_setting's checks.
            template = settings_init.load_template(
                logger, settings_init.handed_installation_template(installation_path)
            )
            prepared = settings_init.prepare_loaded(
                logger, copy.deepcopy(settings), template, str(root), source='settings', handed=True
            )
            return _BroughtUpFrom(prepared, settings_file, engineering_mode)

        return source

    @classmethod
    def _compose(
        cls,
        source: 'Callable[[pathlib.Path], _BroughtUpFrom]',
        installation_path: FilePath | None,
        *,
        simulate: bool,
        simulated_scope: 'SimulatedScope | None',
        outcome_listener: Callable[['Notification'], None] | None,
        on_progress: ProgressCallback | None,
        drawing_gpu: DrawingGpu | None,
        plugins: PluginsToLoad | None,
    ) -> 'ScopeSession':
        """``create``'s bring-up, from what ``source`` gives for the installation's root.

        ``source`` runs inside the region the listener hears, after the log
        is started, so a settings read that fails is reported as every raise
        of bring-up's is.
        """
        from _lumascope.lvp_logger import log_environment_banner, start_session_logging, version
        from _lumascope.modules.app_environment import camera_sdk_probe
        from _lumascope.modules.lumascope_api._lumascope import driver_availability_lines
        from _lumascope.lib.build_files import build_root
        from _lumascope.modules.path_utils import get_source_root

        from _lumascope.modules.notification_center import Severity, notifications

        # Heard from before anything that can raise, so the listener hears
        # every raise of this call's.
        if outcome_listener is not None:
            notifications.add_listener(outcome_listener, min_severity=Severity.DEBUG)
        # What the settings preparation replaced, told once, with what
        # bring-up replaced, however this ends.
        replaced = []
        # What this factory has started, bound as each part comes up: a raise
        # from any step below stops exactly these, the session's shutdown
        # once the session holds them, so no step can sit outside the undo.
        scope = executor_bundle = autofocus_thread = session = None
        try:
            # Inside, so the refusal is reported as every raise of this
            # call's is; nothing is started before it.
            refuse_waiting_on_this_thread('create')
            # The startup reading's window opens first, so it holds the whole
            # bring-up: from create's return to a non-homing host's settle is
            # too short to read another program's share in.
            host_opened = host_resources.read_host(None, read_gpus=False)

            # Every host builds its session here, so the process's environment
            # is logged here, once, before anything below can refuse: a log from
            # the REST server, a script or a probe names its host, build, camera
            # SDKs and drivers as the GUI's does, a bring-up that fails included.
            # The build's own files (version.txt, build_id.txt) ship in the build
            # root, never in the data folder ``installation_path`` names. A session's
            # first call starts the log folder, unless the process already has.
            start_session_logging()
            log_environment_banner(
                str(build_root()), version, camera_sdk_probe(), driver_availability_lines()
            )

            if simulated_scope is not None and not simulate:
                raise ArgumentRefusedError(
                    'needs_simulated_scope', argument='simulated_scope', value=simulated_scope
                )
            if simulated_scope is None:
                from _lumascope.modules.lumascope_api.simulation import SimulatedScope

                simulated_scope = SimulatedScope()
            root = get_source_root(installation_path)
            settings, settings_file, engineering_mode = source(root)
            # Taken before the dict is any session's store: what its load
            # found, carried in the dict so no other load's can reach this
            # session -- the old channel blocks it renamed, for the bring-up
            # to place by the unit; the stored values it replaced, told once
            # however this ends; the user's file it set aside, the session's
            # own verdict that it is provisional.
            old_channel_blocks = settings_init.take_old_channel_blocks(settings)
            replaced = settings_init.take_stored_replacements(settings)
            set_aside = settings_init.take_set_aside(settings)
            from _lumascope.lib import log_helpers

            # This session's bring-up starts here, whatever an earlier session in
            # the process left: its serial, camera and api traffic is kept in
            # bringup.log until its own startup motion ends.
            log_helpers.begin_bring_up()
            _apply_logging(settings)
            _apply_profile_trace(settings)
            _apply_memory_profile(settings)
            _apply_handle_trace(settings)
            import _lumascope.modules.lumascope_api as lumascope_api

            tier_run = cls._simulator_tier(settings) if simulate else None
            scope = lumascope_api.Lumascope(
                simulate=simulate,
                configured_model=settings.get('microscope'),
                sim_model=simulated_scope.model,
                sim_tier=tier_run or SimulatorTier.FAST,
                installation_path=root,
                sim_camera_stall=simulated_scope.camera_stall,
                sim_focal_spread_um=simulated_scope.focal_spread_um,
                sim_camera_present=simulated_scope.camera_present,
                sim_slide=simulated_scope.slide_on_stage,
                sim_drift=simulated_scope.drift,
                sim_camera_supports_high_conversion_gain=simulated_scope.camera_supports_high_conversion_gain,
                sim_unit_config=simulated_scope.unit_config,
                sim_motor_fan=simulated_scope.motor_fan,
                sim_firmware=(
                    SimulatorFirmware(settings['simulator_firmware'])
                    if simulate
                    else SimulatorFirmware.FIELD
                ),
                sim_led_firmware=(
                    SimulatorFirmware(settings['simulator_led_firmware'])
                    if simulate
                    else SimulatorFirmware.FIELD
                ),
                sim_camera_usb_bindings=simulated_scope.camera_usb_bindings,
                sim_classic_running_lumaview_firmware=simulated_scope.classic_running_lumaview_firmware,
                sim_classic_held_by_another_program=simulated_scope.classic_held_by_another_program,
                sim_unidentified_usb_devices=simulated_scope.unidentified_usb_devices,
                sim_boards_without_firmware=simulated_scope.boards_without_firmware,
                sim_empty_led_channels=simulated_scope.empty_led_channels,
                on_progress=on_progress,
                _composition=COMPOSED_BY_CREATE,
            )
            # Armed before the bring-up below, which is what they are for.
            if simulated_scope.model_answer is not None:
                scope.simulation.answer_model(simulated_scope.model_answer.model)
            if simulated_scope.refused_stream_starts != 0:
                scope.simulation.refuse_stream_start(simulated_scope.refused_stream_starts)
            for refusal in simulated_scope.refused_camera_writes:
                scope.simulation.refuse_camera_write(refusal.node, refusal.answer, refusal.count)
            for failure in simulated_scope.refused_camera_reads:
                scope.simulation.refuse_camera_read(failure.node, failure.answer, failure.count)

            from _lumascope.modules.executor_registry import create_default

            # Built and started here, the display thread left for a host
            # with a display to start.
            executor_bundle = create_default(
                scope.io_lane(),
                scope.camera_lane(),
                scope.motion_lane(),
            )

            # Service registration (the camera override key) happens in
            # __init__ for every session-composed scope -- nothing here.

            autofocus_runner, autofocus_thread = cls._build_autofocus_pair(scope=scope)

            session = cls(
                settings=settings,
                scope=scope,
                executor_bundle=executor_bundle,
                autofocus_runner=autofocus_runner,
                autofocus_thread=autofocus_thread,
                engineering_mode=engineering_mode,
                settings_set_aside=set_aside,
                _composition=COMPOSED_BY_CREATE,
            )
            session._host_opened = host_opened
            session._drawing_gpu = drawing_gpu
            session._simulator_tier_run = tier_run
            if outcome_listener is not None:
                session._outcome_listeners.append(outcome_listener)
            report_step(on_progress, CONFIGURING)
            cls._bring_up(session, replaced, old_channel_blocks)
            if simulated_scope.file_stall is not None:
                session._hold_the_file_lane(simulated_scope.file_stall)
            _tell_stored_replacements(replaced)
            # Past every refusal the GUI's fallback create follows, so that
            # create still has it, and before the plugins, which may read it.
            session._firmware_updates_at_start = take_updates_at_start()
            if plugins is not None:
                report_step(on_progress, CONFIGURING, words=LOADING_PLUGINS)
                session._load_plugins(plugins)
            # Last, so a factory that raises has no saver for its teardown's
            # close to save through: a failed create writes no file.
            if settings_file is not None:
                session._start_saving_to(settings_file)
        except BaseException as raised:
            # Before the teardown, which takes back the listeners that hear it.
            # The raise is reported here, once, so every host's listener and
            # the log hear why bring-up failed, a window's included; a caller
            # that reports it again adds nothing. A raise that is not an
            # Exception (a KeyboardInterrupt) is no outcome of bring-up's, and
            # passes through unreported.
            if isinstance(raised, Exception):
                notifications.report_outcome(raised, solicited=True, category='Bring-up')
            _tell_stored_replacements(replaced)
            if session is not None:
                cls._report_teardown_failure(session.shutdown)
            else:
                # Last started, first stopped; the scope's own constructor
                # undid itself if it was the step that raised.
                if autofocus_thread is not None:
                    autofocus_thread.stop(timeout=2.0)
                if executor_bundle is not None:
                    executor_bundle.shutdown()
                if scope is not None:
                    cls._report_teardown_failure(scope.disconnect)
            # Give the listener back: a host that composes again after this
            # raise (the GUI's fallback to the shipped defaults) would
            # otherwise hear every outcome twice.
            if outcome_listener is not None:
                notifications.remove_listener(outcome_listener)
            raise
        return session

    @api(in_process=True, stop='Operation.stop')
    @classmethod
    def start_window_bring_up(
        cls,
        settings: dict | None = None,
        installation_path: FilePath | None = None,
        *,
        simulate: bool = False,
        engineering_mode: bool | None = None,
        simulated_scope: 'SimulatedScope | None' = None,
        outcome_listener: Callable[['Notification'], None] | None = None,
        settings_file: FilePath | None = None,
        on_progress: ProgressCallback | None = None,
        drawing_gpu: DrawingGpu | None = None,
        plugins: PluginsToLoad | None = None,
    ) -> 'Operation[ScopeSession]':
        """Start a window's bring-up; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        A window's bring-up, not ``create`` started: ``create`` is the one
        bring-up a host hands its settings to, and refuses a host that
        hands none, since a script has nobody to ask; a window has a person
        to ask, so this reads and recovers the installation's own settings
        when they are left out. Bring-up runs on a daemon thread of its own
        named ``bring-up``, never the caller's: a window's UI thread stays
        free while the scope comes up, and a close asked meanwhile waits
        behind nothing. The thread acts for the caller this one acts for.

        A window that leaves ``settings`` out has the installation's own read
        there and recovered as LumaViewPro's windows recover them, since a
        window has a person to ask: a ``current.json`` that cannot be used,
        or one holding a model or objective the scope cannot be configured
        from (``CatalogNameRefusedError``, ``ObjectiveUnknownError``, which
        is reported first), is set aside untouched, and the scope comes up
        on the shipped defaults, its session provisional
        (``bring_up_record.settings_set_aside``) until the person answers
        (``retire_set_aside_settings``). Its settings are saved to the
        installation's own file (``user_settings_file``), or to none on a
        simulated scope, whose settings are not the real scope's. A dict
        handed in is brought up as ``create`` brings it up, with no recovery.

        What is known at the call, the refusals below, is raised here before
        any thread starts; anything later settles the operation instead,
        with what ``create`` raises, the defaults' bring-up's included.
        Either is reported to ``outcome_listener`` first, as ``create``
        reports its raises, so a window shows it from its listener alone. A
        window names its UI thread first so that what LumaViewPro delivers
        to it, and what it posts itself (``post_to_ui``,
        ``post_state_to_ui``), runs on that thread.

        ``stop()`` ends a bring-up in flight at its next step, the defaults'
        bring-up included: the operation settles with
        ``concurrent.futures.CancelledError``, logged and never shown, and
        what bring-up had started is torn down, with no settings file
        written. A stop after bring-up's last step changes nothing: the
        operation settles with the session, which the caller then closes
        (``shutdown()``), as a stop only asks. The plugins' load is one step:
        a stop during it is one after the last step, once the load ends.

        Args:
            settings: As ``create``'s; None (the default) is the
                installation's own, read and recovered as above.
            installation_path: As ``create``'s.
            simulate: As ``create``'s.
            engineering_mode: As ``create``'s; None (the default) is the
                mode the installation's settings name when ``settings`` is
                left out, kept by the defaults' bring-up, and False for a
                dict handed in.
            simulated_scope: As ``create``'s.
            outcome_listener: As ``create``'s; what bring-up reports
                reaches it on the bring-up thread.
            settings_file: As ``create``'s, with ``settings`` handed in.
            on_progress: As ``create``'s, told on the bring-up thread, from
                0 again for the defaults' bring-up; a step after ``stop()``
                is not told.
            drawing_gpu: As ``create``'s.
            plugins: As ``create``'s, each ``register`` called on the
                bring-up thread, so a window draws and answers while they
                load.

        Raises:
            UiDispatcherNotSetError: ``'no_ui_dispatcher'``, no UI thread
                named (``set_ui_dispatcher``). No thread was started.
            ArgumentRefusedError: ``'needs_settings'``, a ``settings_file``
                with ``settings`` left out: the installation's own settings
                are saved to its own file. No thread was started.
        """
        from _lumascope.modules.app_config import load_mode
        from _lumascope.modules.caller import calling, current_caller

        stopped = threading.Event()

        def told(percent: float, step: str | None) -> None:
            # A step's boundary is where bring-up can end with nothing half
            # made: create's own teardown undoes every step before it.
            if stopped.is_set():
                raise concurrent.futures.CancelledError('bring-up stopped')
            if on_progress is not None:
                on_progress(percent, step)

        bringing_up: Operation[ScopeSession] = Operation(stop=stopped.set)
        caller = current_caller()

        def compose(
            source: 'Callable[[pathlib.Path], _BroughtUpFrom]', progress: ProgressCallback | None
        ) -> 'ScopeSession':
            return cls._compose(
                source,
                installation_path,
                simulate=simulate,
                simulated_scope=simulated_scope,
                outcome_listener=outcome_listener,
                on_progress=progress,
                drawing_gpu=drawing_gpu,
                plugins=plugins,
            )

        def refused_now(refusal: Exception) -> None:
            def source(_root: pathlib.Path) -> _BroughtUpFrom:
                raise refusal

            # On the caller's thread, through bring-up's own reporting, so
            # the listener hears it once; it raises, and no thread is started.
            compose(source, None)

        if not ui_queue.dispatcher_set():
            refused_now(UiDispatcherNotSetError('start_window_bring_up'))
        if settings is None and settings_file is not None:
            refused_now(
                ArgumentRefusedError(
                    'needs_settings', argument='settings_file', value=settings_file
                )
            )

        # What the installation's own read brought up from, for the defaults'
        # bring-up, which keeps its mode and is not run when it already was
        # the defaults (taken before bring-up takes the verdict out).
        read: dict = {}

        def saves_to(root: pathlib.Path) -> FilePath | None:
            # A simulated scope's settings are not the real scope's: saved
            # into the installation's file they would be what it starts with.
            return None if simulate else cls.user_settings_file(root)

        def the_installations(root: pathlib.Path) -> _BroughtUpFrom:
            # Asked for its refusal alone: a folder that is no installation is
            # refused as the caller's mistake ('not_an_installation'), before
            # the read fails on a file the folder lacks.
            settings_init.handed_installation_template(installation_path)
            prepared = settings_init.load_lvp_settings(logger, str(root))
            read['defaults'] = settings_init.SET_ASIDE in prepared
            read['mode'] = load_mode(prepared) if engineering_mode is None else engineering_mode
            return _BroughtUpFrom(prepared, saves_to(root), read['mode'])

        def the_defaults(unusable: Exception) -> 'Callable[[pathlib.Path], _BroughtUpFrom]':
            def source(root: pathlib.Path) -> _BroughtUpFrom:
                # A stop that came while the first bring-up was refused
                # starts none of this one.
                if stopped.is_set():
                    raise concurrent.futures.CancelledError('bring-up stopped')
                return _BroughtUpFrom(
                    settings_init.fall_back_to_template(logger, str(root), str(unusable)),
                    saves_to(root),
                    read['mode'],
                )

            return source

        # A dict handed in is copied here, on the caller's thread, so a write
        # into it after this returns changes no setting, as with create.
        first = (
            the_installations
            if settings is None
            else cls._handed(
                copy.deepcopy(settings), installation_path, settings_file, bool(engineering_mode)
            )
        )

        def bring_up() -> None:
            try:
                with calling(caller):
                    try:
                        session = compose(first, told)
                    except (CatalogNameRefusedError, ObjectiveUnknownError) as unusable:
                        # Only the installation's own settings are recovered,
                        # and only once: settings already the defaults' have
                        # nothing to fall back to.
                        if settings is not None or read['defaults']:
                            raise
                        session = compose(the_defaults(unusable), told)
            except BaseException as raised:
                concurrent.futures.Future.set_exception(bringing_up, raised)
            else:
                concurrent.futures.Future.set_result(bringing_up, session)

        threading.Thread(target=bring_up, name='bring-up', daemon=True).start()
        return bringing_up

    def _hold_the_file_lane(self, stall: 'SimulatedStall') -> None:
        """At ``stall.after_s``, hold the file lane's worker for ``stall.for_s``.

        A simulated save drive that stops answering: the lane's one worker
        sits in a task that does not return for the stall's length, and the
        writes behind it wait, as they would behind a write to an
        unresponsive drive. The write path itself is not told; the lane
        judges the stall as it judges any other.
        """
        from _lumascope.modules.sequential_io_executor import IOTask

        held = threading.Event()
        handles = []

        def _hold() -> None:
            if held.is_set():
                return
            held.set()
            self.file_io_executor.put(
                IOTask(action=simulated_stuck_write, kwargs={'seconds': stall.for_s})
            )
            for handle in handles:
                self._scheduler.unschedule(handle)

        handles.append(self._scheduler.schedule_interval(_hold, stall.after_s))
        if held.is_set():
            # Fired before its handle was kept (a stall with no delay).
            self._scheduler.unschedule(handles[0])

    @staticmethod
    def _simulator_tier(settings: dict) -> SimulatorTier:
        """The simulated motor board's tier from the settings, resolved for
        this machine.

        The setting is the user's choice and is refused when it names no
        tier. The firmware tier needs a MicroPython runtime on this
        machine; where there is none -- an unsupported platform, or a Linux
        machine that has not built it -- the session runs the fast tier and
        tells it (``SimulatorTierFallbackNotice``), because a simulated
        scope that cannot start on a developer's machine is worse than one
        on the lighter tier. A runtime that is present but broken raises
        further down.
        """
        from _lumascope.drivers.sim_wire.backend import DEFAULT_DIALECT, runtime_missing
        from _lumascope.modules.notification_center import notifications

        tier = SimulatorTier(settings['simulator_tier'])
        missing = runtime_missing(DEFAULT_DIALECT) if tier != SimulatorTier.FAST else None
        if missing is not None:
            notifications.report_outcome(
                SimulatorTierFallbackNotice(tier, missing), solicited=False, category='Simulator'
            )
            return SimulatorTier.FAST
        return tier

    @api(in_process=True)
    @staticmethod
    def load_user_settings(installation_path: FilePath) -> dict:
        """The user's configuration, as the GUI would configure a scope from it.

        For a host with no GUI -- a script, a server -- to pass to
        ``create``: ``create(ScopeSession.load_user_settings(root),
        installation_path=root, simulate=...)``, the settings and the scope from
        one installation. Reading is its own call rather than a default of
        ``create`` so a caller that meant to pass settings and forgot is
        refused for the missing argument instead of quietly configured
        from whatever is on disk. A process that has not started its logging
        starts the log folder here; ``lumascope.configure_logging(log_files=False)``
        called first opens no file.

        Args:
            installation_path: The installation folder whose settings are read:
                its ``current.json`` first, else its shipped ``settings.json``.
                Each call prepares them afresh, so the dict is the caller's;
                a running session's values are its ``setting``'s.

        Raises:
            ArgumentRefusedError: ``'not_an_installation'``, ``installation_path``
                holds no ``settings.json`` template, whatever else it holds.
            SettingsFileError: the user's ``current.json`` is unusable.
            InstallationFileError: ``'installation_file_unusable'``, the installation's own ``scopes.json``,
                whose channel vocabulary the settings are checked against, or
                its ``settings.json`` template, is missing or unusable.
        """
        from _lumascope.lvp_logger import start_session_logging

        # A session's first call starts the log folder, so the repairs and
        # merges the preparation below logs are in the bundle.
        start_session_logging()
        # The same file the GUI reads (current.json first, then
        # settings.json), so a headless session matches the running app,
        # instead of hardcoding settings.json and ignoring live state.
        # The same preparation the GUI runs -- shape check, folds,
        # repairs, default merge -- not just the file read. Reading
        # alone yields a dict that parses and is silently missing
        # whatever newer releases added to the template.
        #
        # A directory with no shipped template is not an installation:
        # a session configured from an empty dict would have no frame
        # and no objective, so it refuses here, naming the root. An
        # unusable current.json surfaces the same way: the GUI answers
        # that by asking the user, and there is nobody to ask here.
        settings_init.handed_installation_template(installation_path)
        return settings_init.prepare_settings(
            logger, installation_path, fall_back_to_template=False
        )

    @api(in_process=True)
    @staticmethod
    def user_settings_file(installation_path: FilePath) -> pathlib.Path:
        """The file the installation at ``installation_path`` keeps its user configuration in.

        For a host that saves accepted writes, to pass to ``create``:
        ``create(settings, installation_path=root,
        settings_file=ScopeSession.user_settings_file(root))``, as the GUI
        and the REST server do on a scope; simulating, they save nothing,
        since this is the file a real start reads. ``load_user_settings`` reads this file
        first. Nothing is read or created here.

        Args:
            installation_path: The installation folder, as ``create`` and
                ``load_user_settings`` take it.

        Raises:
            Nothing.
        """
        return pathlib.Path(settings_init.current_json_path(installation_path))

    @staticmethod
    def _report_teardown_failure(teardown: typing.Callable[[], None]) -> None:
        """Run a teardown on a path that is already failing, and report a
        part that did not shut down instead of letting it out.

        The fault that brought the caller here is the one its own caller
        must see; a disconnect failure raised from inside the handler would
        replace it and survive only as its context.
        """
        from _lumascope.modules.notification_center import notifications

        try:
            teardown()
        except ScopeDisconnectFailedError as e:
            notifications.report_outcome(e, solicited=False, category='Hardware')

    @classmethod
    def _bring_up(
        cls, session: 'ScopeSession', replaced: list, old_channel_blocks: dict[str, str]
    ) -> None:
        """Configure the scope a factory built; ``initialize`` releases the
        camera start gate last, after the capture pixel format. A raise
        from here is the factory's to tear down, as a raise from any of its
        steps is. What the bring-up replaces is added to ``replaced``, the
        load's list, for the factory to tell once.

        The old channel settings are placed first, so the configuration and
        the absent-channel check judge each where this unit holds it."""
        session._place_old_channel_blocks(old_channel_blocks)
        session._configure_scope(replaced)
        session._stop_acquiring_absent_channels()
        # After the configuration, which has replaced a stored plate no
        # protocol can name: the person has a protocol from here on, on the
        # plate the scope is on.
        session._shown_protocol = session.create_empty_protocol()
        sweep_recording_scratch(session.setting('live_folder'))
        # The one marker for "the session is up": a host measures its own
        # consumer's start against it. It says whether the camera is
        # grabbing, which a launch without a camera does not.
        streaming = session._camera_streaming()
        said = {True: 'streaming', False: 'not streaming', None: 'streaming state unknown'}
        logger.info(f'[Session  ] bring-up complete: scope configured, camera {said[streaming]}')

    @staticmethod
    def _build_autofocus_pair(*, scope):
        """Real AF runner + started AF thread for a factory-built session,
        so every host gets the same wiring."""
        from _lumascope.modules.autofocus_runner import AutofocusRunner
        from _lumascope.modules.autofocus_thread import AutofocusThread

        autofocus_runner = AutofocusRunner(scope=scope)
        autofocus_thread = AutofocusThread(afe=autofocus_runner)
        autofocus_thread.start()
        return autofocus_runner, autofocus_thread

    # ------------------------------------------------------------------
    # Convenience wrappers (delegate to config_helpers / scope_commands)
    # ------------------------------------------------------------------

    @_guarded_write
    def _recover_file_writer(self) -> int:
        """Give up on a finished run's unwritten images and unlock a stuck writer.

        When a protocol run's file writer stops making progress, the run
        engine reports the stall once (``FileWriterStalledError``) and
        every subsequent run is refused with the ``files_writing_stalled``
        reason until the writer is recovered or the app restarts; both
        carry this remedy, which a caller takes through ``apply_remedy``,
        and the close applies itself. The run's outstanding images are
        given up on and counted, and the worker stuck mid-write is
        abandoned and replaced. Nothing else queued on the lane is
        discarded. Its answer and its refusals are stated on
        ``apply_remedy``.
        """
        from _lumascope.modules.protocol_image_writer import WRITE_STALL_FATAL_S

        holder = self._activity_claim.owner
        if holder in SCOPE_HOLDING_KINDS:
            raise HardwareCommandRefusedError('scope_held', 'recover_file_writer', holder)
        batch = self._sequenced_capture_runner.write_batch()
        if batch is None or not batch.stalled(WRITE_STALL_FATAL_S):
            raise FileWriterNotStuckError(batch.pending if batch is not None else 0)
        # Given up on first, so the stuck write returning later counts
        # nothing and the writes queued behind it skip their turn.
        abandoned = batch.abandon('File writer recovery')
        self.file_io_executor.replace_stuck_worker(FileWriterReplacedError)
        return abandoned

    @_guarded_write
    def _repair_camera_driver(self) -> 'tuple[UsbIdentityBindings, ...]':
        """Install LumaViewPro's driver for a Lumascope Classic and bind its USB identities to it.

        Offered as the remedy of the bring-up's ``camera_driver_unusable``
        on an installed Windows build that carries the Classic driver, and
        taken through ``apply_remedy`` by any client. It runs the installed
        driver step as an administrator, on the scope PC's desktop: Windows
        asks there for an administrator's approval, then whether to install
        software from Etaluma (unless the person chose to always trust it), so
        someone at the scope answers whoever asked. The step logs every action
        to the install folder's ``logs``. A camera that is up is never
        touched: Repair runs only while no camera is connected and a present
        device is not on LumaViewPro's driver started by Windows, and the
        camera connects on its new driver at the next start, which the
        notice it reports says.
        Its answer and its refusals are stated on ``apply_remedy``.
        """
        from _lumascope.modules import fx2_driver_step
        from _lumascope.modules.lumascope_api.diagnostics import UsbIdentityState
        from _lumascope.modules.notification_center import notifications
        from _lumascope.modules.path_utils import launch_root

        reason = fx2_driver_step.repair_refusal()
        if reason is not None:
            raise CameraDriverRepairRefusedError(reason)
        # The step reinstalls every present device, so a camera that is up
        # would be pulled from under whatever is using it; a binding taken
        # from it since is taken back at the next start, when the connect
        # refuses it and offers Repair.
        bindings = self.scope.diagnostics.read_camera_usb_bindings()
        if bindings is None:
            raise CameraDriverRepairRefusedError('no_classic_bindings')
        states = {identity.state for identity in bindings}
        if self.scope.camera_connected:
            raise CameraDriverRepairRefusedError('driver_already_ours')
        if UsbIdentityState.NOT_USABLE not in states:
            raise CameraDriverRepairRefusedError(
                'driver_already_ours'
                if UsbIdentityState.OURS_STARTED in states
                else 'no_classic_plugged_in'
            )
        step = launch_root() / fx2_driver_step.DRIVER_STEP_EXE
        exit_code = fx2_driver_step.run_as_administrator(
            step, 'install', fx2_driver_step.REPAIR_WAIT_S
        )
        if exit_code is None:
            raise CameraDriverRepairRefusedError('repair_declined')
        if exit_code == fx2_driver_step.NOT_ACCEPTED_EXIT:
            raise CameraDriverRepairRefusedError('driver_not_accepted')
        logs = step.parent / 'logs'
        if exit_code == fx2_driver_step.LOG_UNWRITABLE_EXIT:
            raise CameraDriverRepairFailedError(
                'the driver step could not write a log in its log folder, so it changed nothing',
                logs,
            )
        if exit_code != 0:
            raise CameraDriverRepairFailedError(
                f'the driver step ended with exit code {exit_code}', logs
            )
        after = self.scope.diagnostics.read_camera_usb_bindings()
        after_states = {identity.state for identity in after}
        if UsbIdentityState.NOT_USABLE in after_states:
            raise CameraDriverRepairFailedError(
                "the driver step finished and a device is still not on LumaViewPro's driver, "
                'started by Windows',
                logs,
            )
        if after_states == {UsbIdentityState.NO_DEVICE}:
            raise CameraDriverRepairFailedError(
                'the driver step finished and the scope is no longer on USB', logs
            )
        notifications.report_outcome(
            CameraDriverRepairedNotice(), solicited=True, category='Camera'
        )
        return after

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    def apply_remedy(self, remedy: RemedyName) -> RemedyAnswer:
        """Take the action an outcome named as its remedy, and return its answer.

        The GUI's offer and a REST caller answer an outcome through this,
        sending back the ``name`` of the ``Remedy`` the outcome carried;
        only the remedies listed below are taken. The remedy still decides
        whether it applies now, and refuses if not.

        Args:
            remedy: The name of the remedy taken, the ``name`` of the
                ``Remedy`` the outcome carried: ``recover_file_writer`` gives up on a finished
                run's unwritten images and unlocks its stuck file writer;
                ``repair_camera_driver`` installs LumaViewPro's driver for a
                Lumascope Classic and binds its USB identities to it, on the
                scope PC's desktop, where Windows asks for an administrator's
                approval.

        Returns:
            The remedy's answer, in its own field: ``recover_file_writer``'s
            ``images_given_up``, how many of the run's images it gave up on;
            ``repair_camera_driver``'s ``usb_bindings``, the camera's USB
            identity bindings read after the repair.

        Raises:
            HardwareCommandRefusedError: ``'scope_held'``, the
                file writer's recovery while a run, a diagnostic or a home
                holds the scope: the writer is recovered only while the scope
                is held by nothing, so no live run's captures are given up on.
            FileWriterNotStuckError: ``'file_writer_not_stuck'``, the file writer's recovery when no write
                has stopped making progress; the writer will finish on its
                own, and recovering would lose images for nothing.
            CameraDriverRepairRefusedError: the repair's
                ``'repair_needs_windows'``, ``'repair_needs_installed_build'``,
                ``'repair_needs_driver_package'`` (the installation is missing
                the Classic driver's files), ``'no_classic_bindings'``,
                ``'driver_already_ours'`` (a camera is up, or every present
                device is on LumaViewPro's driver), ``'no_classic_plugged_in'``
                (no device of either identity is plugged in), ``'repair_declined'``
                when the administrator's approval was not given, or
                ``'driver_not_accepted'`` when Windows did not take the
                package (declined at its question, or refused).
            CameraDriverRepairFailedError: ``'camera_driver_repair_failed'``, the repair's step could not start,
                could not write its log, did not finish, ended unsuccessfully,
                left a present device off LumaViewPro's driver, or left no
                device of either identity on USB; the words name its log
                folder.
            CameraUsbLookupFailedError: The bindings could not be read.
        """
        remedies: dict[RemedyName, Callable[[], RemedyAnswer]] = {
            RemedyName.RECOVER_FILE_WRITER: lambda: RemedyAnswer(
                remedy, images_given_up=self._recover_file_writer()
            ),
            RemedyName.REPAIR_CAMERA_DRIVER: lambda: RemedyAnswer(
                remedy, usb_bindings=self._repair_camera_driver()
            ),
        }
        return remedies[remedy]()

    def get_channel_configs(self, specific_channels: list | None = None) -> dict:
        """Each channel's settings block in the session's settings, or only
        those of ``specific_channels``, as ``config_helpers.get_channel_configs``
        builds them.

        Unlike that builder, it refuses a name that is not a channel of this
        release, and on a scope with no Z axis each dict's ``autofocus``
        reads False (``_read_autofocus_as_off_without_z``); the stored
        settings are not changed.

        Raises:
            ArgumentRefusedError: ``'channel_unknown'`` or
                ``'no_channel_selected'``, a name in ``specific_channels`` is
                not a channel.
        """
        import _lumascope.modules.config_helpers as config_helpers

        for channel in specific_channels or ():
            refuse_unknown_channel(channel)

        channel_configs = config_helpers.get_channel_configs(self._settings, specific_channels)
        self._read_autofocus_as_off_without_z(channel_configs.values())
        return channel_configs

    def _read_autofocus_as_off_without_z(self, channel_configs: Iterable[dict]) -> None:
        """Turn off the autofocus switch in copies read from a scope with no Z.

        Autofocus moves Z, so a run that asks for it on this scope is
        refused, and the GUI shows no autofocus control here. A switch
        saved on from a scope with Z is then one the user can neither see
        nor clear; read as it stands, every step and new protocol would
        carry it and every run would be refused. The entries are copies;
        this writes nothing back to the saved settings.
        """
        if self.scope.capabilities.has_focus:
            return
        for entry in channel_configs:
            entry['autofocus'] = False

    @api
    @property
    def channel_colors(self) -> dict[str, tuple[float, float, float]]:
        """Every channel of the release and the color it is shown and written
        in, as red, green and blue weights, each 0 to 1.

        Every capture, recording, build and view takes a channel's color
        from here, the run and each build as it starts.
        A channel's ``display_color`` setting, a ``'#rrggbb'`` color at full
        brightness, overrides its color; null is no override. Without one,
        a channel this unit carries takes the unit's color (from the unit's
        own record of that channel), and any other channel the
        release's, so a folder captured on another unit still has one.

        Raises:
            InstallationFileError: ``'installation_file_unusable'``, the installation's ``scopes.json`` is
                unusable.
        """
        from _lumascope.modules.channel_record import parse_display_color, release_colors

        colors = release_colors()
        for record in self.scope.channel_identity.channels:
            colors[record.key_name] = parse_display_color(record.display_color)
        with self.settings_lock:
            overrides = {key: self._settings[key]['display_color'] for key in colors}
        for key, override in overrides.items():
            if override is not None:
                colors[key] = parse_display_color(override)
        return colors

    @api(in_process=True, reads=True)
    def channel_sliders(self, channel: str) -> ChannelSliders:
        """Where ``channel``'s manual sliders start and stop, and their steps.

        Display hints for a control, never a bound: a typed value may lie
        outside a span or off its step, up to the camera's or the LED
        board's limit; past it the write sets the limit and tells it,
        ``'value_clamped'``. In-process only: a wire client reads the bounds
        in ``scope.camera.setting_limits`` and ``scope.capabilities.max_led_ma``.
        The illumination maximum is None for a channel with no LED on this
        scope; the camera's ends are None while its range is not known
        (``CameraAPI.setting_limits`` raises), and the illumination and
        video spans are answered whatever the camera's.

        Args:
            channel: The channel read.

        Raises:
            ArgumentRefusedError: ``'channel_unknown'``, ``channel`` is not a channel.
        """
        import _lumascope.modules.config_helpers as config_helpers

        refuse_unknown_channel(channel)
        capabilities = self.scope.capabilities
        limits = self.scope.camera.known_setting_limits
        record = self.scope.channel_identity.find(channel)
        lit = record is not None and bool(record.led_addresses)
        return config_helpers.channel_sliders(
            channel,
            camera_limits=limits,
            illumination_cap_ma=capabilities.max_led_ma if lit else None,
        )

    def get_sequenced_capture_config(
        self,
        *,
        tiling: str = '1x1',
        use_zstacking: bool = False,
    ) -> dict:
        """The sequenced capture config for this session's settings.

        What ``new_protocol`` builds from, in-process; a caller of the API
        builds through ``new_protocol``. Tiling and z-stacking are arguments
        rather than stored settings: neither survives a restart, so there is
        nothing for a session to read them from and a caller states what it
        wants.

        Its ``current_z`` is Z's position, or None while Z has none, so a
        config never carries a number nobody read; ``new_protocol`` refuses
        that before a step would be saved at it. While Z moves it is refused,
        so a config never carries a place Z was passing through. A scope
        with no Z motor takes the plate read's answer.

        Raises:
            ObjectiveUnknownError: the objective in the light path is unknown:
                ``'slot_unknown'``, ``'slot_unassigned'`` or
                ``'slot_objective_not_in_catalog'`` on a turret scope; ``'objective_not_confirmed'``
                with no turret, no person has confirmed the objective.
            ProtocolScheduleRefusedError: ``'schedule_not_runnable'``, the
                stored period (``protocol.period_minutes``) is below a second
                and not 0, or the stored duration
                (``protocol.duration_hours``) is below 0.
            AxisStateUnknownError: ``'position_unknown'``, a scope with no Z motor, and an axis it has
                does not know its position (as ``plate_position``).
            AxisMovingError: ``'axis_moving'``, Z is moving, or, on a scope
                with no Z motor, an axis the plate read reads.
            HardwareCommandRefusedError: ``'not_connected'``, the model's
                motor controller is not connected.
        """
        import _lumascope.modules.config_helpers as config_helpers

        z = self.scope.motion.axis_positions.get('Z')
        if z is None:
            current_z = self.plate_position.z_um
        elif z.position_um is None:
            current_z = None
        else:
            current_z = self.scope.motion.settled_positions(('Z',))['Z']
        return config_helpers.get_sequenced_capture_config_from_settings(
            self.capture_settings_snapshot(),
            objective_helper=self.scope.objective_helper,
            wellplate_loader=self.scope.wellplate_loader,
            current_z=current_z,
            tiling=tiling,
            use_zstacking=use_zstacking,
        )

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def load_protocol(self, file_path: ExistingPath) -> 'Protocol':
        """Load the protocol at ``file_path`` and put the scope on its plate.

        A protocol's positions are stated against the plate it names, so it
        is handed back only with the scope on that plate: the plate is
        selected through ``select_labware``, and a refused selection refuses
        the load. On a scope with no XY stage there is no plate to be on; the
        protocol and the scope both take "Center Plate".

        Its contract is the plate. The protocol's period, duration and
        per-channel settings are the protocol's own and are not applied to
        anything else; ``apply_channel_settings`` puts its Layer Settings
        into the session's channels.

        The protocol comes back with no unsaved changes, its file this one
        (``Protocol.has_unsaved_changes``, ``Protocol.file_path``), unless
        it turned on a control its channel does not offer (False Color or
        Sum on transmitted light, auto-gain on luminescence): that control
        is turned off and told once (``'protocol_controls_not_offered'``), and
        the protocol reads as changed, so a save keeps it so.

        Args:
            file_path: The protocol file (``.tsv``) to read.

        Raises:
            PathRefusedError: ``'path_not_found'``, nothing is at
                ``file_path``; ``'not_a_file'``, a folder is.
            ProtocolNotLoadedError: ``'protocol_not_loaded'``, the file is there and cannot be read.
            ProtocolFormatError: ``'protocol_invalid'``, the file is not a protocol LumaViewPro can
                take, or names a plate this installation's labware catalog
                does not have; refused before any protocol exists.
            ProtocolAsksForStimulationError: ``'stimulation_not_performed'``,
                a ``ProtocolFormatError``: the file asks for stimulation,
                which this release does not perform.
            ProtocolScheduleRefusedError: ``'schedule_not_runnable'``, a
                ``ProtocolFormatError``: the file's period is below a second
                and not 0, its duration is below 0, or either is not a
                finite number.
            ProtocolRunRefusedError: ``'validation_failed'``, a step names an
                objective this installation's catalog lacks;
                ``'objective_not_mounted'``,
                ``'objectives_require_turret'``,
                ``'turret_objectives_unassigned'`` or
                ``'not_on_this_scope'``: the file holds a step this scope
                cannot perform; ``'channel_unknown'``, a step names a
                channel no release has; ``'values_out_of_range'``, its Layer
                Settings hold a value no channel setting takes; each the
                reason a run would give for the same file.
            ConfigurationDefectError: ``'channels_unresolved'``, this
                scope's channels could not be resolved, so no step can run.
            HardwareCommandRefusedError: ``'scope_held'``,
                as ``select_labware``; the scope stays on the plate it had.
        """
        protocol = self.scope.protocols.load_protocol(file_path=file_path)
        self.scope.protocols.set_labware(protocol, protocol.labware_id)
        self.select_labware(protocol.labware_id)
        # Loaded whole: the file is its own, by its absolute path, since a
        # relative one is the working folder's, which a later save may not
        # share.
        protocol.record_saved(protocol.fingerprint(), pathlib.Path(os.path.abspath(file_path)))
        # After the record, so the protocol reads as changed and a save keeps it so.
        self._drop_controls_not_offered(protocol)
        return protocol

    def _drop_controls_not_offered(self, protocol: 'Protocol') -> None:
        """Turn off each control ``protocol`` turns on that its channel does not offer, and tell it.

        What a channel offers is what its block carries, as a write judges
        it (``_refuse_fields_not_offered``). Unsolicited, as the load's
        invalid-step notice is: a load may be the startup adoption, which
        nobody asked for.
        """
        with self.settings_lock:
            offered = {
                channel: self._settings[channel].keys() & set(_CHANNEL_FIELDS)
                for channel in common_utils.get_channels()
            }
        dropped = protocol.drop_controls_not_offered(offered)
        if dropped:
            notifications.report_outcome(
                ProtocolControlsNotOfferedNotice(dropped=dropped),
                solicited=False,
                category='Protocol',
            )

    def _channels_on_scope(self) -> set[str]:
        """The channels this scope has, by key name: none when unresolved."""
        return {record.key_name for record in self.scope.channel_identity.channels}

    def _place_old_channel_blocks(self, moved: dict[str, str]) -> None:
        """Place the settings preparation renamed from old channel names by this unit's LEDs.

        An old name meant an LED: preparation, before any scope existed,
        moved each old block to its stock key (``settings_init.
        fold_old_channel_blocks``; ``moved`` is its record, each old name
        and its stock key), and that is this unit's key for the LED
        only where its LEDs are the stock filterset's. Where the unit's key
        differs (``ChannelIdentity.unit_key``: a unit whose own block puts
        488 nm on LED 0), the block the stock key holds becomes the unit's
        key's, every source read before any is written, and a stock key no
        LED of this unit now claims takes the template's block. Logged, not
        told: no value is lost, and the moves happen only on a unit whose
        block is its own.
        """
        if not moved:
            return
        identity = self.scope.channel_identity
        placed = {stock: identity.unit_key(old) for old, stock in moved.items()}
        if all(unit == stock for stock, unit in placed.items()):
            return
        template = self.scope.settings_template
        with self.settings_lock, self._channel_store_opened():
            blocks = {stock: copy.deepcopy(self._settings[stock]) for stock in placed}
            for stock, unit in placed.items():
                self._store_setting(unit, blocks[stock])
            for stock in set(placed) - set(placed.values()):
                self._store_setting(stock, template[stock])
        logger.info(
            "[Session   ] Placed the old channel settings on this unit's LEDs: "
            + ', '.join(
                f'{old} -> {placed[stock]}'
                for old, stock in moved.items()
                if placed[stock] != stock
            )
        )

    def _stop_acquiring_absent_channels(self) -> None:
        """Turn acquiring off on every channel this scope does not have.

        A saved setting from another scope (a configuration carried between
        machines, or one written before this scope's channels were known) can
        have such a channel acquiring, and New, Add and a composite would then
        build steps for it. The stored value is replaced by what this scope
        can deliver, and each replacement is logged.
        """
        present = self._channels_on_scope()
        with self.settings_lock, self._channel_store_opened():
            for name in common_utils.get_channels():
                if name in present or self._settings[name].get('acquire') is None:
                    continue
                logger.warning(
                    f'[Session   ] {name} was set to acquire '
                    f'{self._settings[name]["acquire"]!r}, but this scope '
                    f'({self.scope.channel_identity.model}) has no {name} channel; '
                    'it is set to acquire nothing.'
                )
                self._store_setting(f'{name}.acquire', None)

    @api(admitted_by=(Admission.LANE_CALL, Admission.GUARDED_WRITE))
    @_guarded_write
    def apply_channel_settings(self, protocol: 'Protocol') -> None:
        """Put a protocol's Layer Settings into the session's channels, all of them or none.

        Call it after ``load_protocol``, which changes no channel's settings,
        so that a still, the live view and the next ``add_step`` or
        ``new_protocol`` use the file's. A run needs no such call: each step
        carries its own values.

        A row holds a channel's acquire mode, illumination, gain, auto-gain,
        exposure, false color and sum (``Protocol.channel_settings``). Each
        channel the protocol names takes its row's values, a blank one
        leaving that setting as it was, and every other channel stops
        acquiring, its other settings left as they are. A save writes a row
        only for a channel acquiring at the time, and no row holds a saved
        focus, a display color or a video's length, so none of those is
        brought back. A protocol with no block of its own has its rows taken
        from its steps; one with no steps either stops every channel
        acquiring. A row for a channel this scope does not have is left out,
        and only the log says so; a control its channel does not offer is
        left out too.

        The shown channel's row is on the camera, and on its LED when lit,
        when this returns, as a write by ``set_channel_settings`` is; a value
        past the hardware's limit is set at it and told
        (``'value_clamped'``), and ``channel_settings`` reads what was stored.
        While a run or a diagnostic holds the scope the rows are stored only,
        and its end puts the shown channel's on. A manual recording does not
        hold them back: the camera takes the shown channel's gain and exposure
        while it records.

        On any refusal nothing is stored; the camera may already have taken
        an earlier value of the shown channel's row.

        Args:
            protocol: The protocol whose Layer Settings are applied, as
                ``load_protocol`` returned it or as built in memory.

        Raises:
            ConfigurationDefectError: ``'channels_unresolved'``, this scope's
                channels could not be resolved, so no row can be applied.
            ProtocolRunRefusedError: ``'values_out_of_range'``, a row it
                would apply holds a value outside its channel setting's range,
                each named by channel, column and bound.
            ArgumentRefusedError: ``'gain_range_inverted'``, a row turns
                auto-gain on while the stored auto-gain range has its minimum
                gain above its maximum.
            HardwareCommandRefusedError: ``'scope_held'``, a
                home holds the scope and the shown channel's row would change
                its camera or LED; or the shown channel's LED is lit at 0 mA,
                its row raises it, and a manual recording runs;
                ``'not_connected'``, the camera was lost during the write.
            CameraSettingFailedError: the shown channel's camera did not take
                its gain, exposure or auto-gain, ``'camera_rejected'``, it
                refused one, or ``'camera_no_answer'``, it answered neither of
                two tries, so whether it took it is not known; or
                ``'camera_read_failed'``, any row carries a gain or exposure
                while the camera's gain and exposure range is unread, naming
                them, none sent.
            BoardPortFailedError: ``'board_port_failed'``, the LED board's
                port failed as the lit channel's illumination was sent.
        """
        self.scope.channel_identity.refuse_unless_resolved(
            "the protocol's Layer Settings cannot be applied"
        )
        self.scope.protocols.refuse_channel_settings_out_of_range(protocol)
        rows = protocol.channel_settings
        channels = common_utils.get_channels()
        present = self._channels_on_scope()
        fields: dict[str, dict[str, object]] = {name: {'acquire': None} for name in channels}
        for name, row in rows.items():
            if name not in channels:
                logger.warning(
                    f'[Session   ] Protocol carries settings for unknown channel '
                    f'{name!r}; that channel is dropped on load.'
                )
                continue
            if name not in present:
                logger.warning(
                    f'[Session   ] Protocol carries settings for {name}, which this '
                    f'scope ({self.scope.channel_identity.model}) does not have; '
                    'that channel is dropped on load.'
                )
                continue
            fields[name] = {
                field: getattr(row, field)
                for field in _CHANNEL_FIELDS
                if getattr(row, field) is not None
            }
        self._write_channels(
            self._ask_channel_write(self._offered_fields(fields)),
            member='apply_channel_settings',
            then_camera=True,
        )

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def save_protocol(self, protocol: 'Protocol', file_path: FilePath) -> pathlib.Path:
        """Write a protocol to a file, with this session's Layer Settings.

        The block holds each channel set to acquire an image or a video, with
        the values its controls hold now. ``apply_channel_settings`` puts
        them back, as the window's Load does; ``load_protocol`` hands them
        back in ``Protocol.channel_settings`` and leaves the channels'
        settings as they are.
        A save of the protocol the person has open (the window's Save and
        Save As) makes the file the one the next start opens; a save of any
        other protocol leaves that file as it was: a script's scratch save
        is not the person's protocol, and neither is a protocol a New
        replaced while its Save As was open.

        The protocol then has no unsaved changes, its file is this one, and
        its Layer Settings are the block written (``Protocol.has_unsaved_changes``,
        ``Protocol.file_path``, ``Protocol.channel_settings``), so a run's copy
        of the file and a load of it read what was saved.

        Args:
            protocol: The protocol whose steps are written.
            file_path: The file written, exactly as given: it ends in
                ``.tsv`` (in any case), and nothing is added to it.

        Returns:
            The path written; a missing folder is made.

        Raises:
            PathRefusedError: ``'not_a_file'``, a folder is at
                ``file_path``; ``'wrong_extension'``, its name does not end
                in ``.tsv``; ``'not_a_folder'``, a file is where its folder
                would be. Nothing is written.
            ProtocolNotSavedError: ``'protocol_not_saved'``, the file could not be written; a file
                already at the path is unchanged.
        """
        path = pathlib.Path(file_path)
        records = {}
        with self.settings_lock:
            for name in common_utils.get_channels():
                record = self._stored_channel_settings(name)
                if record.acquire is not None:
                    records[name] = protocol_row_of(record)
        fingerprint = protocol.to_file(file_path=path, channel_settings=records)
        written = pathlib.Path(os.path.abspath(path))
        protocol.record_saved(fingerprint, written, channel_settings=records)
        # Reached only once the file is written: a failed save leaves the
        # next start's file the one still on disk.
        with self._shown_protocol_lock:
            if protocol is self._shown_protocol:
                self._set_protocol_filepath(str(written))
        return path

    @api(reads=True)
    def channel_auto_gain_lock(self, channel: str) -> 'AutoGainLock | None':
        """What the camera reached the last time ``channel``'s auto-gain was turned off.

        The lock the camera's arm took the last time a write turned
        ``channel``'s auto-gain off with no gain or exposure beside it
        (``set_channel_settings(channel, auto_gain=False)``): its ``state``
        says whether the camera converged, hit the exposure ceiling or floor,
        or reported nothing usable, and is None when no auto-gain was running or the camera did not hold the
        channel. It describes that turning off, not the channel now: a later
        turning on, a step's values or a stored gain leave it as it was.
        None when the channel's auto-gain has not been turned off since the
        session started.

        Args:
            channel: The channel read.

        Raises:
            ArgumentRefusedError: ``'channel_unknown'``, ``channel`` is not a channel.
        """
        refuse_unknown_channel(channel)
        with self.settings_lock:
            return self._auto_gain_locks.get(channel)

    @api(reads=True)
    def channel_settings(self, channel: str) -> ChannelSettings:
        """``channel``'s settings, every one, as ``set_channel_settings`` writes them.

        A setting the channel does not carry reads None (the composite
        threshold on a transmitted channel). On a scope with no Z axis ``autofocus`` reads
        False, as a run and a protocol build read it; the stored setting is
        not changed.

        Args:
            channel: The channel read.

        Raises:
            ArgumentRefusedError: ``'channel_unknown'``, ``channel`` is not a channel.
        """
        refuse_unknown_channel(channel)
        with self.settings_lock:
            return self._stored_channel_settings(channel)

    def _stored_channel_settings(self, channel: str) -> ChannelSettings:
        """Under ``settings_lock``: ``channel``'s stored settings as their record."""
        block = self._settings[channel]
        values = {field: copy.deepcopy(block.get(field)) for field in _CHANNEL_FIELDS}
        if values['acquire'] is not None:
            values['acquire'] = AcquireMode(values['acquire'])
        if not self.scope.capabilities.has_focus:
            values['autofocus'] = False
        return ChannelSettings(**values)

    @api(reads=True)
    def depth_advisories(self, channel: str) -> DepthAdvisories:
        """Which depth hints to show: summing or binning cut back to 8 bits, or a JPG of a deeper mode.

        Read from what is stored and held, never from what a window shows:
        ``channel``'s stored ``frames_summed``, the binning the camera holds
        (``scope.camera.binning``; no binning hint while that is unknown),
        the stored image mode, and the stored output formats for a still
        and for a run. Only ``summing`` depends on ``channel``.

        Args:
            channel: The channel whose summing is read.

        Returns:
            The three hints, each True when it is to be shown.

        Raises:
            ArgumentRefusedError: ``'channel_unknown'``, ``channel`` is not a channel.
        """
        refuse_unknown_channel(channel)
        binning = self.scope.camera.binning
        with self.settings_lock:
            mode = self._settings['image_mode']
            frames_summed = self._settings[channel].get('frames_summed')
            formats = self._settings['image_output_format']
            output_formats = (formats['live'], formats['run'])
        return DepthAdvisories(
            summing=depth_truncation_warning_active(frames_summed, mode),
            binning=depth_truncation_warning_active(binning, mode),
            jpg=jpg_depth_warning_active(mode, output_formats),
        )

    @api(sets='channel_settings', admitted_by=(Admission.LANE_CALL, Admission.GUARDED_WRITE))
    @_guarded_write
    def set_channel_settings(
        self,
        channel: str,
        *,
        acquire: AcquireMode | None = NOT_THIS_FIELD,
        illumination_ma: float = NOT_THIS_FIELD,
        gain_db: float = NOT_THIS_FIELD,
        auto_gain: bool = NOT_THIS_FIELD,
        exposure_ms: float = NOT_THIS_FIELD,
        false_color: bool = NOT_THIS_FIELD,
        frames_summed: int = NOT_THIS_FIELD,
        focus_z_um: float | None = NOT_THIS_FIELD,
        autofocus: bool = NOT_THIS_FIELD,
        display_color: str | None = NOT_THIS_FIELD,
        composite_brightness_threshold_pct: float = NOT_THIS_FIELD,
        video_duration_s: float = NOT_THIS_FIELD,
    ) -> ChannelSettings:
        """Write any of ``channel``'s settings, judged whole: all of them are stored, or none.

        Each field named is written; a field left out is left as it is, and
        None is a value (``acquire`` None stops the channel acquiring,
        ``focus_z_um`` None clears the saved focus, ``display_color`` None
        shows the catalog's color). On the wire a key left out is a
        field not written, and null is the value.

        Every field is judged before any is stored: its range, Z's travel
        for a focus, and the stored auto-gain range for auto-gain turned on.
        A gain or exposure past the attached camera's range, a current above
        the LED board's maximum, or a sum above 100 is then set at the limit,
        stored so, and told once (``'value_clamped'``). Then, for the shown
        channel, the camera takes the gain, exposure and auto-gain, and an
        illumination goes on its lit LED, before anything is stored, so a
        value the camera or the LED refuses is not stored and the earlier
        one stays. ``auto_gain`` False named with a gain or an exposure
        means those values, the loop off; named alone, it keeps what the
        loop reached (the lock, read by ``channel_auto_gain_lock``).
        While a run or a
        diagnostic holds the scope the values are stored only and put on at
        its end; while a home holds it, a value the shown channel's camera
        or LED would take is refused.

        Args:
            channel: The channel written.
            acquire: What the channel captures; None, nothing.
            illumination_ma: The LED current, in mA.
            gain_db: The camera gain, in dB.
            auto_gain: The camera's auto-gain is on.
            exposure_ms: The camera exposure, in ms.
            false_color: The channel's image is false-colored.
            frames_summed: How many frames a capture sums, at least 1; above
                100 it is set at 100.
            focus_z_um: The Z saved as the channel's focus, in micrometers;
                None clears it.
            autofocus: A step of the channel autofocuses.
            display_color: The channel's color as ``'#rrggbb'``; None, the
                catalog's.
            composite_brightness_threshold_pct: The brightness, as a percentage
                of full scale, below which the channel's pixels add nothing
                to a composite.
            video_duration_s: How long a video step of the channel records, in s.

        Returns:
            The channel's settings as stored once the write is done, the
            lock's values and the focus as Z stores it among them.

        Raises:
            ArgumentRefusedError: ``'channel_unknown'``, ``channel`` is not a
                channel; ``'gain_range_inverted'``, ``auto_gain`` True while the
                stored auto-gain range has its minimum gain above its
                maximum.
            SettingRefusedError: ``'not_offered'``, a field this channel
                does not carry, a control it does not offer (False Color or
                a Sum on transmitted light, auto-gain on luminescence), its
                read None; ``'wrong_kind'`` or ``'out_of_range'``, a value
                its setting does not take, a focus that is not finite among
                them. The sentence names the field as it was passed
                (``Ex405's composite_brightness_threshold_pct``); ``path``
                is the setting's (``Ex405.composite_brightness_threshold``).
            ConfigurationDefectError: ``'channels_unresolved'``, this scope's
                channels could not be resolved.
            HardwareCommandRefusedError: ``'not_on_this_scope'``, this scope
                does not have ``channel`` and the write sets it to acquire,
                turns its auto-gain on or saves its focus;
                ``'scope_held'``, as described above, or the
                write is the shown channel's illumination, its LED is lit at
                0 mA, the value is above 0 mA, and a manual recording runs (a
                recording keeps the light it started under). Nothing is
                stored.
            CameraSettingFailedError: the shown channel's camera did not take
                its gain, exposure or auto-gain, ``'camera_rejected'``, it
                refused one or its driver raised from the write (chained), or
                ``'camera_no_answer'``, it answered neither of two tries, so
                whether it took it is not known; or ``'camera_read_failed'``,
                a gain or exposure, on any channel, while the camera's gain
                and exposure range is unread, naming them, none sent. Nothing
                is stored.
            ProtocolRunRefusedError: ``'positions_unreachable'``, a focus on a
                scope with no Z axis.
            PositionOutOfRangeError: ``'position_out_of_range'``, a focus outside Z's travel.
        """
        # Read first, before any other name is bound: the fields this call
        # was asked to write, by their parameter names.
        asked = {
            field: value
            for field, value in locals().items()
            if field in _CHANNEL_FIELDS and value is not NOT_THIS_FIELD
        }
        return self._set_channel_fields(channel, asked, member='set_channel_settings')

    @_guarded_write
    def set_channel_stimulation(
        self,
        channel: str,
        *,
        stim_enabled: bool = NOT_THIS_FIELD,
        stim_illumination_ma: float = NOT_THIS_FIELD,
        stim_frequency_hz: float = NOT_THIS_FIELD,
        stim_pulse_width_ms: float = NOT_THIS_FIELD,
        stim_pulse_count: int = NOT_THIS_FIELD,
    ) -> ChannelSettings:
        """Write any of ``channel``'s stimulation settings, as ``set_channel_settings`` writes the others.

        Not API: stimulation is off the published surface until it returns
        in the shape its re-add gives it, and this is the in-process write
        the GUI's stimulation controls make meanwhile. One write routine
        with ``set_channel_settings``, so each value is judged, clamped and
        refused as that member's are. Turning stimulation on stops the
        channel acquiring in the same write, as setting a channel to
        acquire stops it stimulating: one channel does not capture and
        stimulate at once.

        Args:
            channel: The channel written.
            stim_enabled: The channel stimulates.
            stim_illumination_ma: The stimulation's LED current, in mA.
            stim_frequency_hz: The stimulation's pulse rate, in Hz.
            stim_pulse_width_ms: Each stimulation pulse's length, in ms.
            stim_pulse_count: How many pulses a stimulation gives.

        Returns:
            The channel's settings as stored once the write is done.

        Raises:
            As ``set_channel_settings``: ``SettingRefusedError``
            ``'not_offered'`` for a channel that does not stimulate among
            them.
        """
        # Read first, before any other name is bound, as set_channel_settings'.
        asked = {
            field: value
            for field, value in locals().items()
            if field in _CHANNEL_FIELDS and value is not NOT_THIS_FIELD
        }
        if asked.get('stim_enabled') is True:
            asked['acquire'] = None
        return self._set_channel_fields(channel, asked, member='set_channel_stimulation')

    def _set_channel_fields(
        self, channel: str, asked: Mapping[str, object], *, member: str
    ) -> ChannelSettings:
        """Judge and write ``asked``, ``channel``'s fields by name, whole: the one write of a channel's settings by a caller.

        ``member`` is the caller's name, as a refusal names it.
        """
        refuse_unknown_channel(channel)
        # Before the ranges: a field the channel does not carry has no
        # setting to judge a value against.
        self._refuse_fields_not_offered({channel: asked})
        template = self.scope.settings_template
        fields = {}
        for field, value in asked.items():
            value = python_values(value)
            path = f'{channel}.{field}'
            subject = f"{channel}'s {field}"
            try:
                settings_paths.check_value(template, path, value)
            except SettingRefusedError as refused:
                raise refused.naming(subject) from None
            fields[field] = value
        if (
            fields.get('acquire') is not None
            or fields.get('auto_gain') is True
            or fields.get('focus_z_um') is not None
        ):
            self.scope.channel_identity.refuse_unless_on_scope(
                channel, member, then='take these settings'
            )
        self._write_channels(
            self._ask_channel_write({channel: fields}),
            member=member,
            then_camera=True,
        )
        return self.channel_settings(channel)

    def apply_channel_camera(self, channel: str) -> 'CameraSettingsInEffect | None':
        """Put ``channel``'s stored exposure, gain and auto-gain on the camera, and wait.

        Nothing is written when the camera already holds ``channel`` at its
        stored settings (``scope.camera.hold_channel``), and nothing when no
        camera is connected: every caller shows the channel whether or not
        there is a camera to set, and a call that needs the camera itself (a
        capture, a run, Go To Step) is refused by its own check before it
        gets here. This is asked before ``channel`` is checked against the
        scope, since bring-up shows BF before it knows the scope has one.

        The one way a channel's settings reach the camera outside a run,
        in-process: ``show_channel`` (the public way), bring-up's BF,
        ``go_to_step``'s step channel, a write to the shown channel and a run's
        end each call it. A stored auto-gain
        arms the live auto loop, capped to the channel's class and the
        installation's override, as the GUI's Auto Gain/Exp box does; a
        camera without hardware auto-gain applies the channel manually.

        Returns:
            What ``scope.camera.hold_channel`` returns: the gain and exposure
            now in effect; ``None`` with no camera connected.

        Raises:
            ArgumentRefusedError: ``'channel_unknown'``, ``channel`` is not a channel.
            HardwareCommandRefusedError: ``'not_on_this_scope'``, this scope has
                no ``channel``.
            ConfigError: this scope's channels could not be resolved. Nothing is applied.
            HardwareCommandRefusedError: a run, a diagnostic or a home holds the
                scope (an autofocus is a run), or ``'not_connected'``, naming
                the camera, when it leaves during the call; nothing is applied.
            CameraSettingFailedError: the camera did not take a setting --
                refused it, did not answer it, or a read it needed failed so
                it was not sent (its ``reason``); the others were applied.
                With the camera's range unread, ``'camera_read_failed'``
                naming every setting, none of which was sent.
        """
        if not self.scope.camera_connected:
            return None
        return self.scope.camera.hold_channel(channel)

    @api(in_process=True, admitted_by=(Admission.LANE_CALL,))
    def capture_still(
        self,
        channel: str | None = None,
        *,
        force_to_8bit: bool = False,
        accept_dark: bool = False,
        measure_saturation: bool = False,
        timeout_s: float = 0.0,
        frames_summed: int = 1,
        sum_delay_s: float = 0.0,
        exposed_after_call: bool = False,
    ) -> CapturedStill:
        """Take one image and hand it back with its record; nothing is saved (``manual_capture.start_save_still`` saves one).

        In-process: a CapturedStill has no wire form. On the wire it is
        ``POST /api/v1/still``, at the camera's own depth, taking every
        argument but ``force_to_8bit``: the record as JSON, then the
        image's bytes; a Python caller is handed the array.

        Args:
            channel: Must name the shown channel (else
                ``'channel_not_shown'``): the camera takes that channel's
                stored exposure, gain and auto-gain for the frame, and keeps
                them. After a raw camera write (``CameraAPI.set_gain_db``,
                ``set_exposure_ms``, ``set_auto_gain``) the camera holds no channel's
                settings, and none are written: the raw values stand, and the record's
                ``held_channel`` is None. Until the call returns, a change of
                the shown channel is refused ``'capture_in_flight'``. None (the
                default) takes the camera as it is set, and the channel may
                change meanwhile.
            force_to_8bit: Convert the image to 8 bits; False (the default)
                keeps the camera's depth (``CapturedStill.significant_bits``).
            accept_dark: Skip the dark-frame judgment, the record's ``dark``
                None. False (the default) judges the image kept while a
                channel is lit: ``dark`` True when essentially no pixel is
                lit. The frame is kept either way.
            measure_saturation: Measure the frame's saturation, on its record
                (``FrameRecord.saturated_fraction``). A frame at least 98%
                saturated is kept like any other. False leaves it None.
            timeout_s: Seconds each grab keeps taking frames for one that
                every change counts and whose own exposure and gain match the
                values set, from 0 to 30 days; 0, the default, gives each grab
                one try.
            frames_summed: How many frames are summed into the image; above
                100, 100 are, the record's ``frames_summed`` says 100, and the
                capture, once taken, reports one ``'value_clamped'`` notice.
                Above 1 only under a channel that sums, the one named or, with
                none named, the one the camera holds: fluorescence and
                luminescence sum, transmitted light does not (its
                ``channel_settings`` read ``frames_summed`` None).
            sum_delay_s: The wait, in seconds, between summed frames.
            exposed_after_call: True keeps only a frame exposed after this
                call, for a caller that changed what the camera sees outside
                LVP (its own light or shutter) and waited for it to settle.
                False (the default) waits for LVP's own changes only, so the
                frame can predate a change made outside LVP.

        Returns:
            CapturedStill: The image and the instrument's record of its frame.

        Raises:
            ArgumentRefusedError: ``'channel_unknown'``, ``channel`` is not a
                channel; ``'out_of_range'``, ``frames_summed`` is not a whole number
                of at least 1; ``'not_offered'``, it is above 1 under a channel
                that does not sum (``offered`` ``(1,)``); ``'not_a_number'`` or ``'out_of_range'``, a time is not a wait
                from 0 to 30 days, or the wait for the capture
                and every frame of its sum together is longer. Nothing is
                captured.
            HardwareCommandRefusedError: ``'not_on_this_scope'``, this scope
                has no ``channel``; ``'not_connected'``, naming the camera,
                with none connected or one removed during the capture;
                ``'camera_not_streaming'``, its feed is stopped;
                ``'channel_not_shown'``, ``channel`` is not the shown channel,
                nothing captured; ``'other_led_lit'``, given ``channel``, an
                LED other than its own is lit before the grab (nothing
                captured) or lit the frame;
                ``'scope_held'``, a run, a diagnostic or a
                home holds the scope and this call is not made under it.
            ConfigurationDefectError: ``'channels_unresolved'``, this scope's
                channels could not be resolved. Nothing is captured.
            CaptureFailedError: ``'no_frame'``, the camera delivered none
                within its grab window; ``'deadline_expired'``, changes kept
                landing until the deadline passed; ``'no_fresh_frame'``,
                frames came but none within the grab's bound counted for the
                ``setting`` changed; ``'chunk_rejected'``, frames counted but
                none at the ``setting`` asked; ``'record_read_failed'``, a
                frame came but the camera did not answer a read of the gain,
                exposure or black level its record needs, so it was not kept.
            CameraSettingFailedError: given ``channel``, the camera did not take
                one of its settings: ``'camera_rejected'``, it refused one or
                its driver raised from the write (chained);
                ``'camera_no_answer'``, it answered neither of two tries, so
                whether it took it is not known; ``'camera_read_failed'``, the
                camera's gain and exposure range could not be read, so none
                was sent. Nothing was captured.
            CameraReadFailedError: ``'camera_read_failed'``, the camera did not answer whether it is
                grabbing, asked before the capture; nothing was captured.
            FrameDepthError: ``'frame_depth_exceeded'``, the frame holds a value
                above the significant bits it states, so it cannot be
                scaled; a fault in what wrote it.
        """
        for name, value in (('timeout_s', timeout_s), ('sum_delay_s', sum_delay_s)):
            refuse_unless_wait_s(value, name)
        if channel is not None:
            # Asked before the shown channel, which is always on this scope, so
            # a channel that is not is told so rather than that it is not shown.
            self.scope.channel_identity.refuse_unless_on_scope(
                channel, 'capture_still', then='be captured'
            )
        keeping = contextlib.nullcontext() if channel is None else self._keeping_the_shown_channel()
        with keeping:
            if channel is not None and channel != self._shown_channel:
                raise HardwareCommandRefusedError('channel_not_shown', 'capture_still')
            still = self.scope.imaging.capture_still(
                channel,
                force_to_8bit=force_to_8bit,
                accept_dark=accept_dark,
                measure_saturation=measure_saturation,
                timeout_s=timeout_s,
                frames_summed=frames_summed,
                sum_delay_s=sum_delay_s,
                exposed_after_call=exposed_after_call,
            )
        if channel is not None and lit_other_than(
            self.scope.illumination, channel, still.record.illumination_by_address_ma
        ):
            raise HardwareCommandRefusedError('other_led_lit', 'capture_still')
        return still

    @contextlib.contextmanager
    def _keeping_the_shown_channel(self):
        """Refuse a change of the shown channel until the block ends: a still named for it is being taken.

        Entered before the shown channel is read, so a change asked for after
        that read finds the still counted.
        """
        with self._stills_of_the_shown_channel_lock:
            self._stills_of_the_shown_channel += 1
        try:
            yield
        finally:
            with self._stills_of_the_shown_channel_lock:
                self._stills_of_the_shown_channel -= 1

    @api
    def new_protocol(
        self,
        *,
        tiling: str = '1x1',
        use_zstacking: bool = False,
        period_s: float | None = None,
        duration_s: float | None = None,
    ) -> 'Protocol':
        """Build a protocol from this session's settings (the window's New).

        One step per acquiring channel at every well of the session's labware,
        at the current objective, tiled and z-stacked as asked. The build
        is refused when no channel acquires, rather than answering an empty
        protocol; a labware with no wells still gives an empty protocol,
        which ``add_step`` fills at the current position.

        Args:
            tiling: The tile grid at each well, a grid the installation's
                tiling catalog offers, such as ``'3x3'``; ``'1x1'`` (the
                default) is one tile.
            use_zstacking: Stack each step through the stored z-stack (the
                setting ``zstack``); False takes one plane.
            period_s: The protocol's period, in seconds: 0 (one scan) or at
                least 1; None takes the setting ``protocol.period_minutes``.
            duration_s: The protocol's duration, in seconds: 0 (one scan) or
                more; None takes the setting ``protocol.duration_hours``.

        Raises:
            ProtocolRunRefusedError: ``'no_acquiring_channel'``, no channel
                acquires; ``'tiling_unknown'``, a grid this
                installation does not offer; ``'overlap_out_of_range'``, the
                stored tile overlap outside 0 to 50; ``'tiling_scale_unknown'``,
                the optics give no field of view to space the tiles by;
                ``'tiles_outside_travel'``, a tile past the X or Y travel;
                ``'zstack_not_configured'``, a
                z-stack with no extent; ``'positions_unreachable'``, a grid on
                a scope with no X/Y motor or a z-stack on one with no Z
                motor; ``'zslices_outside_travel'``, a slice past the Z travel.
            ObjectiveUnknownError: the objective in the light path is
                unknown, so the config cannot be assembled:
                ``'slot_unknown'``, ``'slot_unassigned'`` or
                ``'slot_objective_not_in_catalog'`` on a turret scope; ``'objective_not_confirmed'``
                with no turret, no person has confirmed the objective.
            ProtocolScheduleRefusedError: ``'schedule_not_runnable'``,
                ``period_s`` is below 1 and not 0, ``duration_s`` is below 0,
                or either is not a finite number.
            AxisStateUnknownError: ``'position_unknown'``, an acquiring channel has no saved focus, so
                its steps would save the current Z, and Z does not know its
                position. Reported once.
            AxisMovingError: ``'axis_moving'``, Z is moving, so the current
                Z is a place it is passing through. Nothing is built.
        """
        from _lumascope.modules.protocol import Protocol, schedule_from_units

        config = self.get_sequenced_capture_config(tiling=tiling, use_zstacking=use_zstacking)
        # Converted here, judged where the protocol is built.
        for key, seconds in (('period', period_s), ('duration', duration_s)):
            if seconds is not None:
                config[key] = schedule_from_units(key, seconds, judged=False, unit='seconds')
        channel_configs = config['channel_configs']
        self.scope.protocols.refuse_no_acquiring_channel(channel_configs)
        if any(
            Protocol.channel_acquires(cfg) and cfg['focus_z_um'] is None
            for cfg in channel_configs.values()
        ):
            self.scope.motion.refuse_unknown_positions(
                ('Z',), recording=True, then='make a new protocol'
            )
        return self.scope.protocols.create_protocol(input_config=config)

    @_guarded_write
    def new_shown_protocol(
        self,
        *,
        tiling: str = '1x1',
        use_zstacking: bool = False,
        period_s: float | None = None,
        duration_s: float | None = None,
    ) -> 'Protocol':
        """Build a protocol as ``new_protocol`` does and make it the one the person has open.

        The window's New: the protocol built is ``shown_protocol``, and the
        next start opens no file, since none holds it until it is saved.
        A refused build changes neither.

        Raises:
            As ``new_protocol``.
        """
        protocol = self.new_protocol(
            tiling=tiling, use_zstacking=use_zstacking, period_s=period_s, duration_s=duration_s
        )
        self._show_protocol(protocol, '')
        return protocol

    @api
    def create_empty_protocol(self) -> 'Protocol':
        """A protocol with no steps, on this session's labware and timing.

        Needs no objective: it has no step to stamp one into, so it can be
        created while the objective in the light path is unknown -- at
        startup, before the turret is in a known slot. Steps added later
        carry the objective they were taken with.

        Raises:
            ProtocolScheduleRefusedError: ``'schedule_not_runnable'``, the
                stored period (``protocol.period_minutes``) is below a second
                and not 0, or the stored duration
                (``protocol.duration_hours``) is below 0.
        """
        import _lumascope.modules.config_helpers as config_helpers

        return self.scope.protocols.create_protocol(
            empty_config=config_helpers.get_empty_protocol_config_from_settings(
                self.settings_snapshot, self.scope.wellplate_loader
            )
        )

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def add_step(
        self,
        protocol: 'Protocol',
        *,
        channels: 'Iterable[str] | None' = None,
        at: PlateLocation | None = None,
        before_step_index: int | None = None,
        after_step_index: int | None = None,
        use_zstacking: bool = False,
    ) -> list[int]:
        """Add a step to ``protocol`` from this session's settings and live position.

        One step per channel whose ``acquire`` is set, at the live stage
        position on the protocol's plate, with the current objective, in
        the settings' channel order (the window's Add Step). It is refused
        when nothing would be added.

        Returns the inserted steps' indexes, in protocol order: each
        stack's slices when stacked. They sit together, so
        ``protocol.step_records[i]`` reads each one.

        Args:
            protocol: The protocol the steps are added to.
            channels: The channels to add a step for, in that order, instead
                of the acquiring channels: each takes its stored settings, and
                one whose ``acquire`` is None is added as an image step, so a
                caller adds without changing the settings. None (the
                default) adds one step per acquiring channel.
            at: Where on the protocol's plate the steps are, instead of the
                live position: X and Y in mm, Z in um. None on an axis this
                scope has no motor for is no position there; on an axis it
                moves, it is refused. None (the default) takes the live
                position.
            before_step_index: The step the new steps are placed before,
                counted from 0.
            after_step_index: The step the new steps are placed after,
                counted from 0. With
                neither given, they follow the last step; both given is
                refused.
            use_zstacking: Make each added step a z-stack of the stored
                z-stack settings, as ``new_protocol`` does for its steps; the
                protocol's other steps are left as they are.

        Raises:
            AxisMovingError: ``'axis_moving'``, with no ``at``, an axis is
                moving, so the live position is a place it is passing
                through. Nothing is added.
            ProtocolRunRefusedError: ``'position_unknown'``, an axis does
                not know its position; ``'no_acquiring_channel'``, no channel
                acquires; ``'step_position_missing'``, ``at`` is None on an
                axis this scope moves; ``'positions_outside_travel'``, ``at``
                lies outside the stage's travel. With ``use_zstacking``, also
                ``'zstack_not_configured'``, ``'positions_unreachable'`` or
                ``'zslices_outside_travel'``, as ``apply_zstacking`` refuses
                the stored stack. Nothing is added.
            ObjectiveUnknownError: the objective in the light path is
                unknown, as ``ScopeSession.objective_id`` refuses:
                ``'slot_unknown'``, ``'slot_unassigned'`` or
                ``'slot_objective_not_in_catalog'`` on a turret scope;
                ``'objective_not_confirmed'`` with no turret, no person has
                confirmed the objective. Nothing is added.
            ConfigurationDefectError: ``'channels_unresolved'``, ``channels`` is given
                and this scope's channels could not be resolved. Nothing is added.
            ArgumentRefusedError: ``'channel_unknown'``, a name in ``channels``
                is not a channel; ``'not_a_number'``, an axis of ``at`` is NaN.
            HardwareCommandRefusedError: ``'not_on_this_scope'``, this scope has
                no channel named in ``channels``; ``'not_connected'``, with no
                ``at``, the model's motor controller is not connected, so
                there is no live position. Nothing is added.
            CatalogNameRefusedError: ``'labware_unknown'``, with no ``at``,
                the protocol's plate is not in the catalog, so the live
                position cannot be stated on it. Nothing is added.
            StepNotFoundError: ``'no_such_step'``, an impossible
                ``before_step_index`` / ``after_step_index``.
            StepEditRefusedError: ``'step_value_refused'``, both given.
        """
        if channels is None:
            # Already in the drawers' order, which is the order the steps take.
            channel_configs = self.get_channel_configs()
            channel_order = None
        else:
            channels = tuple(channels)
            for channel in channels:
                self.scope.channel_identity.refuse_unless_on_scope(
                    channel, 'add_step', then='take a step'
                )
            channel_configs = self.get_channel_configs(list(channels))
            # A channel named is acquired whatever its stored acquire, as a
            # still unless it is stored as a video.
            for channel_config in channel_configs.values():
                if channel_config['acquire'] is None:
                    channel_config['acquire'] = AcquireMode.IMAGE
            channel_order = list(channels)
        zstack_params = None
        if use_zstacking:
            import _lumascope.modules.config_helpers as config_helpers

            with self.settings_lock:
                zstack_params = config_helpers.get_zstack_params_from_settings(self._settings)
        return self.scope.protocols.add_step(
            protocol,
            channel_configs=channel_configs,
            plate_position=at if at is not None else self.plate_position_on(protocol.labware_id),
            channel_order=channel_order,
            before_step_index=before_step_index,
            after_step_index=after_step_index,
            zstack_params=zstack_params,
        )

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def update_step(
        self,
        protocol: 'Protocol',
        step_index: int,
        *,
        channel: str,
        label: str | None = None,
    ) -> str:
        """Rewrite a step of ``protocol`` from this session's settings and live position.

        The window's Change: step ``step_index`` takes ``channel``'s
        settings, the live stage position on the protocol's plate and the
        current objective, as ``add_step`` takes them for a new step.

        Returns the step's name after the update.

        Args:
            protocol: The protocol whose step is rewritten.
            step_index: The step rewritten, counted from 0.
            channel: The channel whose settings the step takes.
            label: The step's new label, its characters other than letters,
                digits, dashes and underscores removed, as ``rename_step``
                takes it; None (the default) keeps its label.

        Raises:
            AxisMovingError: ``'axis_moving'``, an axis is moving, so the live
                position is a place it is passing through. The step is
                unchanged.
            ArgumentRefusedError: ``'channel_unknown'``, ``channel`` is not a channel.
            HardwareCommandRefusedError: ``'not_on_this_scope'``, this scope has
                no ``channel``; ``'not_connected'``, the model's motor
                controller is not connected, so there is no live position.
                Nothing is changed on either.
            ConfigurationDefectError: ``'channels_unresolved'``, this scope's
                channels could not be resolved. The step is unchanged.
            CatalogNameRefusedError: ``'labware_unknown'``, the protocol's
                plate is not in the catalog, so the live position cannot be
                stated on it. The step is unchanged.
            ObjectiveUnknownError: the objective in the light path is
                unknown, as ``add_step`` raises it: ``'slot_unknown'``,
                ``'slot_unassigned'`` or ``'slot_objective_not_in_catalog'`` on
                a turret scope; ``'objective_not_confirmed'`` with no turret.
                The step is unchanged.
            ProtocolRunRefusedError: ``'position_unknown'``, an axis
                does not know its position; ``'no_acquiring_channel'``,
                ``channel`` is not set to acquire; ``'channel_already_in_add'``,
                ``channel`` is already taken by another step made by the same
                ``add_step`` call: steps added together are one composite, one
                image per channel. The step is unchanged.
            StepEditRefusedError: ``'step_value_refused'``, the step is a
                slice of a z-stack and ``channel`` is not its channel: a
                slice's place in its stack is measured from its channel's
                reference slice; or ``label`` has no letter, digit, dash or
                underscore. The step is unchanged.
            StepNotFoundError: ``'no_such_step'``, ``step_index`` is not a
                step of ``protocol``.
        """
        self.scope.channel_identity.refuse_unless_on_scope(
            channel, 'update_step', then='take a step'
        )
        return self.scope.protocols.update_step(
            protocol,
            step_index,
            channel=channel,
            channel_configs=self.get_channel_configs(),
            plate_position=self.plate_position_on(protocol.labware_id),
            label=label,
        )

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def save_channel_focus(self, channel: str) -> float:
        """Save the live Z as ``channel``'s focus; no protocol step changes.

        The channel's focus is where ``new_protocol`` builds each of the
        channel's steps. A step's Z is set by ``add_step`` (the live Z),
        ``update_step``, ``apply_focus_to_channel_steps`` or an autofocus
        scan, never by saving a focus.

        Args:
            channel: The channel whose focus is saved.

        Returns:
            The Z stored as the channel's focus, in micrometers.

        Raises:
            ProtocolRunRefusedError: ``'positions_unreachable'`` -- this scope
                has no Z axis. Nothing is written.
            AxisStateUnknownError: ``'position_unknown'``, Z is homing or lost
                its reference. Nothing is written.
            AxisMovingError: ``'axis_moving'``, Z is moving, so its number is a
                place it is passing through. Nothing is written.
            PositionOutOfRangeError: ``'position_out_of_range'``, the live Z lies outside Z's travel (an
                in-process move past the limits). Nothing is written.
            ArgumentRefusedError: ``'channel_unknown'``, ``channel`` is not a channel.
            HardwareCommandRefusedError: ``'not_on_this_scope'``, this scope has
                no ``channel``; ``'scope_disconnected'`` or ``'not_connected'``,
                Z's motor controller is out of reach. Nothing is written.
            ConfigurationDefectError: ``'channels_unresolved'``, this scope's channels
                could not be resolved. Nothing is written.
        """
        self.scope.channel_identity.refuse_unless_on_scope(
            channel, 'save_channel_focus', then='take a focus'
        )
        z = self.scope.protocols.focus_z_um(then='save the focus')
        stored = self._store_channel_focus(channel, z)
        logger.info(f'[Session  ] Focus saved: {channel} Z={stored}')
        return stored

    def _store_channel_focus(self, channel: str, z_um: float) -> float:
        """A channel's focus through the one channel write, refused unless Z can reach it; returns the Z stored."""
        self._store_channel_fields({channel: {'focus_z_um': z_um}})
        with self.settings_lock:
            return self._settings[channel]['focus_z_um']

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def save_bookmark(self, axes: 'Iterable[StageAxis]') -> PlateLocation:
        """Save where the stage is on ``axes`` as the bookmark (the window's bookmark buttons).

        X and Y are stored in plate millimeters on the selected plate, Z in
        micrometers: the frame the go-to-bookmark moves read them in.

        Args:
            axes: The axes saved, each ``'X'``, ``'Y'`` or ``'Z'``; an axis
                not named keeps its stored bookmark.

        Returns:
            The values stored, as ``bookmark`` reads them; an axis not in
            ``axes`` is None.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, a name in ``axes`` that
                is not X, Y or Z. Nothing is written.
            AxisStateUnknownError: ``'position_unknown'``, an axis it reads
                does not know its position, so the number it reports is not
                one to save: the axes in ``axes``, X and Y together. Nothing
                is written.
            AxisMovingError: ``'axis_moving'``, an axis it reads is moving, so
                its number is a place it is passing through: the axes in
                ``axes``, X and Y together. Nothing is written.
            HardwareCommandRefusedError: ``'not_connected'`` -- the motor
                controller is not connected; ``'axis_absent'`` -- this scope
                has no motor for an axis in ``axes``, so there is no place on
                it to save. Nothing is written.
        """
        import _lumascope.modules.config_helpers as config_helpers

        axes = tuple(axes)
        for axis in axes:
            self.scope.motion.refuse_absent('save_bookmark', axis)
        # Only the axes kept are read, so a Z bookmark is saved while X moves.
        position = config_helpers.kept_plate_position(
            self.scope, self._settings['protocol']['labware'], axes, then='save the bookmark'
        )
        saved = PlateLocation(
            x_mm=position.x_mm if 'X' in axes else None,
            y_mm=position.y_mm if 'Y' in axes else None,
            z_um=position.z_um if 'Z' in axes else None,
        )
        stored = {'X': saved.x_mm, 'Y': saved.y_mm, 'Z': saved.z_um}
        with self.settings_lock:
            for axis in axes:
                self._store_setting(f'bookmark.{axis.lower()}', stored[axis])
        logger.info(f'[Session  ] Bookmark saved: {saved}')
        return saved

    @api
    @property
    def bookmark(self) -> PlateLocation:
        """The bookmark: X and Y in plate millimeters on the selected plate, Z in micrometers.

        What ``save_bookmark`` or ``save_all_bookmarks`` stored, in
        the frame the go-to-bookmark moves read it in.

        Raises:
            Nothing.
        """
        with self.settings_lock:
            stored = self._settings['bookmark']
            return PlateLocation(x_mm=stored['x'], y_mm=stored['y'], z_um=stored['z'])

    @api(stop='Operation.stop', admitted_by=(Admission.LANE_CALL,))
    def start_go_to_bookmark(self, axes: 'Iterable[StageAxis]') -> 'Operation[None]':
        """Start ``axes`` moving to the bookmark; returns its ``Operation`` without waiting for it to end, and ``result()`` waits (the window's go-to-bookmark buttons).

        Reads ``bookmark`` for the axes given, as ``save_bookmark`` wrote
        them: X and Y in mm on the selected plate (``start_move_to_plate``,
        the axes given on one lane task), Z in um (``start_move_z``).

        Args:
            axes: The axes moved, each ``'X'``, ``'Y'`` or ``'Z'``; an axis
                not named is left where it is.

        Returns:
            One ``Operation`` for the moves started, done once every one has
            ended: its ``result()`` is None when all arrived, and raises the
            first that did not, X and Y before Z, as
            ``MotionAPI.start_move_z`` says.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, a name in ``axes`` that
                is not X, Y or Z. Nothing was driven.
            HardwareCommandRefusedError: ``'not_connected'``,
                ``'axis_absent'``, ``'position_unread'``,
                ``'lid_open_before_motion'`` or ``'monitor_ended'``, as
                ``MotionAPI.start_move_to_plate`` or ``MotionAPI.start_move_z``.
                Any move already started is stopped.
            PositionOutOfRangeError: ``'position_out_of_range'``, the bookmark is outside what this
                stage can reach. Any move already started is stopped.
            AxisStateUnknownError: ``'position_unknown'``, an axis of the scope does not know its
                position, whichever axes are named. Any move already
                started is stopped.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer. Nothing was
                driven.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take a command; ``'board_lost'``, the board is no longer
                connected. Any move already started is stopped first, by one
                STOP that withholds no move asked before it, and waited on
                until it settles.
            MotorStopFailedError: ``'motor_stop_failed'``, a move already started could not be
                stopped: the board did not take the STOP, or the move did not
                settle after it.
        """
        axes = frozenset(
            refuse_unless_offered(StageAxis, axis, f'axes[{at}]') for at, axis in enumerate(axes)
        )
        mark = self.bookmark
        motion = self.scope.motion
        with motion.starting_together() as moves:
            if 'X' in axes or 'Y' in axes:
                moves.append(
                    motion.start_move_to_plate(
                        PlateLocation(
                            x_mm=mark.x_mm if 'X' in axes else None,
                            y_mm=mark.y_mm if 'Y' in axes else None,
                            z_um=None,
                        )
                    )
                )
            if 'Z' in axes:
                moves.append(motion.start_move_z(mark.z_um))
        return Operation.all_of(tuple(moves))

    def go_to_bookmark(self, axes: 'Iterable[StageAxis]') -> None:
        """Move ``axes`` to the bookmark, and return once they have arrived.

        ``start_go_to_bookmark`` followed by its operation's ``result()``.

        Args:
            axes: The axes moved, each ``'X'``, ``'Y'`` or ``'Z'``; an axis
                not named is left where it is.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, as
                ``start_go_to_bookmark``.
            HardwareCommandRefusedError: ``'not_connected'``,
                ``'axis_absent'``, ``'position_unread'``,
                ``'lid_open_before_motion'`` or ``'monitor_ended'``, as
                ``start_go_to_bookmark``. Any move already started is stopped.
            PositionOutOfRangeError: ``'position_out_of_range'``, the bookmark is outside what this
                stage can reach. Any move already started is stopped.
            AxisStateUnknownError: ``'position_unknown'``, an axis of the scope does not know its
                position, whichever axes are named. Any move already
                started is stopped.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take a command; or an axis did not arrive and is UNKNOWN, the
                motion monitor's ``'stalled'``, ``'board_lost'``,
                ``'position_unread_after_move'``, ``'status_unread'`` or
                ``'monitor_ended_mid_move'``, or ``'faulted'``; see
                ``MotionAPI.start_move_z``.
            MoveStoppedError: ``'stopped'``, a stop ended a move;
                ``'lid_open_mid_move'``, the lid was opened while it moved.
            MoveSupersededError: ``'superseded'``, another move or a home
                took an axis first.
            MotorStopFailedError: ``'motor_stop_failed'``, as ``start_go_to_bookmark``.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_go_to_bookmark``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was driven.
        """
        refuse_waiting_on_this_thread('go_to_bookmark')
        self.start_go_to_bookmark(axes).result()

    @api(stop='Operation.stop', admitted_by=(Admission.LANE_CALL,))
    def start_go_to_channel_focus(self, channel: str) -> 'Operation[None]':
        """Start Z moving to ``channel``'s saved focus; returns its ``Operation`` without waiting for it to end, and ``result()`` waits (the window's Go To Focus).

        Reads the focus ``channel_settings`` answers as ``focus_z_um`` and
        moves Z there (``MotionAPI.start_move_z``). A channel whose focus
        was never saved has no height to go to: a step built for it takes
        the current Z instead.

        Args:
            channel: The channel whose focus Z moves to.

        Returns:
            The started move, as ``MotionAPI.start_move_z`` returns it.

        Raises:
            ArgumentRefusedError: ``'channel_unknown'``, ``channel`` is not a
                channel. Nothing was driven.
            NoSavedFocusError: ``'no_saved_focus'``, no focus was ever
                saved for ``channel``. Nothing was driven.
            HardwareCommandRefusedError: ``'not_connected'``,
                ``'axis_absent'``, ``'position_unread'`` or
                ``'monitor_ended'``, as ``MotionAPI.start_move_z``. Nothing
                was driven.
            PositionOutOfRangeError: ``'position_out_of_range'``, the focus is outside Z's travel.
                Nothing was driven.
            AxisStateUnknownError: ``'position_unknown'``, an axis of the scope does not know its
                position, Z or another. Nothing was driven.
            MoveBehindAFailureError: ``'behind_a_failure'``, quiet, raised only to
                a window's request (``Caller.GUI``) asked before a window's move
                failed and lost an axis: that failure is its answer. Nothing was
                driven.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take the command; ``'board_lost'``, the board is no longer
                connected.
        """
        from _lumascope.modules.exceptions import NoSavedFocusError

        refuse_unknown_channel(channel)
        with self.settings_lock:
            focus = self._settings[channel]['focus_z_um']
        if focus is None:
            raise NoSavedFocusError(channel)
        return self.scope.motion.start_move_z(focus)

    def go_to_channel_focus(self, channel: str) -> None:
        """Move Z to ``channel``'s saved focus, and return once it has arrived.

        ``start_go_to_channel_focus`` followed by its operation's ``result()``.

        Args:
            channel: The channel whose focus Z moves to.

        Raises:
            ArgumentRefusedError: ``'channel_unknown'``, as
                ``start_go_to_channel_focus``.
            NoSavedFocusError: ``'no_saved_focus'``, no focus was ever
                saved for ``channel``. Nothing was driven.
            HardwareCommandRefusedError: ``'not_connected'``,
                ``'axis_absent'``, ``'position_unread'`` or
                ``'monitor_ended'``, as ``MotionAPI.start_move_z``. Nothing
                was driven.
            PositionOutOfRangeError: ``'position_out_of_range'``, the focus is outside Z's travel.
                Nothing was driven.
            AxisStateUnknownError: ``'position_unknown'``, an axis of the scope does not know its
                position, Z or another. Nothing was driven.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take the command; or Z did not arrive and is UNKNOWN, the
                motion monitor's ``'stalled'``, ``'board_lost'``,
                ``'position_unread_after_move'``, ``'status_unread'`` or
                ``'monitor_ended_mid_move'``, or ``'faulted'``; see
                ``MotionAPI.start_move_z``.
            MoveStoppedError: ``'stopped'``, a stop ended the move;
                ``'lid_open_mid_move'``, the lid was opened while it moved.
            MoveSupersededError: ``'superseded'``, another move or a home
                took Z first.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_go_to_channel_focus``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was driven.
        """
        refuse_waiting_on_this_thread('go_to_channel_focus')
        self.start_go_to_channel_focus(channel).result()

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def save_all_bookmarks(self) -> PlateLocation:
        """Save the live Z as the Z bookmark and as the focus of every channel this scope has.

        The window's Set All Bookmarks. Returns the Z bookmark stored, as
        ``bookmark`` reads it; X and Y, which it does not save, are None.

        Raises:
            ProtocolRunRefusedError: ``'positions_unreachable'`` -- this scope
                has no Z axis. Nothing is written.
            AxisStateUnknownError: ``'position_unknown'``, Z is homing or lost
                its reference. Nothing is written.
            AxisMovingError: ``'axis_moving'``, Z is moving, so its number is a
                place it is passing through. Nothing is written.
            HardwareCommandRefusedError: ``'scope_disconnected'`` or
                ``'not_connected'``, Z's motor controller is out of reach.
                Nothing is written.
            PositionOutOfRangeError: ``'position_out_of_range'``, the live Z lies outside Z's travel (an
                in-process move past the limits), so no step could be saved
                at it. Nothing is written.
        """
        z = self.scope.protocols.focus_z_um(then='save the bookmarks')
        channels = sorted(self._channels_on_scope())
        # Every focus judged before the bookmark is, so a refusal stores
        # neither; then both in one hold.
        foci = self._channel_writing(
            self._judge_channel_fields({channel: {'focus_z_um': z} for channel in channels}), {}
        )
        with self.settings_lock:
            self._store_setting('bookmark.z', z)
            self._write_channel_fields(foci)
        logger.info(f'[Session  ] Bookmarks saved: Z={z}, and as the focus of {channels}')
        return PlateLocation(x_mm=None, y_mm=None, z_um=z)

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def apply_focus_to_channel_steps(self, protocol: 'Protocol', channel: str) -> int:
        """Save the live Z as ``channel``'s focus and as the Z of its every step.

        A slice of a z-stack takes the Z plus its offset from its channel's
        reference slice, so each stack is placed with its reference at the
        Z and keeps its spacing. Returns how many steps took it.

        Args:
            protocol: The protocol whose steps of ``channel`` take the Z.
            channel: The channel whose focus is saved and whose steps take it.

        Raises:
            ProtocolRunRefusedError: ``'positions_unreachable'`` -- this scope
                has no Z axis. Nothing is written.
            AxisStateUnknownError: ``'position_unknown'``, Z is homing or lost
                its reference. Nothing is written.
            AxisMovingError: ``'axis_moving'``, Z is moving, so its number is a
                place it is passing through. Nothing is written.
            PositionOutOfRangeError: ``'position_out_of_range'``, the live Z lies outside Z's travel (an
                in-process move past the limits). Nothing is written.
            ArgumentRefusedError: ``'channel_unknown'``, ``channel`` is not a channel.
            HardwareCommandRefusedError: ``'not_on_this_scope'``, this scope has
                no ``channel``; ``'scope_disconnected'`` or ``'not_connected'``,
                Z's motor controller is out of reach. Nothing is written.
            ConfigurationDefectError: ``'channels_unresolved'``, this scope's channels
                could not be resolved. Nothing is written.
        """
        self.scope.channel_identity.refuse_unless_on_scope(
            channel, 'apply_focus_to_channel_steps', then='take a focus'
        )
        z = self.scope.protocols.focus_z_um(then='apply the focus')
        self._store_channel_focus(channel, z)
        updated = self.scope.protocols.apply_focus_to_channel_steps(protocol, channel, z)
        logger.info(f'[Session  ] Focus applied: {channel} Z={z} to {updated} step(s)')
        return updated

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def delete_step(self, protocol: 'Protocol', step_index: int) -> None:
        """Remove step ``step_index`` from ``protocol``.

        Args:
            protocol: The protocol the step is removed from.
            step_index: The step removed, counted from 0.

        Raises:
            StepNotFoundError: ``'no_such_step'``, ``step_index`` is not a
                step of ``protocol``. Nothing is removed.
        """
        self.scope.protocols.delete_step(protocol, step_index)

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def rename_step(self, protocol: 'Protocol', step_index: int, label: str) -> str:
        """Give step ``step_index`` of ``protocol`` the label ``label``; returns its new name.

        Args:
            protocol: The protocol whose step is renamed.
            step_index: The step renamed, counted from 0.
            label: The step's new label. Every character that is not a
                letter, digit, dash or underscore is removed, a space among
                them; what is left is the label.

        Raises:
            StepNotFoundError: ``'no_such_step'``, ``step_index`` is not a
                step of ``protocol``. The step keeps its name.
            StepEditRefusedError: ``'step_value_refused'``, ``label`` has no
                letter, digit, dash or underscore. The step keeps its name.
        """
        return self.scope.protocols.rename_step(protocol, step_index, label)

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def set_protocol_labware(self, protocol: 'Protocol', labware_id: str) -> str:
        """Put ``protocol`` on the plate ``labware_id``; returns the key it took.

        The protocol's plate only: the scope's is ``select_labware``'s. On a
        scope with no XY stage the protocol takes Center Plate.

        Args:
            protocol: The protocol put on the plate.
            labware_id: The plate's name in the labware catalog.

        Raises:
            CatalogNameRefusedError: ``'labware_unknown'``, ``labware_id`` is not a
                plate the catalog has. The protocol keeps its plate.
        """
        return self.scope.protocols.set_labware(protocol, labware_id)

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def set_protocol_schedule(
        self,
        protocol: 'Protocol',
        *,
        period_s: float,
        duration_s: float,
    ) -> None:
        """Set ``protocol``'s period and duration, in seconds; 0 for both is one scan.

        Args:
            protocol: The protocol rescheduled.
            period_s: The time from one scan's start to the next, in
                seconds: 0 or at least 1.
            duration_s: How long the protocol runs, in seconds: 0 or more.

        Raises:
            ProtocolScheduleRefusedError: ``'schedule_not_runnable'``,
                ``period_s`` is below 1 and not 0, ``duration_s`` is below 0,
                or either is not a finite number;
                the protocol keeps the schedule it had.
        """
        from _lumascope.modules.protocol import schedule_from_units

        protocol.modify_time_params(
            period=schedule_from_units('period', period_s, judged=False, unit='seconds'),
            duration=schedule_from_units('duration', duration_s, judged=False, unit='seconds'),
        )

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def set_protocol_file_name_prefix(self, protocol: 'Protocol', prefix: str) -> None:
        """Give ``protocol`` the prefix its runs' saved file names begin with.

        Args:
            protocol: The protocol given the prefix.
            prefix: The prefix, kept as given; a run's saved file names
                begin with it, made safe for a file name.

        Raises:
            Nothing.
        """
        protocol.modify_file_name_prefix(prefix)

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def set_step_autofocus(
        self, protocol: 'Protocol', *, enabled: bool, step_index: int | None = None
    ) -> None:
        """Turn autofocus on or off for step ``step_index`` of ``protocol``, or for every step.

        A slice of a z-stack is set with every slice of its channel in that
        stack: a stack is focused once, and the found focus is placed on its
        channel's reference slice whichever slices were set.

        Args:
            protocol: The protocol whose steps are set.
            enabled: True turns autofocus on, False off.
            step_index: The step set, counted from 0; None (the default)
                sets every step.

        Raises:
            StepNotFoundError: ``'no_such_step'``, ``step_index`` is not a step of ``protocol``.
                Nothing changes.
        """
        if step_index is None:
            protocol.modify_autofocus_all_steps(enabled=enabled)
        else:
            protocol.modify_autofocus(step_index=step_index, enabled=enabled)

    @api(reads=True)
    def turret_slot_questions(self, protocol: 'Protocol') -> list['TurretSlotQuestion']:
        """What to ask about ``protocol``'s turret slots: one question per objective, or none.

        A step that cannot say which slot it means is one whose objective is
        in two or more slots and that recorded none, or whose recorded slot
        now holds another objective. Each is refused by a run and by going
        to it until ``point_steps_at_turret_slot`` answers its question.
        LumaViewPro asks when a protocol is opened. Empty on a scope with no
        turret, and for steps whose objective no slot holds, which a load
        and a run refuse as ``turret_objectives_unassigned``.

        Args:
            protocol: The protocol whose steps are read.

        Raises:
            Nothing.
        """
        return self.scope.protocols.turret_slot_questions(protocol)

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def point_steps_at_turret_slot(
        self, protocol: 'Protocol', objective_id: str, slot: int
    ) -> tuple[int, ...]:
        """Answer ``objective_id``'s turret slot question: its steps now record ``slot``.

        Points exactly the steps ``turret_slot_questions`` names for
        ``objective_id``; every other step keeps its slot. Returns
        the indexes of the steps pointed, which are empty when no question names it.

        Args:
            protocol: The protocol whose steps are pointed.
            objective_id: The objective the question is about, as
                ``turret_slot_questions`` names it.
            slot: The turret slot its steps record; it holds
                ``objective_id`` now.

        Raises:
            HardwareCommandRefusedError: ``'axis_absent'``, the scope has no
                turret, said before ``slot`` is judged. Nothing is changed.
            ArgumentRefusedError: ``'slot_not_holding_objective'``, ``slot``
                does not hold ``objective_id`` now (``offered``: the slots
                that do). Nothing is changed.
        """
        self._refuse_without_a_turret('point_steps_at_turret_slot')
        return self.scope.protocols.point_steps_at_turret_slot(protocol, objective_id, slot)

    @api
    @property
    def tiling_config(self) -> 'TilingConfig':
        """The tiling grids this installation offers: the scope's copy, read at bring-up.

        What a caller needs to choose a grid: ``available`` lists the
        labels ``new_protocol`` and ``apply_tiling`` accept, and
        ``default`` is the one to preselect; ``Protocol.tiling`` names
        the grid a protocol's steps already carry, or says they carry more
        than one. Read once with the
        installation's other catalogs, so a tiling.json edited while the
        program runs is seen at the next start, and every protocol is built
        against the same grids. The record is frozen: a caller cannot change
        the grids a session offers.

        Raises:
            Nothing.
        """
        return self.scope.protocols.tiling_config

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def apply_tiling(self, protocol: 'Protocol', tiling: str) -> None:
        """Expand each step of ``protocol`` not yet tiled into the tile grid ``tiling``.

        Steps already tiled keep their tiles. The tiles are spaced for the
        configured frame, binning and tile overlap, laid out on the
        protocol's own plate.

        Args:
            protocol: The protocol whose steps are tiled.
            tiling: The grid, one of ``tiling_config.available``, such as
                ``'3x3'``.

        Raises:
            ProtocolRunRefusedError: ``'tiling_unknown'``, ``tiling`` is not
                a grid this installation offers; ``'overlap_out_of_range'``,
                the stored tile overlap outside 0 to 50; ``'already_tiled'``,
                every step of the protocol is; ``'step_position_missing'``, a step
                has no position on an axis the tiles move;
                ``'objective_not_in_catalog'``,
                a step's objective is not in the catalog;
                ``'tiling_scale_unknown'``, the optics give no field of view
                to space the tiles by; ``'positions_unreachable'``, the scope
                has no X/Y motor; ``'tiles_outside_travel'``, a tile falls
                outside the stage's travel. Nothing changes.
            CatalogNameRefusedError: ``'labware_unknown'``, the protocol's plate is
                not in the catalog. Nothing changes.
        """
        import _lumascope.modules.config_helpers as config_helpers

        self.scope.protocols.apply_tiling(
            protocol,
            tiling,
            frame_dimensions=config_helpers.get_frame_dimensions_from_settings(self._settings),
            binning_size=config_helpers.get_binning_from_settings(self._settings),
            overlap_percent=self._settings['tiling_overlap_pct'],
        )

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def apply_zstacking(self, protocol: 'Protocol') -> None:
        """Expand every step of ``protocol`` not already in a stack into the stored z-stack.

        The stack is the stored ``zstack``, as ``new_protocol`` and
        ``add_step`` stack: its extent ``zstack.range_um`` and slice spacing
        ``zstack.step_size_um`` in micrometers, and ``zstack.position``, where
        each step's Z sits in its stack. A caller wanting another stack
        writes those settings first.

        Args:
            protocol: The protocol whose steps are stacked.

        Raises:
            ProtocolRunRefusedError: ``'zstack_not_configured'``, the stored
                range or step size is not greater than zero (the shipped
                default); ``'positions_unreachable'``, the scope has no Z
                motor; ``'step_position_missing'``, a step has no position on
                an axis this scope moves; ``'zslices_outside_travel'``, a
                slice falls outside the Z travel. Nothing changes.
        """
        import _lumascope.modules.config_helpers as config_helpers

        with self.settings_lock:
            stack = config_helpers.get_zstack_params_from_settings(self._settings)
        self.scope.protocols.apply_zstacking(
            protocol,
            range_um=stack['range_um'],
            step_size_um=stack['step_size_um'],
            z_reference=stack['z_reference'],
        )

    @api
    @property
    def zstack_slice_count(self) -> int:
        """How many slices the stored z-stack takes at each position: 0 when it takes none.

        The count ``start_zstack``, ``apply_zstacking`` and a step added with
        ``use_zstacking`` lay down from ``zstack.range_um`` and
        ``zstack.step_size_um``: a slice at each end and one every step between.
        0 while either is not greater than zero (the shipped stack), which
        those members refuse as ``'zstack_not_configured'``.

        Raises:
            Nothing.
        """
        import _lumascope.modules.config_helpers as config_helpers
        from _lumascope.modules.zstack_config import ZStackConfig

        with self.settings_lock:
            stack = config_helpers.get_zstack_params_from_settings(self._settings)
        return ZStackConfig(
            range=stack['range_um'],
            step_size=stack['step_size_um'],
            current_z_reference=stack['z_reference'],
        ).number_of_steps()

    @api(in_process=True, admitted_by=(Admission.LANE_CALL, Admission.GUARDED_WRITE))
    @_guarded_write
    def go_to_step(self, protocol: 'Protocol', step_index: int, *, step_list_revision: int) -> None:
        """Go to step ``step_index`` of ``protocol``; return once the camera holds the step's channel and the stage has arrived.

        What ``start_go_to_step`` does, then the started operation's
        ``result()``: the step's channel goes on the camera while the stage
        travels; see ``start_go_to_step`` for what going to a step does and
        refuses. A refusal names ``go_to_step``.

        Args:
            protocol: The protocol whose step is gone to.
            step_index: The step gone to, counted from 0.
            step_list_revision: ``protocol.step_list_revision`` as the caller
                read it when it chose ``step_index``.

        Raises:
            StepListChangedError: ``'step_list_changed'``, as
                ``start_go_to_step``. Nothing changes.
            StepNotFoundError: ``'no_such_step'``, as ``start_go_to_step``. Nothing changes.
            ProtocolRunRefusedError: ``'step_position_missing'``,
                ``'validation_failed'``,
                ``'turret_objectives_unassigned'``, ``'turret_slot_reassigned'``,
                ``'objective_in_several_slots'``, ``'objective_not_mounted'`` or
                ``'values_out_of_range'``, as ``start_go_to_step``. Nothing
                changes.
            ArgumentRefusedError: ``'channel_unknown'`` or
                ``'gain_range_inverted'``, as ``start_go_to_step``. Nothing
                changes.
            HardwareCommandRefusedError: ``'not_on_this_scope'``,
                ``'not_connected'``, ``'scope_held'`` or
                ``'capture_in_flight'``, as ``start_go_to_step``. Nothing
                changes.
            ConfigurationDefectError: ``'channels_unresolved'``, as
                ``start_go_to_step``. Nothing changes.
            CameraSettingFailedError: ``'camera_read_failed'``, as
                ``start_go_to_step``, and nothing changes; or the camera did
                not take a setting of the step's channel, ``'camera_rejected'``
                or ``'camera_no_answer'``, as ``start_go_to_step``, and the
                moves started are stopped.
            AxisStateUnknownError: ``'position_unknown'``, as ``start_go_to_step``. Nothing changes.
            PositionOutOfRangeError: ``'position_out_of_range'``, as ``start_go_to_step``; any move
                already started is stopped, nothing else changes.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take a command, and any move already started is stopped; or an
                axis did not arrive and is UNKNOWN, the motion monitor's
                ``'stalled'``, ``'board_lost'``,
                ``'position_unread_after_move'``, ``'status_unread'`` or
                ``'monitor_ended_mid_move'``, or ``'faulted'``; see
                ``MotionAPI.start_move_z``.
            MoveStoppedError: ``'stopped'``, a stop ended a move;
                ``'lid_open_mid_move'``, the lid was opened while it moved.
            MoveSupersededError: ``'superseded'``, another move or a home
                took an axis first.
                The channel and the preview are the step's.
            MotorStopFailedError: ``'motor_stop_failed'``, a move already started could not be
                stopped, as ``start_go_to_step``.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread; call either form from a worker. Or
                ``'blocking_on_worker'``, called on a lane's worker.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was started.
        """
        self._start_go_to_step(protocol, step_index, step_list_revision, 'go_to_step').result()

    @api(stop='Operation.stop', admitted_by=(Admission.LANE_CALL, Admission.GUARDED_WRITE))
    @_guarded_write
    def start_go_to_step(
        self, protocol: 'Protocol', step_index: int, *, step_list_revision: int
    ) -> 'Operation[None]':
        """Start going to step ``step_index`` of ``protocol`` (the window's click on a step).

        This start waits for part of its work: it returns once the turret
        has reached the step's objective and the camera holds the step's
        channel's settings, and only the X, Y and Z moves are still under
        way in the ``Operation`` it returns. Since it waits on the camera
        lane, it is refused on the UI thread: call it from a worker.

        Every refusal is asked before anything moves. Then one task on the
        scope's motion lane: the axes are asked once whether they know their
        position; the turret turns to the step's objective and X, Y and Z
        are started towards the step together, on the protocol's own plate,
        at the targets a run computes for the step. Then one task on the LED
        board's lane: the step's values go into its channel's live settings
        as any channel write puts them, the channel acquiring as the step
        does, so the channel and the step agree; its saved focus is left as
        it is, where New starts the next protocol; and the step's LED preview is
        applied -- its channel at its current when ``protocol_led_on`` is
        set, every channel dark when not. The LEDs are free while the turret
        turns: a light the person switches meanwhile is replaced by a first
        visit's preview and kept by a repeat visit to the shown channel. One
        go-to-step runs at a time; another asked meanwhile waits for this
        one. It returns once both tasks have run,
        before the stage arrives, with one ``Operation`` for the moves it
        started, X and Y as one request (``MotionAPI.start_move_xy``) and
        then Z: done once every one has ended, its ``result()`` returns None
        when all arrived and raises the first that did not, in X, Y, Z
        order, as ``MotionAPI.start_move_z`` says; its
        ``stop()`` stops the moves still under way. ``go_to_step`` waits on
        it. A caller that does not wait hears a fault on the way from the
        motion monitor, which reports it. Only the axes this scope has
        are moved: a manual scope moves nothing, does the rest and returns
        an operation already done.

        A repeat of the step this session last went to, in a step list
        unchanged since (``step_list_revision``), does everything but
        the preview: a channel the person lit or put out in between stays as
        they left it, and when
        another channel was shown meanwhile the step's channel is shown again,
        lit or dark as the shown channel was.

        Once those tasks have run, the step's channel's stored settings go on
        the camera before this returns, so a still asked after
        it is taken at the step's settings.

        The step is named by its index in the list the caller read: the
        step is read once, as the call begins, against
        ``step_list_revision``, and everything after goes to that step, so
        an edit of the list made while this waits changes nothing it does.

        Args:
            protocol: The protocol whose step is gone to.
            step_index: The step gone to, counted from 0.
            step_list_revision: ``protocol.step_list_revision`` as the caller
                read it when it chose ``step_index``.

        Raises:
            StepListChangedError: ``'step_list_changed'``, the step list has
                changed since ``step_list_revision`` was read, or a change of
                it is under way, so ``step_index`` may name another step; a
                quiet outcome. Nothing changes.
            StepNotFoundError: ``'no_such_step'``, ``step_index`` is not a step of ``protocol``.
                Nothing changes.
            ProtocolRunRefusedError: ``'step_position_missing'``, the step
                has no position on an axis the scope drives.
                ``'validation_failed'``, the step names an objective this
                installation's catalog lacks. This scope cannot
                put the step's objective in the light path: on a turret scope
                ``'turret_objectives_unassigned'``, no slot carries it, or
                ``'turret_slot_reassigned'`` or ``'objective_in_several_slots'``,
                the slot the step meant is no longer one slot carrying it;
                without a turret ``'objective_not_mounted'``, it is not the
                selected objective. ``'values_out_of_range'``, a value the
                step would store in its channels is outside its channel
                setting's range, each named by column and bound. Nothing
                changes. A value past the hardware's limit is stored at the
                limit and told, a ``value_clamped`` notice, not refused.
            ArgumentRefusedError: ``'channel_unknown'``, the step's channel
                is no channel of the release; ``'gain_range_inverted'``, the step turns
                auto-gain on while the stored auto-gain range has its minimum
                gain above its maximum. Nothing changes.
            ConfigurationDefectError: ``'channels_unresolved'``, this scope's
                channels could not be resolved. Nothing changes.
            AxisStateUnknownError: ``'position_unknown'``, an axis of the scope does not know its
                position, whichever the step moves. Nothing changes.
            HardwareCommandRefusedError: ``'not_on_this_scope'``, the step's
                channel is not one this scope has; ``'not_connected'``, this
                scope's motor controller or camera is not connected, or its
                LED controller is not and the step's preview would light;
                ``'scope_held'``, a run, a diagnostic or a
                home holds the scope, or a manual recording runs and the
                step's channel is not the shown one or its preview would
                light an LED not lit above 0 mA; ``'capture_in_flight'``, a
                saved still is being taken, in the same two cases, or a
                ``capture_still`` that names the shown channel is, and the
                step's channel is another. Nothing changes.
            PositionOutOfRangeError: ``'position_out_of_range'``, the step lies outside an axis's travel;
                any move already started is stopped, nothing else changes.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take an axis's command, and any move already started is
                stopped; ``'board_lost'``, the board is no longer connected; or
                the turret's move to the step's slot did not arrive and the
                turret is UNKNOWN, the motion monitor's ``'stalled'``,
                ``'position_unread_after_move'``, ``'status_unread'`` or
                ``'monitor_ended_mid_move'``, or ``'faulted'``; see
                ``MotionAPI.start_move_z``.
            MoveStoppedError: ``'stopped'`` or ``'lid_open_mid_move'``, the
                turret's move to the step's slot was ended.
            MoveSupersededError: ``'superseded'``, another move or a home
                took the turret first.
            CameraSettingFailedError: ``'camera_read_failed'``, the camera's gain
                and exposure range could not be read after its last readout
                change, naming the step's gain and exposure, and nothing
                changes; or the camera did not take a setting of the step's
                channel, ``'camera_rejected'``, it refused one or its driver
                raised from the write (chained), or ``'camera_no_answer'``,
                it answered neither of two tries, so whether it took it is not
                known; the moves started are stopped, the channel and the
                preview the step's.
            MotorStopFailedError: ``'motor_stop_failed'``, a move already started could not be
                stopped: the board did not take the STOP, or the move did not
                settle after it.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread; ``'blocking_on_worker'``, called on a lane's worker.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was started.

        Any other raise once the moves have started (the preview's LED
        command among them) stops them first, by one STOP that withholds no
        move asked before it, and the step is not counted as gone to: going
        to it again shows its preview. Where another activity holds the
        scope by then, or no STOP can be sent, nothing is sent and the
        raise goes on as it is.
        """
        return self._start_go_to_step(protocol, step_index, step_list_revision, 'start_go_to_step')

    def _start_go_to_step(
        self, protocol: 'Protocol', step_index: int, step_list_revision: int, member: str
    ) -> Operation:
        """``start_go_to_step``, its refusals naming ``member``: the one body of both go-to-step members."""
        refuse_waiting_on_this_thread(member)
        # The lock below is held across waits on the motion and LED lanes, so
        # a lane's worker may not take it: it could wait on a holder that is
        # waiting on that worker.
        refuse_blocking_on_a_lane_worker(member)
        # The one read of the step, against the list the caller chose it
        # from: an edit on the UI thread takes no lock against this worker,
        # so every later use is of this row, whatever the list holds by then.
        step = protocol.step_row_at(step_index, revision=step_list_revision)
        channel = step['channel']
        # One go-to-step at a time, from its refusals to the camera's channel:
        # two interleaved across their lanes would leave the stage at one step
        # and the channel, the preview and the record at the other.
        with self._going_to_a_step, self._a_channel_change(channel, member):
            try:
                with self.scope.motion.starting_together() as started:
                    self._go_to_step_on_the_lanes(
                        protocol, step_index, step_list_revision, step, started
                    )
                    self.apply_channel_camera(channel)
            except BaseException:
                # The record the lane wrote names a step the stage did not reach.
                if self._is_last_step_gone_to(protocol, step_index, step_list_revision):
                    self._last_step_gone_to = None
                raise
        return started[0]

    def _is_last_step_gone_to(
        self, protocol: 'Protocol', step_index: int, step_list_revision: int
    ) -> bool:
        """Whether this is the step last gone to, in a step list unchanged since."""
        last = self._last_step_gone_to
        return (
            last is not None
            and last[0] is protocol
            and last[1:] == (step_index, step_list_revision)
        )

    def _go_to_step_on_the_lanes(
        self,
        protocol: 'Protocol',
        step_index: int,
        step_list_revision: int,
        step,
        started: list[Operation],
    ) -> None:
        """Go to a step: its refusals, its moves on the motion lane, its channel and preview on the LED board's.

        The moves' operation joins ``started`` the moment the motion lane
        returns it, so a raise from the LED board's half stops them.
        """
        from _lumascope.modules.protocol import (
            refuse_values_out_of_range,
            step_channel_values_refused,
        )

        # Converted from the step as the caller's call read it; the
        # conversion asks first whether the scope can put the step's
        # objective in the light path.
        targets = self.scope.protocols.targets_of_step(protocol, step_index, step)
        self.scope.channel_identity.refuse_unless_on_scope(
            step['channel'], 'go_to_step', then='be gone to'
        )
        # The step's own refusal of its values, in the step's form, before
        # the lanes are asked; the channel write's own is asked below.
        refuse_values_out_of_range(
            step_channel_values_refused(step),
            f'Step {step_index + 1}',
        )
        shows, asked = self._refuse_going_to_step(protocol, step_index, step_list_revision, step)
        # Every member inside bounds its own wait, so neither task has a bound
        # of its own to add.
        moves = self.motion_executor.call(
            IOTask(action=self._go_to_step_moves, args=(targets,)),
            'go_to_step',
            timeout_s=None,
        )
        started.append(Operation.all_of(moves))
        self.io_executor.call(
            IOTask(
                action=self._go_to_step_light,
                args=(protocol, step_index, step_list_revision, step, shows, asked),
            ),
            'go_to_step',
            timeout_s=None,
        )

    def _refuse_going_to_step(
        self, protocol: 'Protocol', step_index: int, step_list_revision: int, step
    ) -> tuple[bool, '_AskedChannelWrite']:
        """Every refusal of going to a step that is asked of the scope, before anything moves.

        In the order one task on a lane answered them: what holds the scope,
        then the boards, then the light and the step's channel values. Each
        is asked from a read made here; whatever changes after it is asked
        again where it acts -- a light asks the LED controller and a
        recording at its write, a lane asks the holder at its admission --
        so a late change only refuses after the moves, which then stop.

        Returns:
            Whether this visit shows the step's preview (a first visit, not a
            repeat), and the step's channel values as the channel write asked
            them.
        """
        # What holds the scope, or a control session someone else holds,
        # answers first, as a lane's admission answered before its task ran.
        refusing = self._activity_claim.refusing_holder(current_taking(), falsifies_recording=False)
        if refusing is not None:
            raise command_refused(refusing, 'go_to_step')
        # A motorized scope whose controller is out of reach cannot go to the
        # step: one that never came up has no axes, so the moves would be
        # none and the step a silent no-op.
        self.scope.motion.refuse_controller_not_connected('go_to_step')
        # The step's channel goes onto the camera after the moves; with no
        # camera the step would be moved to and stored with nothing to see.
        self.scope.camera.refuse_camera_not_connected('go_to_step')
        shows = not self._is_last_step_gone_to(protocol, step_index, step_list_revision)
        was_lit = self._channel_lit(self._shown_channel)
        moves_light = shows or self._shown_channel != step['channel']
        lit = self._settings['protocol_led_on'] if shows else was_lit
        address = self._led_address(step['channel'])
        if moves_light and lit and address is not None:
            # A preview that would light needs the LED controller, asked
            # before anything moves; a dark one needs no board. A recording
            # refuses a light of an LED not lit above 0 mA, so it is asked
            # here too, before the stage is sent anywhere; the light's own
            # write asks again on its lane.
            illumination = self.scope.illumination
            illumination.refuse_controller_not_connected('go_to_step')
            refusing = self._activity_claim.refusing_holder(
                current_taking(),
                falsifies_recording=illumination.lights_a_dark_led(
                    {(address, step['Illumination'])}
                ),
            )
            if refusing is not None:
                raise command_refused(refusing, 'go_to_step')
            self._refuse_lighting_a_still(address, step['Illumination'], 'go_to_step')
        # The step's values are judged and held to the hardware's limits
        # before anything moves, so their refusal (the camera's range unread
        # among them) leaves the stage where it is; they are stored once the
        # moves are under way, so a move's refusal stores nothing.
        return shows, self._ask_channel_write(self._offered_fields(self._step_channel_fields(step)))

    def _go_to_step_moves(self, targets: 'StepTargets') -> tuple[Operation, ...]:
        """The motion lane's half of ``go_to_step``: ask the axes once, start the moves.

        Returns the started moves: one XY request for the X and Y this scope
        has (done at once with neither), and Z's move when it has Z.
        """
        motion = self.scope.motion
        # The turret included: a failed turret home leaves T unknown
        # while the stage axes still know theirs. One command, so a capture
        # asked while the turret turns waits for the step's moves rather
        # than taking the new objective at the previous step's position.
        # A raise once a move has started stops the moves started before it
        # goes on.
        turns_turret = (
            targets.turret_slot is not None and targets.turret_slot != motion.turret_status.slot
        )
        with (
            motion.starting_together() as moves,
            motion.one_command(
                self.scope.capabilities.axes,
                then='go to the step',
                turns_turret=turns_turret,
            ),
        ):
            if targets.turret_slot is not None:
                # The step's own Z move follows, so the turret need not put Z back.
                motion.move_turret(targets.turret_slot, restore_z=False)
            moves.append(motion.start_move_xy(targets.x_um, targets.y_um))
            if targets.z_um is not None:
                moves.append(motion.start_move_z(targets.z_um))
        return tuple(moves)

    def _go_to_step_light(
        self,
        protocol: 'Protocol',
        step_index: int,
        step_list_revision: int,
        step,
        shows: bool,
        asked: '_AskedChannelWrite',
    ) -> None:
        """The LED board's lane's half of ``go_to_step``: the step into its channel, then its preview.

        After the step's moves are started. The light is decided here, in
        the task that writes it, from the LEDs as they are now: a light the
        person switched while the turret turned is what a first visit's
        preview replaces and what a repeat visit keeps.
        """
        self._load_step_into_channel(asked)
        self._last_step_gone_to = (protocol, step_index, step_list_revision)
        # A first visit is the step's preview. A repeat leaves the LEDs as the
        # person left them while the step's channel is shown, and moves the shown
        # channel, lit or dark as its LED reads, back to it when another was shown.
        was_lit = self._channel_lit(self._shown_channel)
        if shows or self._shown_channel != step['channel']:
            # A toggle the person makes while the stage travels lands after
            # the step's preview. The step's values are now its channel's, so
            # the channel lights at the step's current.
            lit = self._settings['protocol_led_on'] if shows else was_lit
            self._show_leds(step['channel'], lit)
            self._show_channel(step['channel'], was_lit=was_lit)

    def _load_step_into_channel(self, asked: '_AskedChannelWrite') -> None:
        """The step's asked values into its channel's live settings, through the one channel write.

        A run never writes here: it reads its steps from the protocol, and
        the person's live-view configuration is theirs to keep across it.
        On the IO lane, which may not wait on the camera's: the caller puts
        the step's channel on the camera once it is shown.
        """
        self._write_channels(asked, member='go_to_step', then_camera=False)

    @staticmethod
    def _step_channel_fields(step) -> dict[str, dict[str, object]]:
        """The fields a visit to ``step`` writes into its channel, keyed by the channel.

        The step's config dicts are copied; the protocol owns them. The
        channel's saved focus is not among them: it is where New starts the
        next protocol, so visiting a step must not move it.
        """
        channel_config = {
            'autofocus': step['Auto_Focus'],
            'false_color': step['False_Color'],
            'illumination_ma': step['Illumination'],
            'gain_db': step['Gain'],
            'auto_gain': step['Auto_Gain'],
            'exposure_ms': step['Exposure'],
            'frames_summed': step['Sum'],
        }
        # The step's Video Config cell keeps the protocol file's ``duration``.
        video_config = step.get('Video Config')
        if isinstance(video_config, dict) and 'duration' in video_config:
            channel_config['video_duration_s'] = video_config['duration']
        channel_config['acquire'] = step['Acquire']
        return {step['channel']: channel_config}

    def _led_address(self, channel: str) -> int | None:
        """The LED address ``channel`` lights on this unit, else None.

        None for a channel this unit's identity gives no LED; when the channel
        is one that drives an LED elsewhere, that is logged, since its
        preview would otherwise just not light with nothing naming why.
        """
        address = self.scope.illumination.led_address_of(channel)
        if (
            address is None
            and self.scope.led_connected
            and channel in common_utils.get_channels_with_led()
        ):
            logger.warning(
                f"[Session  ] This scope has no '{channel}' LED channel; preview will not light."
            )
        return address

    def _show_leds(self, channel: str, lit: bool) -> None:
        """``channel``'s LED lit at its stored current when ``lit``, every other LED dark."""
        with self.settings_lock:
            illumination_ma = self._settings[channel]['illumination_ma']
        self._show_leds_at(channel, illumination_ma, lit)

    def _show_leds_at(self, channel: str, illumination_ma: float, lit: bool) -> None:
        """``channel``'s LED lit at ``illumination_ma`` when ``lit``, every other LED dark.

        The one light-one-darken-rest outside a run, through the lease-free
        transition: it diffs against the LED store, so a channel already
        right does not blink, and refuses before anything is turned off.
        """
        self.scope.illumination.apply_transition(
            LedTransition.MANUAL_STEP,
            LedTransitionCtx(
                led_address=self._led_address(channel),
                illumination_ma=illumination_ma,
                preview_on=lit,
            ),
        )

    def _channel_lit(self, channel: str) -> bool:
        """Whether ``channel``'s LED reads lit in the LED store."""
        address = self.scope.illumination.led_address_of(channel)
        if address is None or not self.scope.led_connected:
            return False
        readings = self.scope.illumination.led_states
        return any(r.address == address and r.state == LedState.LIT for r in readings)

    def _show_channel(self, channel: str, *, was_lit: bool | None = None) -> None:
        """Make ``channel`` the shown channel, and tell the listeners when it moved
        or when the act that called this changed its light.

        ``was_lit`` is the shown channel's light as the act read it before it
        wrote; None for a caller that cannot read one (a run's step and end
        hear of the LED only once it has changed), whose light the LED
        event tells.
        """
        lit = self._channel_lit(channel)
        if channel == self._shown_channel and (was_lit is None or was_lit == lit):
            return
        self._shown_channel = channel
        from _lumascope.modules.notification_center import notifications

        notifications.tell_listeners(
            list(self._shown_channel_listeners),
            ShownChannel(channel=channel, lit=lit),
            category='Illumination',
        )

    def _step_lit_by_run(self, channel: str) -> None:
        """A run's step has shown ``channel``: it is the shown channel."""
        if self._shown_before_run is None:
            self._shown_before_run = self._shown_channel
        self._show_channel(channel)

    def _show_the_channel_shown_before_the_run(
        self, light: Callable[[LedTransition, LedTransitionCtx], object]
    ) -> None:
        """The run's cleanup has restored the camera and the LEDs: show the
        channel shown before the run again, at its stored settings.

        Called on the protocol thread, under the run's taking, so the
        camera is admitted; ``light`` is the run's LED door, since its lease
        still holds the LEDs.
        """
        before, self._shown_before_run = self._shown_before_run, None
        if before is not None:
            self._show_channel(before)
        self._apply_shown_channel(light)

    def _apply_shown_channel(
        self, light: Callable[[LedTransition, LedTransitionCtx], object]
    ) -> None:
        """Put the shown channel's stored settings on the camera, and on its LED when lit.

        An activity's end, under its taking: a channel write made while a
        run or a diagnostic held the scope was stored only (Eric's D3), and
        goes on here. With none, the camera already holds the channel and
        its LED is at its current, and nothing is written. The LED is lit
        or dark as the activity's end left it; ``light`` is the door that
        drives it, the run's lease at a run's end.

        Raises:
            What ``apply_channel_camera`` raises, and the LED's refusals.
        """
        channel = self._shown_channel
        self.apply_channel_camera(channel)
        if self._channel_lit(channel):
            with self.settings_lock:
                illumination_ma = self._settings[channel]['illumination_ma']
            light(
                LedTransition.MANUAL_STEP,
                LedTransitionCtx(
                    led_address=self._led_address(channel),
                    illumination_ma=illumination_ma,
                    preview_on=True,
                ),
            )

    @api
    @property
    def shown_channel(self) -> ShownChannel:
        """The channel the scope shows: its channel, and whether its LED is lit.

        Whether it is lit is as the scope last set it, at this read, whoever
        lit or darkened it.

        Raises:
            Nothing.
        """
        channel = self._shown_channel
        return ShownChannel(channel, self._channel_lit(channel))

    @api
    @property
    def last_save_folder(self) -> pathlib.Path | None:
        """The folder of the last file saved, whoever asked for the save.

        A save is a still, a recording, a run's images or a post-processing
        build's output, including what a build that failed part way did
        write. The folder moves when the file lands, never when the work
        starts, so work that wrote nothing leaves it where it was; the last
        save to land wins. None before anything is saved.

        Raises:
            Nothing.
        """
        return self._last_save_folder

    @api
    @property
    def folder_to_open(self) -> pathlib.Path:
        """The folder a person asking to see their saves is shown: the last save's, else the live folder.

        ``last_save_folder`` once anything is saved, else the ``live_folder``
        setting, either made absolute. A folder that is not there is refused
        here rather than answered: a window opening it is told nothing by the
        operating system's file browser, so a person pressing to see their
        saves would see nothing happen and never learn why.

        Raises:
            PathRefusedError: ``'capture_location_unusable'``, the folder is
                missing, is not a folder, or cannot be reached (a drive
                unplugged since the save); ``name`` is the folder, so a
                client still learns where the saves went.
        """
        folder = self._last_save_folder
        if folder is None:
            folder = pathlib.Path(self.setting('live_folder'))
        try:
            path_utils.require_capture_location(folder)
        except path_utils.CaptureLocationError as e:
            raise PathRefusedError('capture_location_unusable', str(folder), str(e)) from e
        return folder.resolve()

    @api
    @property
    def folder_to_load_protocol_from(self) -> pathlib.Path:
        """Where a window opens its question for the protocol to load: the remembered protocol's folder, else the live folder.

        A window's Save As opens there too, with the name of the protocol's
        file, when it has one, filled in. The folder of
        ``protocol.filepath``, the protocol the next start opens, so a person
        loads from where they last opened or saved one.
        The ``live_folder`` setting when none is remembered (after a
        person's New), when the one remembered is the shipped
        template's own default protocol (a fresh install, where no folder
        was chosen), or when its folder is gone: a file picker handed a
        missing folder opens somewhere else without a word. Either made
        absolute, a link in its path kept as the person chose it.

        Raises:
            Nothing.
        """
        with self.settings_lock:
            remembered = self._settings['protocol']['filepath']
        shipped = settings_init.stored_path(
            self.scope.settings_template['protocol']['filepath'], self.scope.installation_path
        )
        if remembered and remembered != shipped:
            folder = pathlib.Path(remembered).parent
            if path_utils.what_is_at(folder) is path_utils.At.FOLDER:
                return folder.absolute()
        return pathlib.Path(self.setting('live_folder')).absolute()

    def _saved(self, folder: pathlib.Path) -> None:
        """Record *folder* as where the last save landed: the producers' one writer of it."""
        self._last_save_folder = pathlib.Path(folder)

    @api(admitted_by=(Admission.LANE_CALL,))
    def show_channel(self, channel: str) -> ShownChannel:
        """Show ``channel``: every other LED dark, ``channel`` lit at its stored
        current if the shown channel was lit, then its camera settings, or
        none with no camera connected.

        The one way the shown channel changes outside a run; a run's steps
        and ``go_to_step`` move it too. A refusal of the request (the
        channel, the LED controller, a recording, a still being taken, a
        control session) is
        decided before any LED is turned off, so it leaves the LEDs as they
        were; what the camera, or a run or home that takes the scope, answers
        comes after the LEDs are shown. A channel this unit gives no LED is
        shown with every LED dark.

        Args:
            channel: The channel shown.

        Returns:
            The shown channel now.

        Raises:
            ArgumentRefusedError: ``'channel_unknown'``, ``channel`` is not a
                channel.
            HardwareCommandRefusedError: ``'not_on_this_scope'``, this scope has
                no ``channel``; ``'not_connected'``, naming the LED
                controller the light needs, or the camera when it leaves
                during the call; or ``'scope_held'``, a run,
                a diagnostic or a home holds the scope, or a manual recording
                runs and ``channel`` is not the shown one, or its LED would be
                lit from dark or 0 mA (a recording keeps one channel and the
                light it started under; nothing is changed);
                ``'capture_in_flight'``, the camera is taking a saved still,
                or a ``capture_still`` that names the shown channel, and
                ``channel`` is not the shown one (a still keeps the
                channel it was asked for; nothing is changed).
            ConfigurationDefectError: ``'channels_unresolved'``, this scope's
                channels could not be resolved.
            CameraSettingFailedError: the camera did not take a setting of the
                channel: ``'camera_rejected'``, it refused one or its driver
                raised from the write (chained); ``'camera_no_answer'``, it
                answered neither of two tries, so whether it took it is not
                known; ``'camera_read_failed'``, the camera's gain and
                exposure range could not be read, so none was sent. Its LEDs
                are already shown.
        """
        self.scope.channel_identity.refuse_unless_on_scope(channel, 'show_channel', then='be shown')
        with self._a_channel_change(channel, 'show_channel'):
            # The light is decided on the lane, in the task that writes it: read
            # off it, another show's switch could be caught between its old
            # LED going dark and its new one lighting.
            self.io_executor.call(
                IOTask(action=self._show_channel_light_on_lane, args=(channel,)),
                'show_channel',
                timeout_s=None,
            )
            self.apply_channel_camera(channel)
        return self.shown_channel

    def _show_channel_light_on_lane(self, channel: str) -> None:
        """The lane half of ``show_channel``: ``channel`` lit if the shown channel is, every other LED dark."""
        was_lit = self._channel_lit(self._shown_channel)
        self._show_leds(channel, was_lit)
        self._show_channel(channel, was_lit=was_lit)

    @contextlib.contextmanager
    def _a_channel_change(self, channel: str, member: str):
        """Change the shown channel to ``channel`` with no recording running and no still being taken.

        A manual recording's frames are named for one channel, so a change of
        it would falsify them: it is refused while one runs, before anything
        is changed, and a recording cannot start while it is under way (the
        claim's falsifying-change count). A still being taken refuses it for
        the same reason, a saved one or a client's that names the shown channel;
        a saved one asked for while the change is under way is taken
        on the channel the change ends on. Showing the channel already shown is
        no change. A control session held by someone else refuses it here
        too, before anything is changed. Any other holder of the scope
        refuses the change itself, on the lane it reaches.

        Raises:
            HardwareCommandRefusedError: ``'scope_held'``,
                naming the recording; ``'capture_in_flight'``, a still is
                being taken.
            ControlSessionRefusedError: ``'control_session_held'``, naming
                the session.
        """
        if channel == self._shown_channel:
            yield
            return
        claim = self._activity_claim
        refusing = claim.enter_falsifying_change(current_taking())
        if isinstance(refusing, ControlSession) or (
            refusing is not None and refusing.kind == WorkKind.RECORDING
        ):
            raise command_refused(refusing, member)
        try:
            if self.manual_capture.being_taken or self._stills_of_the_shown_channel:
                raise HardwareCommandRefusedError('capture_in_flight', member)
            yield
        finally:
            if refusing is None:
                claim.leave_falsifying_change()

    def _refuse_lighting_a_still(self, address: int, illumination_ma: float, member: str) -> None:
        """Refuse a light of the LED at ``address``, dark now, while a still is being taken.

        The still's frames would be part dark, part lit. An LED already lit
        above 0 mA may be lit again, as during a recording.

        Raises:
            HardwareCommandRefusedError: ``'capture_in_flight'``.
        """
        if self.manual_capture.being_taken and self.scope.illumination.lights_a_dark_led(
            {(address, illumination_ma)}
        ):
            raise HardwareCommandRefusedError('capture_in_flight', member)

    @api(admitted_by=(Admission.LANE_CALL,))
    def light_shown_channel(self, lit: bool) -> ShownChannel:
        """Light the shown channel's LED at its stored current, or darken it,
        then put its stored camera settings on the camera.

        Every other LED is dark either way. A channel this unit gives no LED
        has nothing to light, and stays dark. The camera is left on the
        channel's stored settings (nothing is written when it holds them
        already), unless no camera is connected.

        Args:
            lit: True lights the shown channel's LED at its stored current;
                False darkens it.

        Returns:
            The shown channel now.

        Raises:
            HardwareCommandRefusedError: ``'not_on_this_scope'``, the shown
                channel is not one this scope has; ``'not_connected'``, naming the LED
                controller the light needs; or
                ``'scope_held'``, a run, a diagnostic or a
                home holds the scope, or ``lit`` is True while a manual
                recording runs and the channel's LED is not lit above 0 mA
                (a recording keeps the light it started under; nothing is
                changed); ``'capture_in_flight'``, ``lit`` is True while the
                camera is taking a saved still and the channel's LED is not
                lit above 0 mA; nothing is changed. One lit above 0 mA is put
                at the stored current.
            ConfigurationDefectError: ``'channels_unresolved'``, this scope's
                channels could not be resolved.
            CameraSettingFailedError: the camera did not take a setting of the
                channel: ``'camera_rejected'``, it refused one or its driver
                raised from the write (chained); ``'camera_no_answer'``, it
                answered neither of two tries, so whether it took it is not
                known; ``'camera_read_failed'``, the camera's gain and
                exposure range could not be read, so none was sent. Its LED
                is already lit or dark.
        """
        channel = self._shown_channel
        self.scope.channel_identity.refuse_unless_on_scope(
            channel, 'light_shown_channel', then='be lit'
        )
        address = self.scope.illumination.led_address_of(channel)
        if lit and address is not None:
            with self.settings_lock:
                illumination_ma = self._settings[channel]['illumination_ma']
            self._refuse_lighting_a_still(address, illumination_ma, 'light_shown_channel')
        was_lit = self._channel_lit(channel)
        self._show_leds(channel, lit)
        self._show_channel(channel, was_lit=was_lit)
        self.apply_channel_camera(channel)
        return self.shown_channel

    @api(in_process=True, event=SettingsChanged)
    def add_settings_listener(self, listener: Callable[[SettingsChanged], None]) -> None:
        """Call ``listener(changed)`` after each write that stores settings.

        Whoever wrote them -- the GUI, a client, a script, the camera
        storing what it applied.

        Args:
            listener: Called as ``listener(changed)``, a ``SettingsChanged``
                whose ``paths`` are every dotted path that write stored: a
                member that writes several settings calls once. Called on
                the writer's thread, outside the settings lock, so a GUI
                listener schedules its drawing.

        Raises:
            Nothing.
        """
        self._settings_listeners.append(listener)

    @api(in_process=True)
    def remove_settings_listener(self, listener: Callable[[SettingsChanged], None]) -> None:
        """Stop telling ``listener``; a listener never added is a no-op.

        Args:
            listener: The callable ``add_settings_listener`` registered.

        Raises:
            Nothing.
        """
        with contextlib.suppress(ValueError):
            self._settings_listeners.remove(listener)

    def _tell_settings_changed(self, paths: tuple[str, ...]) -> None:
        from _lumascope.modules.notification_center import notifications

        notifications.tell_listeners(
            list(self._settings_listeners), SettingsChanged(paths), category='Settings'
        )

    @api(in_process=True, event=ShownChannel)
    def add_shown_channel_listener(self, listener: Callable[[ShownChannel], None]) -> None:
        """Tell ``listener`` the ``ShownChannel`` each time the shown channel moves, or the session lights or darkens it.

        The session's own acts are told: ``show_channel``,
        ``light_shown_channel`` and ``go_to_step``, and a run's step when it
        moves the shown channel. Every LED change, whoever made it -- a raw
        LED write, a run's light, what its end leaves lit -- is an ``led`` event
        (``scope.illumination.add_led_listener``).

        Args:
            listener: Called as ``listener(shown)``, the ``ShownChannel``
                now shown and whether its LED is lit, on the thread that
                changed it, so a GUI listener schedules its drawing.

        Raises:
            Nothing.
        """
        self._shown_channel_listeners.append(listener)

    @api(in_process=True)
    def remove_shown_channel_listener(self, listener: Callable[[ShownChannel], None]) -> None:
        """Stop telling ``listener``; a listener never added is a no-op.

        Args:
            listener: The callable ``add_shown_channel_listener`` registered.

        Raises:
            Nothing.
        """
        with contextlib.suppress(ValueError):
            self._shown_channel_listeners.remove(listener)

    @api(reads=True)
    def protocol_size_advisory(self, protocol: 'Protocol') -> 'ProtocolSizeAdvisory | None':
        """Warn before a protocol of more than 10,000 steps: its size for one scan and for the full run.

        Sized from the session's settings at the camera's frame size and
        depth now, a video step at the frame-rate limit, else at the rate
        the camera is delivering now, as a run's start sizes it.

        Args:
            protocol: The protocol sized.

        Returns:
            A ``ProtocolSizeAdvisory``, or None for 10,000 steps or fewer.
            Advisory only: a run too large for its disk is refused at its
            start (``'disk_space_insufficient'``).

        Raises:
            Nothing.
        """
        import _lumascope.modules.config_helpers as config_helpers
        from _lumascope.modules.protocol_state_machine import SequencedCaptureRunMode

        run_settings = config_helpers.get_sequenced_run_settings(
            self._settings, run_mode=SequencedCaptureRunMode.FULL_PROTOCOL
        )
        return protocol.size_advisory(
            sizing=write_size.FrameSizing.for_camera(
                self.scope.camera.frame_size,
                self.scope.capabilities,
                run_settings['image_capture_config'],
                self.channel_colors,
            ),
            recording_format=run_settings['recording_format'],
            video_fps=video_sizing_fps(
                run_settings['video_max_fps'],
                self.scope.imaging.delivered_rate.frame_rate_fps,
            ),
        )

    @property
    def settings(self) -> Mapping:
        """The live settings, read where they are, for the host's own reads.

        Read-only at every depth: a write into it raises, and every write
        is ``set_setting``'s or a Session member's. A caller that edits a
        copy takes ``copy.deepcopy`` of it, a plain dict.
        """
        return _ReadOnlySettings(self._settings)

    @api(in_process=True)
    @property
    def settings_snapshot(self) -> dict:
        """A deep copy of the settings dict, taken under the lock.

        A worker thread takes one of these at task entry and reads from it
        for the rest of the task, rather than reading a dict another
        thread may be part-way through rewriting. In-process: a wire client
        reads a setting by its path, through ``setting``.

        ``objective_id`` is the active objective the runtime state answers:
        on a turret scope, the slot's in the light path, or None while that
        is unknown (``objective_id`` itself raises then). Every other value
        is the stored one, a setting a member changes included, as a worker
        that took the copy saw the store.

        Raises:
            Nothing.
        """
        objective_id = self.scope.runtime_state.get_current_objective_id()
        snapshot = self._copy_of_the_store()
        snapshot['objective_id'] = objective_id
        return snapshot

    def _copy_of_the_store(self) -> dict:
        # The store as it is, for the file: on a turret scope its objective_id
        # is the pick a turretless scope proposes, never the slot's answer.
        with self.settings_lock:
            return copy.deepcopy(self._settings)

    @api(reads=True)
    def setting(self, path: str) -> 'SettingValue':
        """A copy of one setting, named by its dotted path: ``'jpg_quality'``, ``'video.max_fps'``.

        Never a value part-way through a write; a copy, so changing it
        changes no setting (``set_setting`` and the Session's members
        do). The value is the stored one, in the
        store's own shape: ``setting('stage_offset')`` is ``{'x': x_um, 'y': y_um}``
        in um.

        A setting a member changes is read there:
        ``setting('binning')`` is refused for
        ``scope.camera.binning``, ``setting('objective_id')`` for
        ``objective_id``, ``setting('bookmark')`` for ``bookmark``,
        ``setting('BF.gain_db')`` for ``channel_settings``. A block read
        holds the stored copy of any such setting inside it:
        ``setting('scale_bar')`` answers the ``enabled`` that
        ``setting('scale_bar.enabled')`` refuses. The live folder and the
        protocol file, which only the host moves, are read here. The
        reference's Settings table names, for every setting, the read
        that answers it: this one, or its member's.

        Args:
            path: The setting's dotted path, each segment a key one level
                down the settings.

        Raises:
            ArgumentRefusedError: ``'not_a_setting'``, the settings have no
                value at ``path``; ``'has_member'``, the setting at or above
                ``path`` has its own read, named in ``member``: its setter's,
                or the read of the action that stores it (``bookmark``,
                ``objective_question``).
        """
        owned = owned_setting_read(path)
        if owned is not None:
            member, read = owned
            raise ArgumentRefusedError(
                'has_member', argument='path', value=path, member=member.path_of(read)
            )
        return self._read_stored_setting(path)

    @api(reads=True)
    def setting_range(self, path: str) -> 'settings_paths.SettingRange':
        """What the setting at ``path`` takes, for a control drawing it: its limits and its choices.

        Display, never a bound: the write judges what it takes and refuses
        the rest, naming the same ``limits``. Answered for every setting,
        one a member writes included: ``setting_range('Lumi.composite_brightness_threshold_pct')``
        answers 0 to 100. A camera's or an LED board's limit is not a
        setting's: ``channel_sliders`` and ``scope.camera.setting_limits``
        answer those.

        Args:
            path: The setting's dotted path, each segment a key one level
                down the settings.

        Raises:
            ArgumentRefusedError: ``'not_a_setting'``, no setting of this
                release has the path (the shipped settings hold no value
                there, or a block of settings).
        """
        if not settings_paths.is_a_setting(self.scope.settings_template, path):
            raise ArgumentRefusedError('not_a_setting', argument='path', value=path)
        return settings_paths.range_of(path)

    def _read_stored_setting(self, path: str) -> 'SettingValue':
        # The store's own value: the scope's reader, from which the active
        # objective is derived, so it cannot be the derived answer.
        with self.settings_lock:
            value = self._settings
            for segment in path.split('.'):
                if not isinstance(value, dict) or segment not in value:
                    raise ArgumentRefusedError('not_a_setting', argument='path', value=path)
                value = value[segment]
            return copy.deepcopy(value)

    @api(sets='setting', admitted_by=(Admission.LANE_CALL, Admission.GUARDED_WRITE))
    def set_setting(self, path: str, value: 'SettingValue') -> 'SettingValue':
        """Write one setting, named by its dotted path: ``'video.max_fps'``, ``'zstack.range_um'``.

        The one write to the live settings for any caller, on any thread;
        a setting is read by ``setting``, or by its own member where it has
        one.

        A setting that has its own member -- the objective, the plate, the
        image mode, every setting of a channel (``set_channel_settings``),
        the live folder, ... -- is changed only through that member, which checks it against the
        scope or changes another setting with it; the refusal names the
        member. A setting that decides how the next start reaches the scope
        or the machine -- the REST server and its key, the start mode, the
        profilers and debugging switches -- is read only from the
        installation's settings file, so no caller can reconfigure the scope
        it drives. A block (``'video'``) is not written whole: each of its
        settings has a path.

        A numpy scalar in ``value``, at any depth, is stored as the Python
        value it holds.

        While the shown channel is on auto-gain, a write to the auto-gain
        bounds goes on the camera before it is stored, so a bound the camera
        refuses is not stored; while a run or a diagnostic holds the scope
        it is stored only, and the activity's end puts the shown channel on;
        while a home holds the scope it is refused. Such a write waits on
        the camera lane, so a caller on
        the UI thread hands it to a worker. Each auto-gain bound is stored
        alone; a minimum left above the maximum is refused when auto-gain is
        armed with them (``ArgumentRefusedError``, ``'gain_range_inverted'``),
        so this write refuses it while the shown channel is on auto-gain,
        and stores it otherwise, to be judged at the next arm.

        The log level and the autofocus score log (``'logging.*'``) take
        effect as they are written.

        Args:
            path: The setting's dotted path, each segment a key one level
                down the settings.
            value: The value stored, of the setting's kind and within its
                range.

        Returns:
            A copy of the setting as stored, as ``setting`` reads it.

        Raises:
            SettingRefusedError: ``'has_member'``, ``path`` is owned by a
                member (named by its path from the session:
                ``scope.camera.set_frame_size`` for the camera's); ``'host_only'``, its member is
                not on the wire, so only the application hosting the scope
                changes it (``live_folder``, ``protocol.filepath``), the
                member named in ``member`` when it is published, in-process;
                ``'installation_only'``, it is set
                only by the installation; ``'not_a_setting'``, it is not a
                setting; ``'block'``, it names a block; ``'not_a_number'``,
                the setting holds a number and ``value`` is not a finite one;
                ``'not_offered'``, the setting holds a closed set and
                ``value`` is not one of its values; ``'wrong_kind'``,
                ``value`` is not the setting's kind; ``'out_of_range'``, it
                is outside its range (a ``protocol.period_minutes`` or
                ``protocol.duration_hours`` no protocol can run among them).
                Nothing is written.
            ConfigurationDefectError: ``'channels_unresolved'``, the write is
                an auto-gain bound the shown channel's camera takes and this
                scope's channels could not be resolved. Nothing is stored,
                and the camera is not changed.
            ArgumentRefusedError: ``'gain_range_inverted'``, the write is an
                auto-gain bound the shown channel's camera takes and leaves
                the minimum gain above the maximum. Nothing is stored, and
                the camera is not changed.
            CameraSettingFailedError: the shown channel's camera did not take
                the auto-gain bound: ``'camera_rejected'``, it refused it or
                its driver raised from the write (chained);
                ``'camera_no_answer'``, it answered neither of two tries, so
                whether it took it is not known; ``'camera_read_failed'``, the
                camera's range, which the arm's exposure ceiling is held to,
                could not be read, so nothing was sent. Nothing is stored.
            HardwareCommandRefusedError: ``'scope_held'``, a
                home holds the scope and the shown channel's camera would take
                the write. Nothing is stored.
        """
        value = python_values(value)
        member = settings_paths.member_for(path)
        mark = mark_of(getattr(_owner_of(member), member.name)) if member is not None else API
        if mark != API:
            # A member no wire carries -- in-process, or not published at
            # all -- is moved only by the host; advice naming the member
            # alone sends a REST client to a route that does not exist, and
            # a member not published is named to nobody.
            changed_by = (
                f'it is changed by {member.words}, which only the application hosting the scope '
                'can call'
                if mark is not None
                else 'only the application hosting the scope changes it'
            )
            raise SettingRefusedError(
                'host_only',
                path,
                f'{changed_by}; a REST client reads it and cannot move it',
                member=member.path if mark is not None else None,
            )
        settings_paths.check_write(self.scope.settings_template, path, value)
        preference = path in settings_paths.PREFERENCES
        with contextlib.nullcontext() if preference else a_guarded_write(self._activity_claim):
            if self._a_bound_the_shown_camera_takes(path):
                self._refuse_during_a_home('set_setting')
                if not self._an_activity_holds_the_scope() and self.scope.camera_connected:
                    self.scope.camera.hold_channel_writing(self._shown_channel, {path: value})
            with self.settings_lock:
                self._store_setting(path, value)
                if path.startswith('logging.'):
                    _apply_logging(self._settings)
        return self.setting(path)

    def _an_activity_holds_the_scope(self) -> bool:
        """Whether a run, a diagnostic or a home holds the scope: a channel
        write then is stored only (Eric's D3)."""
        holder = self._activity_claim.holder
        return holder is not None and holder.kind in SCOPE_HOLDING_KINDS

    def _refuse_during_a_home(self, member: str) -> None:
        """Refuse a write the shown channel's camera or LED would take while a home holds the scope.

        A home ends on the MOTION lane, which may not wait on the camera's, so
        a write held back during it could not be put on at its end; it is
        refused, as every other request during a home is.

        Raises:
            HardwareCommandRefusedError: ``'scope_held'``,
                naming the home.
        """
        holder = self._activity_claim.holder
        if holder is not None and holder.kind == WorkKind.HOME:
            raise HardwareCommandRefusedError('scope_held', member, holder.kind)

    def _a_bound_the_shown_camera_takes(self, path: str) -> bool:
        """Whether ``path`` is an auto-gain bound, which the camera takes while the shown channel is on auto-gain."""
        with self.settings_lock:
            auto_gain = offered_or_off(self._settings[self._shown_channel], 'auto_gain')
        return auto_gain and (path == 'auto_gain' or path.startswith('auto_gain.'))

    def _offered_fields(
        self, fields: Mapping[str, Mapping[str, object]]
    ) -> dict[str, dict[str, object]]:
        """``fields`` without the ones their channel does not carry: what a protocol's values write.

        A protocol step and a Layer Settings row hold a column for every
        control on every channel; the protocol's load turned each one its
        channel does not offer off (``load_protocol``), so
        leaving it out changes nothing the channel does. A caller naming
        its fields is refused one instead (``_refuse_fields_not_offered``).
        """
        with self.settings_lock:
            return {
                channel: {
                    field: value
                    for field, value in values.items()
                    if field in self._settings[channel]
                }
                for channel, values in fields.items()
            }

    def _refuse_fields_not_offered(self, fields: Mapping[str, Mapping[str, object]]) -> None:
        """Refuse a field its channel does not carry: a control the channel does not offer.

        The channel's block is the statement of what it offers, the
        template's, which the load holds it to
        (``settings_init.prepare_loaded``): stimulation on a channel that
        does not stimulate, False Color or a Sum on transmitted light,
        auto-gain on luminescence.

        Raises:
            SettingRefusedError: ``'not_offered'``, naming the first such
                field as ``<channel>'s <field>``. Nothing is stored.
        """
        with self.settings_lock:
            uncarried = [
                (channel, field)
                for channel, values in fields.items()
                for field in values
                if field not in self._settings[channel]
            ]
        if uncarried:
            channel, field = uncarried[0]
            raise SettingRefusedError(
                'not_offered',
                f'{channel}.{field}',
                'the channel does not carry it',
                subject=f"{channel}'s {field}",
            )

    def _judge_channel_fields(
        self, fields: Mapping[str, Mapping[str, object]]
    ) -> dict[str, dict[str, object]]:
        """Refuse a channel write by the rules only the Session can judge, before any of it is stored.

        Each door has judged its numbers against the channel ranges, which
        hold no hardware limit, in its own refusal's form
        (``set_channel_settings``' ``settings_paths.check_value``; a protocol
        row's or a step's ``'values_out_of_range'``). Judged here: a focus Z cannot reach, and
        auto-gain turned on while the stored range has its minimum gain above
        its maximum, which no arm can take, on any channel, since a channel
        stored so is refused at every later show and still.

        Judged first, for every writer: a field its channel does not carry
        (``_refuse_fields_not_offered``).

        Returns:
            ``fields``, each focus as Z stores it.

        Raises:
            SettingRefusedError: ``'not_offered'``, a field its channel does
                not carry.
            ProtocolRunRefusedError: ``'positions_unreachable'``, a focus on
                a scope with no Z axis.
            ArgumentRefusedError: ``'not_a_number'``, a focus that is not a
                finite number; ``'gain_range_inverted'``, naming both bounds.
            PositionOutOfRangeError: ``'position_out_of_range'``, a focus outside Z's travel.
        """
        self._refuse_fields_not_offered(fields)
        judged = {}
        for channel, values in fields.items():
            values = dict(values)
            if values.get('focus_z_um') is not None:
                values['focus_z_um'] = self.scope.protocols.check_focus_z(
                    values['focus_z_um'], then='save the focus'
                )
            if values.get('auto_gain') is True:
                with self.settings_lock:
                    autogain = copy.deepcopy(self._settings['auto_gain'])
                refuse_inverted_gain_range(autogain, 'auto_gain')
            judged[channel] = values
        return judged

    def _ask_channel_write(
        self, fields: Mapping[str, Mapping[str, object]]
    ) -> '_AskedChannelWrite':
        """The asking half of the one channel write: ``fields`` judged whole and held to the hardware's limits.

        ``fields`` maps each channel to its values by field
        (``'gain_db'``, ``'stim_frequency_hz'``), each number already
        judged by its door's ranges. The Session's own rules
        (``_judge_channel_fields``), then each value past the hardware's
        limit set at the limit (``_clamp_channel_fields``), so the camera,
        the LED and the store take the same value. Nothing is touched, so a
        caller that must refuse before it changes anything else (going to a
        step, before the stage moves) asks first and writes after.

        Raises:
            What ``_judge_channel_fields`` and ``_clamp_channel_fields`` raise.
        """
        written, clamped = self._clamp_channel_fields(self._judge_channel_fields(fields))
        return _AskedChannelWrite(fields=written, clamped=tuple(clamped))

    def _write_channels(
        self, asked: '_AskedChannelWrite', *, member: str, then_camera: bool
    ) -> None:
        """The one channel write: ``asked``'s fields put on the shown channel's hardware, then stored.

        ``asked`` is what ``_ask_channel_write`` returned: the fields judged
        whole and held to the hardware's limits. In order, so a refusal
        stores nothing: a home refuses a value the shown channel's camera or
        LED would take; auto-gain turned
        off with no gain or exposure beside it locks the camera's arm, its
        values stored as the channel's (with them, they are the channel's,
        the loop off); when the camera holds no channel's settings (a raw
        write's), it is left as it is. Then, with ``then_camera``, the shown
        channel's camera takes what the write will store
        (``CameraAPI.hold_channel_writing``), so a value the camera refuses
        is never stored; then its illumination goes on its lit LED, so a
        light the LED refuses stores nothing, and the camera is put back on
        the stored values (``apply_channel_camera``). Then every value is
        stored (``_write_channel_fields``), and the values set at a limit
        are told once (``'value_clamped'``), each by its ``ChannelSettings``
        field. While a run or a diagnostic
        holds the scope the values are stored only, and its end puts the
        shown channel on (``_apply_shown_channel``).

        An auto-gain lock taken before a refusal is not undone: the camera
        stays at the locked values, the loop off, until the next hold of the
        channel arms it again.

        ``then_camera`` is False only for a caller that puts the channel on
        the camera itself once it is shown: going to a step, whose write runs
        on the IO lane, which may not wait on the camera's. A write of fields
        no camera or LED takes goes through ``_store_channel_fields``.

        Raises:
            What ``_refuse_during_a_home``, ``CameraAPI.lock_auto_gain``,
            ``CameraAPI.hold_channel_writing`` and the LED raise; nothing is
            stored. When the LED refuses after the camera took the values and
            putting the stored values back is refused too, the camera's
            refusal is raised, the LED's its context.
        """
        from _lumascope.modules.lumascope_api.camera import AutoGainLock

        fields, clamped = asked.fields, list(asked.clamped)
        shown = self._shown_channel
        shown_keys = fields.get(shown, {}).keys()
        if shown_keys & _HARDWARE_FIELDS:
            self._refuse_during_a_home(member)
        held = self._an_activity_holds_the_scope()
        locks = {}
        camera_owed = bool(shown_keys & _CAMERA_FIELDS)
        for channel, values in fields.items():
            if values.get('auto_gain') is False and not values.keys() & {'gain_db', 'exposure_ms'}:
                holds = self.scope.camera.get_held_channel() == channel
                locks[channel] = (
                    self.scope.camera.lock_auto_gain() if holds else AutoGainLock(state=None)
                )
                if channel == shown and not holds and values.keys() <= {'auto_gain', 'acquire'}:
                    # No arm of this channel's to lock: the camera holds a raw
                    # write's values, which stand.
                    camera_owed = False
        writing = self._channel_writing(fields, locks)
        asked = then_camera and not held and camera_owed and self.scope.camera_connected
        if asked:
            self.scope.camera.hold_channel_writing(shown, writing.paths)
        illumination = fields.get(shown, {}).get('illumination_ma')
        if illumination is not None and not held and self._channel_lit(shown):
            try:
                self._show_leds_at(shown, illumination, True)
            except Exception:
                if asked:
                    self.apply_channel_camera(shown)
                raise
        with self.settings_lock:
            self._write_channel_fields(writing)
        if clamped:
            notifications.report_outcome(
                ValueClampedNotice(clamped, self.scope.channel_identity),
                solicited=True,
                category='Settings',
            )

    def _clamp_channel_fields(
        self, fields: Mapping[str, Mapping[str, object]]
    ) -> tuple[dict[str, dict[str, object]], list[tuple[str, str, float, float]]]:
        """``fields`` with each value past the attached hardware's limit set at the limit, and which were.

        The one place a channel write meets a hardware limit, after every
        judge, so a value reaching it is a finite number of the right sign: a
        gain or exposure is held to the camera's range at both ends, a
        channel's two asked together as a write asks them
        (``CameraAPI.applied_write_for``, whose range is read only when a
        camera field is written), a current to the LED board's maximum, a sum
        to 100. With no camera, or no board, that limit is unknown and the
        value goes on as written.

        Returns:
            The fields to write, and ``(channel, setting, asked, applied)``
            for each value set at a limit.

        Raises:
            CameraSettingFailedError: ``'camera_read_failed'``, a gain or
                exposure is written while the camera's range is unread, naming
                each the channel carries.
            HardwareCommandRefusedError: ``'not_connected'``, the camera was
                declared removed by the time the range's read failed.
        """
        camera = self.scope.camera
        clamped = []
        written = {}
        held_to = {
            'illumination_ma': self._held_to_the_led_board,
            'stim_illumination_ma': self._held_to_the_led_board,
            'frames_summed': lambda v: cap_stored_value(v, None, SUM_COUNT_RANGE[1])[1],
        }
        for channel, values in fields.items():
            values = dict(values)
            held = {}
            if values.get('gain_db') is not None or values.get('exposure_ms') is not None:
                on_camera = camera.applied_write_for(
                    gain_db=values.get('gain_db'), exposure_ms=values.get('exposure_ms')
                )
                if on_camera.gain is not None:
                    held['gain_db'] = on_camera.gain.applied_db
                if on_camera.exposure is not None:
                    held['exposure_ms'] = on_camera.exposure.applied_ms
            for key, hold in held_to.items():
                if values.get(key) is not None:
                    held[key] = hold(values[key])
            for key, applied in held.items():
                if applied != values[key]:
                    clamped.append((channel, key, values[key], applied))
                    values[key] = applied
            written[channel] = values
        return written, clamped

    def _held_to_the_led_board(self, current_ma: float) -> float:
        """``current_ma`` held to the attached LED board's maximum; as it is with no board.

        A float, as the setting holds a current, whatever the board declares
        its maximum as.
        """
        return float(cap_stored_value(current_ma, None, self.scope.capabilities.max_led_ma)[1])

    def _store_channel_fields(self, fields: Mapping[str, Mapping[str, object]]) -> None:
        """The one channel write for fields no camera or LED takes (an acquire mode, a focus): judged, then stored.

        What ``_write_channels`` does for such fields, with nothing to put on
        the hardware, so a member writing only them waits on no lane.

        Raises:
            What ``_judge_channel_fields`` raises. RuntimeError: a field the
            camera or LED takes, which only ``_write_channels`` writes.
        """
        hardware = {
            channel: sorted(values.keys() & _HARDWARE_FIELDS)
            for channel, values in fields.items()
            if values.keys() & _HARDWARE_FIELDS
        }
        if hardware:
            raise RuntimeError(f'{hardware} go on the hardware: write them through _write_channels')
        judged = self._judge_channel_fields(fields)
        writing = self._channel_writing(judged, {})
        with self.settings_lock:
            self._write_channel_fields(writing)

    def _channel_writing(
        self, fields: Mapping[str, Mapping[str, object]], locks: Mapping[str, 'AutoGainLock']
    ) -> _ChannelWriting:
        """What a channel write of judged ``fields`` and the auto-gain ``locks`` taken for them stores.

        The one builder of a ``_ChannelWriting``. Takes ``settings_lock``
        itself, so it is called outside a hold. Built once, so the camera is
        asked for what the store then holds
        (``CameraAPI.hold_channel_writing``). A lock that reached a gain
        stores it and its exposure as the channel's, rounded to the 0.1 dB
        and 0.01 ms the settings carry; a channel set to acquire stops
        stimulating, since one channel does not capture and stimulate at
        once.
        """
        writing: dict[str, object] = {}
        with self.settings_lock:
            for channel, values in fields.items():
                lock = locks.get(channel)
                if lock is not None and lock.gain_db is not None:
                    writing[f'{channel}.gain_db'] = round(lock.gain_db, 1)
                    writing[f'{channel}.exposure_ms'] = round(lock.stored_exposure_ms, 2)
                for key, value in values.items():
                    writing[f'{channel}.{key}'] = value
                if values.get('acquire') is not None and 'stim_enabled' in self._settings[channel]:
                    writing[f'{channel}.stim_enabled'] = False
        return _ChannelWriting(
            paths=types.MappingProxyType(writing), locks=types.MappingProxyType(dict(locks))
        )

    def _write_channel_fields(self, writing: _ChannelWriting) -> None:
        """Under ``settings_lock``: store a channel write (``_channel_writing``) and the auto-gain locks taken for it.

        The one store of a channel's fields; ``_store_setting`` refuses one
        stored anywhere else.
        """
        with self._channel_store_opened():
            for path, value in writing.paths.items():
                self._store_setting(path, value)
            for channel, lock in writing.locks.items():
                self._auto_gain_locks[channel] = lock

    @contextlib.contextmanager
    def _channel_store_opened(self) -> Iterator[None]:
        """Under ``settings_lock``: let ``_store_setting`` store channel fields for this hold."""
        self._channel_store_open = True
        try:
            yield
        finally:
            self._channel_store_open = False

    @api(in_process=True, admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def set_live_folder(self, folder: FilePath) -> None:
        """Make ``folder`` the live folder, where captures and runs are saved.

        Stored, as text, in the setting ``live_folder``.

        Args:
            folder: The folder's path, as text or a path object; one given
                relative to the installation is made absolute, and the folder
                is created.

        Raises:
            SettingRefusedError: ``'wrong_kind'``, ``folder`` is a string
                no file system can name (a NUL byte);
                ``'capture_location_unusable'``, a folder that cannot be
                created (a file in the way, no permission, a drive that is
                not there). Nothing is written.
        """
        # Text before anything reads it: an absolute path object is stored as
        # given, and the settings hold text.
        folder = os.fspath(folder)
        try:
            stored, unreachable = settings_init.bring_up_live_folder(
                folder, self.scope.installation_path
            )
        except ValueError as e:
            # pathlib's answer to a string no file system can name (a NUL byte).
            raise SettingRefusedError(
                'wrong_kind', 'live_folder', f'{folder!r} is not a path'
            ) from e
        if unreachable is not None:
            # Told now, not at the first capture into it.
            raise SettingRefusedError(
                'capture_location_unusable',
                'live_folder',
                f'the folder cannot be created ({unreachable})',
            ) from unreachable
        with self.settings_lock:
            self._store_setting('live_folder', stored)

    @api(in_process=True, reads=True)
    def live_folder_path(self, name: str) -> pathlib.Path:
        """The absolute path that ``name``, a name under the live folder, names.

        A REST bridge passes every path a caller gives through this, so the
        caller reaches the live folder and nothing beside it. A Python or GUI
        caller passes any path straight to the member it calls. The live
        folder is not created here: one that is missing is an unplugged drive
        or a stale setting. On the wire it is ``GET /api/v1/files/<name>``,
        answered the file's bytes.

        Args:
            name: A path relative to the live folder, such as
                ``ProtocolData/run1``.

        Raises:
            PathRefusedError: ``'outside_live_folder'``, ``name`` is
                empty, absolute, carries a drive (``C:x``, ``C:\\x``) or a
                network share, is no file system's name (a NUL byte), or
                resolves outside the live folder through
                ``..`` or a link; ``'inside_installation'``, the live
                folder is LumaViewPro's installation folder or holds it, and
                ``name`` leads into it, whose files no caller over REST
                reaches; ``'capture_location_unusable'``, the live
                folder is missing or is not a folder.
        """
        try:
            root = path_utils.require_capture_location(self.setting('live_folder'))
        except path_utils.CaptureLocationError as e:
            raise PathRefusedError('capture_location_unusable', name, str(e)) from e
        root = root.resolve()
        # Read as Windows reads it on every host, so a drive, a share or a
        # rooted name is refused wherever the server runs; its root also
        # catches a POSIX absolute name.
        as_windows = pathlib.PureWindowsPath(name)
        if (
            not name
            or '\x00' in name
            or as_windows.drive
            or as_windows.root
            or not path_utils.resolves_inside(root, root / name)
        ):
            raise PathRefusedError(
                'outside_live_folder',
                name,
                f'{name!r} does not name a place inside the live folder {root}. Please give a '
                'name relative to the live folder, such as ProtocolData/run1.',
            )
        path = (root / name).resolve()
        installation = self.scope.installation_path
        # Only a live folder that holds the installation reaches its files; one
        # inside it, the shipped ./capture, is the installation's own place
        # for captures and is served whole.
        if path_utils.lies_in(root, installation) and path_utils.lies_in(installation, path):
            raise PathRefusedError(
                'inside_installation',
                name,
                f"{name!r} is inside LumaViewPro's installation folder, which REST cannot "
                'reach. Please choose a live folder outside it.',
            )
        return path

    @api(in_process=True, admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def put_live_folder_file(self, name: str, data: bytes) -> pathlib.Path:
        """Write ``data`` as a new file under the live folder: a wire client's upload.

        A file already there is refused, so an upload never replaces a file
        a capture wrote. On the wire it is ``PUT /api/v1/files/<name>``, the
        body the file's bytes; a Python caller writes its own files.

        Args:
            name: The new file's name under the live folder, as
                ``live_folder_path`` takes it; the folders on its way are
                made.
            data: The file's bytes.

        Returns:
            The file written.

        Raises:
            PathRefusedError: ``'outside_live_folder'`` and
                ``'capture_location_unusable'``, as ``live_folder_path``
                raises them; ``'no_room_to_write'``, the drive has too
                little room for the file and the last of the disk a run's
                writes keep, judged as a run's write is; ``'file_exists'``,
                a file is already at the name; ``'not_a_folder'``, a file is
                where one of its folders would be.
            LiveFolderFileNotWrittenError: ``'live_folder_file_not_written'``, the disk refused the write;
                nothing is left at the name.
        """
        path = self.live_folder_path(name)
        # Asked of the live folder itself: the folders on the file's way
        # may not be made yet, and none of them leads off its drive.
        no_room = common_utils.room_to_write(
            self.live_folder_path('.'), f'the upload {name}', len(data) / (1024**2)
        )
        if no_room is not None:
            raise PathRefusedError('no_room_to_write', name, no_room)
        try:
            path_utils.write_new_file(path, data)
        except OSError as e:
            raise LiveFolderFileNotWrittenError(name, e) from e
        return path

    @api(reads=True)
    def live_folder_listing(self, name: str = '.') -> tuple[LiveFolderEntry, ...]:
        """What the folder ``name`` under the live folder holds, one level, sorted by name.

        Each entry is named by its full name under the live folder,
        ``/``-separated on every host, so it is taken as it is by any path
        parameter, a download and a further listing. An entry that is gone
        by the time it is read -- a file a run renames into place, a link to
        nothing -- is not listed. A
        link that leads outside the live folder is listed as what it leads
        to, and refused where its name is used, as ``live_folder_path``
        refuses it.

        Args:
            name: The folder listed, a name under the live folder as
                ``live_folder_path`` takes it; ``'.'`` (the default) lists the
                live folder itself.

        Raises:
            PathRefusedError: ``'outside_live_folder'`` and
                ``'capture_location_unusable'``, as ``live_folder_path``
                raises them; ``'path_not_found'``, ``name`` names nothing;
                ``'not_a_folder'``, ``name`` is a file.
        """
        root = self.live_folder_path('.')
        folder = path_utils.existing_folder(self.live_folder_path(name), given=name)
        entries = []
        # By the name's text: a Windows path compares without case, so
        # sorting the paths would order the same folder differently by host.
        for child in sorted(folder.iterdir(), key=lambda path: path.name):
            try:
                found = child.stat()
            except FileNotFoundError:
                continue
            entries.append(
                LiveFolderEntry(
                    name=child.relative_to(root).as_posix(),
                    kind=EntryKind.FOLDER if stat.S_ISDIR(found.st_mode) else EntryKind.FILE,
                    size_bytes=found.st_size,
                    modified=wall_time.local_time(found.st_mtime_ns),
                )
            )
        return tuple(entries)

    @api(in_process=True, reads=True)
    def live_folder_preview(self, name: str, max_width: int | None = None) -> np.ndarray:
        """The saved image ``name`` under the live folder as it is shown: 2-D 8-bit gray, for display only.

        A display, never the data: the image shrunk to ``max_width``, then
        scaled from the file's own depth and white to 0-255, so a summed
        still is as bright as it was shown; a color image is shown as the
        mean of its channels, and a stack of several planes as its first.
        It is made without holding the whole image, so a stitched mosaic of
        any size previews in about the memory of the preview. On the wire
        it is ``GET /api/v1/previews/<name>``, as a JPEG.

        Args:
            name: The image's name under the live folder, as
                ``live_folder_path`` takes it: a TIFF, PNG or JPEG.
            max_width: The widest the result may be, in pixels; never
                wider than the image. None, the default, is half the
                image's width.

        Raises:
            ArgumentRefusedError: ``'out_of_range'``, a ``max_width`` below 1.
            PathRefusedError: ``'outside_live_folder'``,
                ``'inside_installation'`` and ``'capture_location_unusable'``,
                as ``live_folder_path`` raises them; ``'path_not_found'``,
                ``name`` names nothing; ``'not_a_file'``, ``name`` is a folder.
            InputFramesUnusableError: ``'image_unreadable'``, the file will
                not decode as an image, or states a depth or white no frame
                has.
            FrameDepthError: ``'frame_depth_exceeded'``, a pixel value above the depth the file states.
        """
        if max_width is not None:
            refuse_unless_count(max_width, 'max_width')
        path = path_utils.existing_file(self.live_folder_path(name), given=name)
        return image_utils.file_preview_pixels(path, max_width)

    @property
    def shown_protocol(self) -> 'Protocol':
        """The protocol the person has open: the one the window shows, and New, Load and Save act on.

        Bring-up makes it an empty protocol on the scope's plate;
        ``open_protocol``, ``new_shown_protocol`` and
        ``open_remembered_protocol`` replace it, and a ``save_protocol`` of
        it makes its file the one the next start opens. A host's, not on
        the wire: a wire client's protocol is its own handle.

        Raises:
            ConfigurationDefectError: ``'scope_not_composed'``, a session
                that was not brought up (``ScopeSession.create``) has none.
        """
        shown = self._shown_protocol
        if shown is None:
            raise ConfigurationDefectError(
                'scope_not_composed',
                'this session was not brought up, so no protocol is open: '
                'bring it up with ScopeSession.create',
            )
        return shown

    def _show_protocol(self, protocol: 'Protocol', file_path: str) -> None:
        """Make ``protocol`` the person's and ``file_path`` the next start's file, in one hold."""
        with self._shown_protocol_lock:
            self._shown_protocol = protocol
            self._set_protocol_filepath(file_path)

    @_guarded_write
    def _set_protocol_filepath(self, file_path: str) -> None:
        """Remember ``file_path`` as the protocol to open at the next start; ``''`` forgets it.

        The one writer of ``protocol.filepath``, which the next start opens,
        stored as it is at load. Called only by the members that decide
        which protocol is the person's (``open_protocol``,
        ``new_shown_protocol``, ``save_protocol``,
        ``open_remembered_protocol``).

        Args:
            file_path: The protocol file to open at the next start; one given
                relative is the data root's, as the shipped default is, and
                is stored absolute. ``''`` opens none.

        Raises:
            Nothing.
        """
        if file_path:
            file_path = settings_init.stored_path(file_path, self.scope.installation_path)
        with self.settings_lock:
            self._store_setting('protocol.filepath', file_path)

    @_guarded_write
    def open_protocol(self, file_path: FilePath) -> 'Protocol':
        """Load the protocol at ``file_path`` with its Layer Settings, and make it the person's.

        The GUI's Load: ``load_protocol``, then ``apply_channel_settings``;
        then the protocol is ``shown_protocol`` and its file the one the next
        start opens. Both are written last, once the scope is on the
        protocol's plate and the channel controls hold its settings: a
        refused file leaves the shown protocol and the remembered path where
        they were.

        Raises:
            PathRefusedError: ``'path_not_found'``, nothing is at
                ``file_path``; ``'not_a_file'``, a folder is.
            ProtocolNotLoadedError: ``'protocol_not_loaded'``, as ``load_protocol``.
            ProtocolFormatError: ``'protocol_invalid'``, as ``load_protocol``.
            ProtocolRunRefusedError: ``'validation_failed'``,
                ``'objective_not_mounted'``,
                ``'objectives_require_turret'``,
                ``'turret_objectives_unassigned'`` or
                ``'not_on_this_scope'``: the file holds a step this scope
                cannot perform, a step naming a channel no release has
                (``'channel_unknown'``), or Layer Settings no channel setting
                takes (``'values_out_of_range'``), as ``load_protocol``.
            ConfigurationDefectError: ``'channels_unresolved'``, as
                ``load_protocol``.
            ConfigError: As ``load_protocol`` and ``apply_channel_settings``.
            HardwareCommandRefusedError: ``'scope_held'``,
                as ``load_protocol`` and ``apply_channel_settings``.
            CameraSettingFailedError: As ``apply_channel_settings``.
        """
        protocol = self.load_protocol(file_path)
        self.apply_channel_settings(protocol)
        # The file opened, by its absolute path: a relative one was opened
        # against the working folder, which the next start may not share.
        self._show_protocol(protocol, os.path.abspath(file_path))
        return protocol

    @_guarded_write
    def open_remembered_protocol(self) -> 'Protocol | None':
        """Load the protocol the last start left behind, with its Layer Settings.

        The start-up half of ``open_protocol``: ``open_protocol`` on the
        remembered path. A path is forgotten only when there is no
        file left to remember, or the file cannot be read. A refusal keeps it:
        the file is real and was chosen, and what is wrong (the turret's
        glass, the plate, a channel, the file's contents) can be put right and
        the protocol loaded again.

        The GUI's start-up adoption. When nothing opens, whatever the
        answer or the raise, ``shown_protocol`` is an empty protocol made
        then, on the plate the scope is on: a refusal after the open moved
        the scope to the file's plate leaves it there.

        Returns:
            The protocol, or None when no path is remembered or no file is
            at it, whether nothing or a folder is there (the path is then
            forgotten, logged at INFO: a protocol moved or deleted since is
            not a fault).

        Raises:
            ProtocolNotLoadedError: ``'protocol_not_loaded'``, the file is there and cannot be read; the
                path is forgotten.
            ProtocolFormatError: ``'protocol_invalid'``, as ``load_protocol``; the path is kept.
            ProtocolRunRefusedError: As ``load_protocol``; the path is kept.
            ConfigError: As ``load_protocol``; the path is kept.
            HardwareCommandRefusedError: As ``load_protocol``; the path is
                kept.
            CameraSettingFailedError: As ``open_protocol``; the path is kept.
        """
        with self.settings_lock:
            file_path = self._settings['protocol']['filepath']
        opened = None
        try:
            # Asked before any path test: Path('') is the working folder, which
            # exists, so an empty path would be loaded and fail as a fault.
            if not file_path:
                return None
            opened = self.open_protocol(file_path)
            return opened
        except PathRefusedError as gone:
            logger.info(f'[Session   ] The remembered protocol is gone ({gone}); forgotten.')
            self._set_protocol_filepath('')
            return None
        except ProtocolNotLoadedError:
            self._set_protocol_filepath('')
            raise
        finally:
            if opened is None:
                with self._shown_protocol_lock:
                    self._shown_protocol = self.create_empty_protocol()

    def _store_settings(self, updates: dict[str, object]) -> None:
        """Put each of ``updates`` (dotted path to value) in the live settings, under one ``settings_lock`` hold.

        The scope's writer (``Lumascope.bind_settings``): the camera saves
        the settings it changes through it, past ``set_setting``'s
        refusal of the settings it owns.
        """
        with self.settings_lock:
            for path, value in updates.items():
                self._store_setting(path, value)

    def _store_setting(self, path: str, value: object) -> None:
        """Under ``settings_lock``: put ``value`` at ``path`` in the live settings.

        The Session's own members write their settings through this,
        past ``set_setting``'s refusal of the settings they own. The
        value is stored as plain data (``python_values``): a closed set's
        member as its string, a numpy scalar as its number. Every write
        wakes the saver, which saves a window later, outside the lock.

        While a control session is held, a write that is not its holder's is
        refused here too, preferences aside: every member that writes is a
        guarded write and was refused at its entry, so this refuses only a
        member that skipped it, loudly, instead of storing.

        A channel's field is stored only inside the one channel write
        (``_write_channel_fields``), which judges and applies it, or by
        bring-up placing whole channel blocks.

        Raises:
            ControlSessionRefusedError: ``'control_session_held'``. Nothing
                was stored.
            RuntimeError: ``path`` is a channel's and no channel store is
                open: a member that skipped the one channel write. Nothing
                was stored.
        """
        if path not in settings_paths.PREFERENCES:
            session = self._activity_claim.refusing_control(current_taking())
            if session is not None:
                raise control_refused(session)
        if path.partition('.')[0] in common_utils.get_channels() and not self._channel_store_open:
            raise RuntimeError(
                f'{path} is a channel field, stored only by the one channel write '
                '(ScopeSession._write_channel_fields), which judges and applies it'
            )
        *blocks, leaf = path.split('.')
        holder = self._settings
        for block in blocks:
            holder = holder[block]
        holder[leaf] = python_values(value)
        self.settings_lock.stored(path)
        if self._settings_saver is not None:
            self._settings_saver.wake()

    def _start_saving_to(self, file: FilePath) -> None:
        """Save every accepted write to ``file`` from now on, and the settings at the close.

        The saver is held only once it has started: a start that raises
        leaves the session with no saver, so the close saves nothing.
        """
        saver = SettingsSaver(self._save_settings_file)
        self._settings_file = os.fspath(file)
        saver.start()
        self._settings_saver = saver

    def _save_settings_file(self) -> None:
        """Write the live settings to the session's file, whole, or say why not.

        On the saver's thread, and once on the close's after the saver has
        stopped, so two saves never run at once. Never under
        ``settings_lock``: the snapshot takes it, and a save started inside
        a write would wait on itself.

        A save withheld -- the settings provisional, or no hardware this
        session -- leaves every write in effect and in memory: the first is
        told once, the second logged once, since the person was told no
        microscope is connected. A write the drive refuses is reported where it
        fails, and the file there is unchanged.
        """
        file = self._settings_file
        if self._set_aside is not None:
            withheld = 'settings_provisional'
        elif self.scope.no_hardware:
            withheld = 'settings_unmeasured'
        else:
            withheld = None
        from _lumascope.modules.notification_center import notifications

        if withheld is not None:
            if withheld not in self._unsaved_told:
                self._unsaved_told.add(withheld)
                if withheld == 'settings_provisional':
                    notifications.report_outcome(
                        SettingsNotSavedNotice(file), solicited=False, category='Settings'
                    )
                else:
                    # Logged, not told: the person was told no microscope is
                    # connected, and that the settings go unsaved adds nothing.
                    logger.info(
                        f'settings not saved to {file}: no microscope came up this session, '
                        'so the per-channel values are defaults, not values measured on a scope'
                    )
            return
        snapshot = self._copy_of_the_store()
        t0 = time.monotonic()
        try:
            path_utils.write_whole(file, snapshot, indent=4)
        except OSError as e:
            fault = SettingsFileNotWrittenError(file, e)
            fault.__cause__ = e
            notifications.report_outcome(fault, solicited=False, category='Settings')
            return
        dt = time.monotonic() - t0
        if dt > 0.1:
            logger.warning(f'[Session  ] saving the settings to {file} took {dt * 1000:.0f}ms')

    @api(sets='selected_model', admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def select_model(self, model: str) -> str:
        """Save the operator's scope model, for a scope that does not report its own; returns it, as ``selected_model`` reads it.

        The running scope is not changed. A scope whose motor board does
        not name its model (a Classic FX2) is brought up as the selection at
        its next start. A scope whose board names its model
        (``ChannelIdentity.model_named_by_board``) runs as the board's model
        at every start, so no selection applies to it and none is taken
        there; the saved one stays as it was.

        A model that is not the one running is reported as a
        notice, ``'scope_model_deferred'``, so every
        client hears that it applies at the next start.

        Args:
            model: A model the release's catalog lists.

        Raises:
            CatalogNameRefusedError: ``'model_unknown'``, the scope's
                catalog does not list ``model``; nothing is saved.
            SettingRefusedError: ``'model_named_by_board'``, this scope's
                board names its own model; nothing is saved.
        """
        # The catalogue's lookup refuses a model it does not list, before
        # anything is saved; the record itself is not needed here.
        self.scope.scope_model(model)
        identity = self.scope.channel_identity
        if identity.model_named_by_board:
            raise SettingRefusedError(
                'model_named_by_board',
                'microscope',
                f'this microscope reports its own model, {identity.model}, '
                'and runs as it at every start',
                subject='The scope model',
            )
        with self.settings_lock:
            self._store_setting('microscope', model)
        logger.info(f'[Session  ] scope model {model!r} saved')
        # Reported once the lock is released: listeners run on this thread.
        if model != identity.model:
            from _lumascope.modules.notification_center import notifications

            notifications.report_outcome(
                ScopeModelDeferredNotice(model),
                solicited=True,
                category='Microscope',
            )
        return model

    @api
    @property
    def selected_model(self) -> str:
        """The saved scope model: the one ``select_model`` saved.

        A scope that does not report its own model is brought up as it at
        its next start; a scope whose board names its model runs as the
        board's at every start, refuses a selection, and leaves this as it
        was saved. The running
        scope's model is ``scope.channel_identity.model``; whether a start
        will change it is ``model_at_next_start``.

        Raises:
            Nothing.
        """
        return self._settings['microscope']

    @api
    @property
    def model_at_next_start(self) -> str | None:
        """The model this scope's next start runs as, when it is not the one running, else None.

        On a scope that takes its model from the selection (a Classic FX2),
        what ``select_model`` saved waits for the next bring-up, so until
        then the scope runs as one model and the settings name another. A
        scope whose board names its model runs as the board's at every
        start (``ChannelIdentity.model_named_by_board``), so there it is
        None whatever is saved. A caller shows this rather than comparing
        the models itself.

        Raises:
            Nothing.
        """
        identity = self.scope.channel_identity
        if identity.model_named_by_board:
            return None
        saved = self._settings['microscope']
        return None if saved == identity.model else saved

    def _put_a_stageless_scope_on_center_plate(self) -> None:
        """Replace a stored plate a scope with no XY stage cannot be on with Center Plate.

        Such a scope has one field and no wells to move between, so every
        protocol made from the settings is born on Center Plate and no host
        has to move it there afterwards. The stored plate is a value the
        hardware cannot take, replaced by what it can, and logged.
        """
        from _lumascope.modules.labware_loader import CENTER_PLATE

        if self.scope.capabilities.has_xy_stage:
            return
        stored = self._settings['protocol']['labware']
        if self.select_labware(CENTER_PLATE) == stored:
            return
        logger.info(
            f'[Session  ] stored plate {stored!r} replaced by {CENTER_PLATE!r}: '
            'this scope has no XY stage'
        )

    def _replace_an_unresolvable_stored_plate(self) -> list[tuple[str, object, object]]:
        """Replace a stored plate the catalog cannot resolve with the shipped one.

        An empty name or a plate the catalog no longer has; a null or a
        non-string never reaches here, since the load replaces it and a
        session's door refuses it, by the writer's rule. The catalog is
        first available here, at bring-up, so the name is judged here
        rather than with the load's other stored values. Refusing it
        instead brought the GUI up on the shipped template, dropping every
        other stored setting for one plate name.

        Returns:
            ``[('protocol.labware', stored, shipped)]`` when replaced, else ``[]``.
        """
        from _lumascope.modules.labware_loader import CENTER_PLATE

        stored = self._settings['protocol']['labware']
        if self.scope.wellplate_loader.is_known_plate(stored):
            return []
        # A scope with no XY stage has one plate, which no stored value
        # changes; the shipped plate is a stage scope's.
        shipped = (
            self.scope.settings_template['protocol']['labware']
            if self.scope.capabilities.has_xy_stage
            else CENTER_PLATE
        )
        self.select_labware(shipped)
        logger.info(
            f'[Session  ] stored plate {stored!r} replaced by {shipped!r}: '
            'the catalog has no such plate'
        )
        return [('protocol.labware', stored, shipped)]

    def _replace_an_unknown_stored_objective(self) -> list[tuple[str, object, object]]:
        """Replace a stored objective id the catalog does not hold with the shipped one.

        On a scope with no turret the stored id is the objective, read at
        bring-up and stamped as the scale of every capture, so an id that
        names no catalog objective is replaced here, where the catalog
        is first available, as the plate is. Refusing it instead brought the
        GUI up on the shipped template, dropping every other stored setting
        for one id. A turreted scope does not read the stored id: its
        objective is the slot's assignment, and an unknown assignment is the
        objective question's.

        Returns:
            ``[('objective_id', stored, shipped)]`` when replaced, else ``[]``.
        """
        if self.scope.capabilities.has_turret:
            return []
        stored = self._settings.get('objective_id')
        try:
            self.scope.objective_helper.get_objective_info(objective_id=stored)
        except ConfigError:
            pass
        else:
            return []
        shipped = self.scope.settings_template['objective_id']
        # Stored, not selected: the scope is not initialized yet, so there is
        # no runtime state to write beside the store; ``initialize`` reads
        # the stored id, as it does the model stored above.
        with self.settings_lock:
            self._store_setting('objective_id', shipped)
        logger.info(
            f'[Session  ] stored objective {stored!r} replaced by {shipped!r}: '
            'the catalog has no such objective'
        )
        return [('objective_id', stored, shipped)]

    def _configure_scope(self, replaced: list[tuple[str, object, object]]) -> None:
        """Configure the scope from this session's settings -- the bring-up, once, from ``create``.

        Configure for the model the scope runs as
        (``scope.channel_identity.model``: a model the board reports
        outranks the stored selection, which is left as it is, for a scope
        that does not report its own; with no motor board to ask, the stored
        one must be a model the catalog lists), resolve the model's
        catalog entry, replace a stored plate the catalog cannot resolve
        with the shipped one, build the init config and run
        ``Lumascope.initialize`` -- which refuses a stored objective the
        catalog does not have on a scope with no turret; on a turreted
        scope the objective stays unknown until the turret is in a known
        slot. The scope reads the plate and objective from these settings
        whenever it acts on them. Last, the camera takes BF's stored
        settings (``apply_channel_camera``), the one step that waits on the
        camera lane; a setting it does not take, a write that outlasts the
        lane's bound and a camera that leaves are kept on the bring-up
        record and told once, and the bring-up goes on. Every other step
        runs on the calling thread. What it replaces is added to
        ``replaced``, which ``create`` tells once.

        Raises:
            ConfigError: a settings key ``initialize`` cannot do without is
                missing (``frame``; ``objective_id`` on a scope with no
                turret); or that ``objective_id`` names no shipped objective.
            CatalogNameRefusedError: ``'model_unknown'``, the motor board
                reports no model and the stored ``microscope`` is one the
                catalog does not list.
        """
        from _lumascope.modules.scope_init_config import ScopeInitConfig

        scope_models = self.scope.scope_models
        # The stored selection is never replaced by the board's model: it is
        # the model chosen for a scope that does not report its own, and a
        # start on one that does would lose it for the next unit connected.
        # The motor driver caches its identity at connect, so the read is
        # synchronous; no board (or a board with no model) reports None.
        detected = self.scope.diagnostics.motor_info.model
        stored = self._settings.get('microscope')
        if detected is None:
            if stored not in scope_models:
                # A board that reports a model, an OEM name included,
                # describes the scope itself (its axes, optics and channel
                # block). With no board to ask, the stored selection is the
                # scope's whole description, and one the catalogue does not
                # list would bring it up with no axes, channels or optics to
                # stand on.
                raise CatalogNameRefusedError(
                    'model_unknown',
                    argument='microscope',
                    value=stored,
                    offered=tuple(scope_models),
                )
        elif detected not in scope_models:
            logger.info(
                f'[Session  ] scope reports model {detected}, not in the catalog; '
                f'the stored model {stored!r} stands'
            )
        elif detected != stored:
            logger.info(
                f'[Session  ] scope reports model {detected} and runs as it; the stored '
                f'model {stored!r} stands, for a scope that does not report its own'
            )
        self._put_a_stageless_scope_on_center_plate()
        # The model the scope runs as: the board's when it names one, else
        # the selection.
        scope_config = scope_models.get(self.scope.channel_identity.model)
        # Before anything is commanded: every well position is computed on it.
        replaced.extend(self._replace_an_unresolvable_stored_plate())
        # Dated before the stored id can be replaced, so the confirmation
        # names the id a person picked and a replacement leaves it unmatched.
        self._date_an_undated_objective_confirmation()
        replaced.extend(self._replace_an_unknown_stored_objective())
        config = ScopeInitConfig.from_settings(
            self._settings,
            scope_config=scope_config,
            channel_identity=self.scope.channel_identity,
        )
        self.scope.initialize(config)
        # The camera streams from here on, in every host that configures a
        # scope, so the imaging API starts watching the stream here: a stall
        # nobody is reading is reported to every client, not only to a GUI.
        self.scope.imaging.start_stream_check(self._scheduler)
        # Likewise a finished run's file writer: nobody waits on its files
        # once the run has ended, so a stuck one is reported to every client.
        self._sequenced_capture_runner.start_file_writer_check(self._scheduler)
        # Read once so a session that changes nothing still records the
        # scale it starts with (the read records the optics). An objective
        # not yet known (a turret not yet in a known slot, an objective
        # nobody has confirmed) is recorded as unknown instead; a capture's
        # refusal says which.
        if self.scope.runtime_state.get_current_objective() is None:
            logger.info(
                '[Session  ] objective at bring-up: unknown; captures wait until it is known'
            )
        self._tell_clamped_channels()
        self._apply_bring_up_channel()
        self.scope.end_bring_up()
        # The turret's assignments and the selected objective are settings,
        # so a stored batch may change the optics the scope now tells.
        self.add_settings_listener(lambda _changed: self.scope.runtime_state.ask_optics_again())
        # The confirmation and the turret's assignments are settings, and the
        # turret's slot is the motion's; either may change the question owed.
        self.add_settings_listener(lambda _changed: self._ask_objective_question_again())
        self.scope.motion.add_turret_listener(lambda _changed: self._ask_objective_question_again())

    @api(in_process=True)
    @property
    def clamped_channels(self) -> tuple[str, ...]:
        """This scope's channels whose stored gain, exposure or current the attached hardware cannot reach.

        A stored value outside the camera's range is kept as stored and
        applied at the camera's limit (``CameraAPI.applied_gain_db_for`` and
        kin), and a stored current above the LED board's maximum is lit at
        the maximum, so a display shows the stored value beside the one in
        force. In the scope's channel order. A limit not known clamps nothing:
        no camera, or the camera's range not read
        (``CameraAPI.setting_limits`` raises), for gain and exposure; no LED
        board, for current. A wire client asks per value: ``channel_settings``
        against ``scope.camera.applied_gain_db_for`` and
        ``applied_exposure_ms_for`` (``clamped``), and ``illumination_ma``
        against ``scope.capabilities.max_led_ma``.

        Raises:
            Nothing.
        """
        return tuple(dict.fromkeys(channel for channel, *_ in self._clamped_channel_settings()))

    def _clamped_channel_settings(self) -> tuple[tuple[str, str, float, float], ...]:
        """Each stored channel value the hardware cannot reach: ``(channel, setting, stored, applied)``.

        ``setting`` is ``'gain_db'``, ``'exposure_ms'`` or, for a channel
        that lights an LED, ``'illumination_ma'``; ``applied`` the limit, by
        the rule every apply and every light follows (``cap_stored_value``).
        A limit not known is not read, as ``clamped_channels`` says.
        """
        from _lumascope.modules.finite_number import cap_stored_value

        limits = self.scope.camera.known_setting_limits
        camera_bounds = (
            ()
            if limits is None
            else (
                ('gain_db', limits.min_gain_db, limits.max_gain_db),
                ('exposure_ms', limits.min_exposure_ms, limits.max_exposure_ms),
            )
        )
        max_led_ma = self.scope.capabilities.max_led_ma
        led_bounds = () if max_led_ma is None else (('illumination_ma', None, max_led_ma),)
        clamped: list[tuple[str, str, float, float]] = []
        with self.settings_lock:
            for record in self.scope.channel_identity.channels:
                channel = record.key_name
                bounds = camera_bounds + (led_bounds if record.led_addresses else ())
                for setting, floor, cap in bounds:
                    stored, applied = cap_stored_value(
                        float(self._settings[channel][setting]), floor, cap
                    )
                    if applied != stored:
                        clamped.append((channel, setting, stored, applied))
        return tuple(clamped)

    def _tell_clamped_channels(self) -> None:
        """Tell, as one notice, every saved channel gain, exposure or current the attached hardware cannot reach.

        Each is applied at the camera's or the LED board's limit; this is
        where the person is told, once per bring-up for every clamped channel
        at once (``clamped_channels``). A limit not known clamps nothing and
        tells nothing.
        """
        clamped = list(self._clamped_channel_settings())
        if not clamped:
            return
        from _lumascope.modules.exceptions import ChannelSettingClampedNotice
        from _lumascope.modules.notification_center import notifications

        notifications.report_outcome(
            ChannelSettingClampedNotice(clamped, self.scope.channel_identity),
            solicited=False,
            category='Microscope',
        )

    def _apply_bring_up_channel(self) -> None:
        """Show BF dark and put its stored camera settings on the camera, as the GUI opens on BF.

        Bring-up has darkened every LED, so BF is shown dark whatever was
        shown before. The camera half is skipped when there is no camera to
        set (``apply_channel_camera`` writes nothing then, and bring-up has
        already reported the camera missing), and skipped and said so once
        when this scope has no BF channel (a newer unit whose channels this
        release cannot resolve still comes up). The values are clamped to the
        camera's range first, so a refusal here is the camera failing a write.
        It is one of bring-up's camera writes
        (``scope.write_camera_at_bring_up``): a setting the camera refuses or
        does not answer, a write that outlasts the camera lane's bound and a
        camera that leaves are kept on the camera's part of the bring-up
        record and told once, and the scope comes up.
        """
        channel = common_utils.DEFAULT_CHANNEL
        self._show_channel(channel)
        if channel not in self._channels_on_scope():
            logger.info(
                f'[Session  ] bring-up: this scope has no {channel} channel, '
                'so no channel is applied to the camera'
            )
            return
        self.scope.write_camera_at_bring_up(lambda: self.apply_channel_camera(channel))

    @api
    @property
    def bring_up_record(self) -> 'BringUpRecord':
        """What bring-up found, substituted and set aside, for a client that asks later.

        Which parts came up and, for each that did not, why; what bring-up
        used in place of a saved setting the camera could not take, the
        saved value beside it; and the settings file set aside with its
        reason, while the app runs on the shipped template. A client given
        to ``create(outcome_listener=...)`` heard these as outcomes; this is
        the same facts held, read-through from the scope and the settings
        store, for one that connects afterwards.

        Raises:
            Nothing.
        """
        return self.scope.bring_up_record

    def _settings_set_aside(self) -> 'SettingsSetAside | None':
        """The user's settings file set aside and why, or None while it is in use.

        Read from the session's own record each time: the person's choice to
        start over (``retire_set_aside_settings``) clears it.
        """
        from _lumascope.modules.lumascope_api.bring_up import SettingsSetAside

        set_aside = self._set_aside
        return (
            None
            if set_aside is None
            else SettingsSetAside(pathlib.Path(set_aside[0]), set_aside[1])
        )

    @api(in_process=True)
    @slow_task_budget(SUPPORT_REPORT_SLOW_TASK_S)
    def make_support_report(
        self,
        *,
        output_dir: FilePath,
        on_progress: ProgressCallback | None = None,
    ) -> 'SupportReportSaved':
        """Make the full Tech Support Report: the boards, the motors, the camera and the files.

        Blocks for minutes. The hardware steps and the disk speed test hold
        the scope as a diagnostic does, so a run cannot start under them;
        while anything else holds the scope the report is refused, and
        ``make_logs_zip`` still sends the logs. What the hardware answers
        when a step fails is written into the ZIP; the report does not stop
        for it.

        Args:
            output_dir: The folder the ZIP is written into, made if it is
                missing. A host that writes where a person looks passes
                the user's desktop; the session chooses none.
            on_progress: Called with a percentage and what the report is
                doing, from the thread the report runs on.

        Returns:
            Where the ZIP is, and the words that say where to send it.

        Raises:
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_make_support_report``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was started.
            PathRefusedError: ``'not_a_folder'``, a file is at
                ``output_dir`` or above it; refused before anything is made.
            DiagnosticRefusedError: ``'scope_held'``, a run, a recording, a
                home or another diagnostic holds the scope; nothing was
                written.
            ControlSessionRefusedError: ``'control_session_held'``, a
                control session is held by someone else; nothing was written.
            SessionClosingError: ``'session_closing'``, the session's close
                has begun; nothing was written.
            SupportReportNotSavedError: ``'support_report_not_saved'``, no ZIP was saved; chained from the
                failure, whose words it carries: a failure that is not the
                hardware's answer, such as the data folder's copy.
        """
        refuse_waiting_on_this_thread('make_support_report')
        from _lumascope.modules.tech_support_report import (
            SupportReportKind,
            SupportReportSaved,
            TechSupportReport,
        )

        report = TechSupportReport(session=self)
        with self._count_in_flight(live_work.WorkKind.SUPPORT_REPORT):
            return SupportReportSaved(
                report.generate(callback=on_progress, output_dir=output_dir),
                SupportReportKind.SUPPORT_REPORT,
            )

    @api(in_process=True)
    def make_logs_zip(
        self,
        *,
        output_dir: FilePath,
        on_progress: ProgressCallback | None = None,
    ) -> 'SupportReportSaved':
        """Zip the logs, the data folder, the settings the session runs on, the recent protocols and the recent recordings' records.

        A recent recording's record is its manifests, the count of its
        frames with their first and last numbers, and the record of the run
        that made it, if one did, never the frames themselves.

        Touches no hardware and does not hold the scope: it is for sending
        the record of what already happened.

        Args:
            output_dir: The folder the ZIP is written into, made if it is
                missing. A host that writes where a person looks passes
                the user's desktop; the session chooses none.
            on_progress: Called with a percentage and what the zip is doing,
                from the thread it runs on.

        Returns:
            Where the ZIP is, and the words that say where to send it.

        Raises:
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_make_logs_zip``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was started.
            PathRefusedError: ``'not_a_folder'``, a file is at
                ``output_dir`` or above it; refused before anything is made.
            SupportReportNotSavedError: ``'support_report_not_saved'``, no ZIP was saved; chained from the
                failure, whose words it carries.
        """
        refuse_waiting_on_this_thread('make_logs_zip')
        from _lumascope.modules.tech_support_report import (
            SupportReportKind,
            SupportReportSaved,
            TechSupportReport,
        )

        report = TechSupportReport(session=self)
        with self._count_in_flight(live_work.WorkKind.LOGS_ZIP):
            return SupportReportSaved(
                report.generate_logs_only(callback=on_progress, output_dir=output_dir),
                SupportReportKind.LOGS_ZIP,
            )

    @api
    def start_make_support_report(
        self,
        *,
        output_dir: FilePath,
        on_progress: ProgressCallback | None = None,
    ) -> 'Operation[SupportReportSaved]':
        """Start ``make_support_report``; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        The same report, on the diagnostics lane, so a Stop never waits
        behind it; the operation is done with what ``make_support_report``
        would have returned or raised. A report has no stop: once started it
        runs to its end, a step the hardware fails written into the ZIP.
        The lane is the startup motion's and a logs zip's as well: a report
        started during either waits for it to end.

        Args:
            output_dir: As for ``make_support_report``; over REST, a name
                under the live folder (as ``live_folder_path`` reads it).
            on_progress: As for ``make_support_report``.

        Raises:
            SessionClosingError: ``'session_closing'``, the session's close
                is running or has finished; nothing was started.
            PathRefusedError: ``'not_a_folder'``, a file is at ``output_dir``
                or above it, as ``make_support_report``; the operation raises it, never
                the call.
            DiagnosticRefusedError: ``'scope_held'``, something else holds the
                scope when the report's turn on the lane comes, as
                ``make_support_report``; the operation raises it, never the call.
            ControlSessionRefusedError: ``'control_session_held'``, as
                ``make_support_report``; the operation raises it, never the call.
            SupportReportNotSavedError: ``'support_report_not_saved'``, no ZIP
                was saved, as ``make_support_report``; the operation raises it, never the
                call.
        """
        return self._start_on(
            self.executor_bundle.diagnostics_executor,
            self.make_support_report,
            output_dir=output_dir,
            on_progress=on_progress,
        )

    @api
    def start_make_logs_zip(
        self,
        *,
        output_dir: FilePath,
        on_progress: ProgressCallback | None = None,
    ) -> 'Operation[SupportReportSaved]':
        """Start ``make_logs_zip``; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        The same zip, on the diagnostics lane; the operation is done with
        what ``make_logs_zip`` would have returned or raised. The lane is
        the startup motion's and a support report's as well: a zip started
        during either waits for it to end. A zip has no
        stop: once started it runs to its end.

        Args:
            output_dir: As for ``make_logs_zip``; over REST, a name under
                the live folder (as ``live_folder_path`` reads it).
            on_progress: As for ``make_logs_zip``.

        Raises:
            SessionClosingError: ``'session_closing'``, the session's close
                is running or has finished; nothing was started.
            PathRefusedError: ``'not_a_folder'``, a file is at ``output_dir``
                or above it, as ``make_logs_zip``; the operation raises it, never
                the call.
            SupportReportNotSavedError: ``'support_report_not_saved'``, no ZIP
                was saved, as ``make_logs_zip``; the operation raises it, never the
                call.
        """
        return self._start_on(
            self.executor_bundle.diagnostics_executor,
            self.make_logs_zip,
            output_dir=output_dir,
            on_progress=on_progress,
        )

    def _start_on(
        self,
        executor: 'SequentialIOExecutor',
        member: Callable[..., object],
        *,
        name: str | None = None,
        stop: Callable[[], object] | None = None,
        first: Callable[[], object] | None = None,
        **kwargs,
    ) -> Operation:
        """*member* called with *kwargs* on *executor*, without waiting: the operation it settles.

        The session's one routine for a blocking call on an executor, as an
        ``Operation``. The waiting member itself is the executor's task, so
        the work has one body and its declared slow-task budget reaches the
        executor. ``name`` is the task's, ``member``'s own name when none is
        given; ``stop`` is the operation's stop; ``first`` runs on every
        exit of the task, on the thread that settles it, before the
        operation is done (``Operation.following``).
        """
        waiter: concurrent.futures.Future = concurrent.futures.Future()
        # Marked running before the executor holds it, so only it settles it.
        waiter.set_running_or_notify_cancel()
        executor.submit(
            IOTask(action=member, kwargs=kwargs), name or member.__name__, waiter=waiter
        )
        return Operation.following(waiter, stop=stop, first=first)

    def _start_plugin_run(
        self,
        task: Callable[[], object],
        *,
        name: str,
        stop: Callable[[], object],
        first: Callable[[], object],
    ) -> Operation:
        """A plugin panel's run started on the plugin-run executor: the session's run starter for its panels.

        Raises:
            SessionClosingError: ``'session_closing'``, the close has begun,
                naming the run; nothing was started.
        """
        self._refuse_once_closing(name)
        return self._start_on(
            self.executor_bundle.plugin_run_executor, task, name=name, stop=stop, first=first
        )

    @api
    @property
    def app_version(self) -> str | None:
        """The application's version, such as ``4.0.0``; None where the build has none.

        ``version.txt``'s first line, through its one reader. A build with no
        readable ``version.txt`` answers None rather than a name it does not
        have.

        Raises:
            Nothing.
        """
        version, _build_timestamp = path_utils.read_version()
        return version or None

    @api
    @property
    def app_runtime(self) -> path_utils.AppRuntime:
        """How the application was launched: ``source``, ``bundle`` or ``installed``.

        ``source``: Python running a checkout or pip install. ``bundle``: a
        packaged build the installer did not install. ``installed``: a
        packaged build in the folder the installer wrote, whose data lives in
        the user's Documents folder.

        Raises:
            Nothing.
        """
        return path_utils.app_runtime()

    @api
    @property
    def plugin_health(self) -> 'PluginHealth | None':
        """The loaded plugins, the ones that did not load, and their runtime errors.

        None on a session brought up with no plugins asked for (``create``'s ``plugins``).

        Raises:
            Nothing.
        """
        return None if self._plugins is None else self._plugins.health()

    @api(in_process=True)
    @property
    def plugins(self) -> 'PluginRegistry | None':
        """The plugin contract: the namespaces a plugin registers into, as ``ctx.plugins``.

        None on a session brought up with no plugins asked for (``create``'s ``plugins``).

        Raises:
            Nothing.
        """
        return self._plugins

    @api(in_process=True)
    def load_plugins(self, *, no_engineering: bool = False) -> None:
        """Deprecated, removed in 5.0.0: load the installed plugins and the built-ins into this session.

        Ask for them where the session is brought up instead: ``create``'s
        and ``start_window_bring_up``'s ``plugins``. Called on a window's UI
        thread, this holds the window until every plugin has loaded. Until
        its removal it works as it did in 4.0, and each call gives a
        ``FutureWarning``.

        Each plugin's ``register`` is handed this session as its
        ctx. A plugin that does not load is reported and the rest load;
        nothing here raises for a plugin.
        Call it once, after ``create``, on a session brought up with none.

        Args:
            no_engineering: For Etaluma's own builds; a caller leaves it
                False. True leaves out the installed plugin named
                ``etaluma_engineering``, unreported, as if it were not
                installed.

        Raises:
            AlreadyStartedError: ``'plugins_loaded'``, this session already
                loaded its plugins. Still a ``RuntimeError``.
        """
        # Level 3 is the caller's own line: this body, then the ``@api``
        # wrapper, stand between.
        warnings.warn(
            'ScopeSession.load_plugins is deprecated and is removed in 5.0.0: ask for the '
            "plugins at the session's bring-up, ScopeSession.create(..., plugins='all').",
            FutureWarning,
            stacklevel=3,
        )
        self._load_plugins(
            PluginsToLoad.ALL_BUT_ENGINEERING if no_engineering else PluginsToLoad.ALL
        )

    def _load_plugins(self, plugins: PluginsToLoad) -> None:
        """Load ``plugins`` into this session, handed to each as its ctx; once."""
        version, _build_timestamp = path_utils.read_version()
        if self._plugins is None:
            self._plugins = PluginRegistry(self.scope, run_starter=self._start_plugin_run)
            self._plugins.panels.add_panel_state_listener(self._panel_run_changed)
        self._plugins.load(
            self, version, no_engineering=plugins == PluginsToLoad.ALL_BUT_ENGINEERING
        )

    @api(in_process=True)
    def unload_plugins(self) -> None:
        """Unload each loaded plugin, last loaded first.

        Its frame listener is removed from the camera, then the
        ``unregister(ctx)`` its module may define is called for its own
        cleanup (docs/plugin-tutorial.md).

        A host whose close has to stop plugin work before anything else --
        the GUI's, before it stops runs and saves settings -- calls this
        first; ``shutdown`` calls it as its first step for every other host.
        A second call, and a call on a session with no plugins, does
        nothing. A plugin's own failure is logged and the rest unload.

        Raises:
            Nothing.
        """
        if self._plugins is not None:
            self._plugins.unload(self)

    def _run_protocol_complete_processors(
        self,
        run_dir: pathlib.Path,
        write_batch: 'RunWriteBatch',
        trigger_source: Caller,
        protocol_name: str,
    ) -> None:
        """Hand a finished Full Protocol's folder to the opted-in processors.

        The manifest's ``trigger_source`` is who started the run: ``'gui'``,
        ``'rest'`` or ``'api'`` (``_lumascope.modules.caller``).

        The run engine calls this once per Full Protocol at the run's end,
        once its own builds are on the post-processing lane. The processors
        are put on the lane behind them, isolated from the run, without
        waiting: there they wait for the run's images to be written, then run
        with the files' outcome. Their task's outcome is answered here as it
        settles, so it is never left with nobody to read it. With no
        processor opted in, nothing is put on the lane.
        """
        if self._plugins is None or not self._plugins.has_protocol_complete_processors():
            return
        from _lumascope.modules.notification_center import notifications

        run_dir_str = str(run_dir)
        manifest = {
            'protocol_name': protocol_name,
            'run_dir': run_dir_str,
            'trigger_source': trigger_source,
        }

        def processors() -> None:
            self._plugins.run_protocol_complete_processors(
                run_dir_str, manifest, write_batch.outcome
            )

        def answer(settled: concurrent.futures.Future) -> None:
            # The processors report their own failures inside the task; what
            # reaches here is the task's own.
            failure = settled.exception()
            if failure is not None:
                notifications.report_outcome(failure, solicited=False, category='Plugins')

        waiter = concurrent.futures.Future()
        waiter.set_running_or_notify_cancel()
        # The lane refuses the task when it is closed at shutdown.
        submitted = notifications.reported(
            lambda: self.post_processing.submit_processors(
                processors, after=lambda: write_batch.wait_complete(None), waiter=waiter
            ),
            category='Plugins',
        )
        if not submitted:
            return
        waiter.add_done_callback(answer)

    @api
    @property
    def plugin_api_level(self) -> int:
        """The plugin API level, an integer that rises with each addition a plugin may rely on.

        What each level holds: [plugin-api-levels.md](plugin-api-levels.md).

        Raises:
            Nothing.
        """
        return PLUGIN_API_LEVEL

    @api(in_process=True)
    def host_steady_ns(self) -> int:
        """The host's steady time now, in nanoseconds.

        The clock every steady stamp the scope takes is on, for an
        in-process caller setting its own "now" against them.

        Raises:
            Nothing.
        """
        return self.scope.host_steady_ns()

    @api
    def retire_set_aside_settings(self) -> pathlib.Path | None:
        """Resolve the provisional-settings state: retire the file set aside.

        The settings are provisional while
        ``bring_up_record.settings_set_aside`` is not None: the user's
        current.json could not be used and no one has decided its fate, so
        accepted writes are kept in memory and not saved
        (``'settings_provisional'``).

        Moves the unusable current.json aside (renamed, never deleted --
        it is the user's only copy) so a fresh one can take its place,
        and clears the provisional state, so the session saves again: at
        its next accepted write, and at its close. Call only
        after a human has chosen to start over. Returns the retired
        path, or None when nothing was provisional.

        Raises:
            SettingsFileNotReplacedError: ``'settings_file_not_replaced'``, the rejected file could not be moved
                aside. The settings stay provisional, so the question can be
                answered again.
        """
        # Under the settings lock: the GUI's start-over and a REST caller's
        # can arrive together, and the second must find nothing set aside,
        # never a file already moved.
        with self.settings_lock:
            if self._set_aside is None:
                return None
            retired = settings_init.retire_rejected_current_json(self._set_aside[0])
            self._set_aside = None
        # Provisional settings withheld the question: it may be owed now.
        self._ask_objective_question_again()
        return retired

    def capture_settings_snapshot(self) -> dict:
        """A settings snapshot for composing a capture or a run.

        ``settings_snapshot``, refused while the active objective
        (``objective_id``) is unknown: a capture
        stamps its scale, so it is never composed without one.

        Raises:
            ObjectiveUnknownError: The active objective is unknown:
                ``'slot_unknown'``, ``'slot_unassigned'`` or
                ``'slot_objective_not_in_catalog'`` on a turret scope; ``'objective_not_confirmed'``
                with no turret, no person has confirmed the objective.
        """
        objective_id, _ = self.scope.runtime_state.resolve_current_objective()
        snapshot = self.settings_snapshot
        snapshot['objective_id'] = objective_id
        self._read_autofocus_as_off_without_z(
            snapshot[channel] for channel in common_utils.get_channels()
        )
        return snapshot

    # ------------------------------------------------------------------
    # The objective: the question, the answer and the plain writers
    # ------------------------------------------------------------------

    @api
    @property
    def objective_question(self) -> 'ObjectiveQuestion | None':
        """The question to ask a person before a capture can be stamped with an objective, or None when none can be asked now.

        Owed when no person has confirmed the objective for this scope's
        light path, or the turret slot in the light path has no objective.
        Withheld (None) with no hardware, while settings are provisional,
        while an activity holds the scope, or while any control session is
        held, its holder's included: an answer would be refused or lost.
        None too while the turret is in no known slot: there is no slot to
        answer for until it lands. The answer is the same whichever client
        reads it. ``add_objective_question_listener`` tells each change of
        it, so a window asks when it is told a question and never works out
        when to read. Answer through
        ``confirm_objective(question.proposed, slot=question.turret_slot)``.

        Raises:
            Nothing.
        """
        return self._objective_question_now()[0]

    def _objective_question_now(self) -> 'tuple[ObjectiveQuestion | None, str | None]':
        # The one derivation of the question: the answer, and why it is
        # withheld when one is owed and none can be asked.
        has_turret = self.scope.capabilities.has_turret
        unconfirmed = not self.scope.runtime_state.objective_confirmed()
        slots = self._settings['turret_objectives']
        slot = self.scope.motion.turret_status.slot if has_turret else None
        # A known slot with no assignment owes the question. An unknown slot
        # alone does not: it is unknown during every turret move, and asking
        # then would put the question up while the turret is still turning.
        # The objective is unknown meanwhile, and captures refuse with why.
        slot_unassigned = has_turret and slot is not None and slots.get(slot) is None
        if not (unconfirmed or slot_unassigned):
            return None, None
        if self.scope.no_hardware:
            return None, 'no hardware this session'
        if self._set_aside is not None:
            return None, 'settings are provisional and the answer could not be kept'
        holder = self._activity_claim.owner
        if holder is not None:
            return None, f'a {holder} holds the scope and would refuse the answer'
        # Any session, its holder's too: the answer is one for every client,
        # and the holder took control for its own work. It can still ask on
        # purpose, through current_slot_objective_question.
        control = self._activity_claim.control
        if control is not None:
            return None, f'"{control.name}" has control'
        if has_turret and slot is None:
            return None, 'the turret is in no known slot'
        return self._objective_question_at(slot), None

    @api(in_process=True, event=ObjectiveQuestionChanged)
    def add_objective_question_listener(
        self, listener: Callable[[ObjectiveQuestionChanged], None]
    ) -> None:
        """Tell ``listener`` each change of ``objective_question``'s answer, whatever changed it.

        The listener is called with an ``ObjectiveQuestionChanged`` holding
        the answer after the change: a question to ask the person, or None
        when nothing can be asked now. Told once per change of the answer,
        never for a cause that left it as it was: the turret landing on a
        slot with no assignment, an answer given, a run, a home or another
        activity taking the scope or releasing it, a control session taken
        or ended, provisional settings retired.

        Nothing is told before the session's first startup motion ends
        (``start_startup_motion``). At its end every listener is told the
        answer then, None too, so a window hears the startup's answer
        exactly once. A listener added after that is told the answer now,
        once, and each change from then on. A window shows the question when
        told one, and closes any it shows when told None: an answer sent
        then would be refused or stale. It is told when one can be asked.
        Over REST, the event stream sends each change as
        ``objective_question`` from when a reader connects, so a client
        reads ``objective_question`` once when it connects.

        It fires on the session's own worker, so a listener hands any UI
        work to its own UI thread and never waits.

        Args:
            listener: ``callable(changed: ObjectiveQuestionChanged)``

        Raises:
            Nothing.
        """
        with self._objective_question_lock:
            self._objective_question_listeners.append(listener)
            if self._objective_question_told is None:
                return
            self._objective_question_ungreeted.append(listener)
        self._on_the_objective_question_worker(
            functools.partial(self._greet_with_the_objective_question, listener)
        )

    @api(in_process=True)
    def remove_objective_question_listener(
        self, listener: Callable[[ObjectiveQuestionChanged], None]
    ) -> None:
        """Stop telling ``listener``; a listener never added is a no-op.

        Args:
            listener: The callable ``add_objective_question_listener``
                registered.

        Raises:
            Nothing.
        """
        with self._objective_question_lock:
            for held in (self._objective_question_listeners, self._objective_question_ungreeted):
                with contextlib.suppress(ValueError):
                    held.remove(listener)

    def _ask_objective_question_again(self) -> None:
        """Queue an ask of ``objective_question`` on its worker, told when the answer changed.

        Called at each change of one of the answer's inputs, from the thread
        that changed it. Queued even before the first tell, which the worker
        then passes over: an ask dropped on the caller's side could miss a
        change made while the first tell reads.
        """
        self._on_the_objective_question_worker(self._tell_the_objective_question)

    def _tell_the_first_objective_question(self) -> None:
        """At a startup motion's end, after its claim is released, queue the first tell.

        A later startup motion's end tells nothing of its own: the asks
        tell each change from the first tell on.
        """
        self._on_the_objective_question_worker(
            functools.partial(self._tell_the_objective_question, first=True)
        )

    def _on_the_objective_question_worker(self, action: Callable[[], None]) -> None:
        try:
            self.executor_bundle.objective_question_executor.submit(
                IOTask(
                    action=functools.partial(notifications.reported, action, category='Objective')
                ),
                'objective_question',
            )
        except SessionClosingError:
            # The session is closing: nothing is left to tell.
            return

    def _tell_the_objective_question(self, *, first: bool = False) -> None:
        # On the OBJECTIVE_QUESTION worker alone.
        question, withheld = self._objective_question_now()
        with self._objective_question_lock:
            told = self._objective_question_told
            if first:
                if told is not None:
                    return
            elif told is None or told.question == question:
                return
            changed = ObjectiveQuestionChanged(question)
            self._objective_question_told = changed
            listeners = [
                listener
                for listener in self._objective_question_listeners
                if listener not in self._objective_question_ungreeted
            ]
        if withheld is not None:
            logger.info(f'[Session  ] objective question withheld -- {withheld}')
        notifications.tell_listeners(listeners, changed, category='Objective')

    def _greet_with_the_objective_question(
        self, listener: Callable[[ObjectiveQuestionChanged], None]
    ) -> None:
        # On the OBJECTIVE_QUESTION worker alone: the answer told last, to a
        # listener added after the first tell and not removed since.
        with self._objective_question_lock:
            if listener not in self._objective_question_ungreeted:
                return
            self._objective_question_ungreeted.remove(listener)
            told = self._objective_question_told
        notifications.tell_listeners([listener], told, category='Objective')

    @api
    @property
    def current_slot_objective_question(self) -> ObjectiveQuestion:
        """The objective question for the turret slot in the light path, owed or not.

        Ask, at any time, which objective is in the turret slot in the light
        path -- to change its assignment or to give an unassigned slot one --
        where ``objective_question`` asks only when it is owed. The question
        is that read's, proposing the slot's assignment, so an unchanged
        answer leaves the slot as it is. The answer goes back
        through ``confirm_objective`` with the slot the question names, which
        is the slot written even if the turret has moved since. On a scope
        without a turret the question names no slot and proposes the
        selected objective once one has been confirmed, the catalog
        default before.

        This read refuses nothing during a run or with provisional
        settings; the answer's write does refuse a change while an activity
        holds the scope, and one made while settings are provisional is kept
        in memory like any other setting's, and not saved
        (``bring_up_record.settings_set_aside``).

        Raises:
            ObjectiveUnknownError: ``'slot_unknown'``, the slot in the light
                path is unknown -- the turret is turning or has not been homed.
        """
        if not self.scope.capabilities.has_turret:
            return self._objective_question_at(None)
        slot = self.scope.motion.turret_status.slot
        if slot is None:
            raise ObjectiveUnknownError('slot_unknown')
        return self._objective_question_at(slot)

    def _objective_question_at(self, slot: 'int | None') -> ObjectiveQuestion:
        # The one proposal rule for both reads; slot is None only on a
        # turretless scope.
        slots = self._settings['turret_objectives']
        confirmed = self._settings['objective_confirmed']
        choices = tuple(self.scope.objective_helper.get_objectives_list())
        # The slot's own assignment names glass someone confirmed. On a
        # turretless scope the stored objective_id does once a confirmation
        # exists: owed then, the confirmation was a turret's, or names an id
        # that bring-up or the load replaced, and the stored id is the pick
        # the scope last had. Never confirmed, it is the shipped template's
        # value. Everything else gets the catalogue's default.
        if slot is not None:
            proposed = slots.get(slot)
        else:
            proposed = self._settings['objective_id'] if confirmed is not None else None
        if proposed not in choices:
            from _lumascope.modules.objectives_loader import DEFAULT_PROPOSED_OBJECTIVE_ID

            proposed = DEFAULT_PROPOSED_OBJECTIVE_ID
        return ObjectiveQuestion(turret_slot=slot, proposed=proposed, choices=choices)

    @api(admitted_by=(Admission.LANE_CALL, Admission.GUARDED_WRITE))
    @_guarded_write
    def confirm_objective(self, objective_id: str, slot: 'int | None' = None) -> bool:
        """Answer the objective question: this objective is in the light path.

        On a turret scope, assigns the objective to ``slot``
        (``assign_turret_objective``, which records the confirmation): the
        answer records the glass in a slot and never turns the turret. With no
        turret, selects it (``select_objective``), which records the
        confirmation as the objective id. Records that a person has
        confirmed the objective for this light path, turret or turretless,
        so a scope brought up with the other asks again. Returns whether the
        active objective changed.

        Args:
            objective_id: The objective's catalog key.
            slot: The turret slot, 1-4, the objective is in; required on a
                turret scope, and refused on a scope with none. None is the
                default.

        Raises:
            ArgumentRefusedError: ``'slot_required'``, no
                ``slot`` on a turret scope. Nothing is written.
            HardwareCommandRefusedError: ``'axis_absent'``, a
                ``slot`` on a scope with no turret. Nothing is
                written.
            CatalogNameRefusedError: ``'objective_not_in_catalog'``,
                ``objective_id`` is not exactly a catalog key. Nothing is
                written.
            PositionOutOfRangeError: ``'position_out_of_range'``, ``slot`` is not a slot
                number 1-4.
        """
        if self.scope.capabilities.has_turret:
            if slot is None:
                raise ArgumentRefusedError('slot_required', argument='slot', value=None)
            before = self.scope.runtime_state.get_current_objective_id()
            self.assign_turret_objective(slot, objective_id)
            changed = self.scope.runtime_state.get_current_objective_id() != before
        else:
            if slot is not None:
                self._refuse_without_a_turret('confirm_objective')
            # Without a turret, selecting is saying what is mounted, and
            # records the confirmation itself: the selection's own steps, not
            # its waiting form, which a window's UI thread may not call.
            changed = self._objective_changes(objective_id, 'confirm_objective')
            if changed:
                self._store_selected_objective(objective_id)
        logger.info(
            f'[Session  ] objective confirmed: {objective_id!r}'
            + (f' at turret slot {slot}' if slot is not None else '')
        )
        return changed

    @api
    @property
    def objective_id(self) -> str:
        """The active objective's catalog key.

        On a turret scope it is the assignment of the slot in the light path;
        on a turretless scope, the one ``select_objective`` selected, once a
        person has confirmed it. A display reads it as a state through
        ``scope.runtime_state.optics_status``.

        Raises:
            ObjectiveUnknownError: ``'slot_unknown'``, the turret is in no
                known slot; ``'slot_unassigned'``, the slot in the light path
                has no objective assigned; ``'slot_objective_not_in_catalog'``, its
                assignment is not in the catalog; ``'objective_not_confirmed'``, with
                no turret, no person has confirmed the selected objective.
        """
        objective_id, _ = self.scope.runtime_state.resolve_current_objective()
        return objective_id

    @api(
        in_process=True,
        sets='objective_id',
        admitted_by=(Admission.LANE_CALL, Admission.GUARDED_WRITE),
    )
    @_guarded_write
    def select_objective(self, objective_id: str) -> str:
        """Make ``objective_id`` the active objective. Returns it, as ``objective_id`` reads it.

        A capture after the pick is stamped with the new objective. With no
        turret, the selected objective is the ``objective_id`` setting, which
        the scope reads. On a turret scope the active objective is the
        assignment of the slot in the light path, so picking one turns the
        turret to the one slot holding it (``move_turret``, Z parked and
        restored) and waits for it; which glass is in which slot is
        ``assign_turret_objective``'s, and a pick writes no slot. The resolved
        optics are recorded by the scope's runtime state the next time the
        objective is read, before any capture stamps it. Picking the
        objective already active is a no-op.

        Args:
            objective_id: The objective's catalog key.

        Raises:
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_select_objective``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was started.
            CatalogNameRefusedError: ``'objective_not_in_catalog'``,
                ``objective_id`` is not exactly a catalog key. The refusal
                lands before any write or move.
            ArgumentRefusedError: On a turret scope,
                ``'objective_in_several_slots'``, two or more slots hold
                ``objective_id`` (``offered``: the slots), or
                ``'turret_objectives_unassigned'``, none does (``offered``:
                what the slots hold; assign it and ask again). Nothing is
                moved.
            HardwareCommandRefusedError: A run, a diagnostic, a home or a recording
                holds the scope (``'scope_held'``), nothing
                written or moved; or the turret move's own refusal,
                ``'not_connected'`` or ``'axis_absent'``, nothing moved.
            AxisStateUnknownError: ``'position_unknown'``, an axis of the scope does not know its
                position, the turret or another.
            MoveFaultError: ``'driver_fault'``, the board refused it for a
                failed motor driver; ``'driver_failed'``, the board did not
                take a command; or the Z park, the turret move or the Z restore
                did not arrive and its axis is UNKNOWN, the motion monitor's
                ``'stalled'``, ``'board_lost'``,
                ``'position_unread_after_move'``, ``'status_unread'`` or
                ``'monitor_ended_mid_move'``, or ``'faulted'``; see
                ``MotionAPI.start_move_z``. The slot is unknown afterwards.
            MoveStoppedError: ``'stopped'`` or ``'lid_open_mid_move'``, the
                Z park, the turret move or the Z restore was ended; the slot
                is unknown afterwards, and Z stays where the stop left it, as
                ``MotionAPI.move_turret`` says.
            MoveSupersededError: ``'superseded'``, another move or a home
                took the axis of the Z park, the turret move or the Z
                restore first; the slot is unknown afterwards.
        """
        refuse_waiting_on_this_thread('select_objective')
        if not self._objective_changes(objective_id, 'select_objective'):
            return objective_id
        if self.scope.capabilities.has_turret:
            self.scope.motion.move_turret(self._the_slot_holding(objective_id), restore_z=True)
        else:
            self._store_selected_objective(objective_id)
        return objective_id

    @api(stop='Operation.stop', admitted_by=(Admission.LANE_SUBMIT, Admission.GUARDED_WRITE))
    @_guarded_write
    def start_select_objective(self, objective_id: str) -> Operation[str]:
        """Start the pick ``select_objective`` makes; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        For a caller that must not block for a turret change, such as a
        UI thread.
        Every refusal ``select_objective`` makes is made before this
        returns. On a turret scope the operation is the turret change
        (``MotionAPI.start_move_turret``), done with ``objective_id`` once it
        has ended, or with its raise; its ``stop()`` is the change's. Picking
        the objective already active, or picking on a scope with no turret,
        is done when this returns, with what ``select_objective`` returns.

        Args:
            objective_id: The objective's catalog key.

        Returns:
            The pick's ``Operation``: its ``result()`` is the objective
            selected, as ``objective_id`` reads it, or raises what the
            turret change ended with (below).

        Raises:
            CatalogNameRefusedError: ``'objective_not_in_catalog'``,
                as ``select_objective``.
            ArgumentRefusedError: ``'objective_in_several_slots'`` or
                ``'turret_objectives_unassigned'``, as ``select_objective``.
                Nothing is moved.
            HardwareCommandRefusedError: A run, a diagnostic, a home or a
                recording holds the scope (``'scope_held'``),
                nothing written or moved; or ``'not_connected'`` or
                ``'axis_absent'``, as ``MotionAPI.start_move_turret``.
            AxisStateUnknownError: ``'position_unknown'``, an axis of the
                scope does not know its position; the operation raises it,
                never the call.
            MoveFaultError: ``'driver_fault'``, ``'driver_failed'``,
                ``'stalled'``, ``'board_lost'``,
                ``'position_unread_after_move'``, ``'status_unread'``,
                ``'monitor_ended_mid_move'`` or ``'faulted'``, as
                ``select_objective``; the slot is unknown afterwards. The
                operation raises it, never the call.
            MoveStoppedError: ``'stopped'`` or ``'lid_open_mid_move'``, as
                ``select_objective``; the slot is unknown afterwards and Z
                stays where the stop left it. The operation raises it,
                never the call.
            MoveSupersededError: ``'superseded'``, as ``select_objective``;
                the slot is unknown afterwards. The operation raises it,
                never the call.
        """
        if not self._objective_changes(objective_id, 'start_select_objective'):
            return Operation.all_of((), result=objective_id)
        if self.scope.capabilities.has_turret:
            turn = self.scope.motion.start_move_turret(
                self._the_slot_holding(objective_id), restore_z=True
            )
            return Operation.all_of((turn,), result=objective_id)
        self._store_selected_objective(objective_id)
        return Operation.all_of((), result=objective_id)

    def _objective_changes(self, objective_id: str, member: str) -> bool:
        """Whether picking ``objective_id`` changes the active objective, refusing a pick that cannot."""
        # Refuses an id that is not a catalogue key, before any write and
        # before the no-op compare: an unknown active objective is None, so
        # a None asked for would otherwise match it and pass unrefused.
        self.scope.objective_helper.get_objective_info(objective_id=objective_id)
        if objective_id == self.scope.runtime_state.get_current_objective_id():
            return False
        self._refuse_configuration_change_while_held(member)
        return True

    def _store_selected_objective(self, objective_id: str) -> None:
        # Without a turret, the pick is a person saying what is mounted:
        # the confirmation names the id it vouches for, under the one
        # lock, so no read sees the id without it.
        with self.settings_lock:
            self._store_setting('objective_id', objective_id)
            self._store_setting('objective_confirmed', objective_id)

    def _the_slot_holding(self, objective_id: str) -> int:
        slots = self.scope.runtime_state.turret_config()
        holding = slots_holding(objective_id, slots)
        if len(holding) > 1:
            raise ArgumentRefusedError(
                'objective_in_several_slots',
                argument='objective_id',
                value=objective_id,
                offered=holding,
            )
        if not holding:
            raise ArgumentRefusedError(
                'turret_objectives_unassigned',
                argument='objective_id',
                value=objective_id,
                offered=tuple(held for _, held in sorted(slots.items()) if held is not None),
            )
        return holding[0]

    def _date_an_undated_objective_confirmation(self) -> None:
        # A confirmation stored before it recorded its light path is taken as
        # this scope's: the upgrade asks nothing, and a later change between
        # turret and turretless asks. Only bring-up knows which this scope is
        # (``has_turret`` is fixed when the scope is built). Without a turret
        # it vouches for the objective stored beside it.
        if self._settings['objective_confirmed'] is not True:
            return
        if self.scope.capabilities.has_turret:
            dated = OBJECTIVE_CONFIRMED_ON_A_TURRET
        else:
            dated = self._settings['objective_id']
        with self.settings_lock:
            self._store_setting('objective_confirmed', dated)
        logger.info(f'[Session  ] objective confirmation recorded as {dated!r}')

    def _refuse_without_a_turret(self, member: str) -> None:
        # The scope fact is said first, before the slot or the catalogue is
        # judged: a slot write on a turretless scope lay in the settings until
        # a change of model made it a turret's assignment.
        if not self.scope.capabilities.has_turret:
            turret = MissingPart(Part.TURRET)
            raise HardwareCommandRefusedError(turret.reason, member, missing=turret)

    # ------------------------------------------------------------------
    # The labware
    # ------------------------------------------------------------------

    @api
    @property
    def labware_id(self) -> str:
        """The current plate's catalog key, the one ``select_labware`` selected.

        Its record is ``scope.labware(labware_id)``.

        Raises:
            Nothing.
        """
        return self._settings['protocol']['labware']

    @api(sets='labware_id', admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def select_labware(self, labware_id: str) -> str:
        """Make ``labware_id`` the current plate. Returns the plate selected, as ``labware_id`` reads it.

        The plate the settings name, which the scope reads.

        The name is stored in the catalog's spelling: a plate renamed
        since a protocol or settings file named it is accepted under the old
        name and written under the key, so the settings store never carries
        a spelling the catalog lacks, and whether the plate changed is
        decided on the key rather than on how it was spelled.

        On a scope with no XY stage the one plate is Center Plate: another
        plate's wells are places it cannot move between, and a protocol made
        on one would image one field under every well's name.

        Args:
            labware_id: The plate's name in the labware catalog, or a name
                the plate was known by before a rename.

        Raises:
            CatalogNameRefusedError: ``'labware_unknown'``, the labware
                catalog has no plate by that name. Nothing is written.
            HardwareCommandRefusedError: ``'axis_absent'``, this scope has no
                XY stage and ``labware_id`` is not Center Plate
                (``missing`` is ``MissingPart(Part.XY_STAGE)``). A run, a diagnostic, a home
                or a recording holds the scope and ``labware_id`` is not the
                plate in place (``'scope_held'``): each states
                its positions against the plate it started with. Nothing is
                written.
        """
        from _lumascope.modules.labware_loader import CENTER_PLATE

        labware_id = self.scope.wellplate_loader.resolve_plate_key(labware_id)
        if not self.scope.capabilities.has_xy_stage and labware_id != CENTER_PLATE:
            raise HardwareCommandRefusedError(
                'axis_absent', 'select_labware', missing=MissingPart(Part.XY_STAGE)
            )
        if labware_id == self._settings['protocol']['labware']:
            # A holder is refused only a different plate: the GUI re-selects
            # the current one whenever its panels redraw, under any hold.
            return labware_id
        self._refuse_configuration_change_while_held('select_labware')
        with self.settings_lock:
            self._store_setting('protocol.labware', labware_id)
        logger.info(f'[Session  ] Labware set to {labware_id!r}')
        return labware_id

    @api(sets='turret_objective', admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def assign_turret_objective(self, slot: int, objective_id: str) -> 'str | None':
        """Bind ``objective_id`` to the turret's ``slot``: a person saying which glass the slot holds.

        Records that a person has confirmed the objective for this light
        path, as ``confirm_objective`` does, so ``objective_question`` no
        longer owes the question for want of one. Binding the objective the
        slot already holds changes no slot and records the confirmation,
        under a hold too.

        Args:
            slot: The turret slot, 1-4.
            objective_id: The objective's catalog key.

        Returns:
            The objective bound to ``slot``, as ``turret_objective`` reads it.

        Raises:
            HardwareCommandRefusedError: ``'axis_absent'``, the scope has no
                turret, said before ``slot`` or ``objective_id`` is
                judged; or a run, a diagnostic, a home or a recording holds the
                scope and ``objective_id`` is not the slot's assignment
                (``'scope_held'``). Nothing is written.
            PositionOutOfRangeError: ``'position_out_of_range'``, ``slot`` is not a slot number 1-4.
            CatalogNameRefusedError: ``'objective_not_in_catalog'``,
                ``objective_id`` is not exactly a catalog key.
        """
        self._refuse_without_a_turret('assign_turret_objective')
        refuse_unless_turret_slot(slot)
        self.scope.objective_helper.get_objective_info(objective_id=objective_id)
        rebinds = self._settings['turret_objectives'].get(slot) != objective_id
        if rebinds:
            self._refuse_configuration_change_while_held('assign_turret_objective')
        with self.settings_lock:
            if rebinds:
                # The slots are keyed by integer, which a dotted path cannot
                # name, so the slot map is stored whole.
                slots = {**self._settings['turret_objectives'], slot: objective_id}
                self._store_setting('turret_objectives', slots)
            self._store_setting('objective_confirmed', OBJECTIVE_CONFIRMED_ON_A_TURRET)
        return self.turret_objective(slot)

    @api(reads=True)
    def turret_objective(self, slot: int) -> 'str | None':
        """The objective bound to the turret's ``slot``, or None while it holds none.

        What ``assign_turret_objective`` bound; the active objective is the
        slot's in the light path (``objective_id``).

        Args:
            slot: The turret slot read, 1-4.

        Raises:
            HardwareCommandRefusedError: ``'axis_absent'``, the scope has no
                turret, said before ``slot`` is judged.
            PositionOutOfRangeError: ``'position_out_of_range'``, ``slot`` is not a slot number 1-4.
        """
        self._refuse_without_a_turret('turret_objective')
        refuse_unless_turret_slot(slot)
        return self._settings['turret_objectives'][slot]

    @api
    @property
    def turret_objectives(self) -> dict[int, str | None]:
        """Every turret slot's objective at once: slot (1-4) to what ``turret_objective`` reads.

        None for a slot that holds none. Empty on a scope with no turret
        (``capabilities.has_turret``), where ``turret_objective`` refuses
        every slot: a map of no slots is the answer, not a refusal. A copy:
        changing it changes no assignment (``assign_turret_objective`` does).

        Raises:
            Nothing.
        """
        return self.scope.runtime_state.turret_config()

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def clear_turret_objective(self, slot: int) -> None:
        """Leave the turret's ``slot`` unassigned.

        Logged for every host: with that slot in the light path the active
        objective is now unknown, and a support bundle can only explain a
        capture refused for that afterwards if the clear is in the record.

        Args:
            slot: The turret slot cleared, 1-4.

        Raises:
            HardwareCommandRefusedError: ``'axis_absent'``, the scope has no
                turret, said before ``slot`` is judged; or a run, a
                diagnostic, a home or a recording holds the scope and the slot has an
                assignment (``'scope_held'``). Nothing is
                written.
            PositionOutOfRangeError: ``'position_out_of_range'``, ``slot`` is not a slot number 1-4.
        """
        self._refuse_without_a_turret('clear_turret_objective')
        refuse_unless_turret_slot(slot)
        if self._settings['turret_objectives'].get(slot) is not None:
            self._refuse_configuration_change_while_held('clear_turret_objective')
        with self.settings_lock:
            slots = {**self._settings['turret_objectives'], slot: None}
            self._store_setting('turret_objectives', slots)
        logger.info(
            f'[Session  ] Turret slot {slot} cleared; the active objective is now '
            f'{self.scope.runtime_state.get_current_objective_id()!r}'
        )

    @_guarded_write
    def clear_current_turret_objective(self) -> None:
        """Leave the turret slot in the light path unassigned.

        The counterpart of ``assign_turret_objective`` for the slot in the
        light path: that says which objective is installed in a slot, this
        says none is known to be in the current one. The slot is the API's,
        never the caller's guess of it.

        Raises:
            HardwareCommandRefusedError: ``'axis_absent'``, the scope has no
                turret; or a run, a diagnostic, a home or a recording holds the
                scope and the slot has an assignment
                (``'scope_held'``). Nothing is written.
            ObjectiveUnknownError: ``'slot_unknown'``, the slot in the light
                path is unknown, so there is no slot to clear.
        """
        self._refuse_without_a_turret('clear_current_turret_objective')
        slot = self.scope.motion.turret_status.slot
        if slot is None:
            raise ObjectiveUnknownError('slot_unknown')
        self.clear_turret_objective(slot)

    def _refuse_configuration_change_while_held(self, member: str) -> None:
        # A run reads the active objective at every capture, so a change
        # mid-run would stamp a different scale into the rest of the run's
        # files than the objective its steps were built for. A diagnostic
        # holds the scope the same way: its measurements are taken against
        # the objective it started under. A recording states every frame at
        # the pixel size and in the plate frame it started with, so a new
        # objective or plate would leave the scope disagreeing with its file.
        # The scale bar is drawn on every still a run takes, so a toggle
        # mid-run would draw the run's stills two ways; a recording's live
        # view keeps the bar it started under.
        holder = self._activity_claim.owner
        if holder is not None:
            raise HardwareCommandRefusedError('scope_held', member, holder)

    @api
    @property
    def plate_position(self) -> PlateLocation:
        """The stage's position in plate coordinates, on the session's labware.

        Where the stage is held: what a bookmark or a step records.

        Returns:
            Where the scope is on the plate: X and Y in mm, Z in um; an axis
            this scope has no motor for is None.

        Raises:
            AxisStateUnknownError: ``'position_unknown'``, an axis the scope
                has does not know its position (before a home, after a lost
                reference, while it homes), so there is no position to
                convert. Raised, not reported.
            AxisMovingError: ``'axis_moving'``, an axis is moving, so its
                number is a place it is passing through.
            HardwareCommandRefusedError: ``'not_connected'``, the model's
                motor controller is not connected.
        """
        import _lumascope.modules.config_helpers as config_helpers

        return config_helpers.kept_plate_position(
            self.scope, self._settings['protocol']['labware'], tuple(StageAxis), then=TRY_AGAIN
        )

    def plate_position_on(self, labware_id: str) -> PlateLocation:
        """The stage's position in plate coordinates, on the plate ``labware_id`` names.

        For a caller that states the position on a plate other than the
        session's live selection: a protocol's own plate, or the plate in a
        run's settings snapshot. It refuses a moving axis, whose number is a
        place it is passing through; the step or run the position goes into
        is refused there when an axis's position is unknown.
        It is not part of the L2 API surface: a caller states a position
        through the step and run members that read it.

        Returns:
            Where the scope is on that plate: X and Y in mm, Z in um.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'``, the model's
                motor controller is not connected.
            AxisMovingError: ``'axis_moving'``, an axis it reads is moving,
                so its number is a place it is passing through.
            CatalogNameRefusedError: ``'labware_unknown'``, ``labware_id``
                is not a plate the catalog has.
        """
        import _lumascope.modules.config_helpers as config_helpers

        return config_helpers.get_current_plate_position(self.scope, labware_id)

    # ------------------------------------------------------------------
    # The camera's capture settings: applied, then stored
    # ------------------------------------------------------------------

    @api(sets='scale_bar_enabled', admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def set_scale_bar_enabled(self, enabled: bool) -> bool:
        """Draw the scale bar on captured images, or stop, and store it.

        Stored in ``scale_bar.enabled``, which each capture reads, and so
        does a window that shows the bar on its live picture
        (``scope.imaging.pixels_with_scale_bar``).

        Args:
            enabled: True draws the scale bar on captured images and on a
                window's live picture that asks for it; False does not.

        Returns:
            Whether captures carry the scale bar, as ``scale_bar_enabled``
            reads it.

        Raises:
            HardwareCommandRefusedError: ``'scope_held'``, a
                run, a diagnostic, a home or a recording holds the scope and
                ``enabled`` is not the setting now: each is captured under the
                setting it started with. Nothing is written.
        """
        # The objective's and the plate's rule: a write that changes
        # nothing is admitted under any hold.
        if enabled != self._settings['scale_bar']['enabled']:
            self._refuse_configuration_change_while_held('set_scale_bar_enabled')
            with self.settings_lock:
                self._store_setting('scale_bar.enabled', enabled)
        return self.scale_bar_enabled

    @api
    @property
    def scale_bar_enabled(self) -> bool:
        """Whether captures, and a window's live picture that asks, carry the scale bar, as ``set_scale_bar_enabled`` set it.

        Raises:
            Nothing.
        """
        return self._settings['scale_bar']['enabled']

    @property
    def acceleration_limit_pct(self) -> int:
        """The motors' acceleration limit, as a percent of the firmware's maximum.

        The one ``set_acceleration_limit_pct`` stored, which bring-up gives the
        motor controller.

        Raises:
            Nothing.
        """
        return self._settings['motion']['acceleration_max_pct']

    @_guarded_write
    def set_acceleration_limit_pct(self, limit_pct: int) -> None:
        """Set the motors' acceleration limit, as a percent of the firmware's maximum, and store it.

        The member that sets ``motion.acceleration_max_pct``. The motion API
        stores it once the motor controller took the value, so the board and
        the stored limit cannot disagree.

        Args:
            limit_pct: The limit, a percent of the firmware's maximum
                acceleration, within the range the motion API accepts.

        Raises:
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'axis_absent'``, no motor controller to take it. Nothing
                is stored.
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``,
                ``limit_pct`` is outside the range the motion API accepts
                (``limits``). Nothing is stored.
        """
        self.scope.motion.set_acceleration_limit_pct(limit_pct=limit_pct)

    # --- Hardware commands: NOT forwarded ---
    # The Session surface deliberately carries no hardware-command
    # forwarders. L2 callers reach hardware through the composition
    # root the Session exposes -- session.scope.illumination.*,
    # session.scope.motion.*, session.scope.imaging.*,
    # session.scope.runtime_state.* -- so every command has exactly one
    # public spelling and the Session owns only what is session-scoped:
    # lifecycle (create / shutdown /
    # start_startup_motion / startup_motion), the
    # protocol runner, run-state queries, the settings-composition
    # getters above, and the members that apply a setting and store it
    # (a setting has one store, and it is the Session's).

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def attach_metrics_display(self, display: DisplayRates) -> None:
        """Hand the session's metrics the host's live display, whose rates each system tick logs.

        The display's drawn rate, frame intervals and, from one that times
        its paints, where each frame's time went are logged beside the
        camera's from the next tick on, whenever the metrics start: they
        start at the startup motion's end. A host with no display hands
        none.

        Raises:
            Nothing.
        """
        self.metrics_logger.attach_display(display)

    def _start_metrics(self) -> None:
        """Start the session's periodic metrics logging, on the diagnostics lane after its startup motion's end, once a session.

        Logs the host's environment fingerprint (``[ENV METRICS]``) first,
        once a process, then schedules the periodic ticks on the session's
        scheduler, at the ``settings.profiling.metrics_interval_s`` cadence
        when it is set. A session whose close has begun starts no ticks.
        """
        # Cadence resolution, in precedence order: an explicit setting wins
        # everywhere (a bench operator asking for a specific interval must be
        # honoured even on an engineering machine); otherwise engineering mode
        # takes the bench cadence, several samples an hour, for the gen2 depth
        # and the handle and thread counts a leak hunt reads; otherwise nothing
        # is passed and the logger's own hourly default applies.
        #
        # The engineering flag is the session's, not settings['mode']: the
        # engineering plugin can turn it on when plugins load, so the settings
        # file and the flag disagree on exactly the machines that care. A host
        # loads its plugins before it runs the startup motion.
        start_kwargs = {}
        interval_s = self._settings['profiling']['metrics_interval_s']
        if interval_s is not None:
            start_kwargs['system_metrics_interval_s'] = float(interval_s)
        elif self.engineering_mode:
            start_kwargs['system_metrics_interval_s'] = ENGINEERING_METRICS_INTERVAL_S
        # The host's fixed facts (boot time, OS, Pylon SDK, Defender state)
        # head the series they explain, so a post-mortem can read any tick
        # against the exact host state without the ticks repeating them.
        log_environment_once()
        with self._metrics_lock:
            if self._activity_claim.lifecycle != SessionLifecycle.OPEN:
                return
            self.metrics_logger.start(self._scheduler, **start_kwargs)
            self._metrics_started = True
            # The settled startup footprint, on the session's timer so every
            # session that starts metrics takes it; a shutdown before it fires
            # cancels it.
            from _lumascope.lib import memory_profile

            if memory_profile.is_enabled():
                self._scheduler.schedule_once(
                    lambda: memory_profile.snapshot('cold_start_done'), COLD_START_SNAPSHOT_DELAY_S
                )

    def _stop_metrics(self) -> None:
        """Stop the session's periodic metrics logging, at the close. Idempotent.

        Never shuts the scheduler itself down; the teardown does.
        """
        with self._metrics_lock:
            if not self._metrics_started:
                return
            self._metrics_started = False
            self.metrics_logger.stop()

    @api(in_process=True)
    def shutdown(self) -> None:
        """Finish what the session is doing, then tear down everything it constructed.

        First the close: from its first step nothing new takes the scope (a
        run, a recording, a home or a diagnostic asked for meanwhile, or
        still taking the scope once it has finished, raises
        ``SessionClosingError``); plugins unload, so a plugin's own work
        stops through the ``unregister(ctx)`` its module may define; the
        live run is
        stopped (its ending ``aborted`` / ``shutdown``) and a live recording
        is stopped, one still being set up as soon as it records. Then it waits, without a time limit, until
        ``live_work`` lists nothing: the run's writes and post-run builds,
        the recording's file, post-processing builds running or queued, a
        support report, a still. ``discard_pending_video`` is the escape from
        waiting on video frames, and any client may call it meanwhile. A
        finished run's file writer judged stuck (its ``live_work`` item's
        ``stuck_write``) is recovered by the close itself, its unwritten
        images given up on, counted and reported. A plugin's processing of a
        finished protocol not yet begun is skipped, its plugin having been
        unloaded. Each item's ``at_close`` says which of these its work
        meets. While it waits the close logs what it waits for.

        Then metrics stop, the settings are saved once, the LEDs turned off, motion
        stopped, and the scope disconnected; the outcome listeners are
        removed last, a disconnect that raised included, so nothing after
        the close reaches them.

        For as long as it runs, no outcome is shown: every listener still
        hears each one, its ``shown`` False, and the log has them all, so
        the failures of work cut off by the teardown reach the log and the
        support bundle, not a stack of popups on a closing window. The
        close's end, finished or raised, shows outcomes again, so a session
        brought up after it shows its own. The mute is the process's one
        notification center's: while one session closes, another open in
        the same process shows nothing either.

        Callable from any thread, a run's ``run_ended`` handler included.
        One close runs: a call on another thread while it runs waits for it
        and returns; a call after it is a logged no-op; a call from inside
        the close returns at once; a call that raised part-way can be called
        again. Called on a window's UI thread, it holds that thread for as
        long as ``live_work`` lists anything, so a window closes through
        its request door, ``start_request(session.shutdown, label=...)``,
        after the person's earlier requests, and reads ``live_work``
        meanwhile to show what it waits for; the request's ``Operation``
        settling, and its redraw, are the window's cue that the close has
        returned. A raise is then reported once, to the log and the
        support bundle: the window's listeners were removed by the close,
        so the window shows nothing of it.

        Raises:
            ScopeDisconnectFailedError: ``'disconnect_failed'``, a part of the scope did not shut down
                cleanly; every teardown step has still run, and a second
                call completes.
        """
        with self._close_lock:
            if self._activity_claim.lifecycle != SessionLifecycle.OPEN:
                logger.info('[Session  ] shutdown() called again -- nothing to do')
                return
            finished = False
            notifications.set_shutting_down(True)
            try:
                self._finish_live_work()
                self._save_at_close()
                self._tear_down()
                finished = True
            finally:
                self._activity_claim.end_closing(closed=finished)
                notifications.set_shutting_down(False)

    _CLOSE_WAIT_LOG_S = 5.0

    def _finish_live_work(self) -> None:
        """Refuse what is new, stop the live run and recording, then wait for the rest."""
        from _lumascope.modules.exceptions import FileWriterNotStuckError

        # Ends a held control session too, or it would refuse the close's
        # own writes -- a stuck writer's recovery, a discard. Its run and
        # recording are stopped below with the rest.
        self._activity_claim.begin_closing()
        # Plugins first, while everything they hold still runs: an
        # unregister stops its own work and may wait for it.
        self.unload_plugins()
        runner = self._sequenced_capture_runner
        if runner is not None:
            runner.force_reset(reason='session close')
        started = time.monotonic()
        last_logged = None
        while True:
            # Asked on every turn: a recording whose start was admitted
            # before the close began goes live once its set-up ends, and
            # would otherwise record to its length limit.
            if self.manual_recording.is_recording:
                self.manual_recording.stop()
            work = self.live_work.work
            if not work:
                break
            if self._activity_claim.owner not in SCOPE_HOLDING_KINDS and any(
                item.stuck_write is not None for item in work
            ):
                try:
                    given_up = self._recover_file_writer()
                except FileWriterNotStuckError:
                    # It moved again between the two reads: still writing,
                    # so the close keeps waiting for it.
                    given_up = None
                if given_up is not None:
                    logger.warning(
                        f'[Session  ] shutdown: the file writer was stuck; gave up on '
                        f"{given_up} of the run's image write(s)"
                    )
            now = time.monotonic()
            if last_logged is None or now - last_logged >= self._CLOSE_WAIT_LOG_S:
                waiting_for = '; '.join(
                    item.name if item.left is None else f'{item.name} ({item.left} left)'
                    for item in work
                )
                logger.info(
                    f'[Session  ] shutdown: waiting {now - started:.1f} s for {waiting_for}'
                )
                last_logged = now
            time.sleep(0.05)
        if last_logged is not None:
            logger.info(
                f'[Session  ] shutdown: the session finished its work after '
                f'{time.monotonic() - started:.1f} s'
            )
        # Before the teardown, or their ticks would outlive the executors
        # they snapshot. A start still queued on the diagnostics lane finds
        # the close begun and starts nothing.
        self._stop_metrics()

    def _save_at_close(self) -> None:
        """Stop the saver, then save the settings the session ended with, once.

        After the session's work, so the file holds what a run's last step
        wrote; before the teardown, which a failed save does not stop.
        """
        if self._settings_saver is None:
            return
        self._settings_saver.stop()
        self._save_settings_file()

    def _tear_down(self) -> None:
        """Release everything the session constructed, the hardware last."""
        # First: the close has waited for every run, recording and write, so
        # nothing the request protected is still under way.
        self._keep_awake.release()
        # The session's timers end first: a live health check outliving the
        # session would fire into torn-down state. Then each fan watch is
        # stopped, so its operation settles rather than waiting forever;
        # outside the lock, since a stop waits for a listener's call to end.
        with self._fan_watches_lock:
            self._scheduler.shutdown()
            watches = list(self._fan_watches)
        for watch in watches:
            watch.stop()
        if self.autofocus_thread is not None:
            self.autofocus_thread.stop(timeout=2.0)
        if self.io_executor.worker_alive and self.io_executor.accepts_work():
            # Drain the LEDs through the io lane BEFORE the lanes go down,
            # on the same serial-bus lane as every other LED write, so it
            # cannot race an in-flight LED task the way a bare thread did.
            # Only while the lane's worker is alive: a submission to a lane
            # with no worker is never serviced, and the wait would run out
            # its bound for nothing -- disconnect() below turns the LEDs
            # off inline either way. And only while the lane takes work: a
            # disconnect before this shut the lane without waiting for its
            # worker, which can still be alive while the lane refuses. The
            # scope's own off asks presence first, so with no LED
            # controller it writes nothing. The 2 s
            # bound keeps the calling thread from blocking on slow serial.
            logger.info('[Session  ] shutdown: leds_off through the io lane')
            try:
                from _lumascope.modules.sequential_io_executor import IOTask

                fut = self.io_executor.put(
                    IOTask(action=self.scope.illumination.force_off),
                    return_future=True,
                    override=self._io_override_key,
                )
                if fut is None:
                    logger.warning('[Session  ] io lane refused the shutdown leds_off')
                else:
                    try:
                        fut.result(timeout=2.0)
                    except TimeoutError:
                        # The lane can still be draining protocol-abort
                        # cleanup, which turns the LEDs off itself -- this
                        # expiry does not mean LEDs were left on. The cached
                        # channel state answers that question directly.
                        lit = [
                            r.channel or f'address {r.address}'
                            for r in self.scope.illumination.led_states or ()
                            if r.state == LedState.LIT
                        ]
                        state_text = (
                            'channels still ON: ' + ', '.join(lit) if lit else 'all channels OFF'
                        )
                        logger.warning(
                            f'[Session  ] shutdown leds_off still queued on the io lane '
                            f'after 2.0s; LED state cache reports {state_text}'
                        )
                    except Exception as e:
                        logger.warning(f'[Session  ] shutdown leds_off failed: {e}')
            except Exception as e:
                logger.warning(f'[Session  ] leds_off submission failed during shutdown: {e}')
        try:
            # The bundle stops its consumers before the lanes they consume: a
            # consumer mid-iteration that finds its lane shut can hang on a
            # dispatch that never fires. The display thread consumes the CAMERA
            # lane; the protocol thread drives the IO, MOTION, CAMERA and FILE lanes.
            self.executor_bundle.shutdown()
            # disconnect() shuts the scope's lanes first, so nothing still
            # queued on them runs after the off, then turns the LEDs off
            # inline and bounded, stops motion, ends the motion monitor and
            # unregisters the atexit hook; it is repeatable, so a host's own
            # later disconnect is harmless.
            self.scope.disconnect()
        finally:
            # After the disconnect, which can settle the moves it stops, so their
            # done-callbacks run before the session reports itself closed.
            from _lumascope.modules.operation import join_callback_thread

            join_callback_thread()
            # Last, so a listener hears what the teardown itself reported; in
            # the finally, so a disconnect that raised leaves no listener for
            # its caller's report to reach.
            for listener in list(self._outcome_listeners):
                self.remove_outcome_listener(listener)

    @api(in_process=True, stop='Operation.stop', admitted_by=(Admission.LANE_CALL,))
    def start_startup_motion(
        self,
        *,
        skip_motion: bool = False,
    ) -> 'Operation[None]':
        """Start the standard startup motion; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        The motion, in order:

        1. home every axis (``MotionAPI.home``): Z, T, X, Y, each the board
           has; a Z-only board homes Z alone.

        2. on a scope with a turret (``scope.capabilities.has_turret``),
           move T to position 1; the active objective is then slot 1's
           assignment.

        3. on the simulator, place the stage at its sample plane.

        The scope is the startup's from before this returns until the motion
        ends, as it is a home's: every other request, from any client, is
        refused naming the home, and the controls lock. So a turret pick made
        meanwhile is refused rather than undone by step 2. A logs zip or a
        support report started meanwhile is not refused: the motion runs on
        their lane, the diagnostics lane, so it waits for the motion to end.
        Called from work that already holds the scope, the motion runs as
        part of that work and takes no hold of its own. The
        claim is released before the operation is done, so a caller told
        the motion has ended finds the scope free. Stopped while it still
        waits, by its own ``stop()`` or by a press of Stop, it moves nothing;
        its home is told as stopped, and the metrics and the host reading
        below still follow. Its ``stop()`` sends the
        board's STOP while the motion drives, no press of Stop (unlike
        ``stop_motion``, it ends neither a manual recording nor the live
        run), refused ``'home_not_stoppable'``
        while the home drives on a board that cannot stop one -- the home
        runs to its end, and on the simulator step 3 still moves -- and
        nothing once the motion has ended.

        A failed home is reported as an outcome (``add_outcome_listener``
        hears it) and ends the motion without the turret move -- an absolute
        move against a reference the home did not establish; the operation
        settles with None.

        A close begun while the motion runs, a skip's as well, waits for it,
        and the operation then settles with ``SessionClosingError``: the
        close ended the startup, no host reading is kept, and what a host
        does after the startup motion is not done. It is the close's answer,
        a refusal a window neither shows nor reports. A defect raised while
        the close runs settles as itself.

        ``skip_motion=True`` skips every step: no startup motion on any
        axis. The turret is left where it is, like the stage axes, in no
        known slot -- positioning it without a home would be an absolute
        move against a reference the caller asked not to establish. The
        skip is logged, and no outcome is told.

        A scope whose model has no motor board (the bring-up record's motor
        part not ``expected``) has nothing to home, so it issues no startup motion either;
        nor does one whose motor board bring-up recorded as missing, or came
        up with no axis, which bring-up's own report has already named. A skip takes nothing; it
        is live work (``'startup'``) until it ends, so the close waits for it.

        Every session that runs its startup motion starts its metrics at the
        motion's end, once: a log line describing the host, and the
        periodic ticks in the metrics log, at the cadence read then, so a
        host loads its plugins before it starts the motion. The operation, a
        skip's as well, is done only once the metrics run and the session's
        host reading (``host_reading``) is kept, so a caller told the motion
        has ended finds both.

        Args:
            skip_motion: If True, issue no startup motion at all.

        Raises:
            HardwareCommandRefusedError: ``'home_in_flight'`` or
                ``'scope_held'``: something already holds
                the scope. Nothing was taken.
            SessionClosingError: ``'session_closing'``, the session's close
                had begun: nothing was started. The operation settles with it
                when the close begins while the motion runs.
        """
        from _lumascope.lib import log_helpers

        def skip(why: str) -> None:
            try:
                logger.info(f'startup motion skipped: {why}')
                log_helpers.end_bring_up()
                self._take_the_host_reading()
            finally:
                # Before the operation settles, as the motion's is queued.
                self._tell_the_first_objective_question()

        # On the diagnostics lane, because the host reading walks every
        # process and a GUI asks for the motion on its UI thread. Counted
        # from here until its operation settles, however it settles, so the
        # close waits for it as it waits for the motion's taking; read
        # against the close only once counted, so a close that read no live
        # work has already begun and is refused here. Let go on the settling
        # thread, before the operation is done, so a caller told it has
        # ended finds it gone from the live work.
        def skipped(why: str) -> Operation[None]:
            counted = contextlib.ExitStack()
            counted.enter_context(self._count_in_flight(live_work.WorkKind.STARTUP))
            try:
                self._refuse_once_closing('start_startup_motion')
                return self._start_on(
                    self.executor_bundle.diagnostics_executor, skip, first=counted.close, why=why
                )
            except BaseException:
                counted.close()
                raise

        if skip_motion:
            return skipped('skip_motion asked; the turret is left where it is')
        if not self.scope.has_motor_board:
            return skipped('this scope model has no motor board')

        # Bring-up has already reported the missing board once, in its own
        # report; homing it would only have the home refused as "not
        # connected" and show the same absence a second time.
        if any(status.board == Board.MOTOR for status in self.scope.bring_up_record.missing):
            return skipped('the motor board did not come up at bring-up')
        # A motor board that is up with no axis, its unit file unusable, is
        # reported by bring-up too.
        if not self.scope.capabilities.axes:
            return skipped('the motor board has no axis to home')

        @slow_task_budget(STARTUP_MOTION_SLOW_TASK_S)
        def startup_motion() -> None:
            try:
                self._startup_motion_steps()
            finally:
                log_helpers.end_bring_up()
            self._take_the_host_reading()

        # The whole motion is one home's taking, so no request lands between
        # its moves; the diagnostics worker carries it, because the moves
        # themselves wait on the MOTION lane.
        body, release_if_unrun, stop, taking = self.scope.motion.claim_home(startup_motion)
        waiter: concurrent.futures.Future[None] = concurrent.futures.Future()
        # Marked running before the lane holds it, so only the lane settles
        # it and nothing cancels it beside the claim.
        waiter.set_running_or_notify_cancel()
        # The lane settles the waiter after the body has released the claim,
        # so the first tell finds the scope free of the motion's home.
        waiter.add_done_callback(lambda _settled: self._tell_the_first_objective_question())
        try:
            with acting(taking):
                self.executor_bundle.diagnostics_executor.submit(
                    IOTask(action=body), 'start_startup_motion', waiter=waiter
                )
        except BaseException:
            release_if_unrun()
            raise
        return Operation.following(waiter, stop=stop, first=release_if_unrun)

    def _take_the_host_reading(self) -> None:
        """At the startup motion's end, queue the metrics' start, read the host once, keep it, log it and tell what is past its line.

        The motion's last step on its lane, so its operation is done only once
        the reading is kept. Taken only at a motion that
        ended as the motion's (homed, a reported failed home, a skip, STOP),
        never a defect's, which raises before it, and only once a session, for
        a session ``create`` brought up: a later startup motion's end starts
        and reads nothing.

        A read Windows refuses (``OSError``, its GPUs not listed) is reported
        and leaves no reading: the reading observes the PC, so the motion's
        end stands. The metrics start, Windows Update's reach and the GigE
        camera's adapter are each a diagnostics-lane task of their own,
        queued at the same moment, whatever this reading finds.

        Raises:
            SessionClosingError: ``'session_closing'``, the session's close has begun, before the
                read or during it: the close ended the startup, and nothing
                is kept or told. Read before the read too, so a close during
                the motion does not wait out a read it would discard.
        """
        self._refuse_once_closing('start_startup_motion')
        opened, self._host_opened = self._host_opened, None
        if opened is None:
            return
        # Before the read, so a host whose read Windows refuses runs them too.
        self._start_metrics_later()
        self._read_windows_update_later(solicited=False, category='Host')
        self._read_camera_adapter_later()
        live_folder = self.setting('live_folder')
        try:
            settled = host_resources.read_host(live_folder, read_gpus=True)
        except OSError as refused:
            notifications.report_outcome(refused, solicited=False, category='Host')
            return
        self._refuse_once_closing('start_startup_motion')
        reading = host_resources.reading_between(
            opened, settled, pathlib.Path(live_folder), self._drawing_gpu
        )
        self._host_reading = reading
        logger.info(host_resources.log_line(reading, settled.read_s))
        notice = host_resources.judge(reading)
        if notice is not None:
            notifications.report_outcome(notice, solicited=False, category='Host')

    def _run_committed(self, run_mode: 'SequencedCaptureRunMode') -> None:
        """A run has passed every gate and taken the scope: a full protocol hears what Windows can do to it."""
        from _lumascope.modules.protocol_state_machine import SequencedCaptureRunMode

        if run_mode is SequencedCaptureRunMode.FULL_PROTOCOL:
            # Solicited: it answers the person's start, and an unattended
            # run's scope holds back only what nobody asked for.
            self._read_windows_update_later(solicited=True, category='Protocol')

    def _start_metrics_later(self) -> None:
        """The metrics started on the diagnostics lane, so the startup motion's end does not wait on them.

        A task of its own, as Windows Update's reach is: the environment line
        it logs first reads Defender's state through PowerShell on Windows, up
        to 15 s, which inside the motion held the scope and kept every control
        locked after the stage stopped. Queued with ``put``, which reports a
        task that raises.
        """
        self.executor_bundle.diagnostics_executor.put(IOTask(action=self._start_metrics))

    def _read_windows_update_later(self, *, solicited: bool, category: str) -> None:
        """Windows Update's reach read and told on the diagnostics lane, so nothing waits on the read.

        A task of its own, queued behind whatever the lane is running: the
        read can take seconds, and no motion, capture, Stop or run waits on
        it. Queued with ``put``, which reports a task that raises; ``submit``
        leaves that to a waiter, and nothing waits here.
        """
        self.executor_bundle.diagnostics_executor.put(
            IOTask(
                action=self._tell_windows_update,
                kwargs={'solicited': solicited, 'category': category},
            )
        )

    def _read_camera_adapter_later(self) -> None:
        """The GigE camera's host adapter read and logged on the diagnostics lane, so nothing waits on it.

        A task of its own, as Windows Update's reach is: on Windows the read
        starts PowerShell, seconds on a slow PC. Queued with ``put``, which
        reports a task that raises.
        """
        self.executor_bundle.diagnostics_executor.put(IOTask(action=self._log_camera_adapter))

    def _log_camera_adapter(self) -> None:
        """Log the setup of this PC's adapter a GigE camera streams to; a camera on any other link logs nothing.

        Raises:
            CameraReadFailedError: ``'camera_read_failed'``, the camera's link could not be read.
        """
        link = self.scope.diagnostics.read_camera_link()
        if link is None or link.host_address is None:
            return
        facts = host_network.read_adapter(link.host_address)
        logger.info(f'[NETWORK   ] {host_network.log_line(facts, link.host_address)}')

    def _tell_windows_update(self, *, solicited: bool, category: str) -> None:
        """Read Windows Update's reach, log it, and tell what can stop a run.

        A refused read is reported unsolicited, as the host reading's is: shown
        at startup, and on an unattended run only logged, so a PC whose
        Windows Update service is off is not told so at every run.
        """
        started = time.monotonic()
        try:
            facts = windows_update.read_windows_update()
        except OSError as refused:
            notifications.report_outcome(refused, solicited=False, category=category)
            return
        if facts is None:
            return
        logger.info(windows_update.log_line(facts, time.monotonic() - started))
        notice = windows_update.judge(facts)
        if notice is not None:
            notifications.report_outcome(notice, solicited=solicited, category=category)

    @api
    @property
    def host_reading(self) -> HostReading | None:
        """This PC's resources as read over the session's startup; None until its startup motion has ended.

        Read once a session, over the window from ``create`` to the end of
        the first startup motion that ends as the motion's own (homed, a
        reported failed home, a skip, STOP). ``'low_system_resources'``
        was told then when anything in it was past its line: available
        memory under 4 GiB, the save drive's free space under 50 GiB,
        another program over 30% of the CPU, or LumaViewPro drawing on the
        integrated GPU of a PC Windows types as hybrid; a client that
        connected afterwards reads it here, or in ``status``.

        Raises:
            Nothing.
        """
        return self._host_reading

    def _refuse_once_closing(self, work: str) -> None:
        """Raise ``SessionClosingError``, naming ``work``, when the session's close has begun."""
        if self._activity_claim.lifecycle != SessionLifecycle.OPEN:
            raise SessionClosingError(None, work=work)

    @api(in_process=True, admitted_by=(Admission.LANE_CALL,))
    def startup_motion(
        self,
        *,
        skip_motion: bool = False,
    ) -> None:
        """Run the standard startup motion, and wait for it.

        ``start_startup_motion``, waited for: returns when the startup
        motion has ended and the scope is free, and raises what its
        operation would.

        Args:
            skip_motion: If True, issue no startup motion at all.

        Raises:
            BlockingCallRefusedError: ``'blocking_on_worker'``, called from an
                executor's worker. The motion runs on the diagnostics worker
                and waits on the motion lane, so a worker waiting for it can be
                waiting on itself; ``start_startup_motion`` is the form a
                worker uses. Still a ``RuntimeError``. ``'wait_on_ui_thread'``,
                called on the UI thread, whose form is ``start_startup_motion``
                too. ``'wait_on_motion_monitor'``, called in a position or
                turret listener on the motion monitor's thread. Nothing was
                started.
            HardwareCommandRefusedError: ``'home_in_flight'`` or
                ``'scope_held'``, as
                ``start_startup_motion``; nothing was taken.
                ``'scope_disconnected'``, the scope shut down before or
                during the startup motion.
            SessionClosingError: ``'session_closing'``, as
                ``start_startup_motion``.
        """
        refuse_blocking_on_a_worker('startup_motion')
        refuse_waiting_on_this_thread('startup_motion')
        self.start_startup_motion(skip_motion=skip_motion).result()

    def _startup_motion_steps(self) -> None:
        """The startup motion's steps, run under its taking on the diagnostics worker."""
        # Wait for the home's result and honor it. Turret positioning is
        # an absolute move against the reference frame the home was
        # supposed to establish; running it after a failed home is the
        # secondary cascade users report -- a second error on top of the
        # home's own, for motion that could never have been correct.
        try:
            # The motion as a whole is a home's taking, and one stopped while
            # it waited makes no move: its home ends as a home stopped then
            # does, and what follows the motion still runs.
            self.scope.motion.refuse_home_stopped_before_it_began(HomeTarget.ALL)
            # The plain home: every session starts on slot 1 with Z at its
            # position after home, whatever the person's restore setting says; a scope
            # already homed at connect would otherwise have Z driven back up.
            self.scope.motion.home(HomeTarget.ALL, restore=False)
        except (HomingFailedError, HardwareCommandRefusedError) as e:
            # A refusal for the hardware's state (no board, the lid open, the
            # stage unpowered) is the scope's to report; any other is a defect.
            if (
                isinstance(e, HardwareCommandRefusedError)
                and e.reason not in HARDWARE_STATE_REASONS
            ):
                raise
            from _lumascope.modules.notification_center import notifications

            notifications.report_outcome(e, solicited=False, category='Motion')
            # The failure itself was logged once, at its own level, by the
            # report above; this line only records what was skipped.
            logger.info('startup turret positioning skipped: the stage reference is unknown')
            return
        from _lumascope.lib import memory_profile

        memory_profile.snapshot('post_homing')

        try:
            if self.scope.capabilities.has_turret:
                # Every session starts at position 1, the slot the firmware's
                # home leaves the turret on. After a real home this move is a
                # physical no-op.
                START_POSITION = 1
                self.scope.motion.move_turret(START_POSITION)

            # After the home, not instead of it: the simulator homes to the
            # floor exactly as the instrument does, and only then is placed
            # where its simulated sample is. A real scope is left alone here --
            # its operator does the focusing, and startup moving their stage
            # for them is not a convenience.
            self.scope.move_to_simulated_sample_plane()
        except MoveStoppedError as e:
            if e.reason != 'stopped':
                raise
            # STOP was pressed while the motion ran, so its later legs drive
            # nothing: the person asked for the stage to stop, and it has.
            logger.info(f'startup motion ended by STOP ({e.axis} {e.reason})')
