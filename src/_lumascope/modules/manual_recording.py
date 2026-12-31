# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Manual video recording: the controller between callers and the engine.

Drives ``VideoRecordingEngine`` for manual recordings (the GUI Record
button today, REST/SDK callers tomorrow). The controller owns everything
caller-shaped the engine deliberately does not: reading settings into
the immutable ``RecordingConfig`` snapshot, building the per-leg write
edge (TIFF-per-frame or VFR MP4), registering the camera frame listener,
the rolling disk-floor stop, the duration backstop, and the
post-drain finish (MP4 close, optional hyperstack, drop notification).

GUI-agnostic by construction: no toolkit imports; the caller polls status
properties for titles/buttons, and dispatches its own cleanup from the
recording's ``Operation``.

Timing axis: the engine receives host-epoch seconds. When the camera
reports hardware timestamp ticks and a tick frequency, per-frame times
are the camera's own clock rebased onto the host epoch at the first
frame -- camera-grade intervals on the host axis, which cadence
selection and the VFR pts both need. Without usable ticks the host
arrival time is used and the manifest's timestamp grade reports it.
"""

import concurrent.futures
import functools
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from _lumascope.drivers import host_clock
from _lumascope.drivers.camera import Frame
import _lumascope.modules.image_utils as image_utils
import _lumascope.modules.channel_record as channel_record
import _lumascope.modules.wall_time as wall_time
import _lumascope.modules.path_utils as path_utils
from _lumascope.lvp_logger import logger, version as lvp_version
from _lumascope.modules.activity_claim import ControlSession, guarded_write
from _lumascope.modules.common_utils import DiskCheckInterval, recording_write_mb, room_to_start
from _lumascope.modules.coord_transformations import PlateLocation
from _lumascope.modules.labware import Labware
from _lumascope.modules.axes import StageAxis
from _lumascope.modules.config_helpers import (
    get_image_capture_config_from_settings,
    get_manual_video_max_duration,
)
from _lumascope.modules.exceptions import (
    POST_PROCESSING_RUNNING_MESSAGE,
    FramesLostIn,
    HyperstackNotBuiltError,
    InputFramesUnusableError,
    RecordingDetailsNotSavedError,
    RecordingFinalizeError,
    RecordingFramesUnstampedError,
    RecordingPositionNotRecordedNotice,
    RecordingRefusedError,
    RecordingSavedLateNotice,
    RecordingStoppedError,
    VideoFramesDroppedError,
    VideoNotFinishedError,
    VideoWriterFailedError,
)
from _lumascope.lib.lumascope_error import system_words
from _lumascope.modules.lumascope_api.frame_record import (
    ClockMapping,
    TimestampSource,
    arrival_time,
    camera_frame_time,
)
from _lumascope.modules.lumascope_api.illumination import lit_other_than
from _lumascope.modules.notification_center import notifications
from _lumascope.modules.operation import Operation
from _lumascope.modules.recording_frames import (
    MANUAL_HYPERSTACK_FILENAME,
    FrameDepth,
    RecordingCamera,
    arrival,
    manual_frame_filename_template,
    fit_to_recording,
    filename_time,
    recording_camera,
    write_frame,
)
from _lumascope.modules.image_save import RECORDED_FRAME_WRITERS
from _lumascope.modules.image_mode import RecordingFormat
from _lumascope.modules.recording_manifest import gather_host_provenance
from _lumascope.modules.video_cadence import StallWatch, effective_recording_fps, stall_threshold_s
from _lumascope.modules.video_recording import (
    RecordingEndReason,
    RecordingFinished,
    PreRollEnd,
    RecordingConfig,
    VideoRecordingEngine,
    wait_for_changes_in_force,
)
from _lumascope.modules.scheduler import Scheduler
from _lumascope.modules.video_writer import VideoWriter
from _lumascope.modules.api_surface import Admission, api
from _lumascope.modules.caller import current_caller

if TYPE_CHECKING:
    from _lumascope.modules.post_processing_api import PostProcessingAPI

# The channel LumaViewPro comes up on. A recording that can name no other
# channel was taken on this one, so identity always has a real value and
# nothing downstream has to represent a channel-less recording.

# Health-check cadence while a recording is live. Matches the cadence the
# GUI historically polled at; the check is three reads, so ten a second
# is cheap and catches the duration backstop or a dead feed within a tenth of a
# second.
HEALTH_CHECK_INTERVAL_S = 0.1


def sweep_recording_scratch(live_folder: str) -> None:
    """Delete a leftover pre-engine recording scratch file at startup.

    Earlier releases recorded through a multi-GB ``recording_temp.dat``
    memmap in the user's live folder; a crash mid-recording stranded it
    there (headerless raw -- nothing recoverable exists). The engine
    writes final artifacts directly, so any such file is pure litter:
    delete it with one INFO line carrying its size. Only the current
    live folder is swept; an orphan in a previously-used folder is
    unreachable and stays. A live folder that is not there (an unplugged
    drive), or that the system will not let us look at, holds no scratch
    this can reach, and the settings' preparation has warned about it once,
    so it is passed over in silence: the sweep runs in every host's
    bring-up, which a raise here would stop.
    """
    folder = Path(live_folder)
    if path_utils.what_is_at(folder) is not path_utils.At.FOLDER:
        return
    path = folder / 'recording_temp.dat'
    try:
        size_mb = path.stat().st_size / (1024 * 1024)
    except FileNotFoundError:
        return
    except OSError as e:
        logger.warning(f'[ManualRecord] Could not stat leftover scratch {path}: {e}')
        return
    try:
        path.unlink()
        logger.info(f'[ManualRecord] Deleted leftover recording scratch {path} ({size_mb:.0f} MB)')
    except OSError as e:
        logger.warning(f'[ManualRecord] Could not delete leftover scratch {path}: {e}')


# A controller member that gives up a recording's pending frames, admitted
# and counted by the session's claim (``guarded_write``).
_guarded_write = guarded_write(lambda controller: controller._claim)


class ManualRecordingController:
    """The manual recording: start it, stop it, and read whether it is taking frames and for how long; one at a time."""

    def __init__(
        self,
        *,
        scope: Any,
        settings_snapshot: Callable[[], dict],
        shown_channel: Callable[[], str],
        channel_colors: Callable[[], channel_record.ChannelColors],
        activity_claim: Any,
        scheduler: Scheduler,
        post_processing: 'PostProcessingAPI',
        on_saved: Callable[[Path], None],
        clock: Callable[[], float] = time.time,
        steady_clock: Callable[[], int] = host_clock.steady_ns,
        elapsed_clock: Callable[[], float] = time.monotonic,
    ):
        """The controller the session builds, over its scope and its parts.

        Args:
            scope: The Lumascope instance (frame listener, camera identity,
                exposure, stage position).
            settings_snapshot: Returns a private copy of the session's settings;
                called once per ``start``, after its refusals, and the recording's
                own settings (rate, duration, format, folder, overlay) are read
                from that one copy, so a change made while it starts applies to
                the next recording, not part of this one. The objective and the
                plate are read once the recording holds the scope, which refuses
                a change to either.
            shown_channel: Reads the session's shown channel, once, at
                ``start``, once the recording holds the scope: it names the
                recording.
            channel_colors: Reads every channel's color, from the Session's one
                read of it, once, at ``start``.
            activity_claim: The session's compare-and-claim handle; passed
                through to the engine so a recording and a protocol run are
                mutually exclusive.
            scheduler: The session's scheduler; the controller arms its own
                periodic health check on it at ``start`` and disarms at
                finish. Required: a controller that can start a recording
                but has no armed health bound is the trap this parameter
                exists to make unconstructible.
            post_processing: The session's builds; a recording's stack is
                built through it.
            on_saved: Told the recording's folder when its saving has ended
                with a frame written, before the recording's operation settles.
            clock: Wall-time source (seconds) for what is measured against
                frame timestamps: the engine's cadence, and its start on a
                camera without a clock mapping. Tests drive it.
            steady_clock: The host's steady clock (nanoseconds) the engine
                reads its start on through the recording's clock mapping.
                Tests drive it.
            elapsed_clock: Elapsed-time source (seconds) for the recording's
                bounds: its elapsed time, the duration backstop, the stall watch and
                the disk probe's interval. Monotonic, because wall time steps
                (an NTP correction, a host resume) and a step would end a good
                recording early or let one run past its backstop. Tests drive it.
        """
        self._post_processing = post_processing
        self._on_saved = on_saved
        self._scope = scope
        self._settings_snapshot = settings_snapshot
        self._shown_channel = shown_channel
        self._channel_colors = channel_colors
        self._claim = activity_claim
        self._scheduler = scheduler
        self._clock = clock
        self._steady_clock = steady_clock
        self._elapsed_clock = elapsed_clock
        self._engine: VideoRecordingEngine | None = None
        self._config: RecordingConfig | None = None
        # The active (or last) recording's own state, which its writer lanes
        # are handed: a lane still inside a write after a discard writes into
        # its recording, never into a next one started meanwhile.
        self._recording: _Recording | None = None
        self._start_ts: float | None = None
        self._stall_watch: StallWatch | None = None
        self._effective_fps: float | None = None
        # The camera's clock as the recording took it at start; None on a
        # camera without a latch, whose frames state their arrival.
        self._mapping: ClockMapping | None = None
        # Frames the camera delivered to this recording, stamped or not: the
        # stall watch's count, since a camera sending frames without their
        # timestamps is delivering, not stalled.
        self._frames_delivered = 0
        self._operation: Operation | None = None
        self._finish_thread: threading.Thread | None = None
        # Whether a recording's finish has yet to end. Its own store, not the
        # finish thread's liveness: the thread announces its end as its last
        # step, while still alive, and a listener told of that end must read
        # it as ended.
        self._finishing = False
        self._health_handle: object | None = None
        # Guards the per-recording state slots published by start():
        # the health check reads them from the scheduler's timer thread,
        # and a check racing a start could otherwise pair the new
        # engine with the previous recording's start timestamp.
        self._state_lock = threading.Lock()
        # Why the most recent recording ended when its engine was dropped:
        # only a start unwound after its commit drops it. Every other end
        # is the engine's own reason.
        self._failed_start_reason: RecordingEndReason | None = None

    # ------------------------------------------------------------------
    # Status surface (GUI polls these; all None-safe)
    # ------------------------------------------------------------------

    @api
    @property
    def is_recording(self) -> bool:
        """True from ``start`` until the recording stops taking frames.

        It stops at ``stop``, or at an end ``RecordingFinished.end_reason``
        names, such as the duration limit (``video.max_duration_s``), the disk
        running short, a lost or stalled camera, a failed write.

        Raises:
            Nothing.
        """
        return self._engine is not None and self._engine.is_recording

    @property
    def is_draining(self) -> bool:
        """True from the recording's start until every frame it took is written, while it records as well.

        It does not tell recording from saving: ``is_recording`` does, so
        a recording is saving while this is True and ``is_recording`` is
        False. A discard (``ScopeSession.discard_pending_video``) ends it at
        once.

        Raises:
            Nothing.
        """
        return self._engine is not None and self._engine.is_draining

    @property
    def pending_writes(self) -> int:
        """Frames taken but not yet on disk.

        Raises:
            Nothing.
        """
        return self._engine.pending_writes if self._engine is not None else 0

    @property
    def is_busy(self) -> bool:
        """True until the recording, its drain, AND the finish complete.

        The app-close gate reads this: the recording is not safely over
        until the post-drain finish (MP4 close, hyperstack) has run.

        Raises:
            Nothing.
        """
        return self.is_recording or self.is_draining or self._finishing

    @api
    @property
    def elapsed_s(self) -> float:
        """Seconds since the recording started, while it takes frames; 0.0 otherwise, while it saves included.

        Raises:
            Nothing.
        """
        if self._start_ts is None or not self.is_recording:
            return 0.0
        return self._elapsed_clock() - self._start_ts

    @property
    def recording_dir(self) -> Path | None:
        """The active (or last) recording's output folder.

        Raises:
            Nothing.
        """
        recording = self._recording
        return recording.plan.save_folder if recording is not None else None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @api(stop='Operation.stop', admitted_by=(Admission.LANE_CALL, Admission.LANE_OVERRIDE))
    def start(self) -> 'Operation[RecordingFinished]':
        """Start a recording of the shown channel into the live folder; returns its operation.

        Reads ``video.max_fps``, ``video.max_duration_s``,
        ``video.timestamp_overlay``, ``video_recording_format``, the live
        folder, and the image mode and live image format a still takes, as
        it starts. The
        channel is the shown channel (``session.show_channel``), read once
        the recording holds the scope, when no light can change and the
        shown channel cannot move; a start that would make the name false is
        refused. The frames are rendered in false color when that channel's stored
        ``false_color`` is on, gray when it is off.

        Returns:
            The recording's ``Operation``: done once its frames, MP4 close and
            any hyperstack build are over and a new recording may start, with
            its ``RecordingFinished``: why it ended, and how long saving
            ran on after the recording ended. Its ``stop()`` stops this
            recording as ``stop`` does, and does nothing once it has stopped,
            so it never stops a recording started later.

        Raises:
            RecordingRefusedError: The start cannot proceed, and nothing is
                committed: ``'recording_active'``, a previous recording is
                still recording, draining or finishing;
                ``'scope_held'``, another exclusive activity
                is running; ``'post_processing_running'``, a build is on
                the post-processing lane; ``'falsifying_change_in_flight'``, a
                turret, frame or light change is under way;
                ``'other_led_lit'``, an LED other than the shown channel's is
                lit; ``'camera_holds_another_channel'``, the camera holds
                another channel's settings than the shown one's;
                ``'changes_not_in_force'``, a change the scope
                recorded did not come into force within a capture's limit,
                whether the feed is dead or the change never settles;
                ``'capture_location_unusable'``, the save
                location cannot be used; ``'names_exhausted'``, the recording's
                name and every numbered variant are taken there;
                ``'disk_space_insufficient'``, free disk at the save location
                is below what a start needs.
            HardwareCommandRefusedError: ``'not_connected'``, naming the
                camera, with none connected; ``'scope_disconnected'`` after
                the scope's shutdown. Nothing is committed.
            ControlSessionRefusedError: ``'control_session_held'``, someone
                else holds the control session. Nothing is committed.
            ObjectiveUnknownError: No one can say which objective is in the
                light path, so the recording's frames would carry no scale.
                On a turret scope ``'slot_unknown'``, ``'slot_unassigned'``
                or ``'slot_objective_not_in_catalog'``: the slot in the light path is not
                known, has no objective, or has one the catalog lacks.
                Without a turret ``'objective_not_confirmed'``: no objective has been
                confirmed. Nothing is committed.
            CameraReadFailedError: The camera did not answer the read of its
                frame size, or the latch of its clock the recording maps
                every frame through. Nothing is committed.
        """
        # Exclusivity has to span the finish, not just the drain. The
        # engine frees its claim before the finish thread stops reading
        # this controller's per-recording state, so a second start landing
        # in that gap rebinds every slot underneath a recording that is
        # still closing its encoder and building its hyperstack. Must stay
        # the FIRST statement.
        #
        # Shares the engine's reason code, whose message says "stop it"
        # while this one says "wait". Considered a distinct code; rejected
        # because nothing dispatches on .reason. Revisit if an L2 caller
        # ever branches on it.
        if self.is_busy:
            raise RecordingRefusedError(
                reason='recording_active',
                message=(
                    'A recording is still finishing. Please wait for it to complete, then record '
                    'again.'
                ),
            )
        if self._post_processing.has_work():
            raise RecordingRefusedError(
                reason='post_processing_running', message=POST_PROCESSING_RUNNING_MESSAGE
            )

        settings = self._settings_snapshot()
        scope = self._scope

        scope.camera.refuse_camera_not_connected('start')

        video_settings = settings['video']
        max_fps = video_settings['max_fps']
        # Manual recording asks for no rate of its own: it records every
        # frame the camera delivers, limited only by the user's setting
        # when one is set.
        effective_fps = effective_recording_fps(max_fps)

        duration_s = get_manual_video_max_duration(settings)
        recording_format = RecordingFormat(settings['video_recording_format'])
        capture_config = get_image_capture_config_from_settings(settings)
        camera = scope.capabilities

        start_dt = wall_time.now()
        start_time_str = start_dt.strftime('%Y-%m-%d_%H.%M.%S')
        if recording_format.writes_frames:
            save_folder = Path(settings['live_folder']) / 'Manual' / f'Video_{start_time_str}'
        else:
            save_folder = Path(settings['live_folder']) / 'Manual'

        # The live folder is there before its free space means anything: a
        # disk probe on a missing folder raises instead of refusing.
        try:
            live_folder = path_utils.require_capture_location(settings['live_folder'])
        except path_utils.CaptureLocationError as exc:
            raise RecordingRefusedError(
                reason='capture_location_unusable',
                message=str(exc),
            ) from exc

        # A manual recording runs until it is stopped, so what it will write
        # is not known: the start asks the room its frames keep from their
        # first check, and the rolling check in the write edge carries the
        # guarantee through the recording.
        # Probed on the live folder -- the save subfolders may not exist yet.
        no_room = room_to_start(live_folder, 'a recording', will_write_mb=recording_write_mb())
        if no_room is not None:
            raise RecordingRefusedError(reason=no_room.reason, message=no_room.message)

        if recording_format.writes_frames:
            # Reserve the per-recording folder here: after the last refusal
            # that can still turn this press away, and before RecordingConfig
            # freezes output_dir, so the config carries the name actually
            # taken. Two presses inside one second derive the same name, and
            # joining the first folder mixes both recordings' frames under one
            # manifest with indices that restart.
            try:
                # Create the Manual/ level -- LVP's own subfolder, absent until
                # the first recording -- but NOT its parents: if the configured
                # live folder itself is gone, that is an unplugged drive or a
                # stale path, and the allocator refuses rather than building a
                # fresh tree on whatever is mounted there.
                save_folder.parent.mkdir(exist_ok=True)
                save_folder = path_utils.allocate_directory(save_folder)
            except OSError as exc:
                raise RecordingRefusedError(
                    reason='capture_location_unusable',
                    message=(
                        f'{save_folder.parent.parent} is not an accessible save '
                        'location. Please check that it exists and any external drive '
                        'is connected, then try again.'
                    ),
                ) from exc
            except path_utils.CaptureLocationError as exc:
                # The location's own reason, kept: every numbered name taken
                # is a different fact from a location that is not there.
                raise RecordingRefusedError(reason=exc.reason, message=str(exc)) from exc

        manifest_extra = {
            # As a separate RENDERING fact from the channel the frames are
            # of, whether they were shown in false colour: the video builder
            # colours a rebuild only when it was on, so frames the user
            # deliberately saved gray stay gray, in the colour of the day.
            # It is the channel's own stored choice, set with the channel once
            # the recording holds the scope.
            'camera': {
                'model': camera.camera_model,
                'serial': camera.camera_serial_number,
                'timestamp_tick_hz': camera.camera_timestamp_tick_hz,
            },
            'provenance': {
                'host': gather_host_provenance(),
                'software': {'lvp_version': lvp_version},
            },
        }
        hyperstack = recording_format.builds_stack
        # What the file will claim of the scope -- its frame size, its
        # objective, its plate and the camera's facts -- is read by the engine
        # once it holds the claim: a turret or frame change can neither start
        # then nor still be running, so the file cannot claim the scope as it
        # was an instant before one.
        claimed = {}

        def _make_config() -> tuple[RecordingConfig, ClockMapping | None]:
            claimed['channel'] = channel = self._shown_channel()
            _refuse_a_name_that_would_be_false(scope, channel)
            manifest_extra['channel'] = channel
            # A channel that offers no False Color (transmitted light) carries none.
            false_color = 'false_color' in settings[channel] and settings[channel]['false_color']
            claimed['false_color'] = manifest_extra['false_color'] = false_color
            # The size the file is made at: held, else read, so an unknown one is
            # asked for (CameraReadFailedError when the camera does not answer).
            frame_size = scope.camera.frame_size or scope.camera.read_frame_size()
            claimed['frame_size'] = frame_size
            # The objective cannot change while a recording runs; an unknown
            # one refuses the start, as it refuses a capture: a file with no
            # objective would carry no scale while the scope went on with one
            # the person had not confirmed.
            claimed['objective'], _ = scope.runtime_state.resolve_current_objective()
            claimed['labware'] = (
                scope.runtime_state.get_labware() if recording_format.writes_frames else None
            )
            claimed['to_plate'] = (
                scope.runtime_state.plate_transform() if recording_format.writes_frames else None
            )
            claimed['camera'] = recording_camera(scope) if recording_format.writes_frames else None
            # A loop a run of stills has locked runs again first, so its
            # settle is among the changes waited for.
            scope.camera.run_auto_gain_for_a_recording()
            # A change made just before Record (a gain, an exposure, a move)
            # comes into force first, as it would for a capture, and within
            # a capture's limit: a dead feed or a change that never comes
            # into force refuses the start, with nothing committed. No stop
            # can reach it, since the start has not returned its operation.
            # On READY the wait latches the camera's clock, last before the
            # engine's start: every frame's time and the recording's start are
            # read through this one mapping, so a frame that started before
            # the recording did falls before its start and is not kept. A
            # failed latch fails the start.
            ended, mapping = wait_for_changes_in_force(
                scope.imaging,
                clock=self._elapsed_clock,
                limit_s=scope.imaging.changes_in_force_limit_s(),
            )
            if ended != PreRollEnd.READY:
                raise RecordingRefusedError(
                    reason='changes_not_in_force',
                    message=(
                        'A change to the camera, the light or the stage did not take '
                        'effect in time, so the recording was not started. Please check the '
                        'live view, then record again.'
                    ),
                )
            claimed['mapping'] = mapping
            claimed['config'] = RecordingConfig(
                fps=effective_fps,
                duration_s=duration_s,
                width=frame_size.width,
                height=frame_size.height,
                bit_depth=capture_config.capture_depth,
                output_dir=save_folder,
                filename_template=manual_frame_filename_template(capture_config.output_format_live),
                timestamp_overlay=video_settings['timestamp_overlay'],
                timestamp_source=(
                    TimestampSource.CAMERA_FRAME_START
                    if mapping is not None
                    else TimestampSource.HOST_ARRIVAL
                ),
                manifest_extra=manifest_extra,
                # The MP4 leg's artifacts share the flat Manual folder, so its
                # manifest is named after the video the writer actually wrote --
                # the writer renames itself on collision, so two recordings
                # inside one second write two videos, and a manifest named from
                # the start timestamp would describe whichever one it did not
                # measure. The frames leg owns a per-recording folder and keeps
                # the default name.
                manifest_filename=(
                    'recording_manifest.json' if recording_format.writes_frames else None
                ),
            )
            _publish_and_listen()
            return claimed['config'], mapping

        def _publish_and_listen() -> None:
            # Everything a frame needs is in place, then the camera is heard,
            # then the engine reads the recording's start: a frame delivered
            # between the start and the listening would be lost uncounted.
            # The engine takes none until it has started.
            config = claimed['config']
            recording.plan = plan = _RecordingPlan(
                recording_format=recording_format,
                save_folder=save_folder,
                channel=claimed['channel'],
                false_color_on=claimed['false_color'],
                channel_colors=self._channel_colors(),
                save_encoding=capture_config.save_encoding,
                camera=claimed['camera'],
                objective_id=claimed['objective'],
                labware=claimed['labware'],
                to_plate=claimed['to_plate'],
            )
            if not recording_format.writes_frames:
                save_folder.mkdir(exist_ok=True, parents=True)
                recording.writer = VideoWriter(
                    output_path=save_folder / f'Video_{start_time_str}.mp4',
                    fps=effective_fps,
                    width=claimed['frame_size'].width,
                    height=claimed['frame_size'].height,
                    # Rendering: grey keeps the encoder gray, which is what a
                    # recording with the channel's false colour off must produce.
                    color=channel_record.shown_color(
                        plan.channel, plan.false_color_on, plan.channel_colors
                    ),
                    include_timestamp_overlay=config.timestamp_overlay,
                    vfr=True,
                )
            recording.hyperstack_rows = [] if hyperstack else None
            with self._state_lock:
                self._config = config
                self._recording = recording
                self._start_ts = self._elapsed_clock()
                self._effective_fps = effective_fps
                self._stall_watch = StallWatch(self._stall_threshold_now(effective_fps))
                self._mapping = claimed['mapping']
                self._frames_delivered = 0
                self._operation = operation
                self._failed_start_reason = None
            scope.imaging.add_frame_listener(self._on_camera_frame, name='manual_recording')

        recording = _Recording(disk_check=DiskCheckInterval(self._elapsed_clock))
        engine = VideoRecordingEngine(
            write_frame=functools.partial(self._write_frame, recording),
            writers=RECORDED_FRAME_WRITERS if recording_format.writes_frames else 1,
            on_write_refused=self._stop_for_refused_write,
            claim=self._claim,
            clock=self._clock,
            steady_clock=self._steady_clock,
        )
        recording.engine = engine
        # The frames leg's folder, reserved above; a start that fails from
        # here on leaves it holding nothing.
        frames_folder = save_folder if recording_format.writes_frames else None

        # Its stop is this recording's own engine's, never the controller's
        # current one: a late stop reaches an engine already closed, which
        # keeps the reason it closed with. The frame listener stays until
        # the finish removes it; it offers nothing to a closed engine.
        operation = Operation(stop=lambda: engine.stop(RecordingEndReason.STOPPED))

        # Engine start is the commit point: it acquires the claim or
        # raises. The rest of the controller's state is assigned from inside
        # it, once the claim is held and nothing is left to refuse the start
        # (_make_config). The engine itself is stored first: it announces the
        # recording live from inside start, and a listener told of that
        # edge reads is_recording through this controller. A start refused
        # before then puts back the engine that was there.
        with self._state_lock:
            previous_engine, self._engine = self._engine, engine
        try:
            engine.start(_make_config)
        except BaseException:
            if 'config' in claimed:
                self._unwind_failed_start(recording, frames_folder)
            else:
                with self._state_lock:
                    self._engine = previous_engine
                _discard_if_empty(frames_folder)
            raise
        try:
            if recording_format.writes_frames:
                _say_what_the_frames_cannot_record(scope, claimed['to_plate'])
            self._finish_thread = threading.Thread(
                target=self._finish_after_drain, name='ManualRecordingFinish', daemon=True
            )
            self._finishing = True
            self._finish_thread.start()
            # Armed last, after every state slot above is published: a
            # check firing between engine.start and the publish would
            # read the previous recording's start timestamp against the
            # new engine and stop the fresh recording as expired.
            self._disarm_health_check()
            self._health_handle = self._scheduler.schedule_interval(
                self._health_check, HEALTH_CHECK_INTERVAL_S
            )
        except BaseException:
            # Past the commit point the engine holds the claim, and this is
            # the only frame holding the writer -- the engine is handed a
            # write_frame callable and can never close it.
            self._unwind_failed_start(recording, frames_folder)
            raise
        rate = (
            'every delivered frame' if effective_fps is None else f'{effective_fps:.2f} fps limit'
        )
        logger.info(
            f'[ManualRecord] Recording started: {rate}, '
            f'max {duration_s:.0f} s, {recording_format} '
            f'-> {save_folder}'
        )
        return operation

    def _unwind_failed_start(self, recording: '_Recording', frames_folder: Path | None) -> None:
        """Undo a start that raised after the recording took the scope.

        Order matters: stop delivering frames, then end the recording so
        the writer lanes drain and free the claim, and only then dispose
        the artifact -- disposing first would leave the lane writing into
        a closed encoder and count those frames as saved.
        """
        # Idempotent no-op when the failure preceded the arming.
        self._disarm_health_check()
        self._failed_start_reason = RecordingEndReason.START_FAILED
        # A failure before the listener was added makes this a no-op.
        self._scope.imaging.remove_frame_listener(self._on_camera_frame)

        # Deliberately does not wait for the drain: the lane only has to pop
        # a sentinel to exit and free the claim, and blocking here would run
        # on the single-worker camera executor, so a wedged writer would take
        # the executor down with it rather than just this recording.
        try:
            recording.engine.stop(RecordingEndReason.START_FAILED)
        except Exception:
            logger.exception('[ManualRecord] engine did not end cleanly during start unwind')

        writer = recording.writer
        if writer is not None:
            try:
                writer.close()
                if writer.frame_count == 0:
                    # A start that never completed leaves an empty container
                    # behind; the next recording's collision resolver would
                    # otherwise rename around a file holding no frames.
                    writer.output_path.unlink(missing_ok=True)
            except Exception:
                logger.exception('[ManualRecord] writer disposal failed during start unwind')
        _discard_if_empty(frames_folder)

        self._engine = None
        # A finish already started reads the recording's encoder; it was
        # closed above, and is not closed twice.
        recording.writer = None
        self._finish_thread = None
        self._finishing = False

    @api(is_stop=True)
    def stop(self) -> None:
        """Stop taking frames; frames already taken are still written.

        The operation ``start`` returned is done once the file is finished.
        Its ``RecordingFinished.end_reason`` is ``STOPPED``; a recording
        that ends on its own names its own end.

        Raises:
            Nothing.
        """
        self._end(RecordingEndReason.STOPPED)

    def stop_the_recording_taken_for(self, session: ControlSession) -> None:
        """Stop the recording when it was taken for *session*; nothing otherwise.

        For the session ending a control session. A recording that has
        ended since, and the next one -- the operator's, admitted once the
        session ended -- are not it. Ends as ``stop`` does, ``STOPPED``.
        """
        self._end(RecordingEndReason.STOPPED, session)

    def _end(self, reason: RecordingEndReason, taken_for: ControlSession | None = None) -> None:
        """Close selection as *reason*, the manifest's ``end_reason``; with *taken_for*, only that session's recording."""
        engine = self._engine
        if engine is None or not engine.stop(reason, taken_for=taken_for):
            return
        logger.info(f'[ManualRecord] stopped by {current_caller().words} ({reason})')
        # After the stop: a closed engine takes no frame, so a frame that
        # lands between the two is dropped, as one after the removal is.
        self._scope.imaging.remove_frame_listener(self._on_camera_frame)

    @property
    def end_reason(self) -> RecordingEndReason | None:
        """Why the most recent recording ended, or None before any has.

        The manifest's ``end_reason``, read from the recording's engine as soon
        as its selection closes, so a caller watching is_recording flip
        False can tell a camera death from a user stop while the frames
        still drain. The first close names it: a later stop does not
        rewrite it.

        Raises:
            Nothing.
        """
        engine = self._engine
        if engine is not None and not engine.is_recording:
            return engine.end_reason
        return self._failed_start_reason

    def _health_check(self) -> None:
        """Watch the recording's health; armed by the controller itself.

        Owns the duration backstop and both camera-death checks. The engine
        ends a recording at its duration on its frames' clock; the backstop
        ends, on the steady clock, one whose frames never reach that end (a
        feed of unstamped frames, a wall clock that stepped back under a
        camera without a latch), one stall bound past the duration, so it
        never races a last frame on its way. The checks: the disconnect
        latch, and the stall watch
        for a feed that dies without an event -- delivery stops while
        the camera still reads active. start() schedules this on the
        session's scheduler and the post-drain finish disarms it, so
        every host -- GUI or headless -- carries the same bounds. The
        state snapshot is taken under the lock, which is released
        before any stop or notification runs.
        """
        with self._state_lock:
            engine = self._engine
            config = self._config
            start_ts = self._start_ts
            stall_watch = self._stall_watch
            effective_fps = self._effective_fps
        if engine is None or not engine.is_recording or start_ts is None or config is None:
            return
        # Exposure and gain stay open during a recording, so the interval
        # between frames can grow after start: the bound follows it.
        stall_bound_s = self._stall_threshold_now(effective_fps)
        if self._elapsed_clock() - start_ts >= config.duration_s + stall_bound_s:
            self._end(RecordingEndReason.DURATION_ELAPSED)
            return
        if not self._scope.camera.active:
            self._stop_for_camera_loss(reason=RecordingEndReason.CAMERA_DISCONNECTED)
            return
        if stall_watch is None:
            return
        stall_watch.raise_threshold(stall_bound_s)
        if stall_watch.stalled(self._frames_delivered, self._elapsed_clock()):
            self._stop_for_camera_loss(reason=RecordingEndReason.CAMERA_STALLED)

    def _stall_threshold_now(self, effective_fps: float | None) -> float:
        """The feed-death bound for the longest exposure the camera may be using now.

        A camera whose exposure is unknown is bounded by its sensor's
        maximum (``longest_exposure_ms``), and one whose range is unknown
        too by the floor ``stall_threshold_s`` keeps.
        """
        exposure_ms = self._scope.camera.longest_exposure_ms or 0.0
        return stall_threshold_s(effective_fps, exposure_ms / 1000.0)

    def _disarm_health_check(self) -> None:
        handle = self._health_handle
        self._health_handle = None
        if handle is not None:
            self._scheduler.unschedule(handle)

    def _stop_for_camera_loss(self, reason: RecordingEndReason) -> None:
        # The person reads one sentence for both reasons; the log keeps which.
        logger.info(f'[ManualRecord] Camera feed lost mid-recording ({reason})')
        self._end(reason)
        stopped = RecordingStoppedError(
            reason, recording_format=self._recording.plan.recording_format
        )
        notifications.report_outcome(
            stopped, solicited=False, category='Recording', once_per_run=True
        )

    @_guarded_write
    def discard_pending(self) -> None:
        """Drop the unwritten backlog loudly (the app-close discard path).

        Raises:
            Nothing.
        """
        if self._engine is not None:
            self._engine.discard_pending()

    # ------------------------------------------------------------------
    # Camera-thread ingest
    # ------------------------------------------------------------------

    def _on_camera_frame(self, frame: Frame) -> None:
        """SDK-thread listener: give the frame its time, offer it to the engine.

        Its time is its start on the camera's clock through the recording's
        mapping, or its arrival on a camera without a latch. A frame that
        came without its tick in a recording whose times are the camera's is
        not offered: it is counted (``note_unstamped``) and reported at the
        finish.

        The frame's facts -- where it was, what lit it -- are read HERE,
        when the frame arrives, and ride the queue with it: the write runs
        later, behind the backlog, and a read then would put a stage move
        or an LED change on the wrong frames. Only a
        frames recording writes a per-frame file, so only it pays.
        """
        engine = self._engine
        if engine is None or not engine.is_recording:
            return
        self._frames_delivered += 1
        plan = self._recording.plan
        mapping = self._mapping
        frame_time = (
            camera_frame_time(frame, mapping) if mapping is not None else arrival_time(frame)
        )
        if frame_time is None:
            engine.note_unstamped(frame.chunks)
            return
        chunks = dict(frame.chunks) if frame.chunks is not None else None
        timestamp_s = frame_time.at.timestamp()
        facts = (
            arrival(
                self._scope,
                frame,
                frame_time=frame_time,
                channel_tiebreak=plan.channel,
                to_plate=plan.to_plate,
                camera=plan.camera,
            )
            if plan.recording_format.writes_frames
            else FrameDepth(frame.significant_bits, frame.white_bits)
        )
        engine.ingest_frame(frame.image, timestamp_s, chunks, fact=facts)

    # ------------------------------------------------------------------
    # Writer-lane edge
    # ------------------------------------------------------------------

    def _write_frame(
        self, recording, image, timestamp_s, frame_number, config, chunks, facts
    ) -> Path:
        """Write one kept frame of *recording* as its final artifact (runs on a lane)."""
        self._check_room_to_write(recording, config)

        image = fit_to_recording(image, config.width, config.height)

        if recording.plan.recording_format.writes_frames:
            return self._write_tiff_frame(recording, image, frame_number, config, facts)
        return self._write_mp4_frame(recording, image, timestamp_s, facts)

    def _write_tiff_frame(self, recording, image, frame_number, config, facts) -> Path:
        plan = recording.plan
        _fact, light, record = facts
        if config.bit_depth == 8 and image.dtype != np.uint8:
            image = image_utils.convert_to_8bit(
                image, record.frame_significant_bits, white_bits=record.frame_white_bits
            )

        file_loc = config.output_dir / config.filename_template.format(
            n=frame_number, ts=filename_time(facts)
        )
        write_frame(
            self._scope,
            image,
            file_loc,
            facts,
            frame_number=frame_number,
            objective_id=plan.objective_id,
            labware=plan.labware,
            fallback_focus=None,
            false_color_on=plan.false_color_on,
            channel_colors=plan.channel_colors,
            save_encoding=plan.save_encoding,
        )

        if recording.hyperstack_rows is not None:
            # 'Scan Count' is the T-axis ordinal per the execution-record
            # contract; within one recording the temporal ordinal IS the
            # frame number (this dataframe never mixes with scan-indexed
            # rows -- it feeds only the per-recording hyperstack build).
            # The row is THIS frame's fact, the same one its file carries:
            # the stage and the LEDs are open to other callers while a
            # manual recording runs, so a start-time snapshot would be a
            # claim about frames it never saw. Where the frame was taken is
            # not copied here: the build reads it from the frame's file.
            recording.hyperstack_rows.append(
                {
                    'Filepath': file_loc.name,
                    'Scan Count': frame_number,
                    # Channel identity: what was imaged. Independent of the
                    # false-color toggle, which governs display only, so it
                    # is recorded on every frame regardless of rendering.
                    'channel': light.channel,
                    'Z-Slice': 0,
                }
            )
        return file_loc

    def _write_mp4_frame(self, recording, image, timestamp_s, depth: FrameDepth) -> Path:
        writer = recording.writer
        writer.add_frame(
            image=image,
            timestamp=timestamp_s,
            significant_bits=depth.significant_bits,
            white_bits=depth.white_bits,
        )
        return writer.output_path

    def _check_room_to_write(self, recording, config) -> None:
        """Rolling floor probe; a breach stops selection, never the drain.

        Runs on the write lanes -- the threads consuming disk -- so the
        probe needs no scheduler and works headless. Of lanes reaching it
        together one probes, and at most one reports
        (``DiskCheckInterval``). Stopping selection yields an honest short
        delivery; frames already on disk stay.
        """
        no_room = recording.disk_check.room_to_write(config.output_dir, 'the recording')
        if no_room is not None and recording.engine.is_recording:
            self._stop_unasked(
                RecordingStoppedError(
                    'disk_space_critical', recording_format=recording.plan.recording_format
                ),
                RecordingEndReason.DISK_SPACE_CRITICAL,
            )

    def _stop_for_refused_write(self, refusal) -> None:
        """The engine's ``on_write_refused``: the save location stopped the recording.

        Told here, on the lane, and the recording ended, as the disk floor's
        stop is; the engine then drops what is queued behind it.
        """
        stopped = RecordingStoppedError(
            'write_failed',
            recording_format=self._recording.plan.recording_format,
            refusal=refusal,
        )
        stopped.__cause__ = refusal
        self._stop_unasked(stopped, RecordingEndReason.WRITE_FAILED)

    def _stop_unasked(self, stopped: RecordingStoppedError, reason: RecordingEndReason) -> None:
        """Tell a stop no one asked for, where it is met, and end the recording as *reason*."""
        notifications.report_outcome(
            stopped, solicited=False, category='Recording', once_per_run=True
        )
        self._end(reason)

    # ------------------------------------------------------------------
    # Post-drain finish (its own short-lived thread, one per recording)
    # ------------------------------------------------------------------

    def _finish_after_drain(self) -> None:
        """Wait out the drain, then finish the artifacts and report.

        Runs on the per-recording finish thread: the work here (MP4
        close, hyperstack build) is too heavy for a UI poll and must not
        occupy the shared FILE lane for the length of a drain tail.
        """
        engine = self._engine
        recording = self._recording
        operation = self._operation
        engine.wait_for_drain()
        # The recording is over on every path that gets here (the drain
        # completes only after selection closes); the health check has
        # nothing left to watch. Disarmed here rather than in stop()
        # because the dominant end -- the frame budget filling inside
        # the frame callback -- never goes through stop().
        self._disarm_health_check()
        self._scope.imaging.remove_frame_listener(self._on_camera_frame)

        result = None
        unfinished = None
        hyperstack = None
        try:
            # Close the encoder before reading measured truth. An unclosed
            # container is a corrupt file on disk, while the result is only a
            # report -- and result() raises when the engine never finished
            # finalizing, which is exactly when the close matters most.
            if recording.writer is not None:
                try:
                    recording.writer.close()
                except VideoNotFinishedError as not_finished:
                    # Kept, not raised: the measured truth is still read, so a
                    # writer that died is told as itself. The file stays where
                    # it is, the only copy of what was captured.
                    unfinished = not_finished

            result = engine.result()

            if recording.hyperstack_rows is not None:
                hyperstack = self._build_hyperstack(recording)
        except HyperstackNotBuiltError as not_built:
            # The builder's reason is the whole answer, in its own words:
            # "check the log" is no answer to a REST caller or to a user who
            # cannot read one. The frames are on disk as recorded.
            notifications.report_outcome(
                not_built, solicited=False, category='Recording', once_per_run=True
            )
        except Exception as failed:
            fault = RecordingFinalizeError(
                protocol_step=False, recording_format=recording.plan.recording_format
            )
            fault.__cause__ = failed
            notifications.report_outcome(
                fault, solicited=False, category='Recording', once_per_run=True
            )
        finally:
            # Reporting needs the measured truth; completing the recording
            # does not. Keeping them apart is what lets the operation end --
            # and the UI leave its recording state -- after a failed finish.
            # Every report here is the recording's one answer, told once
            # per recording, so the repeat window does not hold it back.
            # A close that failed is told even beside a stop the lane told:
            # that stop claimed nothing about an MP4, whose file this is.
            refused = result is not None and result.write_refused is not None
            if unfinished is not None:
                notifications.report_outcome(
                    unfinished, solicited=False, category='Recording', once_per_run=True
                )
            if result is not None:
                if result.writer_failure is not None:
                    died = VideoWriterFailedError(
                        protocol_step=False, recording_format=recording.plan.recording_format
                    )
                    died.__cause__ = result.writer_failure
                    notifications.report_outcome(
                        died, solicited=False, category='Recording', once_per_run=True
                    )
                if result.manifest_failure is not None:
                    unsaved = RecordingDetailsNotSavedError(result.manifest_failure, in_run=None)
                    unsaved.__cause__ = result.manifest_failure
                    notifications.report_outcome(
                        unsaved, solicited=False, category='Video Recording', once_per_run=True
                    )
                # Announce the artifact only once its existence is known.
                # A recording that captured nothing leaves NO file at all --
                # the mp4 muxer writes neither header nor trailer for an
                # empty stream -- so naming output_path here would print a
                # path that was never created. frames_written is the same
                # authority the row-recording branches use, rather than a
                # second opinion from a filesystem probe.
                if result.frames_written == 0:
                    logger.info(
                        '[ManualRecord] No video written: the recording captured 0 '
                        'frames, so no file was produced'
                    )
                elif recording.writer is not None and unfinished is None:
                    logger.info(f'[ManualRecord] Video written to {recording.writer.output_path}')
                if result.frames_written:
                    self._on_saved(recording.plan.save_folder)

                # Frames came and none had the camera's timestamp: the
                # recording saved none, and says why in its own words.
                if result.frames_selected == 0 and result.frames_unstamped > 0:
                    notifications.report_outcome(
                        RecordingFramesUnstampedError(result.frames_unstamped, protocol_step=False),
                        solicited=False,
                        category='Recording',
                        once_per_run=True,
                    )
                elif (
                    result.lost_frames()
                    and not result.aborted
                    and not refused
                    and unfinished is None
                ):
                    # An unfinished video's counts describe a file that may
                    # not open, and a stopped one's were told at its stop:
                    # each one's own report is the whole answer.
                    notifications.report_outcome(
                        VideoFramesDroppedError(
                            result.losses().failed_writes,
                            result.frames_selected,
                            frames_unstamped=result.frames_unstamped,
                            frames_skipped=result.frames_skipped,
                            frames_lost_at_camera=result.frames_lost_at_camera,
                            lost_in=FramesLostIn.MANUAL_RECORDING,
                        ),
                        solicited=False,
                        category='Recording',
                        once_per_run=True,
                    )
                save_wait_s = result.save_wait_to_tell()
                # The notice says every frame was kept, untrue of a file that
                # may not open.
                if save_wait_s is not None and unfinished is None:
                    notifications.report_outcome(
                        RecordingSavedLateNotice(
                            save_wait_s=save_wait_s,
                            as_frames=recording.writer is None,
                            protocol_run=False,
                        ),
                        solicited=False,
                        category='Recording',
                        once_per_run=True,
                    )
                logger.info(f'[ManualRecord] Finished: {result.summary()}')
            finished = RecordingFinished(
                end_reason=engine.end_reason,
                save_wait_s=None if result is None else result.save_wait_s,
                files=()
                if result is None
                else (
                    *result.files,
                    *(path for path in (result.manifest_path, hyperstack) if path is not None),
                ),
            )
            # Once it reads False a new recording may start and rebind every
            # per-recording slot this thread reads above. The claim was
            # released when the drain ended, so this end is no transition of
            # the claim's and is announced on its own. The operation is done
            # last, so whoever reads its result may start the next recording.
            self._finishing = False
            self._claim.announce()
            concurrent.futures.Future.set_result(operation, finished)

    def _build_hyperstack(self, recording) -> Path:
        """Build *recording*'s hyperstack from its frames; the file built."""
        plan = recording.plan
        # The lanes append as their writes finish, out of frame order.
        df = pd.DataFrame(sorted(recording.hyperstack_rows, key=lambda row: row['Scan Count']))
        output = plan.save_folder / MANUAL_HYPERSTACK_FILENAME
        try:
            result = self._post_processing.recording_hyperstack(
                df,
                plan.save_folder,
                output,
                save_encoding=plan.save_encoding,
                channel_colors=plan.channel_colors,
            )
        except InputFramesUnusableError as unusable:
            # Frames the stack cannot use are a hyperstack the recording did
            # not get, told under that heading in the builder's words.
            raise HyperstackNotBuiltError(
                str(unusable), _HYPERSTACK_REASON_OF[unusable.reason]
            ) from unusable
        except OSError as failed:
            # The disk refused the stack's file: a hyperstack the recording
            # did not get, in the system's words, not a fault of our own.
            raise HyperstackNotBuiltError(
                f'The hyperstack {output} could not be written ({system_words(failed)}). '
                'The recorded frames are on disk.',
                'hyperstack_not_written',
            ) from failed
        # The builder reports refusal in its return value rather than by
        # raising. Raise it as the typed fault so the finish handler tells
        # the user the builder's reason; announcing a hyperstack the builder
        # declined to write would name a file that does not exist.
        if not result['status']:
            raise HyperstackNotBuiltError(result['error'], 'builder_declined')
        logger.info(f'[ManualRecord] Hyperstack created at {output}')
        return output


# Each reason a recording's frames cannot be used, as the hyperstack fault's.
_HYPERSTACK_REASON_OF = {
    'image_unreadable': 'unreadable_input_frame',
    'mixed_pixel_types': 'mixed_input_pixel_types',
    'images_not_one_shape': 'input_frames_not_one_size',
}
if set(_HYPERSTACK_REASON_OF) != set(InputFramesUnusableError.titles):
    raise ImportError('every InputFramesUnusableError reason needs a hyperstack fault reason')


def _say_what_the_frames_cannot_record(scope, to_plate) -> None:
    """Tell the user, once at start, what a frames recording cannot yet record.

    Each frame records the position the scope knows when the frame
    arrives, so an axis unknown now is recorded from the moment it is
    known -- a home during the recording makes the later frames say where
    they were. The user still hears it once, in the axis's own name,
    because a file with no position for its first frames is a surprise
    without it. The turret is not part of the position. With no labware
    or stage offset selected there is no plate frame to state X and Y in,
    and no home will change that, so that is said too.
    """
    unknown = [ax for ax in StageAxis if ax in scope.motion.axes_without_position]
    if not unknown and to_plate is not None:
        return
    notifications.report_outcome(
        RecordingPositionNotRecordedNotice(unknown_axes=unknown, has_plate=to_plate is not None),
        solicited=False,
        category='Recording',
    )


def _refuse_a_name_that_would_be_false(scope, channel: str) -> None:
    """Refuse a recording named for ``channel`` that would be lit or set for another.

    Read once the recording holds the scope: from then on no LED can be lit
    that was not lit above 0 mA, and the shown channel cannot change, so what
    is read here holds for every frame. A recording is named for the shown channel, so another
    LED lit would image the frames in a channel they are not named for, and
    a camera holding another channel's settings would shoot them at settings
    that are not the named channel's. A camera that holds no channel whole
    (a raw camera write came after one) names no other channel.

    Raises:
        RecordingRefusedError: ``'other_led_lit'``, an LED other than
            ``channel``'s is lit; ``'camera_holds_another_channel'``, the camera
            holds another channel's settings.
    """
    others = lit_other_than(scope.illumination, channel)
    if others:
        raise RecordingRefusedError(
            reason='other_led_lit',
            message=(
                f'{", ".join(others)} is lit while {channel} is shown. Please turn it off, or '
                'show its channel, then record.'
            ),
        )
    held = scope.camera.get_held_channel()
    if held is not None and held != channel:
        raise RecordingRefusedError(
            reason='camera_holds_another_channel',
            message=(
                f"The camera is still on {held}'s settings. Please show {channel} again, "
                'then record.'
            ),
        )


def _discard_if_empty(frames_folder: Path | None) -> None:
    """Remove the frames leg's reserved folder after a start that failed.

    The folder is reserved before the engine's commit point, so a start
    that fails afterwards leaves an empty ``Video_<timestamp>`` folder in
    the user's Manual folder, reading as a recording that holds nothing --
    the mp4 leg already deletes its empty container for the same reason.
    Only an empty folder is removed: anything written into it is kept.
    """
    if frames_folder is None:
        return
    try:
        frames_folder.rmdir()
    except FileNotFoundError:
        return
    except OSError as e:
        logger.warning(f'[ManualRecord] kept {frames_folder} after a failed start: {e}')


@dataclass(eq=False)
class _Recording:
    """One recording's own state, made at its start and handed to its writer lanes.

    The controller outlives its recordings, and a lane can outlive its own:
    a discard finalizes a recording while a lane is still inside a write,
    and a next recording may start. Every write edge reads this recording's
    plan, encoder and hyperstack rows from here, never from the controller,
    so a late write lands in the recording it was taken for.
    """

    # The lanes' free-space check, its interval this recording's.
    disk_check: DiskCheckInterval
    plan: '_RecordingPlan | None' = None
    writer: VideoWriter | None = None
    # One row per frame written, for the hyperstack build; None when the
    # recording builds none. Lanes append concurrently, out of frame order;
    # the build orders the rows by frame number.
    hyperstack_rows: list | None = None
    engine: VideoRecordingEngine | None = None


@dataclass(frozen=True)
class _RecordingPlan:
    """Frozen caller-side snapshot the write edges read (leg, encoding,
    identity); the engine's RecordingConfig carries the engine-visible
    half of the same snapshot."""

    recording_format: RecordingFormat
    save_folder: Path
    # Resolved at start() and never None, so no write edge has to decide
    # what an unnamed channel means.
    channel: str
    false_color_on: bool
    # Every channel's colour as the recording began: each frame is coloured
    # as the channel that lit it, so one colour would not do.
    channel_colors: channel_record.ChannelColors
    save_encoding: str
    # The camera facts every frame shares, read at start(); None when the
    # recording saves no frame files.
    camera: RecordingCamera | None
    # Resolved once at start(), not per frame: the objective cannot change
    # mid-recording, and a per-frame resolve would let one stack hold frames
    # that disagree about their own scale.
    objective_id: str
    # The plate the frames' positions are stated on, read at start(); None
    # when the recording saves no frame files.
    labware: Labware | None
    # The plate transform bound at start(), so every frame is stated in the
    # frame of reference the recording began in; None when the recording
    # saves no frame files, and frames record no plate position.
    to_plate: Callable[[float, float], PlateLocation] | None
