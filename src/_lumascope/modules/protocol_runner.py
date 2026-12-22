# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""
GUI-independent protocol runner.

Provides a clean API for running protocols (scans, full protocols, autofocus)
without any Kivy/GUI dependencies. Used by the REST API and standalone scripts.
The LumaViewPro GUI continues to use ProtocolSettings for UI orchestration,
but both ultimately delegate to SequencedCaptureRunner.

Usage
-----
    from _lumascope.modules.scope_session import ScopeSession

    session = ScopeSession.create(settings=settings)
    runner = session.protocol_runner

    protocol = session.load_protocol("my_protocol.tsv")
    run = runner.start_single_scan(protocol)
    result = run.result(timeout=300)     # run.stop() stops it
    print(result.status, result.reason, result.message)
"""

import pathlib
import typing

from _lumascope.modules.activity_claim import HeldClaim
from _lumascope.modules.exceptions import (
    CompositeFailedError,
)
from _lumascope.modules.finite_number import refuse_unless_wait_s
from _lumascope.modules.channel_record import refuse_unknown_channel
from _lumascope.modules.coord_transformations import PlateLocation
from _lumascope.modules.protocol import Protocol
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.operation import Operation, refuse_waiting_on_this_thread
from _lumascope.modules.run_outcome import RunOutcome
from _lumascope.modules.sequenced_capture_runner import (
    SequencedCaptureRunner,
    SequencedCaptureRunMode,
)

from _lumascope.lvp_logger import logger
from _lumascope.modules.api_surface import Admission, FilePath, admitted_by_of, api


class ProtocolRunner:
    """The session's runs: one at a time, each holding the scope from its start to its end.

    Six kinds of run: a full protocol (``start_protocol``), one scan of a
    protocol (``start_single_scan``), an autofocus at the stage's position
    (``start_autofocus``), an autofocus at every step of a protocol
    (``start_autofocus_all_steps``), a z-stack (``start_zstack``) and a
    composite (``start_composite``). Each ``start_`` form starts its run
    and returns at once with the run's ``Operation``, whose ``result()``
    waits for the run's ``RunOutcome``; over REST the operation is the
    route's job. Each ``run_`` form is its ``start_`` form waited for, in
    process only.

    The session has one runner (``ScopeSession.protocol_runner``):
    LumaViewPro's window, a script and a REST client start and watch their
    runs through the same one.
    """

    def __init__(self, session, *, engine: SequencedCaptureRunner):
        """
        Args:
            session: ScopeSession providing the scope, settings, and
                executors.
            engine: The session's one run engine, handed over by the
                session that composed it (``ScopeSession.protocol_runner``).
        """
        self.session = session
        self._executor = engine

    # ------------------------------------------------------------------
    # Run methods
    # ------------------------------------------------------------------

    @api(
        stop='Operation.stop',
        admitted_by=(Admission.LANE_CALL, Admission.LANE_OVERRIDE, Admission.GUARDED_WRITE),
    )
    def start_single_scan(
        self,
        protocol: Protocol,
        *,
        parent_dir: FilePath | None = None,
        enable_image_saving: bool = True,
        events: RunEvents | None = None,
    ) -> 'Operation[RunOutcome]':
        """Start one scan of ``protocol``'s steps; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        The scan visits every step once, whatever the protocol's period and
        duration. With ``enable_image_saving`` False it captures and saves
        no image, but its run folder is still made, holding the protocol
        file and its ``protocol_record.tsv``.

        Args:
            protocol: The protocol whose steps the scan runs; over REST, its
                handle.
            parent_dir: The folder the run's own folder is made in; None for
                ``ProtocolData`` under the live folder.
            enable_image_saving: Whether the captured images are saved.
            events: The run's event handlers (``RunEvents``); None for none.

        Returns:
            The run's ``Operation``: its ``result()`` is the run's
            ``RunOutcome`` (the status, reason, title and message it ended
            with), ready once the run has let go of the scope and its
            ``run_ended`` has been delivered.

        Raises:
            ProtocolRunRefusedError: The run was refused before anything was
                committed; no run is started.
                ``'positions_outside_travel'`` is a step outside the stage's
                travel. Any run is refused for ``'already_running'``, ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'controls_not_offered'``,
                ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'scope_held'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unread'``, ``'lid_open_before_motion'``,
                ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'objective_in_several_slots'``,
                ``'turret_slot_reassigned'`` or ``'validation_failed'``.
            HardwareCommandRefusedError: ``'not_connected'``, the motor
                controller is gone.
            RunCheckFailedError: ``'validation_crashed'``, the protocol's
                validation failed inside LumaViewPro.
            CameraReadFailedError: ``'camera_read_failed'``, the camera did
                not answer its grab state.
            BoardNoReplyError: ``'board_no_reply'``, the motor board did not
                answer the interlocks read.
            BoardPortFailedError: ``'board_port_failed'``, the port to the
                motor board failed.
            BoardReplyUnreadableError: ``'board_reply_unreadable'``, the motor
                board's answer to the interlocks read could not be read.
            BoardReportedError: ``'board_reported_error'``, the motor board
                refused the interlocks read.
        """
        return self._run(
            settings=self.session.settings_snapshot,
            protocol=protocol,
            run_mode=SequencedCaptureRunMode.SINGLE_SCAN,
            max_scans=1,
            parent_dir=parent_dir,
            enable_image_saving=enable_image_saving,
            events=events,
        )

    @api(
        stop='Operation.stop',
        admitted_by=(Admission.LANE_CALL, Admission.LANE_OVERRIDE, Admission.GUARDED_WRITE),
    )
    def start_protocol(
        self,
        protocol: Protocol,
        *,
        parent_dir: FilePath | None = None,
        enable_image_saving: bool = True,
        events: RunEvents | None = None,
    ) -> 'Operation[RunOutcome]':
        """Start a full run of ``protocol``; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        The run scans every step of ``protocol``, a scan each ``period_s``
        start to start, ``num_scans`` scans in all: its duration over its
        period, whole. With ``enable_image_saving`` False it captures and
        saves no image, but its run folder is still made, holding the
        protocol file and its ``protocol_record.tsv``.

        Args:
            protocol: The protocol whose steps, period and duration the run
                follows; over REST, its handle.
            parent_dir: The folder the run's own folder is made in; None for
                ``ProtocolData`` under the live folder.
            enable_image_saving: Whether the captured images are saved.
            events: The run's event handlers (``RunEvents``); None for none.

        Returns:
            The run's ``Operation``: its ``result()`` is the run's
            ``RunOutcome`` (the status, reason, title and message it ended
            with), ready once the run has let go of the scope and its
            ``run_ended`` has been delivered.

        Raises:
            ProtocolRunRefusedError: The run was refused before anything was
                committed; no run is started. Any run is refused for ``'already_running'``,
                ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'controls_not_offered'``,
                ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'scope_held'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unread'``, ``'lid_open_before_motion'``,
                ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'objective_in_several_slots'``,
                ``'turret_slot_reassigned'`` or ``'validation_failed'``.
            HardwareCommandRefusedError: ``'not_connected'``, the motor
                controller is gone.
            RunCheckFailedError: ``'validation_crashed'``, the protocol's
                validation failed inside LumaViewPro.
            CameraReadFailedError: ``'camera_read_failed'``, the camera did
                not answer its grab state.
            BoardNoReplyError: ``'board_no_reply'``, the motor board did not
                answer the interlocks read.
            BoardPortFailedError: ``'board_port_failed'``, the port to the
                motor board failed.
            BoardReplyUnreadableError: ``'board_reply_unreadable'``, the motor
                board's answer to the interlocks read could not be read.
            BoardReportedError: ``'board_reported_error'``, the motor board
                refused the interlocks read.
        """
        return self._run(
            settings=self.session.settings_snapshot,
            protocol=protocol,
            run_mode=SequencedCaptureRunMode.FULL_PROTOCOL,
            max_scans=None,
            parent_dir=parent_dir,
            enable_image_saving=enable_image_saving,
            events=events,
        )

    @api(
        stop='Operation.stop',
        admitted_by=(Admission.LANE_CALL, Admission.LANE_OVERRIDE, Admission.GUARDED_WRITE),
    )
    def start_composite(
        self,
        *,
        parent_dir: FilePath | None = None,
        events: RunEvents | None = None,
    ) -> 'Operation[RunOutcome]':
        """Start a composite at the current stage position; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        A composite captures one frame per channel set to acquire an image,
        at the current stage position, each at its own stored focus, and
        merges them into one image. This is the form of ``run_composite``
        that does not wait, and the one a REST client calls: a caller that
        must not block, such as a UI thread, gets the same run and waits on
        its operation or not.

        The operation does not raise when the merge made no file, as
        ``run_composite`` does: check the result's ``artifact_path``. None
        means no composite was made, and ``merge_reason`` (with
        ``merge_failure``) says why. A run that reached its end with every
        capture and made no composite ends ``'failed'``,
        ``'composite_failed'``; one that ended any other way keeps its
        ending (``'incomplete'``, ``'captures_failed'``, for a channel that
        captured nothing).

        Args:
            parent_dir: The folder the run's own folder is made in; None for
                ``Manual/Composites`` under the live folder, where
                LumaViewPro's window puts its composites too.
            events: The run's event handlers (``RunEvents``); None for none.

        Returns:
            The run's ``Operation``: its ``result()`` is the run's
            ``RunOutcome`` (the status, reason, title and message it ended
            with), ready once the run has let go of the scope, its
            ``run_ended`` has been delivered and its merge has settled:
            ``artifact_path`` the merged file, None when none was made.

        Raises:
            AxisMovingError: ``'axis_moving'``, an axis is moving, so the
                position the run is built around is a place it is passing
                through. Nothing is started.
            HardwareCommandRefusedError: ``'not_connected'``, the motor
                controller is gone. Nothing is started.
            ObjectiveUnknownError: The objective in the light path is
                unknown, so no frame could say what it was taken with. On a
                turret scope ``'slot_unknown'``, ``'slot_unassigned'`` or
                ``'slot_objective_not_in_catalog'``: the slot in the light path is not
                known, has no objective, or has one the catalog lacks.
                Without a turret ``'objective_not_confirmed'``: no objective has been
                confirmed. Nothing is started.
            ProtocolRunRefusedError: The run was refused before anything was
                committed; no run is started. A composite is
                refused besides for
                ``'composite_needs_two_channels'``, fewer than two channels
                are set to capture an image, so nothing could be merged;
                ``'composite_two_transmitted_channels'`` or
                ``'composite_video_channel'``. Any run is refused for
                ``'already_running'``, ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'controls_not_offered'``,
                ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'scope_held'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unread'``, ``'lid_open_before_motion'``,
                ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'objective_in_several_slots'``,
                ``'turret_slot_reassigned'`` or ``'validation_failed'``.
            RunCheckFailedError: ``'validation_crashed'``, the protocol's
                validation failed inside LumaViewPro.
            CameraReadFailedError: ``'camera_read_failed'``, the camera did
                not answer its grab state.
            BoardNoReplyError: ``'board_no_reply'``, the motor board did not
                answer the interlocks read.
            BoardPortFailedError: ``'board_port_failed'``, the port to the
                motor board failed.
            BoardReplyUnreadableError: ``'board_reply_unreadable'``, the motor
                board's answer to the interlocks read could not be read.
            BoardReportedError: ``'board_reported_error'``, the motor board
                refused the interlocks read.
        """
        import _lumascope.modules.config_helpers as config_helpers

        self._refuse_a_run_now(None)
        settings = self.session.capture_settings_snapshot()
        input_config = config_helpers.get_composite_capture_config_from_settings(
            settings,
            self.session.scope.objective_helper,
            position=self.session.plate_position_on(settings['protocol']['labware']),
        )
        protocol = self.session.scope.protocols.create_protocol(input_config=input_config)

        if parent_dir is None:
            parent_dir = pathlib.Path(settings['live_folder']).resolve() / 'Manual' / 'Composites'

        return self._run(
            settings=settings,
            protocol=protocol,
            run_mode=SequencedCaptureRunMode.SINGLE_COMPOSITE,
            max_scans=1,
            parent_dir=parent_dir,
            enable_image_saving=True,
            events=events,
            composite_thresholds_percent=config_helpers.get_composite_blend_thresholds(settings),
        )

    @api(
        stop='Operation.stop',
        admitted_by=(Admission.LANE_CALL, Admission.LANE_OVERRIDE, Admission.GUARDED_WRITE),
    )
    def start_autofocus(
        self,
        channel: str | None,
        *,
        from_the_floor: bool = False,
        save_characterization_data: bool | None = None,
        parent_dir: FilePath | None = None,
        events: RunEvents | None = None,
        claim: HeldClaim | None = None,
    ) -> 'Operation[RunOutcome]':
        """Start an autofocus on ``channel`` at the current stage position; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        A one-position, one-channel run with autofocus on, saving no images
        and no run artifacts, that leaves the stage at the focus it found.

        The Z it chose is saved as ``channel``'s focus, the Z every new step
        of the channel starts with, before the run lets go of the scope, so
        it is saved when ``result()`` returns; the outcome's
        ``focus_written`` says whether it was. A run that chose no Z leaves
        the focus as it was, however it ended. A run under a ``claim`` saves
        none: it acts inside the caller's activity, which decides what it
        keeps from the outcome's ``autofocus_z_um``.

        The channel has no default: an autofocus on a channel nobody chose
        is not a useful answer. Everything else comes from the settings, as
        an autofocus in LumaViewPro's window takes it.

        The stage is deliberately left where the focus was found, and there
        is no return-to-position input: ending at the focus is the point.
        A caller sweeping the same field repeatedly sets its own Z between
        runs, which it must do anyway for the measurements to be comparable.

        Args:
            channel: Which channel to focus on ('BF', 'Ex488', ...).
            from_the_floor: Find focus: search from the floor focus (where
                the optics focus on the stage floor, ``floor_focus_z_um``)
                up to the objective's safe maximum Z (``max_safe_z_um``)
                at the objective's autofocus half-range, whatever Z the
                stage stands at, then autofocus at the best of that
                sweep, its first window twice the objective's autofocus
                half-range either side, so a second surface the sweep
                merged with the first is searched too. No move it chooses
                goes above the safe maximum; a final pass scoring highest
                there ends the run ``failed``, ``'autofocus_failed'``, its
                message saying the best focus lay at the safe maximum, and
                the stage goes back to where the run found it. False
                autofocuses about the Z the stage stands at.
            save_characterization_data: Whether to write the per-position
                focus scores this sweep measured; None follows the session's
                ``engineering_mode``, read once when the run starts, so a
                caller outside engineering mode that does not ask gets no
                folder. When the data is saved, the
                run's outcome names the file once it was written
                (autofocus_data_path), which is the only way a script or a REST client
                can tell a delivered file from a requested one.
            parent_dir: The folder the characterization data is written in;
                None for ``Autofocus Characterization`` under the live
                folder, where LumaViewPro's window puts it too. Unused when
                no data is saved: that run writes nowhere, so where it would
                have written cannot refuse it.
            events: The run's event handlers (``RunEvents``); None for none.
            claim: A claim the caller holds -- the one
                ``session.diagnostic_claim()`` yields -- to run under
                instead of taking the scope. The run acts inside the
                caller's activity and cannot release its claim; it is
                refused if that claim no longer holds. None takes the scope
                for this run alone. A run under a claim shows a person none
                of its non-fatal failures: the caller reads its outcome; one
                that takes the scope has its failures shown.

        Returns:
            The run's ``Operation``: its ``result()`` is the run's
            ``RunOutcome`` (the status, reason, title and message it ended
            with), ready once the run has let go of the scope and its
            ``run_ended`` has been delivered.

        Raises:
            AxisMovingError: ``'axis_moving'``, an axis is moving, so the
                position the run is built around is a place it is passing
                through. Nothing is started.
            ArgumentRefusedError: ``'channel_unknown'``, or
                ``'no_channel_selected'`` for None; asked before anything
                is read from the scope, after the control session.
            HardwareCommandRefusedError: ``'not_connected'``, the motor
                controller is gone; or ``'activity_ended'``, the ``claim`` no
                longer holds and nothing else holds the scope. Nothing is
                started.
            ObjectiveUnknownError: The objective in the light path is
                unknown, so the focus could not say what it was found with.
                On a turret scope ``'slot_unknown'``, ``'slot_unassigned'``
                or ``'slot_objective_not_in_catalog'``: the slot in the light path is not
                known, has no objective, or has one the catalog lacks.
                Without a turret ``'objective_not_confirmed'``: no objective has been
                confirmed. Nothing is started.
            ProtocolRunRefusedError: The run was refused before anything was
                committed; no run is started. Any run is
                refused for
                ``'already_running'``, ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'controls_not_offered'``,
                ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'scope_held'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unread'``, ``'lid_open_before_motion'``,
                ``'no_room_above_the_floor'``, ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'objective_in_several_slots'``,
                ``'turret_slot_reassigned'`` or ``'validation_failed'``.
            RunCheckFailedError: ``'validation_crashed'``, the protocol's
                validation failed inside LumaViewPro.
            CameraReadFailedError: ``'camera_read_failed'``, the camera did
                not answer its grab state.
            BoardNoReplyError: ``'board_no_reply'``, the motor board did not
                answer the interlocks read.
            BoardPortFailedError: ``'board_port_failed'``, the port to the
                motor board failed.
            BoardReplyUnreadableError: ``'board_reply_unreadable'``, the motor
                board's answer to the interlocks read could not be read.
            BoardReportedError: ``'board_reported_error'``, the motor board
                refused the interlocks read.
        """
        import _lumascope.modules.config_helpers as config_helpers

        self._refuse_while_controlled(claim)
        refuse_unknown_channel(channel)
        self._refuse_a_run_now(claim)
        settings = self.session.capture_settings_snapshot()
        input_config = config_helpers.get_standalone_capture_config_from_settings(
            settings,
            self.session.scope.objective_helper,
            self.session.scope.wellplate_loader,
            channel=channel,
            position=self.session.plate_position_on(settings['protocol']['labware']),
            position_name='Autofocus',
            autofocus=True,
            use_zstacking=False,
        )
        protocol = self.session.scope.protocols.create_protocol(input_config=input_config)

        # Resolved only when data is saved, and then resolved rather than
        # left empty: the autofocus engine raises outright when asked to save
        # with nowhere to save to. Suppressing artifacts and delivering data
        # are not in conflict -- the run directory setup returns early on
        # suppression while the parent directory is still taken from the
        # plan. A run that saves nothing is given no directory at all, so
        # prepare()'s save-location gate never refuses it over a folder it
        # would never write to. The session's engineering mode is read once
        # here, so the folder and the save are decided by one answer.
        if save_characterization_data is None:
            save_characterization_data = self.session.engineering_mode
        if not save_characterization_data:
            parent_dir = None
        elif parent_dir is None:
            parent_dir = (
                pathlib.Path(settings['live_folder']).resolve() / 'Autofocus Characterization'
            )
        return self._run(
            settings=settings,
            protocol=protocol,
            run_mode=SequencedCaptureRunMode.SINGLE_AUTOFOCUS,
            max_scans=1,
            parent_dir=parent_dir,
            enable_image_saving=False,
            events=events,
            disable_saving_artifacts=True,
            save_autofocus_data=save_characterization_data,
            from_the_floor=from_the_floor,
            claim=claim,
        )

    @api(
        stop='Operation.stop',
        admitted_by=(Admission.LANE_CALL, Admission.LANE_OVERRIDE, Admission.GUARDED_WRITE),
    )
    def start_autofocus_all_steps(
        self,
        protocol: Protocol,
        *,
        events: RunEvents | None = None,
    ) -> 'Operation[RunOutcome]':
        """Start an autofocus at every step of ``protocol``, writing the focus into it; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        One scan that visits each step with autofocus on, whatever each
        step's own autofocus setting, and captures nothing. Each step whose
        autofocus found a focus takes it as its Z, written before the run
        lets go of the scope, so it is in the protocol when run_ended is
        sent. A step not reached, or whose autofocus found nothing, keeps
        its Z. A scan stopped or failed partway keeps what it found, and a
        notice says how many steps were focused, once, title 'Autofocus
        Scan Ended Early'.

        The focus belongs to the steps it was found at, so a protocol whose
        steps changed during the scan -- a different number of them, or a
        step at a different position, channel or objective -- is left
        unchanged: the outcome's ``focus_written`` is False, and a notice
        says so once, title 'Focus Not Written'.

        Args:
            protocol: The protocol to focus. Its autofocus settings are not
                changed; only its Z values are written.
            events: The run's event handlers (``RunEvents``); None for none.

        Returns:
            The run's ``Operation``: its ``result()`` is the run's
            ``RunOutcome`` (the status, reason, title and message it ended
            with), ready once the run has let go of the scope and its
            ``run_ended`` has been delivered.

        Raises:
            ProtocolRunRefusedError: The run was refused before anything was
                committed; no run is started. Any run is
                refused for
                ``'already_running'``, ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'controls_not_offered'``,
                ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'scope_held'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unread'``, ``'lid_open_before_motion'``,
                ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'objective_in_several_slots'``,
                ``'turret_slot_reassigned'`` or ``'validation_failed'``.
            HardwareCommandRefusedError: ``'not_connected'``, the motor
                controller is gone.
            RunCheckFailedError: ``'validation_crashed'``, the protocol's
                validation failed inside LumaViewPro.
            CameraReadFailedError: ``'camera_read_failed'``, the camera did
                not answer its grab state.
            BoardNoReplyError: ``'board_no_reply'``, the motor board did not
                answer the interlocks read.
            BoardPortFailedError: ``'board_port_failed'``, the port to the
                motor board failed.
            BoardReplyUnreadableError: ``'board_reply_unreadable'``, the motor
                board's answer to the interlocks read could not be read.
            BoardReportedError: ``'board_reported_error'``, the motor board
                refused the interlocks read.
        """
        scan = protocol.copy_for_run()
        scan.modify_autofocus_all_steps(enabled=True)
        return self._run(
            settings=self.session.settings_snapshot,
            protocol=scan,
            run_mode=SequencedCaptureRunMode.SINGLE_AUTOFOCUS_SCAN,
            max_scans=1,
            enable_image_saving=False,
            events=events,
            disable_saving_artifacts=True,
            write_focus_to=protocol,
        )

    @api(
        stop='Operation.stop',
        admitted_by=(Admission.LANE_CALL, Admission.LANE_OVERRIDE, Admission.GUARDED_WRITE),
    )
    def start_zstack(
        self,
        channel: str | None,
        *,
        parent_dir: FilePath | None = None,
        events: RunEvents | None = None,
        enable_image_saving: bool = True,
    ) -> 'Operation[RunOutcome]':
        """Start a z-stack on ``channel`` around the current stage position; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        The one implementation of a z-stack run, for a script and for
        LumaViewPro's window alike: a one-position, one-channel run that
        expands into one step per slice. The slices are its product, so
        unlike an autofocus this one saves its images unless you say
        otherwise.

        The stack's range, step size and reference -- whether the current
        position is the top, center or bottom of the sweep -- come from the
        settings ``zstack.range_um`` and ``zstack.step_size_um`` (both in
        micrometers, shipped 0, so a stack is refused
        ``'zstack_not_configured'`` until both are written) and
        ``zstack.position``, as does everything else about the capture. The channel
        has no default, as for ``start_autofocus``.

        Autofocus is off for this run, so the stack is built around the
        current stage position. With autofocus on, a z-stack is focused
        once: a sweep at its first slice, centered on the reference slice,
        and every slice is then placed around the focus it found. A
        protocol's z-stack whose channel autofocuses is focused that way
        (``add_step`` with ``use_zstacking=True``).

        When the run ends the stage is put back where it stood when the run
        started (X, Y and Z), the stack's reference, since a stack leaves Z at
        whichever end it finished on, which is not where the operator was
        looking; a press of STOP (``stop_motion``) leaves it where it stopped.

        Args:
            channel: Which channel to capture ('BF', 'Ex488', ...).
            parent_dir: The folder the run's own folder is made in; None for
                ``Manual/Z-Stacks`` under the live folder, where
                LumaViewPro's window puts its z-stacks too.
            events: The run's event handlers (``RunEvents``); None for none.
            enable_image_saving: Whether the slices are written. On by
                default; off, the stack moves and captures and writes no
                file, to exercise the stage without filling the disk.

        Returns:
            The run's ``Operation``: its ``result()`` is the run's
            ``RunOutcome`` (the status, reason, title and message it ended
            with), ready once the run has let go of the scope and its
            ``run_ended`` has been delivered.

        Raises:
            AxisMovingError: ``'axis_moving'``, an axis is moving, so the
                position the run is built around is a place it is passing
                through. Nothing is started.
            ArgumentRefusedError: ``'channel_unknown'``, or
                ``'no_channel_selected'`` for None; asked before anything
                is read from the scope, after the control session.
            HardwareCommandRefusedError: ``'not_connected'``, the motor
                controller is gone. Nothing is started.
            ObjectiveUnknownError: The objective in the light path is
                unknown, so no slice could say what it was taken with. On a
                turret scope ``'slot_unknown'``, ``'slot_unassigned'`` or
                ``'slot_objective_not_in_catalog'``: the slot in the light path is not
                known, has no objective, or has one the catalog lacks.
                Without a turret ``'objective_not_confirmed'``: no objective has been
                confirmed. Nothing is started.
            ProtocolRunRefusedError: The run was refused before anything was
                committed; no run is started. The stack is
                refused as it is built,
                around the stage's Z, for ``'zstack_not_configured'``, a
                range or a step size that is not above 0, or
                ``'zslices_outside_travel'``, a slice past Z's travel. Any run
                is refused for ``'already_running'``, ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'controls_not_offered'``,
                ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'scope_held'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unread'``, ``'lid_open_before_motion'``,
                ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'objective_in_several_slots'``,
                ``'turret_slot_reassigned'`` or ``'validation_failed'``.
            RunCheckFailedError: ``'validation_crashed'``, the protocol's
                validation failed inside LumaViewPro.
            CameraReadFailedError: ``'camera_read_failed'``, the camera did
                not answer its grab state.
            BoardNoReplyError: ``'board_no_reply'``, the motor board did not
                answer the interlocks read.
            BoardPortFailedError: ``'board_port_failed'``, the port to the
                motor board failed.
            BoardReplyUnreadableError: ``'board_reply_unreadable'``, the motor
                board's answer to the interlocks read could not be read.
            BoardReportedError: ``'board_reported_error'``, the motor board
                refused the interlocks read.
        """
        import _lumascope.modules.config_helpers as config_helpers

        self._refuse_while_controlled(None)
        refuse_unknown_channel(channel)
        self._refuse_a_run_now(None)
        # The build stacks around the stage's position and judges the
        # slices' travel; a position no axis vouches for is the run's to
        # refuse first, before it is read.
        self._executor.refuse_unknown_positions()
        settings = self.session.capture_settings_snapshot()
        position = self.session.plate_position_on(settings['protocol']['labware'])
        input_config = config_helpers.get_standalone_capture_config_from_settings(
            settings,
            self.session.scope.objective_helper,
            self.session.scope.wellplate_loader,
            channel=channel,
            position=position,
            position_name='ZStack',
            # Off, and not a caller's choice: the stack is built around this
            # position. With autofocus on, the step runner sweeps once at the
            # first slice and places every slice around the focus it found
            # (protocol_step_runner.py, Protocol.apply_zstack_group_focus).
            autofocus=False,
            use_zstacking=True,
        )
        protocol = self.session.scope.protocols.create_protocol(input_config=input_config)

        if parent_dir is None:
            parent_dir = pathlib.Path(settings['live_folder']).resolve() / 'Manual' / 'Z-Stacks'

        return self._run(
            settings=settings,
            protocol=protocol,
            run_mode=SequencedCaptureRunMode.SINGLE_ZSTACK,
            max_scans=1,
            parent_dir=parent_dir,
            enable_image_saving=enable_image_saving,
            events=events,
            return_to_position=position,
        )

    # ------------------------------------------------------------------
    # Waiting forms: each run's start, waited for. In-process only: over
    # REST a start's job, with Prefer: wait, is the waiting form.
    # ------------------------------------------------------------------

    @api(in_process=True, admitted_by=admitted_by_of(start_single_scan))
    def run_single_scan(
        self,
        protocol: Protocol,
        *,
        parent_dir: FilePath | None = None,
        enable_image_saving: bool = True,
        events: RunEvents | None = None,
        timeout_s: float | None = None,
    ) -> RunOutcome:
        """``start_single_scan``, waited for: returns the run's outcome once it has let go of the scope.

        A run that ends any way returns its outcome, a stopped one included.

        Args:
            protocol: The protocol whose steps the scan runs.
            parent_dir: The folder the run's own folder is made in; None for
                ``ProtocolData`` under the live folder.
            enable_image_saving: Whether the captured images are saved.
            events: The run's event handlers (``RunEvents``); None for none.
            timeout_s: How long to wait for the run to end, in seconds, from 0
                to 30 days; None waits for its end.

        Raises:
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``,
                ``timeout_s`` is not a wait from 0 to 30 days. Nothing was
                started.
            ProtocolRunRefusedError: As ``start_single_scan``; nothing was
                started: ``'already_running'``, ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'controls_not_offered'``,
                ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'scope_held'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unread'``, ``'lid_open_before_motion'``,
                ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'objective_in_several_slots'``,
                ``'turret_slot_reassigned'`` or ``'validation_failed'``.
            HardwareCommandRefusedError: ``'not_connected'``, as
                ``start_single_scan``.
            RunCheckFailedError: ``'validation_crashed'``, as ``start_single_scan``.
            CameraReadFailedError: ``'camera_read_failed'``, as ``start_single_scan``.
            BoardNoReplyError: ``'board_no_reply'``, as ``start_single_scan``.
            BoardPortFailedError: ``'board_port_failed'``, as ``start_single_scan``.
            BoardReplyUnreadableError: ``'board_reply_unreadable'``, as
                ``start_single_scan``.
            BoardReportedError: ``'board_reported_error'``, as ``start_single_scan``.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_single_scan``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was started.
            OperationWaitExpiredError: ``'still_running'``, a ``TimeoutError``:
                ``timeout_s`` ran out; its ``operation`` holds the run, still
                going.
        """
        refuse_waiting_on_this_thread('run_single_scan')
        return self._waited(
            lambda: self.start_single_scan(
                protocol=protocol,
                parent_dir=parent_dir,
                enable_image_saving=enable_image_saving,
                events=events,
            ),
            timeout_s,
        )

    @api(in_process=True, admitted_by=admitted_by_of(start_protocol))
    def run_protocol(
        self,
        protocol: Protocol,
        *,
        parent_dir: FilePath | None = None,
        enable_image_saving: bool = True,
        events: RunEvents | None = None,
        timeout_s: float | None = None,
    ) -> RunOutcome:
        """``start_protocol``, waited for: returns the run's outcome once it has let go of the scope.

        A run that ends any way returns its outcome, a stopped one included.

        Args:
            protocol: The protocol whose steps, period and duration the run
                follows.
            parent_dir: The folder the run's own folder is made in; None for
                ``ProtocolData`` under the live folder.
            enable_image_saving: Whether the captured images are saved.
            events: The run's event handlers (``RunEvents``); None for none.
            timeout_s: How long to wait for the run to end, in seconds, from 0
                to 30 days; None waits for its end.

        Raises:
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``,
                ``timeout_s`` is not a wait from 0 to 30 days. Nothing was
                started.
            ProtocolRunRefusedError: As ``start_protocol``; nothing was
                started: ``'already_running'``, ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'controls_not_offered'``,
                ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'scope_held'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unread'``, ``'lid_open_before_motion'``,
                ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'objective_in_several_slots'``,
                ``'turret_slot_reassigned'`` or ``'validation_failed'``.
            HardwareCommandRefusedError: ``'not_connected'``, as
                ``start_protocol``.
            RunCheckFailedError: ``'validation_crashed'``, as ``start_protocol``.
            CameraReadFailedError: ``'camera_read_failed'``, as ``start_protocol``.
            BoardNoReplyError: ``'board_no_reply'``, as ``start_protocol``.
            BoardPortFailedError: ``'board_port_failed'``, as ``start_protocol``.
            BoardReplyUnreadableError: ``'board_reply_unreadable'``, as
                ``start_protocol``.
            BoardReportedError: ``'board_reported_error'``, as ``start_protocol``.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_protocol``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was started.
            OperationWaitExpiredError: ``'still_running'``, a ``TimeoutError``:
                ``timeout_s`` ran out; its ``operation`` holds the run, still
                going.
        """
        refuse_waiting_on_this_thread('run_protocol')
        return self._waited(
            lambda: self.start_protocol(
                protocol=protocol,
                parent_dir=parent_dir,
                enable_image_saving=enable_image_saving,
                events=events,
            ),
            timeout_s,
        )

    @api(in_process=True, admitted_by=admitted_by_of(start_autofocus))
    def run_autofocus(
        self,
        channel: str | None,
        *,
        from_the_floor: bool = False,
        save_characterization_data: bool | None = None,
        parent_dir: FilePath | None = None,
        events: RunEvents | None = None,
        claim: HeldClaim | None = None,
        timeout_s: float | None = None,
    ) -> RunOutcome:
        """``start_autofocus``, waited for: returns the run's outcome once it has let go of the scope.

        A run that ends any way returns its outcome, a stopped one included.

        Args:
            channel: Which channel to focus on ('BF', 'Ex488', ...).
            from_the_floor: Find focus, as ``start_autofocus``: search from the
                floor focus to the objective's safe maximum Z, then autofocus
                at the best of that sweep.
            save_characterization_data: Whether to write the focus scores the
                sweep measured; None follows the session's
                ``engineering_mode``, as ``start_autofocus``. The outcome says
                whether the file was written and names it.
            parent_dir: Where characterization data goes; None for
                ``Autofocus Characterization`` under the live folder. Unused
                when no data is saved.
            events: The run's event handlers (``RunEvents``); None for none.
            claim: A claim the caller holds, the one
                ``session.diagnostic_claim()`` yields, to run under instead of
                taking the scope; None takes the scope for this run alone.
            timeout_s: How long to wait for the run to end, in seconds, from 0
                to 30 days; None waits for its end.

        Raises:
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``,
                ``timeout_s`` is not a wait from 0 to 30 days; or
                ``'channel_unknown'``, or ``'no_channel_selected'`` for
                None, as ``start_autofocus``. Nothing was started.
            AxisMovingError: ``'axis_moving'``, as ``start_autofocus``.
                Nothing was started.
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'activity_ended'``, as ``start_autofocus``. Nothing was
                started.
            ObjectiveUnknownError: ``'slot_unknown'``, ``'slot_unassigned'``,
                ``'slot_objective_not_in_catalog'`` or ``'objective_not_confirmed'``, as
                ``start_autofocus``. Nothing was started.
            ProtocolRunRefusedError: As ``start_autofocus``; nothing was
                started: ``'already_running'``, ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'controls_not_offered'``,
                ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'scope_held'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unread'``, ``'lid_open_before_motion'``,
                ``'no_room_above_the_floor'``, ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'objective_in_several_slots'``,
                ``'turret_slot_reassigned'`` or ``'validation_failed'``.
            RunCheckFailedError: ``'validation_crashed'``, as ``start_autofocus``.
            CameraReadFailedError: ``'camera_read_failed'``, as ``start_autofocus``.
            BoardNoReplyError: ``'board_no_reply'``, as ``start_autofocus``.
            BoardPortFailedError: ``'board_port_failed'``, as ``start_autofocus``.
            BoardReplyUnreadableError: ``'board_reply_unreadable'``, as
                ``start_autofocus``.
            BoardReportedError: ``'board_reported_error'``, as ``start_autofocus``.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_autofocus``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was started.
            OperationWaitExpiredError: ``'still_running'``, a ``TimeoutError``:
                ``timeout_s`` ran out; its ``operation`` holds the run, still
                going.
        """
        refuse_waiting_on_this_thread('run_autofocus')
        return self._waited(
            lambda: self.start_autofocus(
                channel=channel,
                from_the_floor=from_the_floor,
                save_characterization_data=save_characterization_data,
                parent_dir=parent_dir,
                events=events,
                claim=claim,
            ),
            timeout_s,
        )

    @api(in_process=True, admitted_by=admitted_by_of(start_autofocus_all_steps))
    def run_autofocus_all_steps(
        self,
        protocol: Protocol,
        *,
        events: RunEvents | None = None,
        timeout_s: float | None = None,
    ) -> RunOutcome:
        """``start_autofocus_all_steps``, waited for: returns the run's outcome once it has let go of the scope.

        A run that ends any way returns its outcome, a stopped one included.

        Args:
            protocol: The protocol to focus; only its Z values are written.
            events: The run's event handlers (``RunEvents``); None for none.
            timeout_s: How long to wait for the run to end, in seconds, from 0
                to 30 days; None waits for its end.

        Raises:
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``,
                ``timeout_s`` is not a wait from 0 to 30 days. Nothing was
                started.
            ProtocolRunRefusedError: As ``start_autofocus_all_steps``; nothing
                was started: ``'already_running'``, ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'controls_not_offered'``,
                ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'scope_held'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unread'``, ``'lid_open_before_motion'``,
                ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'objective_in_several_slots'``,
                ``'turret_slot_reassigned'`` or ``'validation_failed'``.
            HardwareCommandRefusedError: ``'not_connected'``, as
                ``start_autofocus_all_steps``.
            RunCheckFailedError: ``'validation_crashed'``, as
                ``start_autofocus_all_steps``.
            CameraReadFailedError: ``'camera_read_failed'``, as
                ``start_autofocus_all_steps``.
            BoardNoReplyError: ``'board_no_reply'``, as ``start_autofocus_all_steps``.
            BoardPortFailedError: ``'board_port_failed'``, as
                ``start_autofocus_all_steps``.
            BoardReplyUnreadableError: ``'board_reply_unreadable'``, as
                ``start_autofocus_all_steps``.
            BoardReportedError: ``'board_reported_error'``, as
                ``start_autofocus_all_steps``.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_autofocus_all_steps``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was started.
            OperationWaitExpiredError: ``'still_running'``, a ``TimeoutError``:
                ``timeout_s`` ran out; its ``operation`` holds the run, still
                going.
        """
        refuse_waiting_on_this_thread('run_autofocus_all_steps')
        return self._waited(
            lambda: self.start_autofocus_all_steps(
                protocol=protocol,
                events=events,
            ),
            timeout_s,
        )

    @api(in_process=True, admitted_by=admitted_by_of(start_zstack))
    def run_zstack(
        self,
        channel: str | None,
        *,
        parent_dir: FilePath | None = None,
        events: RunEvents | None = None,
        enable_image_saving: bool = True,
        timeout_s: float | None = None,
    ) -> RunOutcome:
        """``start_zstack``, waited for: returns the run's outcome once it has let go of the scope.

        A run that ends any way returns its outcome, a stopped one included.

        Args:
            channel: Which channel to capture ('BF', 'Ex488', ...).
            parent_dir: The folder the run's own folder is made in; None for
                ``Manual/Z-Stacks`` under the live folder.
            events: The run's event handlers (``RunEvents``); None for none.
            enable_image_saving: Whether the slices are written.
            timeout_s: How long to wait for the run to end, in seconds, from 0
                to 30 days; None waits for its end.

        Raises:
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``,
                ``timeout_s`` is not a wait from 0 to 30 days; or
                ``'channel_unknown'``, or ``'no_channel_selected'`` for
                None, as ``start_zstack``. Nothing was started.
            AxisMovingError: ``'axis_moving'``, as ``start_zstack``.
                Nothing was started.
            HardwareCommandRefusedError: ``'not_connected'``, as
                ``start_zstack``. Nothing was started.
            ObjectiveUnknownError: ``'slot_unknown'``, ``'slot_unassigned'``,
                ``'slot_objective_not_in_catalog'`` or ``'objective_not_confirmed'``, as
                ``start_zstack``. Nothing was started.
            ProtocolRunRefusedError: As ``start_zstack``; nothing was
                started: ``'zstack_not_configured'``, ``'zslices_outside_travel'``,
                ``'already_running'``, ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'controls_not_offered'``,
                ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'scope_held'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unread'``, ``'lid_open_before_motion'``,
                ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'objective_in_several_slots'``,
                ``'turret_slot_reassigned'`` or ``'validation_failed'``.
            RunCheckFailedError: ``'validation_crashed'``, as ``start_zstack``.
            CameraReadFailedError: ``'camera_read_failed'``, as ``start_zstack``.
            BoardNoReplyError: ``'board_no_reply'``, as ``start_zstack``.
            BoardPortFailedError: ``'board_port_failed'``, as ``start_zstack``.
            BoardReplyUnreadableError: ``'board_reply_unreadable'``, as
                ``start_zstack``.
            BoardReportedError: ``'board_reported_error'``, as ``start_zstack``.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_zstack``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was started.
            OperationWaitExpiredError: ``'still_running'``, a ``TimeoutError``:
                ``timeout_s`` ran out; its ``operation`` holds the run, still
                going.
        """
        refuse_waiting_on_this_thread('run_zstack')
        return self._waited(
            lambda: self.start_zstack(
                channel=channel,
                parent_dir=parent_dir,
                events=events,
                enable_image_saving=enable_image_saving,
            ),
            timeout_s,
        )

    def _waited(self, start: typing.Callable[[], Operation], timeout_s: float | None) -> RunOutcome:
        """Start the run and wait for its outcome; a wait that runs out hands the caller the run, still going.

        The wait is judged before *start* is called, so a wait no host can
        hold is refused with nothing started, never raised out of the wait
        while the run goes on with no handle to it.
        """
        if timeout_s is not None:
            refuse_unless_wait_s(timeout_s, 'timeout_s')
        return start().result(timeout=timeout_s)

    @api(in_process=True, admitted_by=admitted_by_of(start_composite))
    def run_composite(
        self,
        *,
        parent_dir: FilePath | None = None,
        events: RunEvents | None = None,
        timeout_s: float | None = None,
    ) -> RunOutcome:
        """``start_composite``, waited for: returns the run's outcome once its merge has settled, and raises when no composite was made.

        One step per channel set to acquire an image, at the current stage
        position, each at its own stored focus, then the merge into one
        image. The channels are two or more, at most one of them
        transmitted, none set to video.

        A composite is merged from every channel asked for or not at all: a
        channel that captured nothing leaves no composite, and this raises
        ``CompositeFailedError`` (``'merge_raised'``); the run's own record
        names the failed channel.

        Args:
            parent_dir: The folder the run's own folder is made in; None for
                ``Manual/Composites`` under the live folder.
            events: The run's event handlers (``RunEvents``); None for none.
            timeout_s: How long to wait for the run and its merge, in
                seconds, from 0 to 30 days; None waits for their end.

        Returns:
            The run's RunOutcome: ``artifact_path`` the merged composite,
            ``status`` 'completed', and ``captures`` what each channel
            produced.

        Raises:
            ProtocolRunRefusedError: As ``start_composite``; nothing was
                started: ``'composite_needs_two_channels'``,
                ``'composite_two_transmitted_channels'``,
                ``'composite_video_channel'``,
                ``'already_running'``, ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'controls_not_offered'``,
                ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'scope_held'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unread'``, ``'lid_open_before_motion'``,
                ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'objective_in_several_slots'``,
                ``'turret_slot_reassigned'`` or ``'validation_failed'``.
            RunCheckFailedError: ``'validation_crashed'``, as ``start_composite``.
            CameraReadFailedError: ``'camera_read_failed'``, as ``start_composite``.
            BoardNoReplyError: ``'board_no_reply'``, as ``start_composite``.
            BoardPortFailedError: ``'board_port_failed'``, as ``start_composite``.
            BoardReplyUnreadableError: ``'board_reply_unreadable'``, as
                ``start_composite``.
            BoardReportedError: ``'board_reported_error'``, as ``start_composite``.
            AxisMovingError: ``'axis_moving'``, as ``start_composite``.
                Nothing was started.
            HardwareCommandRefusedError: ``'not_connected'``, as
                ``start_composite``. Nothing was started.
            ObjectiveUnknownError: ``'slot_unknown'``, ``'slot_unassigned'``,
                ``'slot_objective_not_in_catalog'`` or ``'objective_not_confirmed'``, as
                ``start_composite``. Nothing was started.
            CompositeFailedError: no composite was produced, so a caller can
                tell an aborted run from a failed merge:
                ``'run_not_completed'``, the run ended before it completed,
                its ending in ``run_ending``; or the merge produced no file,
                ``'no_run_dir'``, the run has no folder to merge from,
                ``'no_composite_config'``, it carries no composite
                thresholds, ``'merge_wrote_no_file'``, the merge finished
                without writing a file, ``'merge_raised'``, the merge raised,
                what it raised in ``merge_failure``, or ``'settling_raised'``, settling
                the run's outcome after it ended raised.
            OperationWaitExpiredError: ``'still_running'``, a ``TimeoutError``:
                ``timeout_s`` ran out before the run or its merge ended;
                its ``operation`` holds the run, still going.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_composite``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was started.
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``,
                ``timeout_s`` is not a wait from 0 to 30 days. Nothing was
                started.
        """
        refuse_waiting_on_this_thread('run_composite')
        settled = self._waited(
            lambda: self.start_composite(
                parent_dir=parent_dir,
                events=events,
            ),
            timeout_s,
        )
        if settled.artifact_path is None:
            # A run that did not complete names its own ending; a completed
            # run with no artifact names what the merge did, and what it
            # failed with beside it. The run's ending is another
            # vocabulary's string, so the failure carries it as a field.
            if settled.merge_reason is None:
                raise CompositeFailedError('run_not_completed', run_ending=settled.reason)
            raise CompositeFailedError(settled.merge_reason, merge_failure=settled.merge_failure)
        return settled

    def _refuse_while_controlled(self, claim: HeldClaim | None) -> None:
        """Refuse a start, at its entry, whose caller another's control session stands in the way of.

        For a start that reads the scope or builds its protocol before
        ``prepare``: the session is told before anything about the start's
        arguments, asked of the claim the run will take, a lent ``claim``'s
        when it runs under one.

        Raises:
            ControlSessionRefusedError: ``'control_session_held'``, a
                control session is held by someone else.
        """
        refusal = self._executor.control_refusal(claim.lend() if claim is not None else None)
        if refusal is not None:
            raise refusal

    def _refuse_a_run_now(self, claim: HeldClaim | None) -> None:
        """Refuse a start that the run's first gate refuses now, before it reads the scope.

        For a start that reads the scope or builds its protocol before
        ``prepare``, asked after its arguments: a run already live, or
        anything else of the scope's state ``prepare`` would refuse first,
        is told before anything the start reads of the scope, such as a
        moving axis. Asked of the claim the run will take, a lent
        ``claim``'s when it runs under one.

        Raises:
            ControlSessionRefusedError: ``'control_session_held'``, a
                control session is held by someone else.
            ProtocolRunRefusedError: ``refuse_a_run_now``'s reasons, such as
                ``'already_running'``.
        """
        self._executor.refuse_a_run_now(claim.lend() if claim is not None else None)

    def _run(
        self,
        settings: dict,
        protocol: Protocol,
        run_mode: SequencedCaptureRunMode,
        max_scans: int | None,
        parent_dir: FilePath | None = None,
        enable_image_saving: bool = True,
        events: RunEvents | None = None,
        return_to_position: PlateLocation | None = None,
        composite_thresholds_percent: dict | None = None,
        disable_saving_artifacts: bool = False,
        save_autofocus_data: bool = False,
        from_the_floor: bool = False,
        claim: HeldClaim | None = None,
        write_focus_to: Protocol | None = None,
    ) -> Operation:
        """Internal: configure and launch the sequenced capture executor.

        ``settings`` is the one copy the member took at its start: every
        value the run reads from the settings comes from it, so an edit
        landing while the run is assembled cannot give one run two answers.

        Returns:
            The run's operation.

        Raises:
            ProtocolRunRefusedError: The runner refused the request (already
                running, files still writing, empty/invalid protocol,
                hardware not connected); no state was committed.
        """
        import _lumascope.modules.config_helpers as config_helpers

        # A run that saves no artifacts and was given no directory writes
        # nowhere, and keeps None: prepare() reads it that way and does not
        # ask whether a folder it will never write to is usable.
        if parent_dir is None:
            if not disable_saving_artifacts:
                parent_dir = pathlib.Path(settings['live_folder']).resolve() / 'ProtocolData'
        else:
            parent_dir = pathlib.Path(parent_dir)

        plan = self._executor.prepare(
            protocol=protocol,
            run_mode=run_mode,
            max_scans=max_scans,
            parent_dir=parent_dir,
            enable_image_saving=enable_image_saving,
            events=events,
            return_to_position=return_to_position,
            composite_thresholds_percent=composite_thresholds_percent,
            engineering_mode=self.session.engineering_mode,
            # Forwarded with the boundary's own names and its own defaults,
            # so this helper and the prepare it wraps stay one-to-one. No
            # existing caller passes either; both were reachable only from
            # inside the engine until a run kind needed to ask for them.
            disable_saving_artifacts=disable_saving_artifacts,
            save_autofocus_data=save_autofocus_data,
            from_the_floor=from_the_floor,
            write_focus_to=write_focus_to,
            borrowed_claim=claim.lend() if claim is not None else None,
            # The image mode and formats are the store's, read from the
            # snapshot for every run kind, so a script and the GUI's Run get
            # the same files from the same settings; scope.camera.set_image_mode
            # is how a caller chooses.
            **config_helpers.get_sequenced_run_settings(settings, run_mode=run_mode),
        )

        # One self-describing record per scan: the per-frame save path runs
        # thousands of times per session and cannot log its depth at info
        # level, so a scan's pixel format / on-disk encoding is otherwise
        # recoverable only by inspecting the output file tags afterward. This
        # line lets a support bundle state the mode the scan ran in and the
        # format the camera is delivering -- the mode's own depth is only
        # what it asked for, and an 8-bit camera delivers 8 in every mode.
        logger.info(
            f'[Protocol] scan "{plan.protocol_file_name}" '
            f'image_mode={plan.image_capture_config.image_mode} '
            f'pixel_format={self.session.scope.camera.pixel_format} '
            f'save_encoding={plan.image_capture_config.save_encoding}'
        )

        # Run-state truth is the session claim, committed inside
        # start()'s gate-and-commit -- a refusal means no state changed.
        return self._executor.start(plan)
