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
    runner = session.protocol_runner()

    protocol = session.load_protocol("my_protocol.tsv")
    run = runner.start_single_scan(protocol, sequence_name="test_scan")
    result = run.result(timeout=300)     # run.stop() stops it
    print(result.status, result.reason, result.message)
"""

import pathlib
import typing

from _lumascope.modules.activity_claim import HeldClaim
from _lumascope.modules.exceptions import (
    CompositeFailedError,
    OperationWaitExpiredError,
    RunWaitExpiredError,
)
from _lumascope.modules.finite_number import refuse_unless_wait_s
from _lumascope.modules.channel_record import refuse_unknown_channel
from _lumascope.modules.coord_transformations import PlateLocation
from _lumascope.modules.protocol import Protocol
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.operation import Operation, refuse_waiting_on_ui_thread
from _lumascope.modules.run_outcome import RunOutcome
from _lumascope.modules.sequenced_capture_runner import (
    SequencedCaptureRunner,
    SequencedCaptureRunMode,
)

from _lumascope.lvp_logger import logger
from _lumascope.modules.api_surface import Admission, FilePath, admitted_by_of, api


class ProtocolRunner:
    """GUI-independent protocol runner wrapping the session's
    SequencedCaptureRunner.

    One engine per session: the runner wraps the session-composed
    instance rather than constructing a second one, so the GUI, L2, and
    REST all drive (and observe) the same run state behind the same
    claim.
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
        sequence_name: str = 'scan',
        parent_dir: FilePath | None = None,
        enable_image_saving: bool = True,
        events: RunEvents | None = None,
        return_to_position: PlateLocation | None = None,
    ) -> 'Operation[RunOutcome]':
        """Run a single scan through the protocol steps.

        Args:
            protocol: Protocol defining the steps to execute
            sequence_name: The name of the protocol file the run saves in
                its folder ('.tsv' added): a name, not a path
            parent_dir: Parent directory for output (defaults to settings['live_folder']/ProtocolData)
            enable_image_saving: Whether to save captured images
            events: The run's event handlers (``RunEvents``); None for none.
            return_to_position: Where to return once the scan ends, on the
                protocol's plate, since the run moves in its protocol's
                frame; an axis that is None is left where the scan left it.
                None returns nowhere.

        Returns:
            The run's operation. Its result() is the run's outcome -- the
            status, reason, title and message the run ended with -- once the
            run has let go of the scope and its run_ended has been delivered.

        Raises:
            ProtocolRunRefusedError: The run was refused before any state
                was committed; no operation is returned and no run is
                started; ``'positions_outside_travel'`` among the refusals,
                a step or ``return_to_position`` outside the stage's travel.
                Any run is refused for ``'already_running'``, ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'exclusive_activity_running'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unknown'``, ``'lid_open_before_motion'``,
                ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``, ``'sequence_name_invalid'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'turret_slot_ambiguous'``,
                ``'turret_slot_reassigned'`` or ``'validation_failed'``.
            ArgumentRefusedError: ``'not_a_number'``, an axis of
                ``return_to_position`` is NaN; no run is started.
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
            sequence_name=sequence_name,
            parent_dir=parent_dir,
            enable_image_saving=enable_image_saving,
            events=events,
            return_to_position=return_to_position,
        )

    @api(
        stop='Operation.stop',
        admitted_by=(Admission.LANE_CALL, Admission.LANE_OVERRIDE, Admission.GUARDED_WRITE),
    )
    def start_protocol(
        self,
        protocol: Protocol,
        *,
        sequence_name: str = 'protocol',
        parent_dir: FilePath | None = None,
        enable_image_saving: bool = True,
        events: RunEvents | None = None,
    ) -> 'Operation[RunOutcome]':
        """Run a full protocol (multiple scans over time).

        Args:
            protocol: Protocol defining the steps, period, and duration
            sequence_name: The name of the protocol file the run saves in
                its folder ('.tsv' added): a name, not a path
            parent_dir: Parent directory for output
            enable_image_saving: Whether to save captured images
            events: The run's event handlers (``RunEvents``); None for none.

        Returns:
            The run's operation. Its result() is the run's outcome -- the
            status, reason, title and message the run ended with -- once the
            run has let go of the scope and its run_ended has been delivered.

        Raises:
            ProtocolRunRefusedError: The run was refused before any state
                was committed; no operation is returned and no run is
                started. Any run is refused for ``'already_running'``,
                ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'exclusive_activity_running'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unknown'``, ``'lid_open_before_motion'``,
                ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``, ``'sequence_name_invalid'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'turret_slot_ambiguous'``,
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
            sequence_name=sequence_name,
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
        sequence_name: str = 'composite',
        parent_dir: FilePath | None = None,
        events: RunEvents | None = None,
    ) -> 'Operation[RunOutcome]':
        """Assemble a composite run and launch it, returning once committed.

        The form of ``run_composite`` that does not wait: a caller that
        must not block, such as a UI thread, gets the same run and waits on
        its operation or not.

        Args:
            sequence_name: The name of the protocol file the run saves in
                its folder ('.tsv' added): a name, not a path.
            parent_dir: Parent directory for output. Defaults to
                'Manual/Composites' under the live folder, where LumaViewPro's
                window puts its composites too.
            events: The run's event handlers (``RunEvents``); None for none.

        Returns:
            The run's operation, to wait on or to ignore; its result() is
            the run's outcome.

        Raises:
            AxisMovingError: ``'axis_moving'``, an axis is moving, so the
                position the run is built around is a place it is passing
                through. Nothing is started.
            HardwareCommandRefusedError: ``'not_connected'``, the motor
                controller is gone. Nothing is started.
            ObjectiveUnknownError: The objective in the light path is
                unknown, so no frame could say what it was taken with. On a
                turret scope ``'slot_unknown'``, ``'slot_unassigned'`` or
                ``'not_in_catalog'``: the slot in the light path is not
                known, has no objective, or has one the catalog lacks.
                Without a turret ``'none_selected'``: no objective has been
                confirmed. Nothing is started.
            ProtocolRunRefusedError: The run was refused before any state
                was committed. A composite is refused besides for
                ``'composite_needs_two_channels'``, fewer than two channels
                are set to capture an image, so nothing could be merged;
                ``'composite_two_transmitted_channels'`` or
                ``'composite_video_channel'``. Any run is refused for
                ``'already_running'``, ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'exclusive_activity_running'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unknown'``, ``'lid_open_before_motion'``,
                ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``, ``'sequence_name_invalid'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'turret_slot_ambiguous'``,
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
            sequence_name=sequence_name,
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
        save_characterization_data: bool = False,
        sequence_name: str = 'autofocus',
        parent_dir: FilePath | None = None,
        events: RunEvents | None = None,
        claim: HeldClaim | None = None,
    ) -> 'Operation[RunOutcome]':
        """Autofocus once on ``channel``, at the current stage position.

        A one-position, one-channel run with autofocus on, saving no images
        and no run artifacts, that leaves the stage at the focus it found.

        The Z it chose is saved as ``channel``'s focus, the Z every new step
        of the channel is born at, before the run lets go of the scope, so
        it is saved when ``result()`` returns; the outcome's
        ``focus_written`` says whether it was. A run that chose no Z leaves
        the focus as it was, however it ended. A run under a ``claim`` saves
        none: it acts inside the caller's activity, which decides what it
        keeps from the outcome's ``autofocus_z_um``.

        The channel has no default: an autofocus on a channel nobody chose
        is not a useful answer. Everything else comes from the settings, so
        this run and an autofocus in LumaViewPro's window resolve the same
        way.

        The stage is deliberately left where the focus was found, and there
        is no return-to-position input: ending at the focus is the point.
        A caller sweeping the same field repeatedly sets its own Z between
        runs, which it must do anyway for the measurements to be comparable.

        Args:
            channel: Which channel to focus on ('BF', 'Ex488', ...).
            from_the_floor: Find focus: search from the floor focus (where
                the optics focus on the stage floor, ``floor_focus_z_um``)
                up to the objective's safe maximum Z (``safe_max_z_um``)
                at the objective's autofocus half-range, whatever Z the
                stage stands at, then autofocus at the best of that
                sweep. No move it chooses goes above the safe maximum; a
                final pass scoring highest there fails
                (``AutofocusFailedError`` ``'best_at_safe_max'``), and the
                stage goes back to where the run found it. False
                autofocuses about the Z the stage stands at.
            save_characterization_data: Whether to write the per-position
                focus scores this sweep measured. Off by default: a caller
                that does not ask for data gets no folder. When on, the
                run's outcome names the file once it was written
                (autofocus_data_path), which is the only way a headless caller
                can tell a delivered file from a requested one.
            sequence_name: The name of the protocol file the run saves in
                its folder ('.tsv' added): a name, not a path.
            parent_dir: Where characterization data goes. Defaults to
                'Autofocus Characterization' under the live folder, where
                LumaViewPro's window puts it too. Unused when no data is saved:
                that run writes nowhere, so where it would have written
                cannot refuse it.
            events: The run's event handlers (``RunEvents``); None for none.
            claim: A claim the caller holds -- the one
                ``session.diagnostic_claim()`` yields -- to run under
                instead of taking the scope. The run acts inside the
                caller's activity and cannot release its claim; it is
                refused if that claim no longer holds. None takes the scope
                for this run alone. The run is attended -- its failures are
                shown -- unless it runs under a claim.

        Returns:
            The run's operation, to wait on or to ignore; its result() is
            the run's outcome.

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
                or ``'not_in_catalog'``: the slot in the light path is not
                known, has no objective, or has one the catalog lacks.
                Without a turret ``'none_selected'``: no objective has been
                confirmed. Nothing is started.
            ProtocolRunRefusedError: The runner refused the request; no
                state was committed. Any run is refused for
                ``'already_running'``, ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'exclusive_activity_running'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unknown'``, ``'lid_open_before_motion'``,
                ``'no_room_above_the_floor'``, ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``, ``'sequence_name_invalid'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'turret_slot_ambiguous'``,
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
        # would never write to.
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
            sequence_name=sequence_name,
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
        """Autofocus at every step of ``protocol``, and write the focus into it.

        One scan that visits each step with autofocus on, whatever each
        step's own autofocus setting, and captures nothing. Each step whose
        autofocus found a focus takes it as its Z, written before the run
        lets go of the scope, so it is in the protocol when run_ended is
        sent. A step not reached, or whose autofocus found nothing, keeps
        its Z. A scan stopped or failed partway keeps what it found and
        tells how many steps were focused, once ('Autofocus Scan Ended
        Early').

        The focus belongs to the steps it was found at, so a protocol whose
        steps changed during the scan -- a different number of them, or a
        step at a different position, channel or objective -- is left
        unchanged, and the person is told once ('Focus Not Saved'). The
        outcome's focus_written says which happened.

        Args:
            protocol: The protocol to focus. Its autofocus settings are not
                changed; only its Z values are written.
            events: The run's event handlers (``RunEvents``); None for none.

        Returns:
            The run's operation, to wait on or to ignore; its result() is
            the run's outcome.

        Raises:
            ProtocolRunRefusedError: The runner refused the request; no
                state was committed. Any run is refused for
                ``'already_running'``, ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'exclusive_activity_running'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unknown'``, ``'lid_open_before_motion'``,
                ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``, ``'sequence_name_invalid'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'turret_slot_ambiguous'``,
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
        scan = protocol.copy_for_execution()
        scan.modify_autofocus_all_steps(enabled=True)
        return self._run(
            settings=self.session.settings_snapshot,
            protocol=scan,
            run_mode=SequencedCaptureRunMode.SINGLE_AUTOFOCUS_SCAN,
            max_scans=1,
            sequence_name='af_scan',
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
        sequence_name: str = 'zstack',
        parent_dir: FilePath | None = None,
        events: RunEvents | None = None,
        return_to_start: bool = True,
        enable_image_saving: bool = True,
    ) -> 'Operation[RunOutcome]':
        """Capture a z-stack on ``channel``, around the current stage position.

        The one implementation of a z-stack run, for a script and for
        LumaViewPro's window alike: a one-position, one-channel run that
        expands into one step per slice. The slices are its product, so
        unlike an autofocus this one saves its images unless you say
        otherwise.

        The stack's range, step size and reference -- whether the current
        position is the top, center or bottom of the sweep -- come from the
        settings, as does everything else about the capture. The channel
        has no default, as for ``start_autofocus``.

        Autofocus is off for this run, so the stack is built around the
        current stage position. With autofocus on, a z-stack is focused
        once: a sweep at its first slice, centered on the reference slice,
        and every slice is then placed around the focus it found. A
        protocol's z-stack whose channel autofocuses is focused that way
        (``add_step`` with ``use_zstacking=True``).

        Args:
            channel: Which channel to capture ('BF', 'Ex488', ...).
            sequence_name: The name of the protocol file the run saves in
                its folder ('.tsv' added): a name, not a path.
            parent_dir: Parent directory for output. Defaults to
                'Manual/Z-Stacks' under the live folder, where LumaViewPro's
                window puts its z-stacks too.
            events: The run's event handlers (``RunEvents``); None for none.
            return_to_start: Whether to put the stage back where the stack
                was centered when the run ends; a press of STOP
                (``stop_motion``) leaves it where it stopped. On by default, because a
                stack leaves Z at whichever end it finished on, which is
                not where the operator was looking. A bool rather than a
                position, so a caller cannot hand back coordinates in a
                frame this run never used.
            enable_image_saving: Whether the slices are written. On by
                default; off, the stack moves and captures and writes no
                file, to exercise the stage without filling the disk.

        Returns:
            The run's operation, to wait on or to ignore; its result() is
            the run's outcome.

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
                ``'not_in_catalog'``: the slot in the light path is not
                known, has no objective, or has one the catalog lacks.
                Without a turret ``'none_selected'``: no objective has been
                confirmed. Nothing is started.
            ProtocolRunRefusedError: The runner refused the request; no
                state was committed. The stack is refused as it is built,
                around the stage's Z, for ``'zstack_not_configured'``, a
                range or a step size that is not above 0, or
                ``'zslices_outside_travel'``, a slice past Z's travel. Any run
                is refused for ``'already_running'``, ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'exclusive_activity_running'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unknown'``, ``'lid_open_before_motion'``,
                ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``, ``'sequence_name_invalid'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'turret_slot_ambiguous'``,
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
            sequence_name=sequence_name,
            parent_dir=parent_dir,
            enable_image_saving=enable_image_saving,
            events=events,
            return_to_position=position if return_to_start else None,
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
        sequence_name: str = 'scan',
        parent_dir: FilePath | None = None,
        enable_image_saving: bool = True,
        events: RunEvents | None = None,
        return_to_position: PlateLocation | None = None,
        timeout_s: float | None = None,
    ) -> RunOutcome:
        """``start_single_scan``, waited for: returns the run's outcome once it has let go of the scope.

        A run that ends any way returns its outcome, a stopped one included.

        Args:
            protocol: The protocol whose steps the scan runs.
            sequence_name: The name of the protocol file the run saves in
                its folder ('.tsv' added): a name, not a path.
            parent_dir: The folder the run's own folder is made in; None for
                ``ProtocolData`` under the live folder.
            enable_image_saving: Whether the captured images are saved.
            events: The run's event handlers (``RunEvents``); None for none.
            return_to_position: Where to return once the scan ends, on the
                protocol's plate; an axis that is None is left where the scan
                left it. None returns nowhere.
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
                ``'channel_unknown'``, ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'exclusive_activity_running'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unknown'``, ``'lid_open_before_motion'``,
                ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``, ``'sequence_name_invalid'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'turret_slot_ambiguous'``,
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
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the
                UI thread, whose form is ``start_single_scan``. Nothing was started.
            RunWaitExpiredError: ``'still_running'``, a ``TimeoutError``:
                ``timeout_s`` ran out; its ``operation`` holds the run, still
                going.
        """
        refuse_waiting_on_ui_thread('run_single_scan')
        return self._waited(
            'run_single_scan',
            lambda: self.start_single_scan(
                protocol=protocol,
                sequence_name=sequence_name,
                parent_dir=parent_dir,
                enable_image_saving=enable_image_saving,
                events=events,
                return_to_position=return_to_position,
            ),
            timeout_s,
        )

    @api(in_process=True, admitted_by=admitted_by_of(start_protocol))
    def run_protocol(
        self,
        protocol: Protocol,
        *,
        sequence_name: str = 'protocol',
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
            sequence_name: The name of the protocol file the run saves in
                its folder ('.tsv' added): a name, not a path.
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
                ``'channel_unknown'``, ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'exclusive_activity_running'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unknown'``, ``'lid_open_before_motion'``,
                ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``, ``'sequence_name_invalid'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'turret_slot_ambiguous'``,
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
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the
                UI thread, whose form is ``start_protocol``. Nothing was started.
            RunWaitExpiredError: ``'still_running'``, a ``TimeoutError``:
                ``timeout_s`` ran out; its ``operation`` holds the run, still
                going.
        """
        refuse_waiting_on_ui_thread('run_protocol')
        return self._waited(
            'run_protocol',
            lambda: self.start_protocol(
                protocol=protocol,
                sequence_name=sequence_name,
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
        save_characterization_data: bool = False,
        sequence_name: str = 'autofocus',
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
                sweep measured; the outcome says whether the file was written
                and names it.
            sequence_name: The name of the protocol file the run saves in
                its folder ('.tsv' added): a name, not a path.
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
                ``'not_in_catalog'`` or ``'none_selected'``, as
                ``start_autofocus``. Nothing was started.
            ProtocolRunRefusedError: As ``start_autofocus``; nothing was
                started: ``'already_running'``, ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'exclusive_activity_running'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unknown'``, ``'lid_open_before_motion'``,
                ``'no_room_above_the_floor'``, ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``, ``'sequence_name_invalid'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'turret_slot_ambiguous'``,
                ``'turret_slot_reassigned'`` or ``'validation_failed'``.
            RunCheckFailedError: ``'validation_crashed'``, as ``start_autofocus``.
            CameraReadFailedError: ``'camera_read_failed'``, as ``start_autofocus``.
            BoardNoReplyError: ``'board_no_reply'``, as ``start_autofocus``.
            BoardPortFailedError: ``'board_port_failed'``, as ``start_autofocus``.
            BoardReplyUnreadableError: ``'board_reply_unreadable'``, as
                ``start_autofocus``.
            BoardReportedError: ``'board_reported_error'``, as ``start_autofocus``.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the
                UI thread, whose form is ``start_autofocus``. Nothing was started.
            RunWaitExpiredError: ``'still_running'``, a ``TimeoutError``:
                ``timeout_s`` ran out; its ``operation`` holds the run, still
                going.
        """
        refuse_waiting_on_ui_thread('run_autofocus')
        return self._waited(
            'run_autofocus',
            lambda: self.start_autofocus(
                channel=channel,
                from_the_floor=from_the_floor,
                save_characterization_data=save_characterization_data,
                sequence_name=sequence_name,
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
                ``'channel_unknown'``, ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'exclusive_activity_running'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unknown'``, ``'lid_open_before_motion'``,
                ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``, ``'sequence_name_invalid'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'turret_slot_ambiguous'``,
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
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the
                UI thread, whose form is ``start_autofocus_all_steps``. Nothing was started.
            RunWaitExpiredError: ``'still_running'``, a ``TimeoutError``:
                ``timeout_s`` ran out; its ``operation`` holds the run, still
                going.
        """
        refuse_waiting_on_ui_thread('run_autofocus_all_steps')
        return self._waited(
            'run_autofocus_all_steps',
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
        sequence_name: str = 'zstack',
        parent_dir: FilePath | None = None,
        events: RunEvents | None = None,
        return_to_start: bool = True,
        enable_image_saving: bool = True,
        timeout_s: float | None = None,
    ) -> RunOutcome:
        """``start_zstack``, waited for: returns the run's outcome once it has let go of the scope.

        A run that ends any way returns its outcome, a stopped one included.

        Args:
            channel: Which channel to capture ('BF', 'Ex488', ...).
            sequence_name: The name of the protocol file the run saves in
                its folder ('.tsv' added): a name, not a path.
            parent_dir: The folder the run's own folder is made in; None for
                ``Manual/Z-Stacks`` under the live folder.
            events: The run's event handlers (``RunEvents``); None for none.
            return_to_start: Whether to put the stage back where the stack
                was centered when the run ends; a press of STOP
                (``stop_motion``) leaves it where it stopped.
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
                ``'not_in_catalog'`` or ``'none_selected'``, as
                ``start_zstack``. Nothing was started.
            ProtocolRunRefusedError: As ``start_zstack``; nothing was
                started: ``'zstack_not_configured'``, ``'zslices_outside_travel'``,
                ``'already_running'``, ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'exclusive_activity_running'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unknown'``, ``'lid_open_before_motion'``,
                ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``, ``'sequence_name_invalid'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'turret_slot_ambiguous'``,
                ``'turret_slot_reassigned'`` or ``'validation_failed'``.
            RunCheckFailedError: ``'validation_crashed'``, as ``start_zstack``.
            CameraReadFailedError: ``'camera_read_failed'``, as ``start_zstack``.
            BoardNoReplyError: ``'board_no_reply'``, as ``start_zstack``.
            BoardPortFailedError: ``'board_port_failed'``, as ``start_zstack``.
            BoardReplyUnreadableError: ``'board_reply_unreadable'``, as
                ``start_zstack``.
            BoardReportedError: ``'board_reported_error'``, as ``start_zstack``.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the
                UI thread, whose form is ``start_zstack``. Nothing was started.
            RunWaitExpiredError: ``'still_running'``, a ``TimeoutError``:
                ``timeout_s`` ran out; its ``operation`` holds the run, still
                going.
        """
        refuse_waiting_on_ui_thread('run_zstack')
        return self._waited(
            'run_zstack',
            lambda: self.start_zstack(
                channel=channel,
                sequence_name=sequence_name,
                parent_dir=parent_dir,
                events=events,
                return_to_start=return_to_start,
                enable_image_saving=enable_image_saving,
            ),
            timeout_s,
        )

    def _waited(
        self, member: str, start: typing.Callable[[], Operation], timeout_s: float | None
    ) -> RunOutcome:
        """Start the run and wait for its outcome; a wait that runs out hands the caller the run, still going.

        The wait is judged before *start* is called, so a wait no host can
        hold is refused with nothing started, never raised out of the wait
        while the run goes on with no handle to it.
        """
        if timeout_s is not None:
            refuse_unless_wait_s(timeout_s, 'timeout_s')
        run = start()
        try:
            return run.result(timeout=timeout_s)
        except OperationWaitExpiredError as expired:
            # A run that ended in another operation's expired wait is not this wait's.
            if expired.operation is not run:
                raise
            raise RunWaitExpiredError(member, timeout_s, run) from None

    @api(in_process=True, admitted_by=admitted_by_of(start_composite))
    def run_composite(
        self,
        *,
        sequence_name: str = 'composite',
        parent_dir: FilePath | None = None,
        events: RunEvents | None = None,
        timeout_s: float | None = None,
    ) -> RunOutcome:
        """Capture one frame per acquiring channel and merge them.

        A composite is a single-position run through the same engine as
        every other run kind: one step per channel at the current stage
        position, each at its own stored focus, followed by the merge that
        combines them into one image.

        The channel set, the capture format and the depth all come from the
        settings snapshot rather than from any widget, so a headless caller
        gets the same run a GUI click does.

        The merged artifact is the run's real product, so this BLOCKS until
        the merge settles and returns the run's outcome, the artifact's path
        on it. A run that reported 'completed' while the merged file was
        missing would be indistinguishable from a successful one to every
        headless caller, which is the boundary this run kind exists to fix.
        A composite is merged from every channel asked for or not at all: a
        channel that captured nothing leaves no composite, the run's status
        'incomplete' with the failed channels in ``captures``.

        Args:
            sequence_name: The name of the protocol file the run saves in
                its folder ('.tsv' added): a name, not a path.
            parent_dir: Parent directory for output. Defaults to
                'Manual/Composites' under the live folder, as start_composite.
            events: The run's event handlers (``RunEvents``); None for none.
            timeout_s: How long to wait for the run and its merge; None
                waits for them to end.

        Returns:
            The run's RunOutcome: ``artifact_path`` the merged composite,
            ``status`` 'completed' or 'incomplete', and ``captures`` what
            each channel produced.

        Raises:
            ProtocolRunRefusedError: As ``start_composite``; nothing was
                started: ``'composite_needs_two_channels'``,
                ``'composite_two_transmitted_channels'``,
                ``'composite_video_channel'``,
                ``'already_running'``, ``'autofocus_running'``,
                ``'camera_not_delivering'``, ``'camera_not_streaming'``,
                ``'camera_range_unread'``, ``'capture_location_unusable'``,
                ``'channel_unknown'``, ``'disk_space_insufficient'``,
                ``'empty_protocol'``, ``'exclusive_activity_running'``,
                ``'files_writing'``, ``'files_writing_stalled'``,
                ``'frame_size_unknown'``, ``'lid_open_before_motion'``,
                ``'not_connected'``, ``'not_on_this_scope'``,
                ``'objective_not_mounted'``, ``'objectives_require_turret'``,
                ``'position_unknown'``, ``'positions_outside_travel'``,
                ``'positions_unreachable'``, ``'post_processing_running'``,
                ``'recording_active'``, ``'sequence_name_invalid'``,
                ``'stage_unpowered_before_motion'``, ``'step_position_missing'``,
                ``'turret_objectives_unassigned'``, ``'turret_slot_ambiguous'``,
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
                ``'not_in_catalog'`` or ``'none_selected'``, as
                ``start_composite``. Nothing was started.
            CompositeFailedError: no composite was produced, so a caller can
                tell an aborted run from a failed merge:
                ``'run_not_completed'``, the run ended before it completed,
                its ending in ``run_ending``; or the merge produced no file,
                ``'no_run_dir'``, the run has no folder to merge from,
                ``'no_composite_config'``, it carries no composite
                thresholds, ``'merge_failed'``, the merge finished without
                writing a file, ``'merge_error'``, the merge failed, what it
                failed with in ``merge_failure``, ``'merge_not_started'``, the
                merge did not start, or ``'cleanup_error'``, the run's cleanup
                failed while it settled the run's outcome.
            RunWaitExpiredError: ``'still_running'``, a ``TimeoutError``:
                ``timeout_s`` ran out before the run or its merge ended;
                its ``operation`` holds the run, still going.
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on
                the UI thread, whose form is ``start_composite``. Nothing
                was started.
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``,
                ``timeout_s`` is not a wait from 0 to 30 days. Nothing was
                started.
        """
        refuse_waiting_on_ui_thread('run_composite')
        settled = self._waited(
            'run_composite',
            lambda: self.start_composite(
                sequence_name=sequence_name,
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
            code = settled.merge_reason or settled.reason
            message = f'no composite was produced ({code})'
            if settled.merge_reason is None:
                raise CompositeFailedError(message, 'run_not_completed', run_ending=settled.reason)
            raise CompositeFailedError(
                message, settled.merge_reason, merge_failure=settled.merge_failure
            )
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
        sequence_name: str,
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

        autogain_settings = config_helpers.get_auto_gain_settings(settings)

        plan = self._executor.prepare(
            protocol=protocol,
            run_mode=run_mode,
            max_scans=max_scans,
            sequence_name=sequence_name,
            parent_dir=parent_dir,
            enable_image_saving=enable_image_saving,
            autogain_settings=autogain_settings,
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
            f'[Protocol] scan "{sequence_name}" '
            f'image_mode={plan.image_capture_config.image_mode} '
            f'pixel_format={self.session.scope.camera.pixel_format} '
            f'save_encoding={plan.image_capture_config.save_encoding}'
        )

        # Run-state truth is the session claim, committed inside
        # start()'s gate-and-commit -- a refusal means no state changed.
        return self._executor.start(plan)
