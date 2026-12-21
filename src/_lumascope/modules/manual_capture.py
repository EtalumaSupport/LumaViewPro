# Copyright Etaluma, Inc.
"""Capture a still and save it: the one path for the GUI, scripts and REST.

The caller says only what it alone knows -- whether the shown channel is
displayed in false color, which overlays it wants -- and every other
decision (channel, folder, name, summing, format, depth, encoding,
retry budget, overlay copy) is made here from the session's settings and the
API. Two callers making the same call get the same file.
"""

import concurrent.futures
import dataclasses
import logging
import pathlib
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import _lumascope.modules.common_utils as common_utils
import _lumascope.modules.config_helpers as config_helpers
import _lumascope.modules.image_utils as image_utils
from _lumascope.modules import capture_overlays, path_utils
from _lumascope.modules.exceptions import (
    CaptureFailedError,
    CapturePositionNotRecordedNotice,
    HardwareCommandRefusedError,
    PathRefusedError,
)
from _lumascope.modules.image_mode import OutputFormat
from _lumascope.modules.image_save import save_image
from _lumascope.modules.image_utils import ImageStatistics
from _lumascope.modules.channel_record import ChannelColors
from _lumascope.modules.lumascope_api.frame_record import CapturedStill, FrameRecord, SumProgress
from _lumascope.modules.lumascope_api.illumination import lit_other_than
from _lumascope.modules.recording_frames import frame_fact
from _lumascope.modules.api_surface import Admission, api, api_fields
from _lumascope.modules.operation import Operation, refuse_waiting_on_ui_thread
from _lumascope.modules.protocol_image_writer import WRITE_STALL_FATAL_S
from _lumascope.modules.sequential_io_executor import refuse_blocking_on_a_lane_worker
from _lumascope.modules.run_events import FrameCaptured, RunEvents, deliver_here

if TYPE_CHECKING:
    from _lumascope.modules.lumascope_api._lumascope import Lumascope

logger = logging.getLogger('LVP.modules.manual_capture')

# How long the capture keeps re-grabbing for a frame that passes the content
# gate. One budget whether or not an overlay is asked for: the overlay is a
# copy of the same frame, not a reason to give up on it sooner.
_CAPTURE_RETRY_BUDGET_S = 5.0

_MEMBER = 'manual_capture.start_save_still'


@api_fields(
    'channel',
    'file',
    'objective_id',
    'output_format',
    'record',
    'significant_bits',
    'statistics',
    'well_label',
    'x_mm',
    'y_mm',
    'z_um',
)
@dataclasses.dataclass(frozen=True)
class SavedStill:
    """One file a still wrote, with the instrument's record of it.

    Built at the capture from what the still read beside its grab, for
    every format alike: a JPG embeds none of it, so the record is the one
    place a JPG's channel, position and frame are stated.

    Attributes:
        file: The file written.
        channel: The channel it is named and set for.
        objective_id: The objective in the light path when it was taken.
        x_mm: The X on the plate where it was taken, in mm; None when the
            axis had no reference.
        y_mm: The Y on the plate, likewise.
        z_um: The focus position, in um, likewise.
        well_label: The well at that position; None off the plate's wells,
            on a plate with none, or at an unknown position.
        significant_bits: The frame's depth as captured (12 for a 12-bit
            frame), or 8 for an overlay copy, the frame's 8-bit rendering.
            It is not the file's depth: a ``SCALED`` file stores the frame
            left-justified in 16 bits and its own record states 16; read the
            file's record to scale the file's values.
        output_format: The format it was saved in; never the hyperstack, which
            a single capture has no meaning for.
        record: The instrument's account of the frame (``FrameRecord``); an
            overlay copy carries its frame's.
        statistics: The frame's values as captured, in counts at
            ``significant_bits``; a ``SCALED`` file's values are these times
            2 ** (16 - ``significant_bits``); an 8-bit frame, a Classic's in
            any mode, is saved as it is.
    """

    file: pathlib.Path
    channel: str
    objective_id: str
    x_mm: float | None
    y_mm: float | None
    z_um: float | None
    well_label: str | None
    significant_bits: int
    output_format: OutputFormat
    record: FrameRecord
    statistics: ImageStatistics


class ManualCaptureController:
    """One still at a time, captured on the camera lane and saved."""

    def __init__(
        self,
        *,
        scope: Any,
        settings_snapshot: Callable[[], dict],
        shown_channel: Callable[[], str],
        engineering_mode: Callable[[], bool],
        channel_colors: Callable[[], ChannelColors],
        on_saved: Callable[[pathlib.Path], None],
    ):
        """The controller the session builds, over its scope and its reads.

        Args:
            scope: The Lumascope instance.
            settings_snapshot: Returns a private copy of the session's settings;
                one is taken per capture, when the capture is asked for.
            shown_channel: Reads the session's shown channel, on the camera
                lane as the frame is taken: it is the still's channel when no
                LED is lit.
            engineering_mode: Reads the session's engineering mode, once per
                capture, when the capture is asked for: a plugin may turn it on
                after the controller is built.
            channel_colors: Reads every channel's color, from the Session's one
                read of it, once per capture, when the capture is asked for.
            on_saved: Told the folder of each still once its files are on disk,
                on the camera lane, before the caller is answered.
        """
        self._on_saved = on_saved
        self._scope = scope
        self._settings_snapshot = settings_snapshot
        self._shown_channel = shown_channel
        self._engineering_mode = engineering_mode
        self._channel_colors = channel_colors
        # Held from the call until the camera-lane body has finished, so a
        # caller that stops waiting cannot let a second still overtake a slow
        # grab. Released on the lane, which a plain Lock allows.
        self._in_flight = threading.Lock()
        # The sum loop's own count, one record replaced whole, so a reader on
        # another thread never sees one pass's kept beside another's total.
        self._sum_progress: SumProgress | None = None

    @property
    def in_flight(self) -> bool:
        """True from a ``start_save_still`` call until its camera-lane body has ended.

        Raises:
            Nothing.
        """
        return self._in_flight.locked()

    @property
    def sum_progress(self) -> SumProgress | None:
        """How far the still's sum has got, from before its first frame until the still ends.

        ``kept`` is 0 until the sum keeps its first frame. None for a still
        of one frame, before its grab starts, and once the still has ended
        however it ended.

        Raises:
            Nothing.
        """
        return self._sum_progress

    def _record_sum_progress(self, progress: SumProgress) -> None:
        self._sum_progress = progress

    @api(admitted_by=(Admission.LANE_SUBMIT,))
    def start_save_still(
        self,
        *,
        bullseye: bool,
        crosshairs: bool,
        events: RunEvents | None = None,
    ) -> 'Operation[tuple[SavedStill, ...]]':
        """Take one still and save it into the live folder; returns at once with its operation (``ScopeSession.capture_still`` hands back the array instead).

        The still is named for the shown channel (``session.show_channel``),
        read as its frame is taken, and refused while another LED is lit. The
        camera holds that channel's stored settings for the frame and after
        it; after a raw camera write it keeps the written values, and the
        frame's record says no channel was held. The file is rendered in
        false color when that channel's stored ``false_color`` is on, gray
        when it is off -- how the file is rendered, never what it says was
        imaged. In the session's engineering mode the name carries the turret
        slot.

        Args:
            bullseye: Whether the marked copy carries the bullseye color map.
            crosshairs: Whether the marked copy carries the center
                crosshairs. With either, one marked file is written, from
                the same frame, beside the unmarked one; with neither, none.
                Both are required: whether a marked copy is wanted is the
                caller's word, which no default gives for it, and a call
                that leaves either out is refused before anything is taken
                (``TypeError``; over REST a 422 naming the field).
            events: The still sends ``frame_captured`` alone, once its
                unmarked file is written: the frame as the file got it, a
                sum when summing, read-only, with its sum count, its depth
                and the channel it was named for; on the camera lane, which
                waits for it, so it must not block. A handler's raise is
                reported once and fails nothing. None for none.

        Returns:
            An ``Operation`` whose result is a ``SavedStill`` per file
            written, the unmarked file first: its file and the instrument's
            record of it. A still has no stop: ``stop()`` does nothing.
            What the operation raises is reported by no one but its
            reader: a window that sends the still through
            ``ScopeSession.start_request`` and returns this operation has
            it reported under its request's label.

        Raises:
            HardwareCommandRefusedError: The call raises
                ``'capture_in_flight'``, an earlier still has not finished;
                ``'scope_held'``, a run, a diagnostic or a home holds the
                scope; ``'scope_disconnected'``, the session has shut down.
                The operation raises ``'not_connected'``, the camera is
                absent or was removed during the still;
                ``'camera_not_streaming'``, its feed is stopped;
                ``'other_led_lit'``, an LED other than the shown channel's is
                lit before the frame or lit it, and nothing is saved;
                ``'scope_held'``, a run took the scope while the still was
                queued behind other camera work, or a recording runs and the
                camera would have to change channels for the still (nothing
                is written, and the recording is unchanged);
                ``'scope_disconnected'``, the scope disconnected after the
                call and before the still started.
            ObjectiveUnknownError: no one can say which objective is in the
                light path, so the still would carry no scale: on a turret
                scope ``'slot_unknown'``, ``'slot_unassigned'`` or
                ``'slot_objective_not_in_catalog'``, the slot in the light path is not known,
                has no objective, or has one the catalog lacks; without a
                turret ``'objective_not_confirmed'``, no objective has been confirmed.
                Nothing is captured; the operation raises it, never the call.
                Also ``'slot_unknown'`` when a turret change begins as the
                frame is taken: the frame is not saved.
            PathRefusedError: ``'capture_location_unusable'``, the
                live folder cannot take the still; the operation raises it,
                never the call.
            CaptureFailedError: no frame passed, with the capture's own
                reason (``ScopeSession.capture_still``): ``'no_frame'``,
                ``'deadline_expired'``, ``'no_fresh_frame'``,
                ``'chunk_rejected'`` or ``'record_read_failed'``; the
                operation raises it, never the call.
            ImageSaveError: ``'image_save_failed'``, the frame was taken but
                the disk refused its file (a missing or read-only folder, a
                full disk, a denied permission); the operation raises it,
                never the call.
            LaneCallStillRunningError: ``'call_overran'``, the still has not
                finished within the bound a capture and its write are given,
                or ``'lane_closed'``, the scope disconnected while it ran: the
                still may yet be taken and saved, its file logged when it is,
                and a second still is refused until then (the
                ``HardwareCommandRefusedError`` above); the operation raises
                it, never the call.
            FrameDepthError: ``'frame_depth_exceeded'``, the frame holds a value
                above the significant bits it states, so it cannot be
                scaled; a fault in what wrote it; the operation raises it.
        """
        if not self._in_flight.acquire(blocking=False):
            raise HardwareCommandRefusedError('capture_in_flight', _MEMBER)
        try:
            request = _StillRequest(
                scope=self._scope,
                settings=self._settings_snapshot(),
                bullseye=bullseye,
                crosshairs=crosshairs,
                engineering_mode=self._engineering_mode(),
                channel_colors=self._channel_colors(),
                events=events if events is not None else RunEvents(),
            )
            waiter: concurrent.futures.Future = concurrent.futures.Future()
            # Marked running before the lane holds it, so only the lane
            # settles it and nothing releases the guard a second time
            # beside the lane. The guard is let go when the lane settles it,
            # before the caller is told, and never when the bound runs out:
            # a still past its bound may still run.
            waiter.set_running_or_notify_cancel()
            waiter.add_done_callback(lambda _: self._release_if_unrun(request))
            # Submitted on the caller's thread, under the caller's taking: a
            # diagnostic holding the scope takes a still under its own, and
            # a run that takes the scope after this returns finds the still
            # already on the lane. The caller waits as a capture of the channel
            # shown now waits, plus the write's own stall bound; a still
            # retaken on another shown channel shares the first capture's
            # budget.
            channel = self._shown_channel()
            channel_config = config_helpers.get_channel_configs(request.settings, [channel])[
                channel
            ]
            told = request.scope.imaging.submit_still(
                self._still_body,
                _MEMBER,
                args=(request,),
                waiter=waiter,
                timeout_s=_CAPTURE_RETRY_BUDGET_S,
                frames_summed=channel_config['frames_summed'],
                sum_delay_s=channel_config['exposure_ms'] / 1000,
                write_bound_s=WRITE_STALL_FATAL_S,
            )
        except BaseException:
            self._in_flight.release()
            raise
        return Operation.following(told)

    @api(in_process=True, admitted_by=(Admission.LANE_SUBMIT,))
    def save_still(
        self,
        *,
        bullseye: bool,
        crosshairs: bool,
        events: RunEvents | None = None,
    ) -> tuple[SavedStill, ...]:
        """Take one still and save it into the live folder, and wait for it.

        ``start_save_still``, waited for: returns once every file is on disk,
        and raises what its operation would.

        Args:
            bullseye: As ``start_save_still``; required.
            crosshairs: As ``start_save_still``; required.
            events: As ``start_save_still``.

        Returns:
            A ``SavedStill`` per file written, the unmarked file first.

        Raises:
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the
                UI thread; ``'blocking_on_worker'``, called on a lane's
                worker, which the still's own lane work could be waiting
                behind. ``start_save_still`` is the form either uses. Nothing
                was started.
            HardwareCommandRefusedError: as ``start_save_still``:
                ``'capture_in_flight'``, ``'not_connected'``,
                ``'camera_not_streaming'``, ``'other_led_lit'``,
                ``'scope_held'`` or ``'scope_disconnected'``.
            ObjectiveUnknownError: as ``start_save_still``: ``'slot_unknown'``,
                ``'slot_unassigned'``, ``'slot_objective_not_in_catalog'`` or
                ``'objective_not_confirmed'``.
            PathRefusedError: ``'capture_location_unusable'``, as
                ``start_save_still``.
            CaptureFailedError: as ``start_save_still``: ``'no_frame'``,
                ``'deadline_expired'``, ``'no_fresh_frame'``,
                ``'chunk_rejected'`` or ``'record_read_failed'``.
            ImageSaveError: ``'image_save_failed'``, as ``start_save_still``.
            LaneCallStillRunningError: ``'call_overran'`` or ``'lane_closed'``,
                as ``start_save_still``.
            FrameDepthError: ``'frame_depth_exceeded'``, as
                ``start_save_still``.
        """
        refuse_waiting_on_ui_thread('save_still')
        refuse_blocking_on_a_lane_worker('save_still')
        return self.start_save_still(
            bullseye=bullseye, crosshairs=crosshairs, events=events
        ).result()

    def _release_if_unrun(self, request: '_StillRequest') -> None:
        # Refused while queued or dropped before the lane ran the body, so
        # the body's own release never happens.
        if not request.body_started.is_set():
            self._in_flight.release()

    def _still_body(self, request: '_StillRequest') -> tuple[SavedStill, ...]:
        """The whole still on the camera worker: grab, record and write.

        One lane task, so no camera write can land between the grab and the
        record the save builds about it. The save reads the camera and LED
        when it builds that record; writing off the lane needs a record that
        travels with the frame, which the save does not yet take.
        """
        request.body_started.set()
        try:
            saved = self._capture_and_save(request)
            self._on_saved(saved[0].file.parent)
            return saved
        finally:
            self._sum_progress = None
            self._in_flight.release()

    def _grab_named(self, scope, capture_config) -> tuple[str, CapturedStill]:
        """The still and the channel it was taken under.

        The channel is the shown channel, the name a manual recording takes
        too, read on the lane, and the camera holds that channel's stored
        settings for the grab (``ImagingAPI.capture_holding_channel_on_lane``),
        which refuses it while another LED is lit. The shown channel is read
        again once the frame has passed: a channel shown during the grab
        (``show_channel``) means the frame is taken again on it, and every
        retake shares the first capture's budget. The frame's record says
        which LEDs lit it, and one other than the shown channel's refuses the
        still.

        Raises:
            CaptureFailedError: ``'deadline_expired'``, the shown channel kept
                changing past the first capture's budget; and whatever the
                capture raises.
            HardwareCommandRefusedError: ``'other_led_lit'``, another LED
                was lit before the grab or lit the frame.
        """
        started = time.monotonic()
        first_capture = None
        channel = self._shown_channel()
        while True:
            # The summing row is the imaged channel's, from the store the camera
            # is made to hold; the delay is a settle between summed frames.
            channel_config = config_helpers.get_channel_configs(
                self._settings_snapshot(), [channel]
            )[channel]
            # The lane-inline capture, not capture_still: this still is already
            # the lane task its taking admitted, and capture_still would be
            # admitted again, inline, against whatever holds the scope now -- a
            # run that took it after the still was put on the lane would refuse
            # the still it waits for. A sum is counted from before its first
            # frame, nothing kept yet, and a retake counts its own channel's sum.
            sum_count = channel_config['frames_summed']
            self._sum_progress = SumProgress(kept=0, of=sum_count) if sum_count > 1 else None
            still = scope.imaging.capture_holding_channel_on_lane(
                channel,
                _MEMBER,
                force_to_8bit=capture_config.capture_depth == 8,
                measure_saturation=True,
                timeout_s=_CAPTURE_RETRY_BUDGET_S,
                sum_count=sum_count,
                sum_iteration_callback=self._record_sum_progress,
            )
            if first_capture is None:
                first_capture = scope.imaging.last_capture_info
            shown = self._shown_channel()
            if shown == channel:
                if lit_other_than(
                    scope.illumination, channel, still.record.illumination_by_address_ma
                ):
                    raise HardwareCommandRefusedError('other_led_lit', _MEMBER)
                return channel, still
            if time.monotonic() - started > first_capture['deadline_s']:
                raise CaptureFailedError('deadline_expired')
            logger.info(
                f'[ManualCapture] The shown channel changed from {channel} to {shown} while '
                f'the still was taken; it is taken again on {shown}.'
            )
            channel = shown

    def _capture_and_save(self, request: '_StillRequest') -> tuple[SavedStill, ...]:
        scope = request.scope
        settings = request.settings
        capture_config = config_helpers.get_image_capture_config_from_settings(settings)

        # The live folder is asked of the location owner before anything is
        # captured, and only the levels inside it are created here.
        try:
            manual_folder = path_utils.require_capture_location(settings['live_folder']) / 'Manual'
        except path_utils.CaptureLocationError as exc:
            raise PathRefusedError(
                'capture_location_unusable', str(settings['live_folder']), str(exc)
            ) from exc
        _make_folder(settings, manual_folder)

        # An objective unknown now refuses the still before anything is
        # captured; which objective the file states is read after the grab.
        scope.runtime_state.resolve_current_objective()
        channel, still = self._grab_named(scope, capture_config)
        # After the grab, because the grab waits out a turret change asked
        # since the read above and keeps a frame through the objective it
        # turned in. A change leaves the slot unknown from its start and
        # records the new one only as its last move ends, before any frame
        # through it counts, so this read names the objective of the frame
        # the grab kept, or refuses for a change begun since.
        objective_id, _ = scope.runtime_state.resolve_current_objective()
        # How the file is rendered, the imaged channel's own stored choice, as
        # the drawer's toggle and a client's settings write leave it; a
        # channel that offers no False Color (transmitted light) carries none.
        false_color_on = 'false_color' in settings[channel] and settings[channel]['false_color']
        array = still.image
        save_folder = manual_folder
        if settings['separate_folder_per_channel']:
            save_folder = manual_folder / channel
            _make_folder(settings, save_folder)

        # The instrument's account of this frame, handed back with it.
        frame_record = still.record
        # A blown or dark still is kept and saved, and told here, once: the
        # capture records it and leaves the telling to whoever took it.
        if frame_record.blown:
            logger.warning(
                f'[ManualCapture] The still is {frame_record.saturated_fraction * 100.0:.0f}% '
                f'saturated -- likely over-exposure or a stale camera gain; the frame may '
                f'be unusable.'
            )
        if frame_record.dark:
            logger.warning(
                '[ManualCapture] The still is dark -- no pixel above the dark floor with '
                'illumination on -- and was saved.'
            )
        labware = scope.runtime_state.get_labware()
        # The frame's own depth (8 for uint8, a sum's the bits it can reach,
        # else the per-frame delivery stamp), from its record.
        significant_bits = still.significant_bits
        # Where the stage was, read beside the grab with the reader a
        # recording uses for every frame: an axis without its reference
        # answers no position, and the file then states none for it.
        fact = frame_fact(scope, to_plate=scope.runtime_state.plate_transform())

        # The well at the position the file records, read beside the grab.
        well_label = fact.well_label(labware)
        if well_label is None and scope.capabilities.has_xy_stage:
            # The image is real; only where it was taken is not known. It is
            # saved, and says so once, here -- the save takes this label, so
            # this is the one place it is known to be missing. A scope with no
            # XY stage has no well to know, and homing would not give it one.
            from _lumascope.modules.notification_center import notifications

            notifications.report_outcome(
                CapturePositionNotRecordedNotice(), solicited=False, category='Capture'
            )
        # A zero-well plate or an unknown position has no label; no leading
        # underscore for it.
        append = f'{well_label}_{channel}' if well_label else channel
        # The writer's own renderer, so a manual still and a protocol step
        # spell the turret slot the same way; an unknown slot, or no turret,
        # adds nothing.
        turret = scope.motion.turret_status if request.engineering_mode else None
        append = common_utils.build_step_name(
            common_utils.StepNameComponents(
                custom_prefix=append,
                turret_position=turret.slot if turret is not None else None,
            )
        )

        raw_path = save_image(
            scope,
            array,
            save_folder=save_folder,
            file_root='live_',
            append=append,
            tail_id_mode='increment',
            significant_bits=significant_bits,
            white_bits=frame_record.frame_significant_bits,
            channel=channel,
            false_color_on=false_color_on,
            channel_colors=request.channel_colors,
            output_format=capture_config.output_format_live,
            jpeg_quality=capture_config.jpg_quality,
            save_encoding=capture_config.save_encoding,
            plate_x_mm=fact.plate_x_mm,
            plate_y_mm=fact.plate_y_mm,
            stage_z_um=fact.z_um,
            objective_id=objective_id,
            frame_record=frame_record,
            labware=labware,
            well_label=well_label,
            # A manual still is taken where the stage stands; no autofocus
            # chose its focus.
            fallback_focus=None,
        )
        deliver_here(
            request.events.frame_captured,
            'frame_captured',
            FrameCaptured(
                array,
                frame_record.frames_summed,
                frame_record.frame_significant_bits,
                channel,
            ),
        )

        def saved(path: pathlib.Path, written: Any, bits: int) -> SavedStill:
            return SavedStill(
                file=path,
                channel=channel,
                objective_id=objective_id,
                x_mm=fact.plate_x_mm,
                y_mm=fact.plate_y_mm,
                z_um=fact.z_um,
                well_label=well_label,
                significant_bits=bits,
                output_format=capture_config.output_format_live,
                record=frame_record,
                statistics=image_utils.image_statistics(written),
            )

        stills = [saved(raw_path, array, significant_bits)]

        if request.bullseye or request.crosshairs:
            # The overlay is drawn on the 8-bit rendering the frame is shown
            # as: a sum against one frame's white, brighter, so its bullseye
            # bands sit where the sum is bright.
            overlay = image_utils.convert_sum_to_8bit(
                array, frame_record.frames_summed, frame_record.frame_significant_bits
            )
            if request.bullseye:
                overlay = capture_overlays.transform_to_bullseye(overlay)
            if request.crosshairs:
                overlay = capture_overlays.add_crosshairs(overlay)
            # Named after the unmarked file it copies, so the pair sorts
            # together and cannot be mismatched.
            raw_stem = image_utils.name_without_format(raw_path)
            # The 8-bit rendering's depth, whatever the frame's.
            overlay_bits = 8
            overlay_path = save_image(
                scope,
                overlay,
                save_folder=save_folder,
                file_root='',
                append=f'{raw_stem}_overlay',
                tail_id_mode='if_collision',
                significant_bits=overlay_bits,
                # Already the 8-bit rendering, shown as it is.
                white_bits=None,
                channel=channel,
                false_color_on=false_color_on,
                channel_colors=request.channel_colors,
                output_format=capture_config.output_format_live,
                jpeg_quality=capture_config.jpg_quality,
                save_encoding=capture_config.save_encoding,
                plate_x_mm=fact.plate_x_mm,
                plate_y_mm=fact.plate_y_mm,
                stage_z_um=fact.z_um,
                objective_id=objective_id,
                frame_record=frame_record,
                labware=labware,
                well_label=well_label,
                fallback_focus=None,
            )
            stills.append(saved(overlay_path, overlay, overlay_bits))

        # Both depths, because they differ: a scaled encoding left-justifies a
        # 12-bit capture to fill the 16-bit container, so the file is 16-bit
        # while the sensor gave 12, and logging one of them reads as a file
        # tagged at the wrong depth.
        saved_significant_bits = image_utils.written_significant_bits(
            capture_config.save_encoding,
            significant_bits,
            array.dtype,
            image_utils.is_color_image(array),
        )
        logger.info(
            f'[ManualCapture] encoding={capture_config.save_encoding} '
            f'capture_bits={significant_bits} saved_significant_bits={saved_significant_bits} '
            f'dtype={array.dtype} shape={array.shape} -> '
            f'{", ".join(s.file.name for s in stills)}'
        )
        return tuple(stills)


def _make_folder(settings: dict, folder: pathlib.Path) -> None:
    """Create ``folder`` inside the live folder, or refuse the still.

    Raises:
        PathRefusedError: ``'capture_location_unusable'``.
    """
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise PathRefusedError(
            'capture_location_unusable',
            str(settings['live_folder']),
            f'{folder.parent} is not an accessible save location. Check that it '
            'exists and any external drive is connected, then try again.',
        ) from exc


@dataclasses.dataclass(kw_only=True)
class _StillRequest:
    """Everything one still is decided from, fixed when it is asked for."""

    scope: 'Lumascope'
    settings: dict
    bullseye: bool
    crosshairs: bool
    engineering_mode: bool
    channel_colors: ChannelColors
    events: RunEvents
    # Set as the lane body's first act: after it, the body owns releasing
    # the in-flight guard.
    body_started: threading.Event = dataclasses.field(default_factory=threading.Event)
